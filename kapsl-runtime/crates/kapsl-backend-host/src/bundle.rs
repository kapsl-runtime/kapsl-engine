//! Offline `.kapsl-bundle` creation and activation.
//!
//! Bundles carry the exact signed backend index and pack archives used on the
//! preparation machine. The offline runtime feeds those artifacts back through
//! `BackendManager`; there is no weaker import-only verification path.

use crate::BackendPackManifest;
use kapsl_engine_core::DynError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};
use tar::Builder;

mod activate;
mod create;
mod target;
mod verify;
pub use activate::*;
pub use create::*;
use target::*;
use verify::*;

const BUNDLE_SCHEMA_VERSION: u32 = 1;
const BUNDLE_MANIFEST_NAME: &str = "bundle-manifest.json";
const BUNDLE_INDEX_PATH: &str = "backend-index.json";
const BUNDLE_INDEX_SIGNATURE_PATH: &str = "signatures/backend-index.json.sig";
const BUNDLE_CHECKSUMS_PATH: &str = "checksums/SHA256SUMS";
const BUNDLE_LICENSES_PATH: &str = "licenses/backend-notices.json";
const BUNDLE_CACHE_ENV: &str = "KAPSL_BUNDLE_CACHE_DIR";
const MAX_BUNDLE_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;
const MAX_BUNDLE_PAYLOAD_BYTES: u64 = 1024 * 1024 * 1024 * 1024;
const BUNDLE_EXTRACTION_OVERHEAD_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct BundleTarget {
    platform: String,
    architecture: String,
    accelerator: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct BundledModel {
    name: String,
    path: String,
    sha256: String,
    bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct BundledBackend {
    backend: String,
    profile: String,
    path: String,
    sha256: String,
    bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct BundleManifest {
    schema_version: u32,
    runtime_version: String,
    created_at_unix_seconds: u64,
    target: BundleTarget,
    total_payload_bytes: u64,
    backend_index_sha256: String,
    backend_index_signature_sha256: String,
    checksums_sha256: String,
    licenses_sha256: String,
    models: Vec<BundledModel>,
    backends: Vec<BundledBackend>,
}

struct PreparedPack {
    manifest: BackendPackManifest,
    archive: PathBuf,
    bundle_path: String,
}

/// What `kapsl bundle` asks for. The command line's own argument type is in
/// `app/cli`, which converts it into this.
#[derive(Debug)]
pub struct BundleRequest {
    /// The .aimod packages to include.
    pub model: Vec<PathBuf>,
    /// Output .kapsl-bundle path.
    pub output: PathBuf,
    /// Target host, for example linux-x86_64-cuda or linux-x86_64-cpu.
    pub target: Option<String>,
    /// Resolve signed backend archives from this local directory instead of
    /// downloading them.
    pub backend_artifacts_dir: Option<PathBuf>,
}

/// What `write_bundle` wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleSummary {
    pub output: PathBuf,
    pub models: usize,
    /// Distinct backend packs; models that share one store it once.
    pub backend_packs: usize,
    /// For example `linux-x86_64-cuda`.
    pub target: String,
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, DynError> {
    let file = File::open(path)?;
    if file.metadata()?.len() > limit {
        return Err(format!("{} exceeds its {} byte limit", path.display(), limit).into());
    }
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(format!("{} exceeds its {} byte limit", path.display(), limit).into());
    }
    Ok(bytes)
}

fn append_bytes<W: Write>(
    archive: &mut Builder<W>,
    path: &str,
    bytes: &[u8],
    mode: u32,
) -> std::io::Result<()> {
    let mut header = tar::Header::new_gnu();
    header.set_size(bytes.len() as u64);
    header.set_mode(mode);
    header.set_mtime(0);
    header.set_cksum();
    archive.append_data(&mut header, path, bytes)
}

fn append_file<W: Write>(
    archive: &mut Builder<W>,
    path: &str,
    source: &Path,
    mode: u32,
) -> std::io::Result<()> {
    let mut file = File::open(source)?;
    let mut header = tar::Header::new_gnu();
    header.set_size(file.metadata()?.len());
    header.set_mode(mode);
    header.set_mtime(0);
    header.set_cksum();
    archive.append_data(&mut header, path, &mut file)
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn sanitize_bundle_name(value: &str) -> String {
    let sanitized = value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '.' | '-' | '_') {
                character
            } else {
                '_'
            }
        })
        .collect::<String>();
    if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        "item".to_string()
    } else {
        sanitized
    }
}

fn unique_nonce() -> String {
    format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    )
}

fn bundle_process_path_lock(path: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<BTreeMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let locks = LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut locks = locks
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    locks
        .entry(path.to_path_buf())
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

#[cfg(test)]
mod tests;
