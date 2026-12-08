//! Reading a bundle's manifest and checking it: its shape, its paths
//! and digests, the checksum inventory and the extracted tree.

use crate::bundle::{
    read_bounded, BundleManifest, BUNDLE_CACHE_ENV, BUNDLE_CHECKSUMS_PATH, BUNDLE_INDEX_PATH,
    BUNDLE_INDEX_SIGNATURE_PATH, BUNDLE_LICENSES_PATH, BUNDLE_MANIFEST_NAME, BUNDLE_SCHEMA_VERSION,
    MAX_BUNDLE_MANIFEST_BYTES, MAX_BUNDLE_PAYLOAD_BYTES,
};
use crate::sha256_file;
use flate2::read::GzDecoder;
use kapsl_engine_core::runtime::release::backend_cache_root;
use kapsl_engine_core::DynError;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use tar::Archive;

pub(super) fn inspect_bundle_manifest(path: &Path) -> Result<BundleManifest, DynError> {
    let file = File::open(path)?;
    let decoder = GzDecoder::new(file);
    let mut archive = Archive::new(decoder);
    for (position, entry) in archive.entries()?.enumerate() {
        if position > 64 {
            break;
        }
        let entry = entry?;
        if entry.path()?.as_ref() == Path::new(BUNDLE_MANIFEST_NAME) {
            if entry.size() > MAX_BUNDLE_MANIFEST_BYTES {
                return Err("Offline bundle manifest exceeds its size limit".into());
            }
            let mut bytes = Vec::new();
            entry
                .take(MAX_BUNDLE_MANIFEST_BYTES + 1)
                .read_to_end(&mut bytes)?;
            return Ok(serde_json::from_slice(&bytes)?);
        }
    }
    Err(format!("{} does not contain {BUNDLE_MANIFEST_NAME}", path.display()).into())
}

pub(super) fn read_bundle_manifest_file(path: &Path) -> Result<BundleManifest, DynError> {
    Ok(serde_json::from_slice(&read_bounded(
        path,
        MAX_BUNDLE_MANIFEST_BYTES,
    )?)?)
}

pub(super) fn validate_bundle_manifest_shape(manifest: &BundleManifest) -> Result<(), DynError> {
    if manifest.schema_version != BUNDLE_SCHEMA_VERSION {
        return Err(format!(
            "Unsupported offline bundle schema {}; expected {}",
            manifest.schema_version, BUNDLE_SCHEMA_VERSION
        )
        .into());
    }
    if manifest.models.is_empty() {
        return Err("Offline bundle contains no models".into());
    }
    if manifest.total_payload_bytes == 0 || manifest.total_payload_bytes > MAX_BUNDLE_PAYLOAD_BYTES
    {
        return Err(format!(
            "Offline bundle declares invalid payload size {}",
            manifest.total_payload_bytes
        )
        .into());
    }
    validate_sha256_text(&manifest.backend_index_sha256)?;
    validate_sha256_text(&manifest.backend_index_signature_sha256)?;
    validate_sha256_text(&manifest.checksums_sha256)?;
    validate_sha256_text(&manifest.licenses_sha256)?;
    for model in &manifest.models {
        validate_bundle_relative_path(&model.path)?;
        if !model.path.starts_with("models/")
            || !model.path.to_ascii_lowercase().ends_with(".aimod")
        {
            return Err(format!(
                "Bundled model path must be models/*.aimod: `{}`",
                model.path
            )
            .into());
        }
        validate_sha256_text(&model.sha256)?;
    }
    for backend in &manifest.backends {
        validate_bundle_relative_path(&backend.path)?;
        if !backend.path.starts_with("backends/")
            || !backend.path.to_ascii_lowercase().ends_with(".tar.gz")
        {
            return Err(format!(
                "Bundled backend path must be backends/*.tar.gz: `{}`",
                backend.path
            )
            .into());
        }
        validate_sha256_text(&backend.sha256)?;
    }
    Ok(())
}

pub(super) fn bundle_cache_root() -> Result<PathBuf, DynError> {
    if let Some(path) = std::env::var_os(BUNDLE_CACHE_ENV) {
        return Ok(PathBuf::from(path));
    }
    let data_root = backend_cache_root()
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .ok_or("Could not determine bundle cache directory; set KAPSL_BUNDLE_CACHE_DIR")?;
    Ok(data_root.join("bundles"))
}

pub(super) fn validate_bundle_relative_path(value: &str) -> Result<(), DynError> {
    let path = Path::new(value);
    if value.is_empty()
        || path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(format!("Invalid path in offline bundle manifest: `{value}`").into());
    }
    Ok(())
}

fn validate_sha256_text(value: &str) -> Result<(), DynError> {
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!("Invalid SHA-256 digest in offline bundle: `{value}`").into());
    }
    Ok(())
}

pub(super) fn verify_digest(path: &Path, expected: &str, label: &str) -> Result<(), DynError> {
    let actual = sha256_file(path)?;
    if actual != expected.to_ascii_lowercase() {
        return Err(format!(
            "Offline bundle {label} failed checksum verification: expected {expected}, got {actual}"
        )
        .into());
    }
    Ok(())
}

pub(super) fn verify_checksum_inventory(
    root: &Path,
    manifest: &BundleManifest,
) -> Result<(), DynError> {
    let bytes = read_bounded(&root.join(BUNDLE_CHECKSUMS_PATH), 8 * 1024 * 1024)?;
    let text = std::str::from_utf8(&bytes)?;
    let expected = [
        (
            BUNDLE_INDEX_PATH.to_string(),
            manifest.backend_index_sha256.clone(),
        ),
        (
            BUNDLE_INDEX_SIGNATURE_PATH.to_string(),
            manifest.backend_index_signature_sha256.clone(),
        ),
        (
            BUNDLE_LICENSES_PATH.to_string(),
            manifest.licenses_sha256.clone(),
        ),
    ]
    .into_iter()
    .chain(
        manifest
            .models
            .iter()
            .map(|model| (model.path.clone(), model.sha256.clone())),
    )
    .chain(
        manifest
            .backends
            .iter()
            .map(|backend| (backend.path.clone(), backend.sha256.clone())),
    )
    .collect::<BTreeMap<_, _>>();
    let mut seen = HashSet::new();
    for (line_number, line) in text.lines().enumerate() {
        let (digest, path) = line.split_once("  ").ok_or_else(|| {
            format!(
                "Invalid checksum inventory line {} in offline bundle",
                line_number + 1
            )
        })?;
        validate_sha256_text(digest)?;
        validate_bundle_relative_path(path)?;
        if !seen.insert(path.to_string()) {
            return Err(format!("Duplicate checksum inventory path `{path}`").into());
        }
        let expected_digest = expected.get(path).ok_or_else(|| {
            format!("Unexpected checksum inventory path `{path}` in offline bundle")
        })?;
        if !digest.eq_ignore_ascii_case(expected_digest) {
            return Err(format!(
                "Checksum inventory digest for `{path}` does not match the bundle manifest"
            )
            .into());
        }
        verify_digest(&root.join(path), digest, path)?;
    }
    if seen.is_empty() {
        return Err("Offline bundle checksum inventory is empty".into());
    }
    let expected_paths = expected.keys().cloned().collect::<HashSet<_>>();
    if seen != expected_paths {
        let missing = expected_paths
            .difference(&seen)
            .cloned()
            .collect::<Vec<_>>();
        let unexpected = seen
            .difference(&expected_paths)
            .cloned()
            .collect::<Vec<_>>();
        return Err(format!(
            "Offline bundle checksum inventory does not match its manifest (missing: {missing:?}, unexpected: {unexpected:?})"
        )
        .into());
    }
    Ok(())
}

pub(super) fn verify_bundle_tree(root: &Path, manifest: &BundleManifest) -> Result<(), DynError> {
    let allowed = [
        BUNDLE_MANIFEST_NAME.to_string(),
        BUNDLE_INDEX_PATH.to_string(),
        BUNDLE_INDEX_SIGNATURE_PATH.to_string(),
        BUNDLE_CHECKSUMS_PATH.to_string(),
        BUNDLE_LICENSES_PATH.to_string(),
    ]
    .into_iter()
    .chain(manifest.models.iter().map(|model| model.path.clone()))
    .chain(manifest.backends.iter().map(|backend| backend.path.clone()))
    .map(PathBuf::from)
    .collect::<HashSet<_>>();

    fn visit(root: &Path, path: &Path, allowed: &HashSet<PathBuf>) -> Result<(), DynError> {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let entry_path = entry.path();
            let metadata = fs::symlink_metadata(&entry_path)?;
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "Offline bundle contains an unsupported symlink: {}",
                    entry_path.display()
                )
                .into());
            }
            if metadata.is_dir() {
                visit(root, &entry_path, allowed)?;
                continue;
            }
            let relative = entry_path.strip_prefix(root)?;
            if !metadata.is_file() || !allowed.contains(relative) {
                return Err(format!(
                    "Offline bundle contains an undeclared entry: {}",
                    relative.display()
                )
                .into());
            }
        }
        Ok(())
    }

    visit(root, root, &allowed)
}
