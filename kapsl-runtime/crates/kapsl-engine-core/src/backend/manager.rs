//! Signed backend-pack resolution and installation.
//!
//! A model package may select a backend policy, but it never supplies an
//! executable or URL.  Those deployment details come only from the signed
//! runtime-specific backend index handled here.

use ed25519_dalek::VerifyingKey;
use std::fmt;
use std::path::PathBuf;

mod cache;
mod checksums;
mod command;
mod extract;
mod files;
mod index;
mod install;
mod manifest;
mod select;
mod target;
mod validate;

pub(crate) use cache::*;
pub use command::*;
pub(crate) use extract::*;
pub(crate) use files::*;
// `index` and `validate` hold only helpers for the modules of this directory.
use index::*;
pub(crate) use manifest::*;
pub(crate) use select::*;
pub use target::*;
use validate::*;

pub(crate) const BACKEND_INDEX_SCHEMA_VERSION: u32 = 1;
pub(crate) const BACKEND_PACK_SCHEMA_VERSION: u32 = 1;
pub(crate) const BACKEND_RUNTIME_ABI: u32 = 1;
pub(crate) const MANAGED_VLLM_PACK_PROFILE: &str = "cu130-flash-attn";
pub(crate) const MANAGED_SGLANG_PACK_PROFILE: &str = "cu130";
pub(crate) const ONNX_CPU_PACK_PROFILE: &str = "cpu";
pub(crate) const ONNX_CUDA12_PACK_PROFILE: &str = "cuda12";
pub(crate) const ONNX_TENSORRT10_PACK_PROFILE: &str = "tensorrt10";
pub(crate) const STANDARD_NATIVE_ADAPTER_ABI: &str = "kapsl-backend-v1";
pub(crate) const LLAMA_CPP_CPU_PACK_PROFILE: &str = "cpu";
pub(crate) const LLAMA_CPP_CUDA12_PACK_PROFILE: &str = "cuda12";

const BACKEND_CACHE_ENV: &str = "KAPSL_BACKEND_CACHE_DIR";
const BACKEND_INDEX_URL_ENV: &str = "KAPSL_BACKEND_INDEX_URL";
const BACKEND_INDEX_PATH_ENV: &str = "KAPSL_BACKEND_INDEX_PATH";
const BACKEND_PUBLIC_KEYS_ENV: &str = "KAPSL_BACKEND_PUBLIC_KEYS";
const OFFLINE_ENV: &str = "KAPSL_OFFLINE";
const DEFAULT_DOWNLOAD_BASE_URL: &str = "https://downloads.kapsl.net";
const MAX_INDEX_BYTES: u64 = 8 * 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;
const INSTALL_SPACE_OVERHEAD_BYTES: u64 = 256 * 1024 * 1024;
const INSTALLED_SIZE_TOLERANCE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ARCHIVE_ENTRIES: usize = 250_000;
const INSTALL_RECORD_NAME: &str = ".kapsl-backend.json";
const PAYLOAD_MANIFEST_NAME: &str = "backend-pack.json";

#[derive(Debug)]
pub struct BackendManagerError(String);

impl BackendManagerError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for BackendManagerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for BackendManagerError {}

impl From<std::io::Error> for BackendManagerError {
    fn from(error: std::io::Error) -> Self {
        Self::new(error.to_string())
    }
}

pub(crate) type ManagerResult<T> = Result<T, BackendManagerError>;

#[derive(Clone)]
struct BackendManagerConfig {
    cache_root: PathBuf,
    runtime_version: String,
    index_url: String,
    index_path: Option<PathBuf>,
    offline: bool,
    trusted_keys: Vec<VerifyingKey>,
    allow_file_artifacts: bool,
}

#[derive(Clone)]
pub struct BackendManager {
    config: BackendManagerConfig,
}

impl BackendManager {
    pub fn from_env(force_offline: bool) -> ManagerResult<Self> {
        let runtime_version = runtime_release_version();
        let cache_root = backend_cache_root().ok_or_else(|| {
            BackendManagerError::new(
                "could not determine the local data directory for the backend cache; set KAPSL_BACKEND_CACHE_DIR",
            )
        })?;
        let index_url = std::env::var(BACKEND_INDEX_URL_ENV)
            .unwrap_or_else(|_| default_backend_index_url(&runtime_version));
        let index_path = std::env::var_os(BACKEND_INDEX_PATH_ENV).map(PathBuf::from);
        let offline = force_offline || env_flag(OFFLINE_ENV);
        let trusted_keys = trusted_public_keys()?;
        Ok(Self {
            config: BackendManagerConfig {
                cache_root,
                runtime_version,
                index_url,
                index_path,
                offline,
                trusted_keys,
                allow_file_artifacts: false,
            },
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        cache_root: PathBuf,
        runtime_version: &str,
        index_path: PathBuf,
        trusted_key: VerifyingKey,
        offline: bool,
    ) -> Self {
        Self {
            config: BackendManagerConfig {
                cache_root,
                runtime_version: runtime_version.to_string(),
                index_url: String::new(),
                index_path: Some(index_path),
                offline,
                trusted_keys: vec![trusted_key],
                allow_file_artifacts: true,
            },
        }
    }

    pub(crate) fn runtime_version(&self) -> &str {
        &self.config.runtime_version
    }

    pub(crate) fn installed_path(&self, pack: &BackendPackManifest) -> ManagerResult<PathBuf> {
        validate_cache_component("backend", &pack.backend)?;
        validate_cache_component("profile", &pack.profile)?;
        if pack.pack_version.trim().is_empty()
            || pack.platform.trim().is_empty()
            || pack.architecture.trim().is_empty()
        {
            return Err(BackendManagerError::new(
                "backend pack version, platform, and architecture must be non-empty",
            ));
        }
        Ok(self
            .runtime_cache_root()
            .join(&pack.backend)
            .join(&pack.profile))
    }
}

pub fn runtime_release_version() -> String {
    // The release workflow injects KAPSL_VERSION at compile time. Never accept
    // a process-time override here: cache namespaces, signed indexes, and ABI
    // compatibility must describe the binary that is actually executing.
    // Without one, the version is that of the `kapsl` package, which the build
    // script reads from its manifest.
    option_env!("KAPSL_VERSION")
        .unwrap_or(env!("KAPSL_ENGINE_PACKAGE_VERSION"))
        .to_string()
}

pub(crate) fn backend_cache_root() -> Option<PathBuf> {
    std::env::var_os(BACKEND_CACHE_ENV)
        .map(PathBuf::from)
        .or_else(|| dirs::data_local_dir().map(|path| path.join("kapsl/backends")))
}

pub(crate) fn current_platform() -> String {
    format!(
        "{}-{}",
        std::env::consts::OS,
        normalize_architecture(std::env::consts::ARCH)
    )
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

#[cfg(test)]
mod tests;
