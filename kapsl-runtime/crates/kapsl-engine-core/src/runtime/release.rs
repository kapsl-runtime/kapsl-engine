//! The release this binary belongs to and where its backend packs are cached.
//!
//! The managed-server environments and the backend-pack manager both find an
//! installed pack under `<cache root>/<release version>/`.

use std::path::PathBuf;

const BACKEND_CACHE_ENV: &str = "KAPSL_BACKEND_CACHE_DIR";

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
