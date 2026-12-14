//! The backend-pack host of kapsl-engine.
//!
//! A backend pack is a signed, separately installed backend build. This
//! crate resolves, verifies, installs and activates packs, loads them
//! in-process through the native pack ABI, and builds offline bundles of
//! them. It is built on `kapsl-engine-core`, which does not depend on it:
//! the model lifecycle reaches packs through the core's `BackendPacks`
//! port, which [`SignedBackendPacks`] implements.
//!
//! - `manager`: the signed index, the pack cache and `kapsl backend`
//! - `native`: the in-process loader and engine bridge of the pack ABI
//! - `llama_cpp`: the pack route of GGUF models
//! - `pack_route`: the pack of a model that no backend-specific route keeps
//! - `bundle`: offline bundles (`kapsl bundle`)
//! - `selection`: `kapsl backend-plan` and preliminary memory admission

mod bundle;
#[cfg(test)]
mod inventory_tests;
// Only a runtime with GPU pool authority makes KV pools.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
mod kv_pool;
mod llama_cpp;
mod manager;
mod native;
mod pack_route;
mod packs;
mod selection;
#[cfg(test)]
mod test_package;

pub use bundle::*;
pub(crate) use llama_cpp::*;
pub use manager::*;
pub use native::*;
pub use packs::*;
pub use selection::*;

use std::sync::atomic::{AtomicBool, Ordering};

/// Whether this process uses only the backend packs that are installed.
static OFFLINE: AtomicBool = AtomicBool::new(false);

/// Configure the backend packs of this process before any model lifecycle
/// work. Once an invocation is offline, later lifecycle operations cannot
/// weaken it.
pub fn configure_backend_packs(offline: bool) {
    if offline {
        OFFLINE.store(true, Ordering::Release);
    }
}

pub(crate) fn backend_packs_are_offline() -> bool {
    OFFLINE.load(Ordering::Acquire)
}

/// `KAPSL_LAZY_BACKENDS` (default on) lets a model load install the signed
/// pack it needs. Off, a load uses only packs already installed, as when Kapsl
/// is offline. `kapsl backend install` and `kapsl backend ensure` ignore it.
pub(crate) const LAZY_BACKENDS_ENV: &str = "KAPSL_LAZY_BACKENDS";

/// Whether a model load may use only packs already installed: Kapsl is
/// offline, or `KAPSL_LAZY_BACKENDS` turns installs at load time off.
pub(crate) fn installed_packs_only(offline: bool) -> bool {
    offline || !kapsl_engine_core::runtime::config::env_switch(LAZY_BACKENDS_ENV, true)
}

/// `DeviceInfo::total_memory` is reported in KiB, while pack manifests and
/// memory-governance snapshots use bytes.
pub(crate) fn guarded_host_memory_bytes(total_memory_kib: u64, guard_percent: u64) -> u64 {
    total_memory_kib
        .saturating_mul(1024)
        .saturating_mul(100_u64.saturating_sub(guard_percent))
        .saturating_div(100)
}

#[cfg(test)]
mod tests {
    use super::guarded_host_memory_bytes;

    #[test]
    fn guarded_host_memory_converts_kib_to_bytes() {
        assert_eq!(
            guarded_host_memory_bytes(16 * 1024 * 1024, 10),
            16 * 1024 * 1024 * 1024 * 9 / 10
        );
    }
}
