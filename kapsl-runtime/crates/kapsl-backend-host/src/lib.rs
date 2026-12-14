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
//! - `kv_pool`: the engine-owned KV pools a native pack may take
//! - `pack_route`: the pack the signed index chooses for a model
//! - `bundle`: offline bundles (`kapsl bundle`)
//! - `selection`: `kapsl backend-plan`

mod bundle;
#[cfg(test)]
mod inventory_tests;
// Only a runtime with GPU pool authority makes KV pools.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
mod kv_pool;
mod manager;
mod native;
mod pack_route;
mod packs;
mod selection;
#[cfg(test)]
mod test_package;

pub use bundle::*;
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
