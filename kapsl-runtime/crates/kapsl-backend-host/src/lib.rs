//! The backend-pack host of kapsl-engine.
//!
//! A backend pack is a signed, separately installed backend build. This
//! crate resolves, verifies, installs and activates packs, loads them
//! in-process through the native pack ABI, and builds offline bundles of
//! them. It is built on `kapsl-engine-core`, which does not depend on it.
//!
//! - `manager`: the signed index, the pack cache and `kapsl backend`
//! - `native`: the in-process loader and engine bridge of the pack ABI
//! - `kv_pool`: the engine-owned KV pools a native pack may take
//! - `pack_route`: the pack the signed index chooses for a model
//! - `bundle`: offline bundles (`kapsl bundle`)
//! - `selection`: `kapsl backend-plan`
//! - `offers`: the backends the guided `kapsl build` and `kapsl run` offer
//!   for a model

mod bundle;
#[cfg(test)]
mod inventory_tests;
// Only a runtime with GPU pool authority makes KV pools.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
mod kv_pool;
mod manager;
mod native;
mod offers;
mod pack_route;
mod selection;
#[cfg(test)]
mod test_package;

pub use bundle::*;
pub use manager::*;
pub use native::*;
pub use offers::{backends_running, backends_serving, BackendOffer};
pub use selection::*;

/// `KAPSL_LAZY_BACKENDS` (default on) lets a model load install the signed
/// pack it needs. Off, a load uses only packs already installed, as when Kapsl
/// is offline. `kapsl backend install` and `kapsl backend ensure` ignore it.
pub(crate) const LAZY_BACKENDS_ENV: &str = "KAPSL_LAZY_BACKENDS";

/// Whether a model load may use only packs already installed: Kapsl is
/// offline, or `KAPSL_LAZY_BACKENDS` turns installs at load time off.
pub(crate) fn installed_packs_only(offline: bool) -> bool {
    offline || !kapsl_engine_core::runtime::config::env_switch(LAZY_BACKENDS_ENV, true)
}
