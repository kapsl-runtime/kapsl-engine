//! What a pack has to match: the accelerator and the host a backend is
//! resolved for.

use crate::manager::BackendPackManifest;

// The target a pack is resolved for is the engine core's.
pub use kapsl_engine_core::runtime::model::BackendTarget;
pub(crate) use kapsl_engine_core::runtime::model::{
    current_platform, published_pack_accelerators, BackendAccelerator,
};

/// Constraints a signed pack declares, for comparison against a host later.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackConstraints {
    /// For example `cuda` or `cpu`.
    pub accelerator: String,
    pub minimum_cuda: Option<String>,
    pub minimum_driver: Option<String>,
}

impl PackConstraints {
    pub(super) fn of(pack: &BackendPackManifest) -> Self {
        Self {
            accelerator: pack.accelerator_profile.clone(),
            minimum_cuda: pack.minimum_cuda.clone(),
            minimum_driver: pack.minimum_driver.clone(),
        }
    }
}
