//! What a pack has to match: the accelerator, the pack profile and the
//! host a backend is resolved for.

use crate::manager::{
    BackendPackManifest, LLAMA_CPP_CPU_PACK_PROFILE, LLAMA_CPP_CUDA12_PACK_PROFILE,
};
use kapsl_hal::device::DeviceInfo;

// The target a pack is resolved for is the engine core's.
pub use kapsl_engine_core::runtime::model::BackendTarget;
pub(crate) use kapsl_engine_core::runtime::model::{
    current_platform, host_has_cuda_packs, published_pack_accelerators, BackendAccelerator,
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum LlamaCppBackendPackProfile {
    Cpu,
    Cuda12,
}

impl LlamaCppBackendPackProfile {
    pub(crate) fn profile(self) -> &'static str {
        match self {
            Self::Cpu => LLAMA_CPP_CPU_PACK_PROFILE,
            Self::Cuda12 => LLAMA_CPP_CUDA12_PACK_PROFILE,
        }
    }

    pub(crate) fn accelerator(self) -> BackendAccelerator {
        match self {
            Self::Cpu => BackendAccelerator::Cpu,
            Self::Cuda12 => BackendAccelerator::Cuda,
        }
    }
}

/// Whether signed llama.cpp packs exist for `platform`. Kapsl serves GGUF
/// models only from them.
pub(crate) fn packs_published_for(platform: &str) -> bool {
    !published_pack_accelerators(platform).is_empty()
}

/// Why a GGUF model cannot be served on `platform`, which has no signed
/// packs.
pub(crate) fn packs_unpublished(manifest: &kapsl_core::Manifest, platform: &str) -> String {
    format!(
        "model `{}` needs a signed backend pack, and none is published for {platform}",
        manifest.project_name
    )
}

pub(super) fn ensure_llama_profile(
    manifest: &kapsl_core::Manifest,
    device_info: &DeviceInfo,
    requested: Option<&BackendTarget>,
) -> Option<LlamaCppBackendPackProfile> {
    match requested {
        Some(target) => crate::llama_cpp_pack_profile_for_target(manifest, target.accelerator),
        None => crate::llama_cpp_pack_profile_for_manifest(manifest, device_info),
    }
}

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
