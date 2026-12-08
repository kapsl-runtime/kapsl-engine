//! What a pack has to match: the accelerator, the pack profile and the
//! host a backend is resolved for.

use crate::manager::{
    current_platform, BackendPackManifest, LLAMA_CPP_CPU_PACK_PROFILE,
    LLAMA_CPP_CUDA12_PACK_PROFILE, ONNX_CPU_PACK_PROFILE, ONNX_CUDA12_PACK_PROFILE,
    ONNX_TENSORRT10_PACK_PROFILE,
};
use kapsl_hal::device::{DeviceBackend, DeviceInfo};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BackendAccelerator {
    Cpu,
    Cuda,
    TensorRt,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum OnnxBackendPackProfile {
    Cpu,
    Cuda12,
    TensorRt10,
}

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

impl OnnxBackendPackProfile {
    pub(crate) fn profile(self) -> &'static str {
        match self {
            Self::Cpu => ONNX_CPU_PACK_PROFILE,
            Self::Cuda12 => ONNX_CUDA12_PACK_PROFILE,
            Self::TensorRt10 => ONNX_TENSORRT10_PACK_PROFILE,
        }
    }

    pub(crate) fn provider(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda12 => "cuda",
            Self::TensorRt10 => "tensorrt",
        }
    }

    pub(crate) fn accelerator(self) -> BackendAccelerator {
        match self {
            Self::Cpu => BackendAccelerator::Cpu,
            Self::Cuda12 => BackendAccelerator::Cuda,
            Self::TensorRt10 => BackendAccelerator::TensorRt,
        }
    }
}

impl BackendAccelerator {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::TensorRt => "tensorrt",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BackendTarget {
    pub(crate) platform: String,
    pub(crate) architecture: String,
    pub(crate) accelerator: BackendAccelerator,
    pub(crate) cuda_version: Option<String>,
    pub(crate) driver_version: Option<String>,
}

impl BackendTarget {
    pub fn current(device_info: &DeviceInfo) -> Self {
        let cuda = device_info
            .devices
            .iter()
            .find(|device| device.backend == DeviceBackend::Cuda);
        Self {
            platform: current_platform(),
            architecture: std::env::consts::ARCH.to_string(),
            accelerator: if device_info.has_cuda {
                BackendAccelerator::Cuda
            } else {
                BackendAccelerator::Cpu
            },
            cuda_version: cuda.and_then(|device| device.cuda_version.clone()),
            driver_version: cuda.and_then(|device| device.driver_version.clone()),
        }
    }

    /// Parse `<os>-<architecture>-<cpu|cuda|tensorrt>` into a synthetic target
    /// that names a runtime family rather than a particular host.
    pub(crate) fn from_triple(requested: &str) -> Result<Self, String> {
        let (platform, accelerator) = [
            ("-tensorrt", BackendAccelerator::TensorRt),
            ("-cuda", BackendAccelerator::Cuda),
            ("-cpu", BackendAccelerator::Cpu),
        ]
        .into_iter()
        .find_map(|(suffix, accelerator)| {
            requested
                .strip_suffix(suffix)
                .map(|platform| (platform.to_string(), accelerator))
        })
        .ok_or_else(|| {
            format!(
                "Invalid target `{requested}`; expected <os>-<architecture>-cpu, -cuda, or -tensorrt"
            )
        })?;
        let architecture = platform
            .rsplit_once('-')
            .map(|(_, architecture)| architecture.to_string())
            .ok_or_else(|| format!("Invalid target platform `{platform}`"))?;
        Ok(Self {
            platform,
            architecture,
            accelerator,
            // A cross-target names a runtime family, not a particular host.
            // Actual minimum versions are enforced again on bundle activation.
            cuda_version: (accelerator != BackendAccelerator::Cpu).then(|| "999.0".to_string()),
            driver_version: (accelerator != BackendAccelerator::Cpu).then(|| "9999.0".to_string()),
        })
    }
}

/// Whether `backend ensure` should plan for CUDA. An explicit target replaces
/// hardware probing entirely.
pub(super) fn ensure_has_cuda(device_info: &DeviceInfo, requested: Option<&BackendTarget>) -> bool {
    requested.map_or(device_info.has_cuda, |target| {
        target.accelerator != BackendAccelerator::Cpu
    })
}

pub(super) fn ensure_onnx_profile(
    manifest: &kapsl_core::Manifest,
    device_info: &DeviceInfo,
    requested: Option<&BackendTarget>,
) -> Result<Option<OnnxBackendPackProfile>, String> {
    match requested {
        Some(target) => crate::onnx_pack_profile_for_target(manifest, target.accelerator),
        None => crate::onnx_pack_profile_for_manifest(manifest, device_info),
    }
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
