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

/// The accelerators signed llama.cpp and ONNX Runtime packs are published for
/// on `platform`. Linux x86_64 has CPU, CUDA and TensorRT packs (llama.cpp
/// serves a TensorRT target from its CUDA pack). The other release platforms
/// have CPU packs only, and any other platform has none.
pub(crate) fn published_pack_accelerators(platform: &str) -> &'static [BackendAccelerator] {
    match platform {
        "linux-x86_64" => &[
            BackendAccelerator::Cpu,
            BackendAccelerator::Cuda,
            BackendAccelerator::TensorRt,
        ],
        "linux-aarch64" | "macos-aarch64" | "windows-x86_64" => &[BackendAccelerator::Cpu],
        _ => &[],
    }
}

/// Whether signed llama.cpp and ONNX Runtime packs exist for `platform`. Kapsl
/// serves GGUF and ONNX models only from them.
pub(crate) fn packs_published_for(platform: &str) -> bool {
    !published_pack_accelerators(platform).is_empty()
}

/// Why a GGUF or ONNX model cannot be served on `platform`, which has no
/// signed packs.
pub(crate) fn packs_unpublished(manifest: &kapsl_core::Manifest, platform: &str) -> String {
    format!(
        "model `{}` needs a signed backend pack, and none is published for {platform}",
        manifest.project_name
    )
}

/// Whether this host's packs can use its CUDA device. Off Linux x86_64 only
/// CPU packs are published, whatever the hardware.
pub(crate) fn host_has_cuda_packs(device_info: &DeviceInfo) -> bool {
    device_info.has_cuda
        && published_pack_accelerators(&current_platform()).contains(&BackendAccelerator::Cuda)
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
    /// This host as a pack target. Its accelerator is CUDA only where CUDA
    /// packs are published: elsewhere the host's packs are the CPU ones.
    pub fn current(device_info: &DeviceInfo) -> Self {
        let cuda = device_info
            .devices
            .iter()
            .find(|device| device.backend == DeviceBackend::Cuda);
        Self {
            platform: current_platform(),
            architecture: std::env::consts::ARCH.to_string(),
            accelerator: if host_has_cuda_packs(device_info) {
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
        // A release platform without CUDA packs has no CUDA runtime family to
        // prepare for. Unknown platforms are left to the pack checks.
        let published = published_pack_accelerators(&platform);
        if !published.is_empty() && !published.contains(&accelerator) {
            return Err(format!(
                "Invalid target `{requested}`: Kapsl on {platform} runs on the CPU only; use {platform}-cpu"
            ));
        }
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
