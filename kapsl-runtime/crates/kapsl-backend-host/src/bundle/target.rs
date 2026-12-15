//! The host a bundle is built for: the target of each pack profile and
//! the target a request or the running host resolves to.

use crate::bundle::BundleTarget;
use crate::{
    current_platform, BackendAccelerator, BackendTarget, LlamaCppBackendPackProfile,
    OnnxBackendPackProfile,
};
use kapsl_engine_core::runtime::resources::{no_cuda_reason, BUILD_USES_CUDA};
use kapsl_engine_core::DynError;
use kapsl_hal::device::DeviceInfo;

pub(super) fn target_for_onnx_profile(
    target: &BackendTarget,
    profile: OnnxBackendPackProfile,
) -> BackendTarget {
    let mut resolved = target.clone();
    resolved.accelerator = profile.accelerator();
    if profile == OnnxBackendPackProfile::Cpu {
        resolved.cuda_version = None;
        resolved.driver_version = None;
    }
    resolved
}

pub(super) fn target_for_llama_profile(
    target: &BackendTarget,
    profile: LlamaCppBackendPackProfile,
) -> BackendTarget {
    let mut resolved = target.clone();
    resolved.accelerator = profile.accelerator();
    if profile == LlamaCppBackendPackProfile::Cpu {
        resolved.cuda_version = None;
        resolved.driver_version = None;
    }
    resolved
}

pub(super) fn target_for_accelerator_profile(
    target: &BackendTarget,
    accelerator_profile: &str,
) -> Result<BackendTarget, DynError> {
    let accelerator = match accelerator_profile.trim().to_ascii_lowercase().as_str() {
        "cpu" => BackendAccelerator::Cpu,
        "cuda" => BackendAccelerator::Cuda,
        "tensorrt" => BackendAccelerator::TensorRt,
        other => {
            return Err(format!(
                "Signed bundle backend declares unsupported accelerator profile `{other}`"
            )
            .into())
        }
    };
    let mut resolved = target.clone();
    resolved.accelerator = accelerator;
    if accelerator == BackendAccelerator::Cpu {
        resolved.cuda_version = None;
        resolved.driver_version = None;
    }
    Ok(resolved)
}

pub(super) fn resolve_bundle_target(
    requested: Option<&str>,
    device_info: &DeviceInfo,
) -> Result<(BackendTarget, BundleTarget), DynError> {
    if let Some(requested) = requested {
        let target = BackendTarget::from_triple(requested)?;
        let manifest = BundleTarget {
            platform: target.platform.clone(),
            architecture: target.architecture.clone(),
            accelerator: target.accelerator.as_str().to_string(),
        };
        return Ok((target, manifest));
    }

    let target = BackendTarget::current(device_info);
    let manifest = BundleTarget {
        platform: target.platform.clone(),
        architecture: target.architecture.clone(),
        accelerator: target.accelerator.as_str().to_string(),
    };
    Ok((target, manifest))
}

pub(super) fn target_for_bundle_host(
    declared: &BundleTarget,
    device_info: &DeviceInfo,
) -> Result<BackendTarget, DynError> {
    if declared.platform != current_platform() {
        return Err(format!(
            "Offline bundle targets {}, but this host is {}",
            declared.platform,
            current_platform()
        )
        .into());
    }
    let platform_architecture = declared
        .platform
        .rsplit_once('-')
        .map(|(_, architecture)| architecture)
        .ok_or_else(|| format!("Invalid offline bundle platform `{}`", declared.platform))?;
    if normalize_bundle_architecture(platform_architecture)
        != normalize_bundle_architecture(&declared.architecture)
        || normalize_bundle_architecture(&declared.architecture)
            != normalize_bundle_architecture(std::env::consts::ARCH)
    {
        return Err(format!(
            "Offline bundle architecture {} does not match platform {} or host {}",
            declared.architecture,
            declared.platform,
            std::env::consts::ARCH
        )
        .into());
    }
    let accelerator = match declared.accelerator.as_str() {
        "cpu" => BackendAccelerator::Cpu,
        "cuda" => BackendAccelerator::Cuda,
        "tensorrt" => BackendAccelerator::TensorRt,
        other => return Err(format!("Unsupported bundle accelerator `{other}`").into()),
    };
    if accelerator != BackendAccelerator::Cpu && !device_info.has_cuda {
        return Err(format!(
            "Offline bundle requires {}, but {}",
            declared.accelerator,
            no_cuda_reason(BUILD_USES_CUDA)
        )
        .into());
    }
    let mut target = BackendTarget::current(device_info);
    target.accelerator = accelerator;
    target.platform = declared.platform.clone();
    target.architecture = declared.architecture.clone();
    Ok(target)
}

fn normalize_bundle_architecture(value: &str) -> &str {
    match value {
        "amd64" => "x86_64",
        "arm64" => "aarch64",
        other => other,
    }
}
