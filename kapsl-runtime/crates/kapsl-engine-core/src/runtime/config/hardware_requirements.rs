//! Whether a machine meets a package's hardware requirements.
//!
//! The engine's own copy of the check `kapsl_backends::BackendFactory` makes,
//! so a build without the embedded backends checks packages the same way.

use super::cuda_version_at_least;
use kapsl_core::HardwareRequirements;
use kapsl_hal::device::{Device, DeviceInfo};

/// Check `requirements` against the machine: enough host memory, and at least
/// one of the preferred and fallback providers present with a device that has
/// enough VRAM and a new enough CUDA version. A package that names no provider
/// passes; the CPU provider always passes.
pub(crate) fn validate_hardware_requirements(
    requirements: &HardwareRequirements,
    device_info: &DeviceInfo,
) -> Result<(), String> {
    if let Some(min_mem_mb) = requirements.min_memory_mb {
        // The probe reports host memory in KiB.
        let available_mb = device_info.total_memory / 1024;
        if available_mb < min_mem_mb {
            return Err(format!(
                "Insufficient memory: need {min_mem_mb}MB, have {available_mb}MB"
            ));
        }
    }

    let providers: Vec<&String> = requirements
        .preferred_provider
        .iter()
        .chain(requirements.fallback_providers.iter())
        .collect();
    if providers.is_empty() {
        return Ok(());
    }

    let strategy = requirements
        .strategy
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let allow_multi = matches!(
        strategy.as_str(),
        "pool"
            | "round-robin"
            | "data-parallel"
            | "pipeline"
            | "pipeline-parallel"
            | "tensor-parallel"
            | "auto"
    );

    let mut reasons = Vec::new();
    for provider in providers {
        let provider_lower = provider.to_lowercase();
        let backend_key = match provider_lower.as_str() {
            "tensorrt" => "cuda",
            "coreml" => "metal",
            other => other,
        };
        if backend_key == "cpu" {
            return Ok(());
        }
        if !device_info.has_provider(backend_key) {
            reasons.push(format!("Provider {provider} not available"));
            continue;
        }
        let is_backend =
            |device: &&Device| device.backend.to_string().to_lowercase() == backend_key;

        if allow_multi {
            if device_info
                .devices
                .iter()
                .filter(is_backend)
                .any(|device| device_problem(requirements, backend_key, device).is_none())
            {
                return Ok(());
            }
            reasons.push(format!(
                "No devices meet requirements for provider {provider}"
            ));
            continue;
        }

        let device_id = requirements.device_id.unwrap_or(0) as usize;
        let Some(device) = device_info
            .devices
            .iter()
            .filter(is_backend)
            .find(|device| device.id == device_id)
        else {
            reasons.push(format!(
                "Device ID {device_id} not found for provider {provider}"
            ));
            continue;
        };
        match device_problem(requirements, backend_key, device) {
            None => return Ok(()),
            Some(DeviceProblem::Vram) => reasons.push(format!(
                "Provider {provider} (Device {device_id}) has insufficient VRAM: {}MB < required {}MB",
                device.memory_mb,
                requirements.min_vram_mb.unwrap_or_default()
            )),
            Some(DeviceProblem::CudaVersion(version)) => reasons.push(format!(
                "CUDA version too old: {version} < required {}",
                requirements.min_cuda_version.as_deref().unwrap_or_default()
            )),
            Some(DeviceProblem::UnknownCudaVersion) => {
                reasons.push("Unknown CUDA version on device".to_string())
            }
        }
    }
    Err(format!(
        "No compatible provider found. Reasons: {reasons:?}"
    ))
}

enum DeviceProblem<'a> {
    Vram,
    CudaVersion(&'a str),
    UnknownCudaVersion,
}

/// Why `device` does not meet the VRAM and CUDA-version requirements, if it
/// does not.
fn device_problem<'a>(
    requirements: &HardwareRequirements,
    backend_key: &str,
    device: &'a Device,
) -> Option<DeviceProblem<'a>> {
    if let Some(min_vram) = requirements.min_vram_mb {
        if device.memory_mb < min_vram {
            return Some(DeviceProblem::Vram);
        }
    }
    if backend_key == "cuda" {
        if let Some(min_version) = &requirements.min_cuda_version {
            match &device.cuda_version {
                Some(version) if cuda_version_at_least(version, min_version) => {}
                Some(version) => return Some(DeviceProblem::CudaVersion(version)),
                None => return Some(DeviceProblem::UnknownCudaVersion),
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host with `total_memory` as the probe reports it, in KiB.
    fn host(total_memory: u64) -> DeviceInfo {
        DeviceInfo {
            cpu_cores: 8,
            total_memory,
            os_type: "linux".to_string(),
            os_release: "test".to_string(),
            has_cuda: false,
            has_metal: false,
            has_rocm: false,
            has_directml: false,
            devices: Vec::new(),
        }
    }

    #[test]
    fn min_memory_mb_is_compared_with_host_memory_in_mib() {
        let host = host(64 * 1024 * 1024); // 64 GiB
        let need = |min_memory_mb| HardwareRequirements {
            min_memory_mb: Some(min_memory_mb),
            ..HardwareRequirements::default()
        };

        validate_hardware_requirements(&need(8 * 1024), &host).expect("8 GiB of 64 GiB");
        validate_hardware_requirements(&need(64 * 1024), &host).expect("all 64 GiB");

        let error = validate_hardware_requirements(&need(64 * 1024 + 1), &host)
            .expect_err("1 MiB more than the host has");
        assert_eq!(error, "Insufficient memory: need 65537MB, have 65536MB");
    }
}
