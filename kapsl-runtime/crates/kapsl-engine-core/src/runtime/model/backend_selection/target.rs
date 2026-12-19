//! The host a backend pack is resolved for, and the rules that compare a
//! pack's platform, accelerator and versions with it.

use kapsl_hal::device::{DeviceBackend, DeviceInfo};

/// The accelerator a backend pack is resolved for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BackendAccelerator {
    Cpu,
    Cuda,
    TensorRt,
}

impl BackendAccelerator {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::TensorRt => "tensorrt",
        }
    }
}

/// Whether a pack built for the accelerator profile `profile` runs on
/// `target`. A CUDA pack also serves a TensorRT target; a CPU pack serves
/// only a CPU target.
pub(super) fn accelerator_matches(profile: &str, target: BackendAccelerator) -> bool {
    match profile.trim().to_ascii_lowercase().as_str() {
        "cpu" => target == BackendAccelerator::Cpu,
        "cuda" => matches!(
            target,
            BackendAccelerator::Cuda | BackendAccelerator::TensorRt
        ),
        "tensorrt" => target == BackendAccelerator::TensorRt,
        _ => false,
    }
}

pub fn normalize_architecture(value: &str) -> &str {
    match value {
        "amd64" => "x86_64",
        "arm64" => "aarch64",
        other => other,
    }
}

/// The platform this engine runs on, as pack manifests name it.
pub fn current_platform() -> String {
    format!(
        "{}-{}",
        std::env::consts::OS,
        normalize_architecture(std::env::consts::ARCH)
    )
}

/// The first four numeric parts of a version string.
pub fn numeric_version_components(value: &str) -> Vec<u64> {
    value
        .split(|character: char| !character.is_ascii_digit())
        .filter(|part| !part.is_empty())
        .take(4)
        .map(|part| part.parse::<u64>().unwrap_or(0))
        .collect()
}

/// Whether the detected version `actual` is `minimum` or newer. A version
/// without a number never is.
pub(super) fn version_at_least(actual: &str, minimum: &str) -> bool {
    let mut actual = numeric_version_components(actual);
    let mut minimum = numeric_version_components(minimum);
    if actual.is_empty() || minimum.is_empty() {
        return false;
    }
    let length = actual.len().max(minimum.len());
    actual.resize(length, 0);
    minimum.resize(length, 0);
    actual >= minimum
}

/// Orders two pack versions: semver when both parse, a semver version above
/// one that is not, else by their numeric parts.
pub fn compare_pack_versions(left: &str, right: &str) -> std::cmp::Ordering {
    match (semver::Version::parse(left), semver::Version::parse(right)) {
        (Ok(left), Ok(right)) => left.cmp(&right),
        (Ok(_), Err(_)) => std::cmp::Ordering::Greater,
        (Err(_), Ok(_)) => std::cmp::Ordering::Less,
        (Err(_), Err(_)) => {
            let left_numeric = numeric_version_components(left);
            let right_numeric = numeric_version_components(right);
            left_numeric
                .cmp(&right_numeric)
                .then_with(|| left.cmp(right))
        }
    }
}

/// The accelerators signed llama.cpp and ONNX Runtime packs are published for
/// on `platform`. Linux x86_64 has CPU, CUDA and TensorRT packs (llama.cpp
/// serves a TensorRT target from its CUDA pack). The other release platforms
/// have CPU packs only, and any other platform has none.
pub fn published_pack_accelerators(platform: &str) -> &'static [BackendAccelerator] {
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

/// Whether this host's packs can use its CUDA device. Off Linux x86_64 only
/// CPU packs are published, whatever the hardware.
pub fn host_has_cuda_packs(device_info: &DeviceInfo) -> bool {
    device_info.has_cuda
        && published_pack_accelerators(&current_platform()).contains(&BackendAccelerator::Cuda)
}

/// The host a backend pack is resolved for.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendTarget {
    /// The OS and architecture as pack manifests name them, for example
    /// `linux-x86_64`.
    pub platform: String,
    pub architecture: String,
    pub accelerator: BackendAccelerator,
    pub cuda_version: Option<String>,
    pub driver_version: Option<String>,
}

/// What a pack manifest declares about the host it runs on.
#[derive(Clone, Copy, Debug)]
pub struct PackHostNeeds<'a> {
    pub platform: &'a str,
    pub architecture: &'a str,
    /// `cpu`, `cuda` or `tensorrt`.
    pub accelerator_profile: &'a str,
    pub minimum_cuda: Option<&'a str>,
    pub minimum_driver: Option<&'a str>,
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
    pub fn from_triple(requested: &str) -> Result<Self, String> {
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

    /// Why a pack with these needs cannot run on this target.
    pub fn check_pack(&self, pack: &PackHostNeeds<'_>) -> Result<(), String> {
        if pack.platform != self.platform {
            return Err(format!(
                "platform {} does not match {}",
                pack.platform, self.platform
            ));
        }
        if normalize_architecture(pack.architecture) != normalize_architecture(&self.architecture) {
            return Err(format!(
                "architecture {} does not match {}",
                pack.architecture, self.architecture
            ));
        }
        if !accelerator_matches(pack.accelerator_profile, self.accelerator) {
            return Err(format!(
                "accelerator profile {} does not match {}",
                pack.accelerator_profile,
                self.accelerator.as_str()
            ));
        }
        if let Some(minimum) = pack.minimum_cuda {
            let actual = self
                .cuda_version
                .as_deref()
                .ok_or_else(|| format!("CUDA {minimum} or newer is required"))?;
            if !version_at_least(actual, minimum) {
                return Err(format!(
                    "CUDA {minimum} or newer is required; detected {actual}"
                ));
            }
        }
        if let Some(minimum) = pack.minimum_driver {
            let actual = self
                .driver_version
                .as_deref()
                .ok_or_else(|| format!("driver {minimum} or newer is required"))?;
            if !version_at_least(actual, minimum) {
                return Err(format!(
                    "driver {minimum} or newer is required; detected {actual}"
                ));
            }
        }
        Ok(())
    }
}
