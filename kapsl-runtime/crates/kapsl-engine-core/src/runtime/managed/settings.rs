//! Settings of one managed vLLM model, parsed from its manifest: KV cache
//! policy, live resize and launch policy.

use crate::runtime::managed::{
    DEFAULT_COMPILED_STARTUP_TIMEOUT, DEFAULT_KV_GROW_UTILIZATION_PERCENT,
    DEFAULT_KV_HEADROOM_PERCENT, DEFAULT_KV_SHRINK_IDLE_SECONDS,
    DEFAULT_KV_SHRINK_UTILIZATION_PERCENT, DEFAULT_LEGACY_GPU_MEMORY_UTILIZATION,
    DEFAULT_STARTUP_TIMEOUT, MANAGED_VLLM_MEMORY_MODE_ENV, MAX_KV_HEADROOM_PERCENT,
};
use kapsl_core::loader::Manifest;
use std::time::Duration;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum ManagedVllmKvCachePolicy {
    Auto {
        target_concurrency: Option<usize>,
        headroom_percent: usize,
        min_bytes: Option<usize>,
        max_bytes: Option<usize>,
        strict: bool,
    },
    Fixed {
        bytes: usize,
    },
    LegacyFraction {
        gpu_memory_utilization: f64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ManagedVllmLiveResizeSettings {
    pub(super) maximum_concurrency: usize,
    pub(super) grow_utilization_percent: usize,
    pub(super) shrink_utilization_percent: usize,
    pub(super) shrink_idle: Duration,
}

#[derive(Clone, Debug)]
pub(super) struct ManagedVllmSettings {
    /// Compatibility value retained only for explicit legacy-fraction
    /// manifests. Exact auto/fixed launches are driven exclusively by the
    /// certified planner and authority grant.
    pub(super) gpu_memory_utilization: f64,
    pub(super) kv_cache_policy: ManagedVllmKvCachePolicy,
    pub(super) live_resize: Option<ManagedVllmLiveResizeSettings>,
    pub(super) legacy_top_level_fraction_authored: bool,
    pub(super) max_model_len: usize,
    pub(super) startup_timeout: Duration,
    /// Launch vLLM with `--enforce-eager`, which turns off `torch.compile`
    /// and CUDA graphs. Off by default: small models decode two to three
    /// times faster compiled. Compiled launches start slower and hold CUDA
    /// graph memory, which admission charges per layer (see
    /// `managed_vllm_cuda_graph_bytes`). `metadata.serving.vllm.enforce_eager:
    /// true` opts back in.
    pub(super) enforce_eager: bool,
}

impl ManagedVllmSettings {
    pub(super) fn from_manifest(manifest: &Manifest) -> Result<Self, String> {
        let mut settings = Self {
            gpu_memory_utilization: DEFAULT_LEGACY_GPU_MEMORY_UTILIZATION,
            kv_cache_policy: ManagedVllmKvCachePolicy::Auto {
                target_concurrency: None,
                headroom_percent: DEFAULT_KV_HEADROOM_PERCENT,
                min_bytes: None,
                max_bytes: None,
                strict: false,
            },
            live_resize: None,
            legacy_top_level_fraction_authored: false,
            max_model_len: 1024,
            startup_timeout: DEFAULT_COMPILED_STARTUP_TIMEOUT,
            enforce_eager: false,
        };
        let Some(vllm) = manifest
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.get("serving"))
            .and_then(|serving| serving.get("vllm"))
        else {
            settings.apply_memory_mode_override(
                std::env::var(MANAGED_VLLM_MEMORY_MODE_ENV).ok().as_deref(),
            )?;
            return Ok(settings);
        };
        let object = vllm
            .as_mapping()
            .ok_or_else(|| "metadata.serving.vllm must be an object when present".to_string())?;
        let value = |name: &str| object.get(serde_yaml::Value::String(name.to_string()));

        let legacy_fraction = value("gpu_memory_utilization");
        let kv_cache = value("kv_cache");
        if legacy_fraction.is_some() && kv_cache.is_some() {
            return Err(
                "metadata.serving.vllm.gpu_memory_utilization conflicts with metadata.serving.vllm.kv_cache"
                    .to_string(),
            );
        }
        if let Some(raw) = legacy_fraction {
            let utilization =
                parse_gpu_memory_utilization(raw, "metadata.serving.vllm.gpu_memory_utilization")?;
            settings.gpu_memory_utilization = utilization;
            settings.kv_cache_policy = ManagedVllmKvCachePolicy::LegacyFraction {
                gpu_memory_utilization: utilization,
            };
            settings.legacy_top_level_fraction_authored = true;
        } else if let Some(raw) = kv_cache {
            let (policy, compatibility_fraction, live_resize) = parse_kv_cache_policy(raw)?;
            settings.kv_cache_policy = policy;
            settings.live_resize = live_resize;
            if let Some(utilization) = compatibility_fraction {
                settings.gpu_memory_utilization = utilization;
            }
        }

        if let Some(raw) = value("max_model_len") {
            let raw = raw.as_u64().ok_or_else(|| {
                "metadata.serving.vllm.max_model_len must be a positive integer".to_string()
            })?;
            settings.max_model_len = usize::try_from(raw)
                .map_err(|_| "metadata.serving.vllm.max_model_len is too large".to_string())?;
        }
        if settings.max_model_len == 0 {
            return Err(
                "metadata.serving.vllm.max_model_len must be a positive integer".to_string(),
            );
        }

        if let Some(raw) = value("enforce_eager") {
            settings.enforce_eager = raw.as_bool().ok_or_else(|| {
                "metadata.serving.vllm.enforce_eager must be a boolean".to_string()
            })?;
            if settings.enforce_eager {
                settings.startup_timeout = DEFAULT_STARTUP_TIMEOUT;
            }
        }

        if let Some(raw) = value("startup_timeout_seconds") {
            let seconds = raw.as_u64().ok_or_else(|| {
                "metadata.serving.vllm.startup_timeout_seconds must be an integer".to_string()
            })?;
            if !(30..=1800).contains(&seconds) {
                return Err(
                    "metadata.serving.vllm.startup_timeout_seconds must be between 30 and 1800"
                        .to_string(),
                );
            }
            settings.startup_timeout = Duration::from_secs(seconds);
        }
        settings.apply_memory_mode_override(
            std::env::var(MANAGED_VLLM_MEMORY_MODE_ENV).ok().as_deref(),
        )?;
        Ok(settings)
    }

    pub(super) fn apply_memory_mode_override(&mut self, mode: Option<&str>) -> Result<(), String> {
        let Some(mode) = mode.map(str::trim).filter(|mode| !mode.is_empty()) else {
            return Ok(());
        };
        match mode.to_ascii_lowercase().as_str() {
            "exact" | "auto" => {
                if matches!(
                    self.kv_cache_policy,
                    ManagedVllmKvCachePolicy::LegacyFraction { .. }
                ) {
                    return Err(format!(
                        "{MANAGED_VLLM_MEMORY_MODE_ENV}={mode} conflicts with explicitly configured legacy_fraction memory sizing"
                    ));
                }
            }
            "legacy" | "legacy-fraction" | "legacy_fraction" => {
                self.kv_cache_policy = ManagedVllmKvCachePolicy::LegacyFraction {
                    gpu_memory_utilization: self.gpu_memory_utilization,
                };
            }
            _ => {
                return Err(format!(
                    "{MANAGED_VLLM_MEMORY_MODE_ENV} must be exact or legacy-fraction"
                ));
            }
        }
        Ok(())
    }

    pub(super) fn validate_launch_policy(&self) -> Result<(), String> {
        if let Some(live_resize) = &self.live_resize {
            let ManagedVllmKvCachePolicy::Auto {
                target_concurrency, ..
            } = &self.kv_cache_policy
            else {
                return Err(
                    "managed vLLM live_resize is supported only with kv_cache.mode: auto"
                        .to_string(),
                );
            };
            if target_concurrency.is_some_and(|target| live_resize.maximum_concurrency < target) {
                return Err(
                    "managed vLLM live_resize.maximum_concurrency cannot be below target_concurrency"
                        .to_string(),
                );
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_managed_vllm_launch_policy(manifest: &Manifest) -> Result<(), String> {
    ManagedVllmSettings::from_manifest(manifest)?.validate_launch_policy()
}

/// Whether the manifest's managed vLLM launch captures CUDA graphs, which
/// admission must charge before the child starts.
pub(crate) fn managed_vllm_uses_cuda_graphs(manifest: &Manifest) -> Result<bool, String> {
    Ok(!ManagedVllmSettings::from_manifest(manifest)?.enforce_eager)
}

fn parse_gpu_memory_utilization(raw: &serde_yaml::Value, path: &str) -> Result<f64, String> {
    let utilization = raw
        .as_f64()
        .ok_or_else(|| format!("{path} must be a number"))?;
    if !(0.1..=0.9).contains(&utilization) {
        return Err(format!("{path} must be between 0.1 and 0.9"));
    }
    Ok(utilization)
}

fn parse_kv_cache_policy(
    raw: &serde_yaml::Value,
) -> Result<
    (
        ManagedVllmKvCachePolicy,
        Option<f64>,
        Option<ManagedVllmLiveResizeSettings>,
    ),
    String,
> {
    const PATH: &str = "metadata.serving.vllm.kv_cache";
    let object = raw
        .as_mapping()
        .ok_or_else(|| format!("{PATH} must be an object"))?;
    let value = |name: &str| object.get(serde_yaml::Value::String(name.to_string()));
    let mode = value("mode")
        .and_then(serde_yaml::Value::as_str)
        .ok_or_else(|| format!("{PATH}.mode must be one of auto, fixed, or legacy_fraction"))?;

    let allowed = match mode {
        "auto" => &[
            "mode",
            "target_concurrency",
            "headroom_percent",
            "min_bytes",
            "max_bytes",
            "strict",
            "live_resize",
        ][..],
        "fixed" => &["mode", "bytes"][..],
        "legacy_fraction" => &["mode", "gpu_memory_utilization"][..],
        _ => {
            return Err(format!(
                "{PATH}.mode must be one of auto, fixed, or legacy_fraction"
            ));
        }
    };
    for key in object.keys() {
        let key = key
            .as_str()
            .ok_or_else(|| format!("{PATH} field names must be strings"))?;
        if !allowed.contains(&key) {
            return Err(format!("{PATH}.{key} conflicts with mode {mode}"));
        }
    }

    match mode {
        "auto" => {
            let target_concurrency = value("target_concurrency")
                .map(|raw| parse_positive_usize(raw, &format!("{PATH}.target_concurrency")))
                .transpose()?;
            let headroom_percent = value("headroom_percent")
                .map(|raw| parse_usize(raw, &format!("{PATH}.headroom_percent")))
                .transpose()?
                .unwrap_or(DEFAULT_KV_HEADROOM_PERCENT);
            if headroom_percent > MAX_KV_HEADROOM_PERCENT {
                return Err(format!(
                    "{PATH}.headroom_percent must be between 0 and {MAX_KV_HEADROOM_PERCENT}"
                ));
            }
            let min_bytes = value("min_bytes")
                .map(|raw| parse_positive_usize(raw, &format!("{PATH}.min_bytes")))
                .transpose()?;
            let max_bytes = value("max_bytes")
                .map(|raw| parse_positive_usize(raw, &format!("{PATH}.max_bytes")))
                .transpose()?;
            if min_bytes.zip(max_bytes).is_some_and(|(min, max)| min > max) {
                return Err(format!("{PATH}.min_bytes must not exceed {PATH}.max_bytes"));
            }
            let strict = value("strict")
                .map(|raw| {
                    raw.as_bool()
                        .ok_or_else(|| format!("{PATH}.strict must be a boolean"))
                })
                .transpose()?
                .unwrap_or(false);
            let live_resize = value("live_resize")
                .map(parse_live_resize_settings)
                .transpose()?
                .flatten();
            Ok((
                ManagedVllmKvCachePolicy::Auto {
                    target_concurrency,
                    headroom_percent,
                    min_bytes,
                    max_bytes,
                    strict,
                },
                None,
                live_resize,
            ))
        }
        "fixed" => {
            let bytes = value("bytes")
                .ok_or_else(|| format!("{PATH}.bytes is required when mode is fixed"))
                .and_then(|raw| parse_positive_usize(raw, &format!("{PATH}.bytes")))?;
            Ok((ManagedVllmKvCachePolicy::Fixed { bytes }, None, None))
        }
        "legacy_fraction" => {
            let utilization = value("gpu_memory_utilization")
                .map(|raw| {
                    parse_gpu_memory_utilization(raw, &format!("{PATH}.gpu_memory_utilization"))
                })
                .transpose()?
                .unwrap_or(DEFAULT_LEGACY_GPU_MEMORY_UTILIZATION);
            Ok((
                ManagedVllmKvCachePolicy::LegacyFraction {
                    gpu_memory_utilization: utilization,
                },
                Some(utilization),
                None,
            ))
        }
        _ => unreachable!("mode was validated above"),
    }
}

fn parse_live_resize_settings(
    raw: &serde_yaml::Value,
) -> Result<Option<ManagedVllmLiveResizeSettings>, String> {
    const PATH: &str = "metadata.serving.vllm.kv_cache.live_resize";
    let object = raw
        .as_mapping()
        .ok_or_else(|| format!("{PATH} must be an object"))?;
    let value = |name: &str| object.get(serde_yaml::Value::String(name.to_string()));
    let allowed = [
        "enabled",
        "maximum_concurrency",
        "grow_utilization_percent",
        "shrink_utilization_percent",
        "shrink_idle_seconds",
    ];
    for key in object.keys() {
        let key = key
            .as_str()
            .ok_or_else(|| format!("{PATH} field names must be strings"))?;
        if !allowed.contains(&key) {
            return Err(format!("{PATH}.{key} is not supported"));
        }
    }
    let enabled = value("enabled")
        .map(|raw| {
            raw.as_bool()
                .ok_or_else(|| format!("{PATH}.enabled must be a boolean"))
        })
        .transpose()?
        .unwrap_or(true);
    if !enabled {
        if object.len() != usize::from(value("enabled").is_some()) {
            return Err(format!(
                "{PATH} cannot configure resize thresholds when enabled is false"
            ));
        }
        return Ok(None);
    }
    let maximum_concurrency = value("maximum_concurrency")
        .ok_or_else(|| format!("{PATH}.maximum_concurrency is required when enabled"))
        .and_then(|raw| parse_positive_usize(raw, &format!("{PATH}.maximum_concurrency")))?;
    let grow_utilization_percent = value("grow_utilization_percent")
        .map(|raw| parse_positive_usize(raw, &format!("{PATH}.grow_utilization_percent")))
        .transpose()?
        .unwrap_or(DEFAULT_KV_GROW_UTILIZATION_PERCENT);
    let shrink_utilization_percent = value("shrink_utilization_percent")
        .map(|raw| parse_usize(raw, &format!("{PATH}.shrink_utilization_percent")))
        .transpose()?
        .unwrap_or(DEFAULT_KV_SHRINK_UTILIZATION_PERCENT);
    if grow_utilization_percent > 100 || shrink_utilization_percent >= grow_utilization_percent {
        return Err(format!(
            "{PATH} requires 0 <= shrink_utilization_percent < grow_utilization_percent <= 100"
        ));
    }
    let shrink_idle_seconds = value("shrink_idle_seconds")
        .map(|raw| parse_positive_usize(raw, &format!("{PATH}.shrink_idle_seconds")))
        .transpose()?
        .unwrap_or(DEFAULT_KV_SHRINK_IDLE_SECONDS as usize);
    if shrink_idle_seconds > 3600 {
        return Err(format!("{PATH}.shrink_idle_seconds must not exceed 3600"));
    }
    Ok(Some(ManagedVllmLiveResizeSettings {
        maximum_concurrency,
        grow_utilization_percent,
        shrink_utilization_percent,
        shrink_idle: Duration::from_secs(shrink_idle_seconds as u64),
    }))
}

fn parse_usize(raw: &serde_yaml::Value, path: &str) -> Result<usize, String> {
    let value = raw
        .as_u64()
        .ok_or_else(|| format!("{path} must be a non-negative integer"))?;
    usize::try_from(value).map_err(|_| format!("{path} is too large"))
}

fn parse_positive_usize(raw: &serde_yaml::Value, path: &str) -> Result<usize, String> {
    let value = parse_usize(raw, path)?;
    if value == 0 {
        return Err(format!("{path} must be a positive integer"));
    }
    Ok(value)
}
