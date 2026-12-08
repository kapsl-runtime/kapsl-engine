//! Settings of one managed SGLang model, parsed from its manifest: the
//! KV pool size, live resize and the launch policy.

use crate::runtime::managed::sglang::DEFAULT_TOKENS_PER_REQUEST;
use crate::runtime::managed::{
    DEFAULT_KV_GROW_UTILIZATION_PERCENT, DEFAULT_KV_SHRINK_IDLE_SECONDS,
    DEFAULT_KV_SHRINK_UTILIZATION_PERCENT, DEFAULT_STARTUP_TIMEOUT,
};
use kapsl_core::loader::Manifest;
use std::time::Duration;

/// When the supervisor grows or shrinks an elastic pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SglangLiveResizePolicy {
    pub(super) grow_utilization_percent: u64,
    pub(super) shrink_utilization_percent: u64,
    /// How long utilization stays at the shrink threshold before a shrink.
    pub(super) shrink_idle: Duration,
}

/// Launch settings read from `metadata.serving.sglang`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ManagedSglangSettings {
    /// Size of SGLang's KV pool in tokens (`--max-total-tokens`).
    pub(super) max_total_tokens: Option<u64>,
    /// Longest context a request may use (`--context-length`).
    pub(super) context_length: Option<u64>,
    /// Bytes to admit for the KV pool instead of the config.json estimate.
    pub(super) kv_pool_bytes: Option<u64>,
    pub(super) startup_timeout: Duration,
    /// Run the elastic shared-pool tier under this policy instead of the
    /// opaque tier.
    pub(super) live_resize: Option<SglangLiveResizePolicy>,
}

impl ManagedSglangSettings {
    pub(super) fn from_manifest(manifest: &Manifest) -> Result<Self, String> {
        let mut settings = Self {
            max_total_tokens: None,
            context_length: None,
            kv_pool_bytes: None,
            startup_timeout: DEFAULT_STARTUP_TIMEOUT,
            live_resize: None,
        };
        let Some(sglang) = manifest
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.get("serving"))
            .and_then(|serving| serving.get("sglang"))
        else {
            return Ok(settings);
        };
        let object = sglang
            .as_mapping()
            .ok_or_else(|| "metadata.serving.sglang must be an object when present".to_string())?;
        for (key, value) in object {
            let key = key
                .as_str()
                .ok_or_else(|| "metadata.serving.sglang keys must be strings".to_string())?;
            let path = format!("metadata.serving.sglang.{key}");
            match key {
                "max_total_tokens" => {
                    let tokens = positive_integer(value, &path)?;
                    if tokens > u64::from(u32::MAX) {
                        return Err(format!("{path} must not exceed {}", u32::MAX));
                    }
                    settings.max_total_tokens = Some(tokens);
                }
                "context_length" => {
                    settings.context_length = Some(positive_integer(value, &path)?);
                }
                "kv_pool_bytes" => {
                    settings.kv_pool_bytes = Some(positive_integer(value, &path)?);
                }
                "startup_timeout_seconds" => {
                    let seconds = positive_integer(value, &path)?;
                    if !(30..=1800).contains(&seconds) {
                        return Err(format!("{path} must be between 30 and 1800"));
                    }
                    settings.startup_timeout = Duration::from_secs(seconds);
                }
                "live_resize" => {
                    settings.live_resize = parse_live_resize(value, &path)?;
                }
                // A misspelled limit must not silently launch with a default.
                _ => {
                    return Err(format!(
                        "{path} is not a managed SGLang setting; expected max_total_tokens, context_length, kv_pool_bytes, startup_timeout_seconds, or live_resize"
                    ));
                }
            }
        }
        if settings.live_resize.is_some() && settings.kv_pool_bytes.is_some() {
            return Err(
                "metadata.serving.sglang.kv_pool_bytes sizes the opaque pool SGLang allocates itself; with live_resize the runtime sizes and owns the pool, so remove one of them"
                    .to_string(),
            );
        }
        Ok(settings)
    }

    pub(super) fn pool_tokens(&self, target_concurrency: usize) -> Result<u64, String> {
        match self.max_total_tokens {
            Some(tokens) => Ok(tokens),
            None => u64::try_from(target_concurrency.max(1))
                .ok()
                .and_then(|concurrency| concurrency.checked_mul(DEFAULT_TOKENS_PER_REQUEST))
                .filter(|tokens| *tokens <= u64::from(u32::MAX))
                .ok_or_else(|| {
                    "managed SGLang default KV pool size overflowed; set metadata.serving.sglang.max_total_tokens"
                        .to_string()
                }),
        }
    }
}

/// `live_resize: true`, `false`, or an object of policy thresholds. Defaults
/// match managed vLLM's.
fn parse_live_resize(
    raw: &serde_yaml::Value,
    path: &str,
) -> Result<Option<SglangLiveResizePolicy>, String> {
    let mut policy = SglangLiveResizePolicy {
        grow_utilization_percent: DEFAULT_KV_GROW_UTILIZATION_PERCENT as u64,
        shrink_utilization_percent: DEFAULT_KV_SHRINK_UTILIZATION_PERCENT as u64,
        shrink_idle: Duration::from_secs(DEFAULT_KV_SHRINK_IDLE_SECONDS),
    };
    if let Some(enabled) = raw.as_bool() {
        return Ok(enabled.then_some(policy));
    }
    let object = raw
        .as_mapping()
        .ok_or_else(|| format!("{path} must be a boolean or an object"))?;
    let mut enabled = true;
    for (key, value) in object {
        let key = key
            .as_str()
            .ok_or_else(|| format!("{path} keys must be strings"))?;
        let field = format!("{path}.{key}");
        match key {
            "enabled" => {
                enabled = value
                    .as_bool()
                    .ok_or_else(|| format!("{field} must be a boolean"))?;
            }
            "grow_utilization_percent" => {
                policy.grow_utilization_percent = positive_integer(value, &field)?;
            }
            "shrink_utilization_percent" => {
                policy.shrink_utilization_percent = value
                    .as_u64()
                    .ok_or_else(|| format!("{field} must be a non-negative integer"))?;
            }
            "shrink_idle_seconds" => {
                let seconds = positive_integer(value, &field)?;
                if seconds > 3600 {
                    return Err(format!("{field} must not exceed 3600"));
                }
                policy.shrink_idle = Duration::from_secs(seconds);
            }
            _ => {
                return Err(format!(
                    "{field} is not supported; expected enabled, grow_utilization_percent, shrink_utilization_percent, or shrink_idle_seconds"
                ));
            }
        }
    }
    if !enabled {
        if object.len() != 1 {
            return Err(format!(
                "{path} cannot configure resize thresholds when enabled is false"
            ));
        }
        return Ok(None);
    }
    if policy.grow_utilization_percent > 100
        || policy.shrink_utilization_percent >= policy.grow_utilization_percent
    {
        return Err(format!(
            "{path} requires 0 <= shrink_utilization_percent < grow_utilization_percent <= 100"
        ));
    }
    Ok(Some(policy))
}

pub fn validate_managed_sglang_launch_policy(manifest: &Manifest) -> Result<(), String> {
    ManagedSglangSettings::from_manifest(manifest).map(|_| ())
}

fn positive_integer(raw: &serde_yaml::Value, path: &str) -> Result<u64, String> {
    raw.as_u64()
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("{path} must be a positive integer"))
}
