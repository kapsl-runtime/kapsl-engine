//! Managed SGLang, launched through the Kapsl adapter in one of two tiers.
//!
//! Opaque (the default): SGLang keeps its own KV pool and allocates all of it
//! at startup. The runtime bounds the pool with `--max-total-tokens`, admits
//! the server's whole static footprint (weights, workspace, and that pool) at
//! model load, and lets the adapter take a capacity lease per request. The
//! server becomes routable once it answers its health endpoint and its
//! participant has registered a pool no larger than the one admitted.
//!
//! Elastic shared pool (`metadata.serving.sglang.live_resize`): the runtime
//! owns the KV memory. Before each start it reserves a provisioning grant for
//! the minimum pool, one full context, and provisions a striped CUDA VMM pool
//! (one stripe per K or V buffer) when the adapter registers. The supervisor
//! then grows the pool when a reservation is turned away or utilization is
//! high, and shrinks it when the server has been idle.

use super::kv_sizing::PoolReading;
use super::server::{
    ManagedKvStatus, ManagedServerDriver, ManagedServerEngine, ManagedServerProcess,
    ManagedServerSpec,
};
use crate::runtime::kv::{
    ExternalKvCoordinator, ProvisionalKvCandidate, ProvisionalKvGrantRequest,
};
use crate::runtime::managed::server::{
    managed_kv_participant_config, ManagedServerDeployment, PreparedManagedServerDeployment,
};
use crate::runtime::managed::{
    child_cuda_visibility, model_fingerprint, reserve_loopback_port, sanitize_identifier,
    DEFAULT_KV_GROW_UTILIZATION_PERCENT, DEFAULT_KV_SHRINK_IDLE_SECONDS,
    DEFAULT_KV_SHRINK_UTILIZATION_PERCENT, DEFAULT_STARTUP_TIMEOUT, MANAGED_VLLM_KV_ABI_MAJOR,
    MANAGED_VLLM_KV_ABI_MINOR,
};
use crate::runtime::model::ResolvedServingBackend;
use crate::runtime::release::{backend_cache_root, runtime_release_version};
use kapsl_core::loader::Manifest;
use kapsl_engine_api::{
    Engine, EngineError, MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource,
    MemoryDomain, MemoryReport,
};
use kapsl_kv_abi::{KvAdapterProfile, KvMemoryDomain, KV_MAX_POOL_STRIPES};
use parking_lot::Mutex;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) const MANAGED_SGLANG_ADAPTER_ID: &str = "kapsl-sglang-adapter";
pub(crate) const MANAGED_SGLANG_ADAPTER_VERSION: &str = "0.3.0";
pub(crate) const MANAGED_SGLANG_BACKEND_VERSION: &str = "0.5.23";
/// Profile of the signed pack that carries the certified SGLang environment.
pub(crate) const MANAGED_SGLANG_PACK_PROFILE: &str = "cu130";
/// Profile the adapter claims for the elastic shared-pool tier.
pub(crate) const MANAGED_SGLANG_SHARED_POOL_PROFILE_ID: &str =
    "sglang-v1-striped-cuda-vmm/mha-nhd-token";
/// KV ABI the shared-pool tier registers at: the first with striped pools.
const MANAGED_SGLANG_SHARED_POOL_ABI: (u64, u64) = (1, 6);
const SGLANG_CAPACITY_POOL_ID: &str = "sglang.pool.0";
const SGLANG_CAPACITY_GROUP_ID: &str = "sglang.kv.0";

/// Python executable of an operator-provided SGLang environment. When set it
/// overrides the signed managed-SGLang backend pack: Kapsl validates and runs
/// that environment and never installs or substitutes the pack.
const MANAGED_SGLANG_PYTHON_ENV: &str = "KAPSL_SGLANG_PYTHON";
/// Package-layout override naming an unpacked SGLang backend root that
/// contains `bin/python`.
const MANAGED_SGLANG_BUNDLE_ENV: &str = "KAPSL_SGLANG_BUNDLE";
/// Module behind the adapter's `kapsl-sglang-serve` launcher, which refuses to
/// start SGLang unless the adapter will govern it.
const MANAGED_SGLANG_LAUNCH_MODULE: &str = "kapsl_sglang_adapter.launch";
const DEFAULT_TOKENS_PER_REQUEST: u64 = 4096;
/// SGLang stores K and V in the model's 16-bit float type unless told
/// otherwise, and this launcher never tells it otherwise.
const KV_ELEMENT_BYTES: u64 = 2;
/// SGLang allocates one padding page beyond the schedulable pool; its default
/// page is one token.
const KV_PADDING_TOKENS: u64 = 1;

/// Allowlist entry for the shared-pool profile of the certified adapter.
pub(crate) fn certified_sglang_shared_pool_profile() -> String {
    format!(
        "{MANAGED_SGLANG_ADAPTER_ID},{MANAGED_SGLANG_ADAPTER_VERSION},{MANAGED_SGLANG_BACKEND_VERSION},{MANAGED_SGLANG_SHARED_POOL_PROFILE_ID}"
    )
}

/// Validate the SGLang environment and prepare the deployment.
pub fn prepare_managed_sglang(
    state_dir: Option<&Path>,
    requested_control_socket: Option<&Path>,
    lease_ttl_ms: u64,
) -> Result<PreparedManagedServerDeployment, String> {
    if !cfg!(all(feature = "gpu-device-pool", target_os = "linux")) {
        return Err(
            "managed SGLang requires a Linux Kapsl build with `gpu-device-pool` enabled"
                .to_string(),
        );
    }
    let python = discover_sglang_python()?;
    log::info!(
        "Managed SGLang environment: {} (SGLang {}, {} {})",
        python.display(),
        MANAGED_SGLANG_BACKEND_VERSION,
        MANAGED_SGLANG_ADAPTER_ID,
        MANAGED_SGLANG_ADAPTER_VERSION,
    );
    ManagedServerDeployment::prepare(
        ResolvedServingBackend::Sglang,
        "SGLang",
        python,
        state_dir,
        requested_control_socket,
        lease_ttl_ms,
        vec![certified_sglang_shared_pool_profile()],
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CertifiedManagedSglangSource {
    Missing,
    LazyCache,
    Other,
}

/// Identify whether the environment that discovery would select comes from
/// the signed lazy-pack cache, as `certified_managed_vllm_source` does for
/// vLLM. A cache entry has to pass through `BackendManager`, which checks the
/// signed install record and installed-file hashes, on every run, so this
/// never executes one before the manager has validated it.
pub fn certified_managed_sglang_source() -> CertifiedManagedSglangSource {
    // An explicit Python is wholly operator-managed. `prepare` still probes it
    // and reports an unusable one; the lazy manager must not replace it.
    if explicit_sglang_python().is_some() {
        return CertifiedManagedSglangSource::Other;
    }
    let cached_python = managed_sglang_cache_python_candidate();
    for candidate in managed_sglang_pre_cache_candidates() {
        if cached_python.as_ref() != Some(&candidate)
            && fs::symlink_metadata(&candidate).is_ok()
            && validate_sglang_python(&candidate).is_ok()
        {
            return CertifiedManagedSglangSource::Other;
        }
    }
    if cached_python
        .as_deref()
        .is_some_and(|path| fs::symlink_metadata(path).is_ok())
    {
        CertifiedManagedSglangSource::LazyCache
    } else {
        CertifiedManagedSglangSource::Missing
    }
}

fn explicit_sglang_python() -> Option<PathBuf> {
    std::env::var_os(MANAGED_SGLANG_PYTHON_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Environments laid out outside the lazy-pack cache: a backend root named by
/// `KAPSL_SGLANG_BUNDLE`, or one installed beside the Kapsl binary.
fn managed_sglang_pre_cache_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(bundle) =
        std::env::var_os(MANAGED_SGLANG_BUNDLE_ENV).filter(|value| !value.is_empty())
    {
        candidates.push(PathBuf::from(bundle).join("bin/python"));
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(parent) = executable.parent() {
            candidates.push(parent.join("backends/sglang/bin/python"));
            candidates.push(parent.join("../backends/sglang/bin/python"));
        }
    }
    candidates
}

/// Where `BackendManager` installs the signed SGLang pack.
fn managed_sglang_cache_python_candidate() -> Option<PathBuf> {
    backend_cache_root().map(|cache| {
        cache
            .join(runtime_release_version())
            .join("sglang")
            .join(MANAGED_SGLANG_PACK_PROFILE)
            .join("bin/python")
    })
}

fn validate_sglang_python(python: &Path) -> Result<(), String> {
    probe_sglang_python(python).and_then(|environment| check_sglang_environment(&environment))
}

/// Find the SGLang environment: an explicit `KAPSL_SGLANG_PYTHON` override,
/// otherwise the first usable environment from a bundle, the layout beside the
/// binary, or the signed pack in the lazy-pack cache.
fn discover_sglang_python() -> Result<PathBuf, String> {
    if let Some(python) = explicit_sglang_python() {
        validate_sglang_python(&python).map_err(|error| {
            format!(
                "{MANAGED_SGLANG_PYTHON_ENV}={} is not a usable managed-SGLang environment: {error}",
                python.display()
            )
        })?;
        return Ok(python);
    }
    let mut candidates = managed_sglang_pre_cache_candidates();
    candidates.extend(managed_sglang_cache_python_candidate());
    let mut seen = HashSet::new();
    let mut failures = Vec::new();
    for candidate in candidates {
        if !seen.insert(candidate.clone()) || fs::symlink_metadata(&candidate).is_err() {
            continue;
        }
        match validate_sglang_python(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) => failures.push(format!("{}: {error}", candidate.display())),
        }
    }
    Err(format!(
        "no certified managed-SGLang environment is available. Expected SGLang {MANAGED_SGLANG_BACKEND_VERSION} with {MANAGED_SGLANG_ADAPTER_ID} {MANAGED_SGLANG_ADAPTER_VERSION}. Kapsl installs the signed SGLang backend pack on first use unless it is offline or KAPSL_LAZY_BACKENDS is off; `kapsl backend ensure` installs it ahead of time, and {MANAGED_SGLANG_PYTHON_ENV} selects an environment of your own. {}",
        if failures.is_empty() {
            "No installed environment was found.".to_string()
        } else {
            format!("Rejected: {}", failures.join("; "))
        }
    ))
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct ManagedSglangEnvironment {
    sglang: String,
    adapter_distribution: String,
    adapter: String,
    pinned_sglang: Vec<String>,
    kv_abi_major: u64,
    kv_abi_minor: u64,
    participant_config_env: String,
    shared_pool_profile_id: String,
    shared_pool_abi_major: u64,
    shared_pool_abi_minor: u64,
}

fn probe_sglang_python(python: &Path) -> Result<ManagedSglangEnvironment, String> {
    // Importing the adapter does not import SGLang or torch, so this stays a
    // metadata probe; the launcher and the scheduler hook repeat the checks
    // that need the real modules.
    const PROBE: &str = r#"
import importlib.metadata as md
import json
import kapsl_sglang_adapter as adapter
from kapsl_sglang_adapter.config import PARTICIPANT_CONFIG_ENV
print(json.dumps({
    "sglang": md.version("sglang"),
    "adapter_distribution": md.version("kapsl-sglang-adapter"),
    "adapter": adapter.ADAPTER_VERSION,
    "pinned_sglang": list(adapter.PINNED_SGLANG_VERSIONS),
    "kv_abi_major": adapter.ABI_VERSION["major"],
    "kv_abi_minor": adapter.ABI_VERSION["minor"],
    "participant_config_env": PARTICIPANT_CONFIG_ENV,
    "shared_pool_profile_id": adapter.SHARED_POOL_PROFILE_ID,
    "shared_pool_abi_major": adapter.SHARED_POOL_ABI_VERSION["major"],
    "shared_pool_abi_minor": adapter.SHARED_POOL_ABI_VERSION["minor"],
}, sort_keys=True))
"#;
    let output = Command::new(python)
        .args(["-c", PROBE])
        .output()
        .map_err(|error| format!("could not execute Python: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("environment probe exited with {}", output.status)
        } else {
            stderr
        });
    }
    let stdout = String::from_utf8(output.stdout)
        .map_err(|error| format!("environment probe emitted non-UTF-8 output: {error}"))?;
    serde_json::from_str(stdout.trim())
        .map_err(|error| format!("environment probe emitted invalid fields: {error}"))
}

fn check_sglang_environment(actual: &ManagedSglangEnvironment) -> Result<(), String> {
    let mut problems = Vec::new();
    if actual.sglang != MANAGED_SGLANG_BACKEND_VERSION {
        problems.push(format!(
            "SGLang {} is installed, but exactly {MANAGED_SGLANG_BACKEND_VERSION} is supported",
            actual.sglang
        ));
    }
    if actual.adapter != MANAGED_SGLANG_ADAPTER_VERSION
        || actual.adapter_distribution != MANAGED_SGLANG_ADAPTER_VERSION
    {
        problems.push(format!(
            "{MANAGED_SGLANG_ADAPTER_ID} {} (distribution {}) is installed, but exactly {MANAGED_SGLANG_ADAPTER_VERSION} is supported",
            actual.adapter, actual.adapter_distribution
        ));
    }
    if !actual
        .pinned_sglang
        .iter()
        .any(|version| version == MANAGED_SGLANG_BACKEND_VERSION)
    {
        problems.push(format!(
            "the adapter does not pin SGLang {MANAGED_SGLANG_BACKEND_VERSION}"
        ));
    }
    if (actual.kv_abi_major, actual.kv_abi_minor)
        != (MANAGED_VLLM_KV_ABI_MAJOR, MANAGED_VLLM_KV_ABI_MINOR)
    {
        problems.push(format!(
            "the adapter speaks KV ABI {}.{}, but this runtime speaks {MANAGED_VLLM_KV_ABI_MAJOR}.{MANAGED_VLLM_KV_ABI_MINOR}",
            actual.kv_abi_major, actual.kv_abi_minor
        ));
    }
    if actual.participant_config_env != kapsl_kv_abi::KV_PARTICIPANT_CONFIG_ENV {
        problems.push(format!(
            "the adapter reads its configuration from {}, but this runtime writes {}",
            actual.participant_config_env,
            kapsl_kv_abi::KV_PARTICIPANT_CONFIG_ENV
        ));
    }
    if actual.shared_pool_profile_id != MANAGED_SGLANG_SHARED_POOL_PROFILE_ID
        || (actual.shared_pool_abi_major, actual.shared_pool_abi_minor)
            != MANAGED_SGLANG_SHARED_POOL_ABI
    {
        problems.push(format!(
            "the adapter's shared-pool tier is {} at KV ABI {}.{}, but this runtime provisions {MANAGED_SGLANG_SHARED_POOL_PROFILE_ID} at {}.{}",
            actual.shared_pool_profile_id,
            actual.shared_pool_abi_major,
            actual.shared_pool_abi_minor,
            MANAGED_SGLANG_SHARED_POOL_ABI.0,
            MANAGED_SGLANG_SHARED_POOL_ABI.1,
        ));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems.join("; "))
    }
}

/// When the supervisor grows or shrinks an elastic pool.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SglangLiveResizePolicy {
    grow_utilization_percent: u64,
    shrink_utilization_percent: u64,
    /// How long utilization stays at the shrink threshold before a shrink.
    shrink_idle: Duration,
}

/// Launch settings read from `metadata.serving.sglang`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ManagedSglangSettings {
    /// Size of SGLang's KV pool in tokens (`--max-total-tokens`).
    max_total_tokens: Option<u64>,
    /// Longest context a request may use (`--context-length`).
    context_length: Option<u64>,
    /// Bytes to admit for the KV pool instead of the config.json estimate.
    kv_pool_bytes: Option<u64>,
    startup_timeout: Duration,
    /// Run the elastic shared-pool tier under this policy instead of the
    /// opaque tier.
    live_resize: Option<SglangLiveResizePolicy>,
}

impl ManagedSglangSettings {
    fn from_manifest(manifest: &Manifest) -> Result<Self, String> {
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

    fn pool_tokens(&self, target_concurrency: usize) -> Result<u64, String> {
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

#[derive(Debug, Deserialize)]
struct SglangModelConfig {
    num_hidden_layers: Option<u64>,
    num_attention_heads: Option<u64>,
    num_key_value_heads: Option<u64>,
    hidden_size: Option<u64>,
    head_dim: Option<u64>,
    max_position_embeddings: Option<u64>,
}

/// Shape of SGLang's multi-head-attention KV pool, read from config.json.
///
/// SGLang keeps one K and one V buffer per layer, each a row per token. The
/// shared-pool tier maps each buffer as one stripe of the runtime's pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SglangKvGeometry {
    layers: u64,
    kv_heads: u64,
    head_dim: u64,
    /// Bytes of one token in one K or V buffer.
    row_bytes: u64,
    /// Bytes of one token over every buffer.
    bytes_per_token: u64,
    max_position_embeddings: Option<u64>,
}

impl SglangKvGeometry {
    /// One stripe per K and per V buffer.
    fn stripe_count(&self) -> u64 {
        2 * self.layers
    }
}

/// Device bytes one token occupies in SGLang's multi-head-attention KV pool:
/// a K and a V vector per layer and KV head.
fn kv_bytes_per_token(model_root: &Path) -> Result<u64, String> {
    sglang_kv_geometry(model_root).map(|geometry| geometry.bytes_per_token)
}

fn sglang_kv_geometry(model_root: &Path) -> Result<SglangKvGeometry, String> {
    let path = model_root.join("config.json");
    let raw = std::fs::read(&path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let config: SglangModelConfig = serde_json::from_slice(&raw)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    let unsupported = |field: &str| {
        format!(
            "{} has no usable {field}, so the KV pool cannot be sized from it; set metadata.serving.sglang.kv_pool_bytes",
            path.display()
        )
    };
    let layers = config
        .num_hidden_layers
        .filter(|value| *value > 0)
        .ok_or_else(|| unsupported("num_hidden_layers"))?;
    let attention_heads = config.num_attention_heads.filter(|value| *value > 0);
    let kv_heads = config
        .num_key_value_heads
        .filter(|value| *value > 0)
        .or(attention_heads)
        .ok_or_else(|| unsupported("num_key_value_heads"))?;
    let head_dim = config
        .head_dim
        .filter(|value| *value > 0)
        .or_else(|| {
            let heads = attention_heads?;
            config
                .hidden_size
                .filter(|hidden| *hidden > 0 && hidden % heads == 0)
                .map(|hidden| hidden / heads)
        })
        .ok_or_else(|| unsupported("head_dim"))?;
    let implausible = || {
        format!(
            "{} describes an implausibly large KV geometry",
            path.display()
        )
    };
    let row_bytes = [kv_heads, head_dim]
        .into_iter()
        .try_fold(KV_ELEMENT_BYTES, u64::checked_mul)
        .ok_or_else(implausible)?;
    let bytes_per_token = layers
        .checked_mul(2)
        .and_then(|buffers| buffers.checked_mul(row_bytes))
        .ok_or_else(implausible)?;
    Ok(SglangKvGeometry {
        layers,
        kv_heads,
        head_dim,
        row_bytes,
        bytes_per_token,
        max_position_embeddings: config.max_position_embeddings.filter(|value| *value > 0),
    })
}

/// Bytes to admit for a pool of `pool_tokens`. The adapter charges a fully
/// leased pool at its physical size rounded up to whole bytes per page, which
/// the last term covers.
fn kv_pool_claim_bytes(pool_tokens: u64, bytes_per_token: u64) -> Result<u64, String> {
    pool_tokens
        .checked_add(KV_PADDING_TOKENS)
        .and_then(|tokens| tokens.checked_mul(bytes_per_token))
        .and_then(|bytes| bytes.checked_add(pool_tokens))
        .ok_or_else(|| "managed SGLang KV pool size overflowed".to_string())
}

fn safetensors_weight_bytes(model_root: &Path) -> Result<usize, String> {
    let entries = std::fs::read_dir(model_root)
        .map_err(|error| format!("read model directory {}: {error}", model_root.display()))?;
    let mut weight_bytes = 0usize;
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "read an entry in model directory {}: {error}",
                model_root.display()
            )
        })?;
        if entry.path().extension().and_then(|value| value.to_str()) != Some("safetensors") {
            continue;
        }
        let metadata = entry
            .metadata()
            .map_err(|error| format!("stat model shard {}: {error}", entry.path().display()))?;
        weight_bytes = usize::try_from(metadata.len())
            .ok()
            .and_then(|bytes| weight_bytes.checked_add(bytes))
            .ok_or_else(|| {
                format!(
                    "SafeTensors weight bytes overflowed for model directory {}",
                    model_root.display()
                )
            })?;
    }
    if weight_bytes == 0 {
        return Err(format!(
            "managed SGLang model directory {} contains no .safetensors weights",
            model_root.display()
        ));
    }
    Ok(weight_bytes)
}

/// Static device footprint of one SGLang server: its weights, a workspace
/// estimate, and, in the opaque tier, the whole KV pool it allocates at
/// startup. A shared pool is the runtime's and is charged through its grant.
fn managed_sglang_memory_report(
    model_root: &Path,
    device_id: usize,
    model_id: u32,
    replica_id: u32,
    kv_pool_bytes: Option<u64>,
) -> Result<MemoryReport, String> {
    let weight_bytes = safetensors_weight_bytes(model_root)?;
    let workspace_bytes = (weight_bytes / 8).max(256 * 1024 * 1024);
    let kv_pool_bytes = kv_pool_bytes
        .map(usize::try_from)
        .transpose()
        .map_err(|_| "managed SGLang KV pool is too large for this host".to_string())?;
    let allocation = |part: &str, class, bytes| MemoryAllocation {
        allocation_id: format!("managed-sglang:{model_id}:{replica_id}:{part}:{device_id}"),
        domain: MemoryDomain::Cuda { device_id },
        class,
        source: MemoryAllocationSource::BackendManaged,
        bytes,
    };
    let mut allocations = vec![
        allocation(
            "weights",
            MemoryAllocationClass::PersistentWeights,
            weight_bytes,
        ),
        allocation(
            "workspace",
            MemoryAllocationClass::TransientWorkspace,
            workspace_bytes,
        ),
    ];
    if let Some(kv_pool_bytes) = kv_pool_bytes {
        allocations.push(allocation(
            "kv-pool",
            MemoryAllocationClass::KvCache,
            kv_pool_bytes,
        ));
    }
    Ok(MemoryReport { allocations })
}

/// Minimum and maximum pool in blocks (one token each) for `alignment`, the
/// fewest blocks whose bytes in one stripe fill whole CUDA VMM granules.
///
/// The minimum holds one full context plus SGLang's padding page: SGLang fixes
/// its longest request from the pool it starts with, so the pool must never
/// shrink below that. The maximum is the pool SGLang reserves address space
/// for; `--max-total-tokens` is one less, since the padding page is not
/// schedulable.
fn shared_pool_bounds(
    alignment: u64,
    context_length: u64,
    pool_tokens: u64,
) -> Result<(u64, u64), String> {
    if alignment == 0 {
        return Err("the CUDA VMM block alignment is zero".to_string());
    }
    let round_up = |blocks: u64| {
        blocks
            .checked_add(alignment - 1)
            .map(|blocks| blocks / alignment * alignment)
    };
    let minimum = context_length
        .checked_add(KV_PADDING_TOKENS)
        .and_then(round_up)
        .ok_or_else(|| "the managed SGLang minimum KV pool overflowed".to_string())?;
    let maximum = pool_tokens
        .checked_add(KV_PADDING_TOKENS)
        .map(|blocks| blocks.max(minimum))
        .and_then(round_up)
        .filter(|maximum| maximum - 1 <= u64::from(u32::MAX))
        .ok_or_else(|| {
            "the managed SGLang maximum KV pool exceeds SGLang's token limit; lower metadata.serving.sglang.max_total_tokens or context_length".to_string()
        })?;
    Ok((minimum, maximum))
}

/// Digest of what the grant certifies, bound into the provisioning proof.
fn shared_pool_geometry_digest(geometry: &SglangKvGeometry, minimum: u64, maximum: u64) -> String {
    let canonical = format!(
        "{MANAGED_SGLANG_SHARED_POOL_PROFILE_ID};layers={};kv_heads={};head_dim={};element_bytes={KV_ELEMENT_BYTES};page_tokens=1;stripes={};row_bytes={};minimum_blocks={minimum};maximum_blocks={maximum}",
        geometry.layers,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.stripe_count(),
        geometry.row_bytes,
    );
    format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()))
}

/// Everything one replica needs to run the elastic shared-pool tier.
struct SglangSharedPool {
    deployment: Arc<ManagedServerDeployment>,
    participant_base: String,
    model_fingerprint: String,
    device_id: u32,
    geometry: SglangKvGeometry,
    /// Longest request, and with it the smallest pool.
    context_length: u64,
    /// Tokens the pool may grow to.
    pool_tokens: u64,
    target_concurrency: u64,
    /// How long a reserved grant waits for the child to register.
    grant_ttl: Duration,
    policy: SglangLiveResizePolicy,
    /// When utilization last dropped to the shrink threshold.
    low_since: Mutex<Option<Instant>>,
}

/// What one start of the server is launched with.
struct SglangSharedLaunch {
    participant_config: String,
    max_total_tokens: u64,
}

impl SglangSharedPool {
    fn memory_domains(&self) -> BTreeSet<KvMemoryDomain> {
        BTreeSet::from([KvMemoryDomain::Cuda {
            device_id: self.device_id,
        }])
    }

    /// The grant request for one start, sized by `alignment`.
    fn grant_request(&self, alignment: u64) -> Result<ProvisionalKvGrantRequest, String> {
        let (minimum, maximum) =
            shared_pool_bounds(alignment, self.context_length, self.pool_tokens)?;
        let stripe_count = u32::try_from(self.geometry.stripe_count())
            .ok()
            .filter(|stripes| *stripes <= KV_MAX_POOL_STRIPES)
            .ok_or_else(|| {
                format!(
                    "a model with {} layers has more K and V buffers than the {KV_MAX_POOL_STRIPES} stripes one pool can carry",
                    self.geometry.layers
                )
            })?;
        Ok(ProvisionalKvGrantRequest {
            participant_base: self.participant_base.clone(),
            backend: "sglang".to_string(),
            model_fingerprint: self.model_fingerprint.clone(),
            geometry_digest: shared_pool_geometry_digest(&self.geometry, minimum, maximum),
            adapter_profile: KvAdapterProfile {
                adapter_id: MANAGED_SGLANG_ADAPTER_ID.to_string(),
                adapter_version: MANAGED_SGLANG_ADAPTER_VERSION.to_string(),
                backend_version: MANAGED_SGLANG_BACKEND_VERSION.to_string(),
                profile_id: MANAGED_SGLANG_SHARED_POOL_PROFILE_ID.to_string(),
            },
            capacity_pool_id: SGLANG_CAPACITY_POOL_ID.to_string(),
            group_ids: BTreeSet::from([SGLANG_CAPACITY_GROUP_ID.to_string()]),
            memory_domains: self.memory_domains(),
            // The pool starts at its minimum: the headroom above it is mapped
            // by growth, as separate segments the pool can shrink back from.
            candidates: vec![ProvisionalKvCandidate {
                block_count: minimum,
                bytes_per_block: self.geometry.bytes_per_token,
                effective_target_concurrency: self.target_concurrency,
            }],
            maximum_block_count: Some(maximum),
            stripe_count: Some(stripe_count),
            ttl: self.grant_ttl,
        })
    }

    /// Reserve the provisioning grant for one start, and the configuration
    /// that hands it to the child. Each start needs a fresh grant: a grant is
    /// single-use, and retiring the previous process cancels an unused one.
    fn launch(&self) -> Result<SglangSharedLaunch, String> {
        let coordinator = self.deployment.coordinator()?;
        let alignment = coordinator.managed_vllm_live_resize_alignment_blocks(
            &self.memory_domains(),
            self.geometry.row_bytes,
        )?;
        let request = self.grant_request(alignment)?;
        let maximum = request
            .maximum_block_count
            .expect("a shared-pool grant is elastic");
        let grant = coordinator.reserve_provisional_kv_grant(&request)?;
        let config = (|| {
            let mut config = managed_kv_participant_config(
                &self.deployment.control_endpoint,
                &self.participant_base,
                &self.model_fingerprint,
                kapsl_kv_abi::KvParticipantMode::SharedPool,
                &[self.device_id as usize],
                self.deployment.lease_ttl_ms,
            )?;
            config.live_resize = true;
            config.provisioning_grant = Some(grant.proof.clone());
            config
                .validate()
                .map_err(|error| format!("managed SGLang participant config: {error}"))?;
            serde_json::to_string(&config)
                .map_err(|error| format!("serialize managed SGLang participant config: {error}"))
        })();
        let participant_config = match config {
            Ok(config) => config,
            Err(error) => {
                coordinator.cancel_provisional_kv_grants(&self.participant_base);
                return Err(error);
            }
        };
        log::info!(
            "[sglang-memory] participant={} device={} stripes={} bytes_per_token={} minimum_tokens={} maximum_tokens={} alignment_tokens={}",
            self.participant_base,
            self.device_id,
            self.geometry.stripe_count(),
            self.geometry.bytes_per_token,
            grant.selected_candidate.block_count,
            maximum,
            alignment,
        );
        Ok(SglangSharedLaunch {
            participant_config,
            max_total_tokens: maximum - 1,
        })
    }

    fn kv_status(
        &self,
        coordinator: &ExternalKvCoordinator,
        participant_base: &str,
    ) -> Result<Option<ManagedKvStatus>, String> {
        let Some(snapshot) = coordinator.managed_shared_kv_snapshot(participant_base)? else {
            return Ok(None);
        };
        if !snapshot.active {
            return Ok(None);
        }
        Ok(Some(ManagedKvStatus {
            revision: snapshot.participant_epoch,
            capacity_bytes: snapshot.mapped_bytes,
            leased_bytes: snapshot.leased_bytes,
            active_leases: snapshot.active_leases,
        }))
    }

    /// One pass of the resize policy. Returns the blocks to ask reclaim for
    /// when every growth target was turned away while a reservation waits.
    fn supervise(
        &self,
        coordinator: &ExternalKvCoordinator,
        participant_base: &str,
    ) -> Result<Option<u64>, String> {
        if !coordinator
            .managed_shared_kv_snapshot(participant_base)?
            .is_some_and(|snapshot| snapshot.active)
        {
            return Ok(None);
        }
        let Some(resize) = coordinator.managed_vllm_resize_snapshot(participant_base)? else {
            return Ok(None);
        };
        if let Some(failure) = resize.failure {
            return Err(format!("coordinator fenced the pending resize: {failure}"));
        }
        let mut low_since = self.low_since.lock();
        if resize.pending_generation.is_some() {
            *low_since = None;
            return Ok(None);
        }
        let devices = coordinator.managed_vllm_kv_snapshot(participant_base)?;
        if devices.is_empty() || devices.iter().any(|device| device.allocated_blocks == 0) {
            return Ok(None);
        }
        // SGLang's pool counts tokens, so a block here is one token.
        let active = devices
            .iter()
            .map(|device| device.active_blocks)
            .max()
            .unwrap_or_default();
        let utilization_percent = active
            .saturating_mul(100)
            .div_ceil(resize.current_block_count.max(1));
        let reading = PoolReading {
            current: resize.current_block_count,
            floor: resize.minimum_block_count,
            maximum: resize.maximum_block_count,
            alignment: resize.resize_alignment_blocks,
            active,
            unmet: resize.unmet_demand_blocks,
            sequence_blocks: self.context_length,
        };
        let policy = &self.policy;
        // A reservation the pool turned away is demand that leased
        // utilization does not show. Grow for it without waiting for the
        // threshold.
        let targets = if (utilization_percent >= policy.grow_utilization_percent
            || resize.unmet_demand_blocks != 0)
            && resize.current_block_count < resize.maximum_block_count
        {
            *low_since = None;
            reading.growth_targets()
        } else if utilization_percent <= policy.shrink_utilization_percent {
            let since = *low_since.get_or_insert_with(Instant::now);
            if since.elapsed() >= policy.shrink_idle
                && resize.current_block_count > resize.minimum_block_count
            {
                let target = reading.shrink_target(
                    policy.grow_utilization_percent,
                    policy.shrink_utilization_percent,
                );
                if target.is_none() {
                    // The pool holds no more than it should keep; start a
                    // fresh idle window.
                    *low_since = None;
                }
                target.into_iter().collect()
            } else {
                Vec::new()
            }
        } else {
            *low_since = None;
            Vec::new()
        };
        let mut refused_target = None;
        for target in targets {
            // SGLang places a request's tokens anywhere in the mapped pool
            // and cannot drain a tail while it runs, so a shrink is admitted
            // only while the server holds no lease. One that is not admitted
            // is retried on the next pass.
            match coordinator.request_managed_vllm_resize(participant_base, target, false) {
                Ok(generation) => {
                    *low_since = None;
                    log::info!(
                        "[sglang-supervisor] requested live KV resize participant={participant_base} generation={generation} from_tokens={} target_tokens={target} active_tokens={active} unmet_demand_tokens={}",
                        resize.current_block_count,
                        resize.unmet_demand_blocks,
                    );
                    return Ok(None);
                }
                Err(error) if error.contains("resize was not admitted") => {
                    log::debug!(
                        "[sglang-supervisor] deferred live KV resize participant={participant_base} target_tokens={target}: {error}"
                    );
                    refused_target = Some(target);
                }
                Err(error) => return Err(error),
            }
        }
        // Every target was turned away. A growth among them is memory the
        // GPU lacks, which reclaim may free from other models.
        Ok(reading.reclaim_growth(refused_target))
    }
}

struct SglangDriver {
    python: PathBuf,
    model_root: PathBuf,
    served_model_name: String,
    port: u16,
    pool_tokens: u64,
    context_length: Option<u64>,
    cuda_visible_devices: String,
    participant_config: String,
    /// Bytes admitted for the KV pool at model load.
    admitted_kv_bytes: u64,
    /// The elastic shared-pool tier; `None` runs the opaque tier with the
    /// fields above.
    shared: Option<SglangSharedPool>,
}

impl SglangDriver {
    /// `PATH` for the child, with the environment's `bin` directory first.
    fn child_path(&self) -> Result<Option<OsString>, EngineError> {
        let Some(bin_dir) = self
            .python
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
        else {
            return Ok(None);
        };
        let mut paths = vec![bin_dir.to_path_buf()];
        if let Some(existing) = std::env::var_os("PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        std::env::join_paths(paths)
            .map(Some)
            .map_err(|error| EngineError::backend(format!("build managed SGLang PATH: {error}")))
    }
}

impl ManagedServerDriver for SglangDriver {
    fn name(&self) -> &'static str {
        "SGLang"
    }

    fn log_label(&self) -> &'static str {
        "sglang"
    }

    fn command(&self) -> Result<Command, EngineError> {
        let path = self.child_path()?;
        // Reserved last, so nothing after it can fail and strand the grant
        // until the process is retired.
        let launch = self
            .shared
            .as_ref()
            .map(|shared| {
                shared.launch().map_err(|error| {
                    EngineError::backend(format!("plan the managed SGLang KV pool: {error}"))
                })
            })
            .transpose()?;
        let (participant_config, max_total_tokens, context_length) = match (&launch, &self.shared) {
            (Some(launch), Some(shared)) => (
                launch.participant_config.as_str(),
                launch.max_total_tokens,
                Some(shared.context_length),
            ),
            _ => (
                self.participant_config.as_str(),
                self.pool_tokens,
                self.context_length,
            ),
        };
        let mut command = Command::new(&self.python);
        command
            .arg("-m")
            .arg(MANAGED_SGLANG_LAUNCH_MODULE)
            .arg("--model-path")
            .arg(&self.model_root)
            .args(["--served-model-name", &self.served_model_name])
            .args(["--host", "127.0.0.1"])
            .args(["--port", &self.port.to_string()])
            .args(["--max-total-tokens", &max_total_tokens.to_string()])
            .env(kapsl_kv_abi::KV_PARTICIPANT_CONFIG_ENV, participant_config)
            .env("CUDA_VISIBLE_DEVICES", &self.cuda_visible_devices)
            // SGLang's default /health runs a one-token generation. That
            // request needs a KV lease like any other, so a device with no
            // lease capacity left would read as a dead server and be
            // restarted. Liveness is /health; governance is the participant.
            .env("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "false");
        if let Some(context_length) = context_length {
            command.args(["--context-length", &context_length.to_string()]);
        }
        if let Some(shared) = &self.shared {
            // SGLang otherwise caps its request table from the pool it starts
            // with, which here is the minimum.
            command.args([
                "--max-running-requests",
                &shared.target_concurrency.to_string(),
            ]);
        }
        if let Some(path) = path {
            command.env("PATH", path);
        }
        Ok(command)
    }

    fn supervises_kv(&self) -> bool {
        self.shared.is_some()
    }

    fn supervise_kv(
        &self,
        coordinator: &ExternalKvCoordinator,
        participant_base: &str,
    ) -> Result<Option<u64>, String> {
        match &self.shared {
            Some(shared) => shared.supervise(coordinator, participant_base),
            None => Ok(None),
        }
    }

    fn kv_status(
        &self,
        coordinator: &ExternalKvCoordinator,
        participant_base: &str,
    ) -> Result<Option<ManagedKvStatus>, String> {
        if let Some(shared) = &self.shared {
            return shared.kv_status(coordinator, participant_base);
        }
        let Some(snapshot) = coordinator.managed_opaque_kv_snapshot(participant_base)? else {
            return Ok(None);
        };
        let capacity_bytes = snapshot.capacity_bytes.ok_or_else(|| {
            format!("participant under '{participant_base}' registered a KV pool with no ceiling")
        })?;
        if capacity_bytes > self.admitted_kv_bytes {
            return Err(format!(
                "participant under '{participant_base}' registered a {capacity_bytes}-byte KV pool, but {} bytes were admitted for it; set metadata.serving.sglang.kv_pool_bytes to the pool's real size",
                self.admitted_kv_bytes
            ));
        }
        Ok(Some(ManagedKvStatus {
            revision: snapshot.participant_epoch,
            capacity_bytes,
            leased_bytes: snapshot.leased_bytes,
            active_leases: snapshot.active_leases,
        }))
    }
}

/// Build the engine for one SGLang replica on one CUDA device. Nothing is
/// launched until the engine is loaded.
pub(crate) fn create_managed_sglang_engine(
    deployment: Arc<ManagedServerDeployment>,
    manifest: &Manifest,
    model_path: &Path,
    model_id: u32,
    replica_id: u32,
    device_id: usize,
    target_concurrency: usize,
) -> Result<Box<dyn Engine>, String> {
    let model_root = if model_path.is_dir() {
        model_path.to_path_buf()
    } else {
        model_path.parent().unwrap_or(model_path).to_path_buf()
    };
    if !model_root.join("config.json").is_file() {
        return Err(format!(
            "managed SGLang requires a Hugging Face model directory containing config.json; package cache {} does not contain it",
            model_root.display()
        ));
    }

    let settings = ManagedSglangSettings::from_manifest(manifest)?;
    let pool_tokens = settings.pool_tokens(target_concurrency)?;
    let participant_base = format!(
        "kapsl-{}-{}-{}",
        sanitize_identifier(&manifest.project_name),
        model_id,
        replica_id
    );
    let fingerprint = model_fingerprint(manifest, &model_root)?;
    let shared = settings
        .live_resize
        .clone()
        .map(|policy| {
            let geometry = sglang_kv_geometry(&model_root)?;
            let context_length = settings
                .context_length
                .or(geometry.max_position_embeddings)
                .ok_or_else(|| {
                    "managed SGLang live_resize needs a context length, and config.json has no max_position_embeddings; set metadata.serving.sglang.context_length".to_string()
                })?;
            Ok::<_, String>(SglangSharedPool {
                deployment: deployment.clone(),
                participant_base: participant_base.clone(),
                model_fingerprint: fingerprint.clone(),
                device_id: u32::try_from(device_id)
                    .map_err(|_| format!("CUDA device {device_id} does not fit the KV contract"))?,
                geometry,
                context_length,
                pool_tokens,
                target_concurrency: u64::try_from(target_concurrency.max(1)).unwrap_or(u64::MAX),
                grant_ttl: (settings.startup_timeout + Duration::from_secs(60))
                    .min(Duration::from_secs(3600)),
                policy,
                low_since: Mutex::new(None),
            })
        })
        .transpose()?;
    let admitted_kv_bytes = match (&shared, settings.kv_pool_bytes) {
        (Some(_), _) => 0,
        (None, Some(bytes)) => bytes,
        (None, None) => kv_pool_claim_bytes(pool_tokens, kv_bytes_per_token(&model_root)?)?,
    };
    let memory_report = managed_sglang_memory_report(
        &model_root,
        device_id,
        model_id,
        replica_id,
        shared.is_none().then_some(admitted_kv_bytes),
    )?;

    let port = reserve_loopback_port()?;
    let replica_dir = deployment
        .runtime_root
        .join(format!("model-{model_id}-replica-{replica_id}"));
    std::fs::create_dir_all(&replica_dir).map_err(|error| {
        format!(
            "create managed SGLang model directory {}: {error}",
            replica_dir.display()
        )
    })?;
    // The shared tier builds its configuration per start, with that start's
    // provisioning grant.
    let participant_config = if shared.is_some() {
        String::new()
    } else {
        let participant_config = managed_kv_participant_config(
            &deployment.control_endpoint,
            &participant_base,
            &fingerprint,
            kapsl_kv_abi::KvParticipantMode::Opaque,
            &[device_id],
            deployment.lease_ttl_ms,
        )?;
        participant_config
            .validate()
            .map_err(|error| format!("managed SGLang participant config: {error}"))?;
        serde_json::to_string(&participant_config)
            .map_err(|error| format!("serialize managed SGLang participant config: {error}"))?
    };

    log::info!(
        "[sglang-memory] model={} replica={} device={} tier={} pool_tokens={} admitted_kv_pool_bytes={} admitted_static_bytes={}",
        manifest.project_name,
        replica_id,
        device_id,
        if shared.is_some() { "shared_pool" } else { "opaque" },
        pool_tokens,
        admitted_kv_bytes,
        memory_report
            .allocations
            .iter()
            .fold(0usize, |total, allocation| total
                .saturating_add(allocation.bytes)),
    );

    let driver = SglangDriver {
        python: deployment.python.clone(),
        model_root,
        served_model_name: manifest.project_name.clone(),
        port,
        pool_tokens,
        context_length: settings.context_length,
        cuda_visible_devices: child_cuda_visibility(&[device_id])?,
        participant_config,
        admitted_kv_bytes,
        shared,
    };
    let process = ManagedServerProcess::new(
        Box::new(driver),
        ManagedServerSpec {
            served_model_name: manifest.project_name.clone(),
            participant_base,
            replica_id,
            endpoint: format!("http://127.0.0.1:{port}"),
            log_path: replica_dir.join("sglang.log"),
            startup_timeout: settings.startup_timeout,
            target_concurrency: target_concurrency.max(1),
        },
    )?;
    ManagedServerEngine::create(deployment, process, model_id, memory_report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_kv_abi::KvCoordinator as _;
    use std::collections::HashMap;

    fn manifest(sglang: Option<&str>) -> Manifest {
        Manifest {
            project_name: "test-model".to_string(),
            framework: "safetensors".to_string(),
            version: "1.0.0".to_string(),
            created_at: String::new(),
            model_file: "model.safetensors".to_string(),
            format: Some("safetensors".to_string()),
            model_type: Some("causal-lm".to_string()),
            task: Some("generate".to_string()),
            metadata: sglang.map(|settings| {
                serde_yaml::from_str(&format!(
                    "serving:\n  backend: sglang\n  sglang: {settings}\n"
                ))
                .expect("serving metadata")
            }),
            hardware_requirements: kapsl_core::HardwareRequirements::default(),
            cron_jobs: Vec::new(),
        }
    }

    fn driver(admitted_kv_bytes: u64) -> SglangDriver {
        SglangDriver {
            python: PathBuf::from("/opt/sglang/bin/python"),
            model_root: PathBuf::from("/models/qwen"),
            served_model_name: "qwen".to_string(),
            port: 30000,
            pool_tokens: 8192,
            context_length: None,
            cuda_visible_devices: "1".to_string(),
            participant_config: "{\"kapsl_kv_mode\":\"opaque\"}".to_string(),
            admitted_kv_bytes,
            shared: None,
        }
    }

    #[test]
    fn settings_default_and_parse_every_field() {
        let defaults = ManagedSglangSettings::from_manifest(&manifest(None)).unwrap();
        assert_eq!(defaults.max_total_tokens, None);
        assert_eq!(defaults.startup_timeout, DEFAULT_STARTUP_TIMEOUT);
        assert_eq!(
            defaults.pool_tokens(4).unwrap(),
            4 * DEFAULT_TOKENS_PER_REQUEST
        );
        assert_eq!(defaults.pool_tokens(0).unwrap(), DEFAULT_TOKENS_PER_REQUEST);

        let settings = ManagedSglangSettings::from_manifest(&manifest(Some(
            "{max_total_tokens: 2048, context_length: 1024, kv_pool_bytes: 4096, startup_timeout_seconds: 60}",
        )))
        .unwrap();
        assert_eq!(
            settings,
            ManagedSglangSettings {
                max_total_tokens: Some(2048),
                context_length: Some(1024),
                kv_pool_bytes: Some(4096),
                startup_timeout: Duration::from_secs(60),
                live_resize: None,
            }
        );
        assert_eq!(settings.pool_tokens(4).unwrap(), 2048);
    }

    #[test]
    fn live_resize_selects_the_shared_tier_with_vllm_defaults_or_thresholds() {
        let defaults = SglangLiveResizePolicy {
            grow_utilization_percent: DEFAULT_KV_GROW_UTILIZATION_PERCENT as u64,
            shrink_utilization_percent: DEFAULT_KV_SHRINK_UTILIZATION_PERCENT as u64,
            shrink_idle: Duration::from_secs(DEFAULT_KV_SHRINK_IDLE_SECONDS),
        };
        let parse = |settings: &str| {
            ManagedSglangSettings::from_manifest(&manifest(Some(settings)))
                .unwrap()
                .live_resize
        };
        assert_eq!(parse("{live_resize: true}"), Some(defaults.clone()));
        assert_eq!(parse("{live_resize: false}"), None);
        assert_eq!(parse("{live_resize: {enabled: false}}"), None);
        assert_eq!(
            parse(
                "{live_resize: {grow_utilization_percent: 90, shrink_utilization_percent: 10, shrink_idle_seconds: 30}}"
            ),
            Some(SglangLiveResizePolicy {
                grow_utilization_percent: 90,
                shrink_utilization_percent: 10,
                shrink_idle: Duration::from_secs(30),
            })
        );
        assert_eq!(
            parse("{live_resize: {}, context_length: 8191}"),
            Some(defaults)
        );
    }

    #[test]
    fn live_resize_rejects_bad_thresholds_and_an_opaque_pool_size() {
        for (settings, expected) in [
            ("{live_resize: 1}", "must be a boolean or an object"),
            ("{live_resize: {grow: 90}}", "is not supported"),
            (
                "{live_resize: {enabled: false, shrink_idle_seconds: 5}}",
                "when enabled is false",
            ),
            (
                "{live_resize: {grow_utilization_percent: 20, shrink_utilization_percent: 20}}",
                "shrink_utilization_percent < grow_utilization_percent",
            ),
            (
                "{live_resize: {grow_utilization_percent: 101}}",
                "grow_utilization_percent <= 100",
            ),
            (
                "{live_resize: {shrink_idle_seconds: 3601}}",
                "must not exceed 3600",
            ),
            (
                "{live_resize: true, kv_pool_bytes: 4096}",
                "remove one of them",
            ),
        ] {
            let error = validate_managed_sglang_launch_policy(&manifest(Some(settings)))
                .expect_err(settings);
            assert!(error.contains(expected), "{settings}: {error}");
        }
    }

    #[test]
    fn shared_pool_bounds_hold_one_context_and_end_one_token_past_the_limit() {
        // Qwen2.5-0.5B rows are 256 bytes, so 2 MiB granules give A = 8192.
        assert_eq!(
            shared_pool_bounds(8192, 8191, 65535).unwrap(),
            (8192, 65536)
        );
        // Both ends round up to whole granules in every stripe.
        assert_eq!(
            shared_pool_bounds(8192, 8192, 40_000).unwrap(),
            (16384, 40960)
        );
        // The maximum is never below the minimum.
        assert_eq!(
            shared_pool_bounds(8192, 32768, 4096).unwrap(),
            (40960, 40960)
        );
        assert!(shared_pool_bounds(0, 8191, 65535).is_err());
        assert!(shared_pool_bounds(8192, 8191, u64::from(u32::MAX) + 1)
            .unwrap_err()
            .contains("max_total_tokens"));
    }

    #[test]
    fn settings_reject_unknown_keys_and_unusable_values() {
        for (settings, expected) in [
            ("{max_total_token: 2048}", "is not a managed SGLang setting"),
            ("{max_total_tokens: 0}", "must be a positive integer"),
            ("{max_total_tokens: -1}", "must be a positive integer"),
            ("{max_total_tokens: 4294967296}", "must not exceed"),
            ("{context_length: many}", "must be a positive integer"),
            ("{kv_pool_bytes: 0}", "must be a positive integer"),
            ("{startup_timeout_seconds: 5}", "between 30 and 1800"),
            ("[1, 2]", "must be an object"),
        ] {
            let error = validate_managed_sglang_launch_policy(&manifest(Some(settings)))
                .expect_err(settings);
            assert!(error.contains(expected), "{settings}: {error}");
        }
    }

    #[test]
    fn kv_geometry_follows_the_model_config() {
        let root = tempfile::tempdir().unwrap();
        let write = |config: serde_json::Value| {
            std::fs::write(root.path().join("config.json"), config.to_string()).unwrap();
        };

        // Qwen2.5-0.5B: 24 layers, 2 KV heads of 64 dimensions, 16-bit floats.
        write(serde_json::json!({
            "num_hidden_layers": 24,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "hidden_size": 896,
            "torch_dtype": "bfloat16",
        }));
        assert_eq!(
            kv_bytes_per_token(root.path()).unwrap(),
            2 * 24 * 2 * 64 * 2
        );

        // Without grouped-query attention every attention head holds KV.
        write(serde_json::json!({
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "hidden_size": 768,
        }));
        assert_eq!(
            kv_bytes_per_token(root.path()).unwrap(),
            2 * 12 * 12 * 64 * 2
        );

        // An explicit head dimension wins over hidden_size / heads.
        write(serde_json::json!({
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "hidden_size": 1024,
            "head_dim": 128,
        }));
        assert_eq!(kv_bytes_per_token(root.path()).unwrap(), 2 * 2 * 128 * 2);

        write(serde_json::json!({"num_attention_heads": 4, "hidden_size": 1024}));
        let error = kv_bytes_per_token(root.path()).unwrap_err();
        assert!(error.contains("num_hidden_layers"), "{error}");
        assert!(error.contains("kv_pool_bytes"), "{error}");

        write(
            serde_json::json!({"num_hidden_layers": 2, "num_attention_heads": 3, "hidden_size": 1024}),
        );
        assert!(kv_bytes_per_token(root.path())
            .unwrap_err()
            .contains("head_dim"));
    }

    #[test]
    fn kv_pool_claim_covers_the_padding_page_and_per_page_rounding() {
        assert_eq!(
            kv_pool_claim_bytes(8192, 12_288).unwrap(),
            8193 * 12_288 + 8192
        );
        assert!(kv_pool_claim_bytes(u64::MAX, 2).is_err());
        assert!(kv_pool_claim_bytes(u64::from(u32::MAX), u64::MAX / 2).is_err());
    }

    #[test]
    fn memory_report_admits_weights_workspace_and_the_whole_pool() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("model-00001.safetensors"), [0u8; 4096]).unwrap();
        std::fs::write(root.path().join("model-00002.safetensors"), [0u8; 1024]).unwrap();
        std::fs::write(root.path().join("tokenizer.json"), [0u8; 512]).unwrap();

        let report = managed_sglang_memory_report(root.path(), 1, 7, 0, Some(1_000_000)).unwrap();
        let rows = report
            .allocations
            .iter()
            .map(|allocation| {
                assert_eq!(allocation.domain, MemoryDomain::Cuda { device_id: 1 });
                assert_eq!(allocation.source, MemoryAllocationSource::BackendManaged);
                (
                    allocation.allocation_id.as_str(),
                    allocation.class,
                    allocation.bytes,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            rows,
            vec![
                (
                    "managed-sglang:7:0:weights:1",
                    MemoryAllocationClass::PersistentWeights,
                    5120
                ),
                (
                    "managed-sglang:7:0:workspace:1",
                    MemoryAllocationClass::TransientWorkspace,
                    256 * 1024 * 1024
                ),
                (
                    "managed-sglang:7:0:kv-pool:1",
                    MemoryAllocationClass::KvCache,
                    1_000_000
                ),
            ]
        );

        // A shared pool is charged through its grant, not at model load.
        let shared = managed_sglang_memory_report(root.path(), 1, 7, 0, None).unwrap();
        assert_eq!(
            shared
                .allocations
                .iter()
                .map(|allocation| allocation.class)
                .collect::<Vec<_>>(),
            [
                MemoryAllocationClass::PersistentWeights,
                MemoryAllocationClass::TransientWorkspace
            ]
        );

        let empty = tempfile::tempdir().unwrap();
        assert!(managed_sglang_memory_report(empty.path(), 0, 1, 0, Some(1))
            .unwrap_err()
            .contains("no .safetensors weights"));
    }

    fn shared_pool(root: &Path) -> SglangSharedPool {
        let prepared = ManagedServerDeployment::prepare(
            ResolvedServingBackend::Sglang,
            "SGLang",
            PathBuf::from("/opt/sglang/bin/python"),
            Some(root),
            None,
            30_000,
            vec![certified_sglang_shared_pool_profile()],
        )
        .unwrap();
        assert_eq!(
            prepared.shared_pool_profiles,
            ["kapsl-sglang-adapter,0.3.0,0.5.23,sglang-v1-striped-cuda-vmm/mha-nhd-token"]
        );
        SglangSharedPool {
            deployment: prepared.deployment,
            participant_base: "kapsl-model-1-0".to_string(),
            model_fingerprint: "sha256:model".to_string(),
            device_id: 2,
            // Qwen2.5-0.5B.
            geometry: SglangKvGeometry {
                layers: 24,
                kv_heads: 2,
                head_dim: 64,
                row_bytes: 256,
                bytes_per_token: 48 * 256,
                max_position_embeddings: Some(32768),
            },
            context_length: 8191,
            pool_tokens: 65535,
            target_concurrency: 8,
            grant_ttl: Duration::from_secs(660),
            policy: SglangLiveResizePolicy {
                grow_utilization_percent: 80,
                shrink_utilization_percent: 25,
                shrink_idle: Duration::from_secs(60),
            },
            low_since: Mutex::new(None),
        }
    }

    #[test]
    fn grant_request_is_a_striped_elastic_sglang_grant_starting_at_the_minimum() {
        let root = tempfile::tempdir().unwrap();
        let pool = shared_pool(root.path());
        let request = pool.grant_request(8192).unwrap();
        assert_eq!(request.backend, "sglang");
        assert_eq!(request.participant_base, "kapsl-model-1-0");
        assert_eq!(request.capacity_pool_id, "sglang.pool.0");
        assert_eq!(
            request.group_ids,
            BTreeSet::from(["sglang.kv.0".to_string()])
        );
        assert_eq!(
            request.memory_domains,
            BTreeSet::from([KvMemoryDomain::Cuda { device_id: 2 }])
        );
        assert_eq!(
            request.adapter_profile,
            KvAdapterProfile {
                adapter_id: "kapsl-sglang-adapter".to_string(),
                adapter_version: "0.3.0".to_string(),
                backend_version: "0.5.23".to_string(),
                profile_id: "sglang-v1-striped-cuda-vmm/mha-nhd-token".to_string(),
            }
        );
        assert_eq!(
            request.candidates,
            [ProvisionalKvCandidate {
                block_count: 8192,
                bytes_per_block: 12_288,
                effective_target_concurrency: 8,
            }]
        );
        assert_eq!(request.maximum_block_count, Some(65536));
        assert_eq!(request.stripe_count, Some(48));
        assert_eq!(request.ttl, Duration::from_secs(660));
        // The digest is canonical and changes with what it certifies.
        assert!(request.geometry_digest.starts_with("sha256:"));
        assert_eq!(request.geometry_digest.len(), "sha256:".len() + 64);
        assert_eq!(
            request.geometry_digest,
            pool.grant_request(8192).unwrap().geometry_digest
        );
        assert_ne!(
            request.geometry_digest,
            pool.grant_request(16384).unwrap().geometry_digest
        );
    }

    #[test]
    fn grant_request_refuses_more_buffers_than_one_pool_can_carry() {
        let root = tempfile::tempdir().unwrap();
        let mut pool = shared_pool(root.path());
        pool.geometry.layers = 127;
        assert!(pool.grant_request(8192).unwrap_err().contains("127 layers"));
    }

    #[test]
    fn command_runs_the_adapter_launcher_with_one_config_document() {
        let mut driver = driver(1);
        driver.context_length = Some(4096);
        let command = driver.command().unwrap();
        assert_eq!(command.get_program(), "/opt/sglang/bin/python");
        let args = command
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert_eq!(
            args,
            [
                "-m",
                "kapsl_sglang_adapter.launch",
                "--model-path",
                "/models/qwen",
                "--served-model-name",
                "qwen",
                "--host",
                "127.0.0.1",
                "--port",
                "30000",
                "--max-total-tokens",
                "8192",
                "--context-length",
                "4096",
            ]
        );
        let environment = command
            .get_envs()
            .filter_map(|(name, value)| {
                Some((
                    name.to_string_lossy().into_owned(),
                    value?.to_string_lossy().into_owned(),
                ))
            })
            .collect::<HashMap<_, _>>();
        assert_eq!(
            environment["KAPSL_KV_PARTICIPANT_CONFIG"],
            "{\"kapsl_kv_mode\":\"opaque\"}"
        );
        assert_eq!(environment["CUDA_VISIBLE_DEVICES"], "1");
        assert_eq!(
            environment["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"],
            "false"
        );
        assert!(!environment
            .keys()
            .any(|name| name.starts_with("KAPSL_KV_") && name != "KAPSL_KV_PARTICIPANT_CONFIG"));
    }

    #[test]
    fn participant_config_is_the_opaque_contract_document() {
        let config = managed_kv_participant_config(
            "unix:///run/kapsl/kv-control.sock",
            "kapsl-model-1-0",
            "sha256:model",
            kapsl_kv_abi::KvParticipantMode::Opaque,
            &[3],
            30_000,
        )
        .unwrap();
        config.validate().unwrap();
        assert_eq!(
            serde_json::to_value(&config).unwrap(),
            serde_json::json!({
                "kapsl_control_endpoint": "unix:///run/kapsl/kv-control.sock",
                "kapsl_participant_id": "kapsl-model-1-0",
                "kapsl_model_fingerprint": "sha256:model",
                "kapsl_kv_mode": "opaque",
                "kapsl_memory_domains": [{"kind": "cuda", "device_id": 3}],
                "kapsl_rank_device_map": {"0": 3},
                "kapsl_lease_ttl_ms": 30_000,
                "kapsl_live_resize": false,
                "kapsl_vmm_conformance": false,
            })
        );
    }

    #[test]
    fn environment_check_names_every_mismatch() {
        let supported = || ManagedSglangEnvironment {
            sglang: MANAGED_SGLANG_BACKEND_VERSION.to_string(),
            adapter_distribution: MANAGED_SGLANG_ADAPTER_VERSION.to_string(),
            adapter: MANAGED_SGLANG_ADAPTER_VERSION.to_string(),
            pinned_sglang: vec![MANAGED_SGLANG_BACKEND_VERSION.to_string()],
            kv_abi_major: MANAGED_VLLM_KV_ABI_MAJOR,
            kv_abi_minor: MANAGED_VLLM_KV_ABI_MINOR,
            participant_config_env: "KAPSL_KV_PARTICIPANT_CONFIG".to_string(),
            shared_pool_profile_id: MANAGED_SGLANG_SHARED_POOL_PROFILE_ID.to_string(),
            shared_pool_abi_major: 1,
            shared_pool_abi_minor: 6,
        };
        check_sglang_environment(&supported()).unwrap();

        let mut old_pool = supported();
        old_pool.shared_pool_abi_minor = 5;
        assert!(check_sglang_environment(&old_pool)
            .unwrap_err()
            .contains("shared-pool tier"));

        let mut drifted = supported();
        drifted.sglang = "0.5.24".to_string();
        drifted.adapter = "0.1.0".to_string();
        drifted.kv_abi_minor += 1;
        drifted.participant_config_env = "KAPSL_KV_CONTROL_ENDPOINT".to_string();
        let error = check_sglang_environment(&drifted).unwrap_err();
        for expected in [
            "SGLang 0.5.24 is installed",
            "kapsl-sglang-adapter 0.1.0",
            "speaks KV ABI",
            "reads its configuration from KAPSL_KV_CONTROL_ENDPOINT",
        ] {
            assert!(error.contains(expected), "{expected}: {error}");
        }

        let mut unpinned = supported();
        unpinned.pinned_sglang = vec!["0.5.22".to_string()];
        assert!(check_sglang_environment(&unpinned)
            .unwrap_err()
            .contains("does not pin SGLang"));
    }

    fn coordinator() -> Arc<ExternalKvCoordinator> {
        use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
        let info = DeviceInfo {
            cpu_cores: 1,
            total_memory: 1024 * 1024,
            os_type: "test".to_string(),
            os_release: "test".to_string(),
            has_cuda: false,
            has_metal: false,
            has_rocm: false,
            has_directml: false,
            devices: vec![Device {
                id: 0,
                name: "test-cpu".to_string(),
                backend: DeviceBackend::Cpu,
                memory_mb: 0,
                compute_units: 1,
                pci_bus_id: None,
                partition_id: None,
                driver_version: None,
                cuda_version: None,
                compute_capability: None,
                utilization_gpu_pct: None,
                temperature_c: None,
                supports_fp16: false,
                supports_int8: true,
            }],
        };
        let memory = crate::runtime::memory::MemoryAuthority::new(&info).expect("authority");
        ExternalKvCoordinator::new(memory, Duration::from_secs(30)).expect("coordinator")
    }

    fn registration(max_allocations: Option<u64>) -> kapsl_kv_abi::KvParticipantRegistration {
        kapsl_kv_abi::KvParticipantRegistration {
            participant_id: "kapsl-model-1-0:scheduler".to_string(),
            backend: "sglang".to_string(),
            model_fingerprint: "sha256:test".to_string(),
            capabilities: kapsl_kv_abi::KvBackendCapabilities::opaque_connected(),
            capacity_model: kapsl_kv_abi::KvCapacityModel {
                groups: vec![kapsl_kv_abi::KvCapacityGroup {
                    group_id: "sglang.kv.0".to_string(),
                    pool_id: "sglang.pool.0".to_string(),
                    allocation_granularity_tokens: 1,
                    bytes_per_allocation: 64,
                    memory_domains: vec![kapsl_kv_abi::KvMemoryDomain::Host],
                    max_allocations,
                }],
            },
            adapter_profile: None,
            topology: None,
            provisioning_grant: None,
        }
    }

    #[test]
    fn readiness_needs_a_registered_pool_within_the_admitted_bytes() {
        let coordinator = coordinator();
        let base = "kapsl-model-1-0";
        assert_eq!(driver(6400).kv_status(&coordinator, base).unwrap(), None);

        let receipt = coordinator.register(&registration(Some(100))).unwrap();
        assert_eq!(
            driver(6400).kv_status(&coordinator, base).unwrap(),
            Some(ManagedKvStatus {
                revision: receipt.participant_epoch,
                capacity_bytes: 6400,
                leased_bytes: 0,
                active_leases: 0,
            })
        );

        // A server whose pool is larger than what was admitted stays unroutable.
        let error = driver(6399).kv_status(&coordinator, base).unwrap_err();
        assert!(error.contains("registered a 6400-byte KV pool"), "{error}");
        assert!(error.contains("6399 bytes were admitted"), "{error}");
    }

    #[test]
    fn readiness_refuses_a_pool_without_a_ceiling() {
        let coordinator = coordinator();
        coordinator.register(&registration(None)).unwrap();
        let error = driver(u64::MAX)
            .kv_status(&coordinator, "kapsl-model-1-0")
            .unwrap_err();
        assert!(error.contains("no ceiling"), "{error}");
    }
}
