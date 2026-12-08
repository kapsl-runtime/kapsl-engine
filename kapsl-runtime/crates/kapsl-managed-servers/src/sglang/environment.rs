//! The certified Python environment managed SGLang runs in: where it is
//! found and how it is checked.

use crate::server::{ManagedServerDeployment, PreparedManagedServerDeployment};
use crate::sglang::{
    certified_sglang_shared_pool_profile, sglang_engine_for, MANAGED_SGLANG_ADAPTER_ID,
    MANAGED_SGLANG_ADAPTER_VERSION, MANAGED_SGLANG_BACKEND_VERSION, MANAGED_SGLANG_BUNDLE_ENV,
    MANAGED_SGLANG_PYTHON_ENV, MANAGED_SGLANG_SHARED_POOL_ABI,
    MANAGED_SGLANG_SHARED_POOL_PROFILE_ID,
};
use crate::{MANAGED_VLLM_KV_ABI_MAJOR, MANAGED_VLLM_KV_ABI_MINOR};
use kapsl_engine_core::runtime::model::ResolvedServingBackend;
use kapsl_engine_core::runtime::release::{
    backend_cache_root, runtime_release_version, MANAGED_SGLANG_PACK_PROFILE,
};
use kapsl_engine_core::runtime::resources::BUILD_USES_CUDA;
use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Validate the SGLang environment and prepare the deployment.
pub fn prepare_managed_sglang(
    state_dir: Option<&Path>,
    requested_control_socket: Option<&Path>,
    lease_ttl_ms: u64,
) -> Result<PreparedManagedServerDeployment, String> {
    if !(BUILD_USES_CUDA && cfg!(target_os = "linux")) {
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
        sglang_engine_for,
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
pub(super) struct ManagedSglangEnvironment {
    pub(super) sglang: String,
    pub(super) adapter_distribution: String,
    pub(super) adapter: String,
    pub(super) pinned_sglang: Vec<String>,
    pub(super) kv_abi_major: u64,
    pub(super) kv_abi_minor: u64,
    pub(super) participant_config_env: String,
    pub(super) shared_pool_profile_id: String,
    pub(super) shared_pool_abi_major: u64,
    pub(super) shared_pool_abi_minor: u64,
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

pub(super) fn check_sglang_environment(actual: &ManagedSglangEnvironment) -> Result<(), String> {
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
