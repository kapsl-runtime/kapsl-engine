//! The certified Python environment a managed vLLM runs in: where it is
//! found and how it is checked.

use crate::runtime::managed::MANAGED_VLLM_PACK_PROFILE;
use crate::runtime::managed::{
    MANAGED_VLLM_ADAPTER_ID, MANAGED_VLLM_ADAPTER_VERSION, MANAGED_VLLM_BACKEND_VERSION,
    MANAGED_VLLM_BUNDLE_ENV, MANAGED_VLLM_CUDA_RUNTIME_VERSION, MANAGED_VLLM_ELASTIC_PROFILE_ID,
    MANAGED_VLLM_KV_ABI_MAJOR, MANAGED_VLLM_KV_ABI_MINOR, MANAGED_VLLM_PROFILE_ID,
    MANAGED_VLLM_PYTHON_ENV, MANAGED_VLLM_PYTHON_VERSION, MANAGED_VLLM_TORCHAUDIO_VERSION,
    MANAGED_VLLM_TORCHVISION_VERSION, MANAGED_VLLM_TORCH_VERSION,
};
use crate::runtime::release::{backend_cache_root, runtime_release_version};
use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) fn certified_vllm_profile() -> String {
    format!(
        "{MANAGED_VLLM_ADAPTER_ID},{MANAGED_VLLM_ADAPTER_VERSION},{MANAGED_VLLM_BACKEND_VERSION},{MANAGED_VLLM_PROFILE_ID}"
    )
}

pub(crate) fn certified_vllm_elastic_profile() -> String {
    format!(
        "{MANAGED_VLLM_ADAPTER_ID},{MANAGED_VLLM_ADAPTER_VERSION},{MANAGED_VLLM_BACKEND_VERSION},{MANAGED_VLLM_ELASTIC_PROFILE_ID}"
    )
}

pub(super) fn managed_vllm_runtime_root(state_dir: Option<&Path>) -> PathBuf {
    match state_dir {
        Some(state_dir) => state_dir
            .join("managed-vllm")
            .join(std::process::id().to_string()),
        None => std::env::temp_dir().join(format!("kapsl-vllm-{}", std::process::id())),
    }
}

pub(super) fn absolute_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .map_err(|error| format!("resolve {}: {error}", path.display()))
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct ManagedVllmEnvironment {
    python: String,
    torch: String,
    torchvision: String,
    torchaudio: String,
    vllm: String,
    connector_distribution: String,
    connector: String,
    profile: String,
    elastic_profile: String,
    kv_abi_major: u64,
    kv_abi_minor: u64,
    cuda_runtime: String,
    cuda_available: bool,
    planner_schema_version: u64,
    exact_cache_memory_flag: bool,
    exact_cache_memory_guard_compatible: bool,
    no_async_scheduling_flag: bool,
}

/// What the installed connector declares about itself beyond the exact
/// versions in [`ManagedVllmEnvironment`]. The default is a connector that
/// declares nothing, and Kapsl then launches vLLM as it always has.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct ManagedVllmConnectorCapabilities {
    /// The connector acknowledges a KV tail retirement only after every model
    /// batch scheduled before it has run, so live resize is safe while vLLM's
    /// async scheduling keeps two batches in flight. Without this the
    /// connector accepts live resize only with one batch at a time, and vLLM
    /// must be started with `--no-async-scheduling`.
    pub(super) live_resize_async_scheduling: bool,
    /// The connector drains a shrinking pool's tail while requests still use
    /// part of it, and gives the tail back if Kapsl cancels the shrink. Kapsl
    /// may then shrink while the participant holds leases. Without this a
    /// shrink is requested only while the participant holds none.
    pub(super) live_resize_drains_tail: bool,
}

pub(super) fn discover_certified_vllm_python(
) -> Result<(PathBuf, ManagedVllmConnectorCapabilities), String> {
    let explicit_python = std::env::var_os(MANAGED_VLLM_PYTHON_ENV).map(PathBuf::from);
    let candidates = if let Some(python) = explicit_python.as_ref() {
        vec![python.clone()]
    } else {
        managed_vllm_python_candidates()
    };

    let mut failures = Vec::new();
    for candidate in candidates {
        match validate_certified_vllm_python(&candidate) {
            Ok(capabilities) => return Ok((candidate, capabilities)),
            Err(error) => failures.push(format!("{}: {error}", candidate.display())),
        }
    }

    let explicit_note = if explicit_python.is_some() {
        format!(" Fix or remove {MANAGED_VLLM_PYTHON_ENV}.")
    } else {
        format!(
            " Install the certified GPU backend bundle beside Kapsl or set {MANAGED_VLLM_PYTHON_ENV} to its Python executable."
        )
    };
    Err(format!(
        "no certified managed-vLLM environment is available. Expected Python {}, PyTorch {}, torchvision {}, torchaudio {}, CUDA runtime {}, vLLM {}, and {} {} (profile {}).{} Checked: {}",
        MANAGED_VLLM_PYTHON_VERSION,
        MANAGED_VLLM_TORCH_VERSION,
        MANAGED_VLLM_TORCHVISION_VERSION,
        MANAGED_VLLM_TORCHAUDIO_VERSION,
        MANAGED_VLLM_CUDA_RUNTIME_VERSION,
        MANAGED_VLLM_BACKEND_VERSION,
        MANAGED_VLLM_ADAPTER_ID,
        MANAGED_VLLM_ADAPTER_VERSION,
        MANAGED_VLLM_PROFILE_ID,
        explicit_note,
        if failures.is_empty() {
            "no Python candidates found".to_string()
        } else {
            failures.join("; ")
        }
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CertifiedManagedVllmSource {
    Missing,
    LazyCache,
    Other,
}

/// Identify whether the certified environment selected by the normal vLLM
/// discovery order came from the signed lazy-pack cache. Cache candidates must
/// still pass through `BackendManager` on every run so a valid version probe
/// cannot bypass the signed install record and critical-file hashes. In
/// particular, this function never executes a cache entrypoint before the
/// manager has validated it.
pub fn certified_managed_vllm_source() -> CertifiedManagedVllmSource {
    // An explicit Python is wholly operator-managed. `prepare` still performs
    // the complete version/profile probe and reports an invalid override; the
    // lazy manager must not silently replace it.
    if std::env::var_os(MANAGED_VLLM_PYTHON_ENV).is_some() {
        return CertifiedManagedVllmSource::Other;
    }

    let cached_python = managed_vllm_cache_python_candidate();
    for candidate in managed_vllm_pre_cache_candidates() {
        if cached_python.as_ref() != Some(&candidate)
            && validate_certified_vllm_python(&candidate).is_ok()
        {
            return CertifiedManagedVllmSource::Other;
        }
    }
    if cached_python
        .as_deref()
        .is_some_and(|path| fs::symlink_metadata(path).is_ok())
    {
        return CertifiedManagedVllmSource::LazyCache;
    }
    if validate_certified_vllm_python(Path::new("python3")).is_ok() {
        CertifiedManagedVllmSource::Other
    } else {
        CertifiedManagedVllmSource::Missing
    }
}

fn managed_vllm_python_candidates() -> Vec<PathBuf> {
    let mut candidates = managed_vllm_pre_cache_candidates();
    if let Some(python) = managed_vllm_cache_python_candidate() {
        candidates.push(python);
    }
    candidates.push(PathBuf::from("python3"));

    let mut seen = HashSet::new();
    candidates
        .into_iter()
        .filter(|candidate| seen.insert(candidate.clone()))
        .collect()
}

fn managed_vllm_pre_cache_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(bundle) = std::env::var_os(MANAGED_VLLM_BUNDLE_ENV) {
        candidates.push(PathBuf::from(bundle).join("bin/python"));
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(parent) = executable.parent() {
            candidates.push(parent.join("backends/vllm/bin/python"));
            candidates.push(parent.join("../backends/vllm/bin/python"));
        }
    }
    candidates
}

fn managed_vllm_cache_python_candidate() -> Option<PathBuf> {
    backend_cache_root().map(|cache| {
        cache
            .join(runtime_release_version())
            .join("vllm")
            .join(MANAGED_VLLM_PACK_PROFILE)
            .join("bin/python")
    })
}

fn validate_certified_vllm_python(
    python: &Path,
) -> Result<ManagedVllmConnectorCapabilities, String> {
    const PROBE: &str = r#"
import argparse
import importlib.metadata as md
import json
import platform
import torch
import kapsl_vllm_connector
from kapsl_vllm_connector import ADAPTER_PROFILE_ID, ADAPTER_VERSION, ELASTIC_ADAPTER_PROFILE_ID
from kapsl_vllm_connector.contract import ABI_VERSION
from kapsl_vllm_connector.planning import PLANNER_SCHEMA_VERSION, planner_json_schema
from vllm.engine.arg_utils import EngineArgs
parser = argparse.ArgumentParser(add_help=False)
EngineArgs.add_cli_args(parser)
exact_cache_memory_flag = any(
    "--kv-cache-memory-bytes" in action.option_strings
    for action in parser._actions
)
exact_cache_memory_guard_compatible = False
if exact_cache_memory_flag:
    exact_args = EngineArgs(
        model="__kapsl_exact_probe__",
        kv_cache_memory_bytes=4096,
        gpu_memory_utilization=1e-9,
    )
    exact_cache_memory_guard_compatible = (
        exact_args.kv_cache_memory_bytes == 4096
        and exact_args.gpu_memory_utilization == 1e-9
    )
no_async_scheduling_flag = any(
    "--no-async-scheduling" in action.option_strings
    for action in parser._actions
)
planner_schema = planner_json_schema()
print(json.dumps({
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": md.version("torchvision"),
    "torchaudio": md.version("torchaudio"),
    "vllm": md.version("vllm"),
    "connector_distribution": md.version("kapsl-vllm-connector"),
    "connector": ADAPTER_VERSION,
    "profile": ADAPTER_PROFILE_ID,
    "elastic_profile": ELASTIC_ADAPTER_PROFILE_ID,
    "kv_abi_major": ABI_VERSION["major"],
    "kv_abi_minor": ABI_VERSION["minor"],
    "cuda_runtime": str(torch.version.cuda),
    "cuda_available": bool(torch.cuda.is_available()),
    "planner_schema_version": PLANNER_SCHEMA_VERSION,
    "planner_schema_const": planner_schema["properties"]["schema_version"]["const"],
    "exact_cache_memory_flag": exact_cache_memory_flag,
    "exact_cache_memory_guard_compatible": exact_cache_memory_guard_compatible,
    "no_async_scheduling_flag": no_async_scheduling_flag,
    "live_resize_async_scheduling": getattr(
        kapsl_vllm_connector, "LIVE_RESIZE_ASYNC_SCHEDULING", False
    ) is True,
    "live_resize_drains_tail": getattr(
        kapsl_vllm_connector, "LIVE_RESIZE_DRAINS_TAIL", False
    ) is True,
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
    parse_certified_vllm_environment(&stdout)
}

/// Check the probe's report against the certified environment and return what
/// the connector declared. Every version and flag must match exactly. The
/// capabilities are the connector's own statement, so they are read, not
/// compared: a connector that does not declare one is run without it.
pub(super) fn parse_certified_vllm_environment(
    stdout: &str,
) -> Result<ManagedVllmConnectorCapabilities, String> {
    let mut value: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|error| format!("environment probe emitted invalid JSON: {error}"))?;
    let schema_const = value
        .get("planner_schema_const")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| "environment probe omitted planner schema const".to_string())?;
    let schema_version = value
        .get("planner_schema_version")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| "environment probe omitted planner schema version".to_string())?;
    if schema_const != schema_version {
        return Err(format!(
            "connector planner schema mismatch: module={schema_version} schema={schema_const}"
        ));
    }
    let report = value
        .as_object_mut()
        .expect("the environment probe was validated as a JSON object");
    report.remove("planner_schema_const");
    let capabilities = ManagedVllmConnectorCapabilities {
        live_resize_async_scheduling: report
            .remove("live_resize_async_scheduling")
            .and_then(|declared| declared.as_bool())
            .ok_or_else(|| {
                "environment probe omitted the live-resize scheduling capability".to_string()
            })?,
        live_resize_drains_tail: report
            .remove("live_resize_drains_tail")
            .and_then(|declared| declared.as_bool())
            .ok_or_else(|| {
                "environment probe omitted the live-resize tail-drain capability".to_string()
            })?,
    };
    let actual: ManagedVllmEnvironment = serde_json::from_value(value)
        .map_err(|error| format!("environment probe emitted invalid fields: {error}"))?;
    let expected = ManagedVllmEnvironment {
        python: MANAGED_VLLM_PYTHON_VERSION.to_string(),
        torch: MANAGED_VLLM_TORCH_VERSION.to_string(),
        torchvision: MANAGED_VLLM_TORCHVISION_VERSION.to_string(),
        torchaudio: MANAGED_VLLM_TORCHAUDIO_VERSION.to_string(),
        vllm: MANAGED_VLLM_BACKEND_VERSION.to_string(),
        connector_distribution: MANAGED_VLLM_ADAPTER_VERSION.to_string(),
        connector: MANAGED_VLLM_ADAPTER_VERSION.to_string(),
        profile: MANAGED_VLLM_PROFILE_ID.to_string(),
        elastic_profile: MANAGED_VLLM_ELASTIC_PROFILE_ID.to_string(),
        kv_abi_major: MANAGED_VLLM_KV_ABI_MAJOR,
        kv_abi_minor: MANAGED_VLLM_KV_ABI_MINOR,
        cuda_runtime: MANAGED_VLLM_CUDA_RUNTIME_VERSION.to_string(),
        cuda_available: true,
        planner_schema_version: 1,
        exact_cache_memory_flag: true,
        exact_cache_memory_guard_compatible: true,
        no_async_scheduling_flag: true,
    };
    if actual != expected {
        return Err(format!(
            "binary environment mismatch: {actual:?} != {expected:?}"
        ));
    }
    Ok(capabilities)
}
