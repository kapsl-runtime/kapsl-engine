//! What a managed vLLM reports to the memory authority: its KV grant, the
//! process overhead and the CUDA graph charge.

use crate::{
    managed_vllm_uses_cuda_graphs, validate_managed_vllm_launch_policy, CUDA_GRAPH_BYTES_PER_LAYER,
    CUDA_GRAPH_MIN_BYTES, CUDA_GRAPH_UNKNOWN_DEPTH_BYTES, MANAGED_VLLM_PROCESS_OVERHEAD_ENV,
    PROCESS_OVERHEAD_BYTES,
};
use kapsl_core::loader::Manifest;
use kapsl_engine_api::{
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain, MemoryReport,
};
use kapsl_engine_core::runtime::resources::ManagedPreflight;
use std::path::Path;

/// A KV grant below the package's target concurrency used to show only in a
/// counter. In #324 a model started with room for 1 of its 16 target requests
/// and nothing said so.
pub(super) fn reduced_kv_grant_notice(
    model: &str,
    target_concurrency: u64,
    effective_concurrency: u64,
    granted_bytes: u64,
    requested_bytes: u64,
) -> String {
    format!(
        "managed vLLM model `{model}` starts with {granted_bytes} bytes of KV cache per device, room for {effective_concurrency} of its target {target_concurrency} concurrent max_model_len requests. It asked for {requested_bytes} bytes and the device's KV budget had no room for more. Set kv_cache.strict in the package to refuse the model instead of starting it with a smaller cache"
    )
}

/// Weights, workspace, the process's own overhead and, for a compiled launch
/// (`cuda_graphs`), the CUDA graph memory vLLM keeps on each device. The KV
/// cache is charged separately by its exact grant.
pub(crate) fn managed_vllm_memory_report(
    model_path: &Path,
    device_ids: &[usize],
    model_id: u32,
    replica_id: u32,
    cuda_graphs: bool,
) -> Result<MemoryReport, String> {
    let process_overhead_bytes = managed_vllm_process_overhead_bytes(
        std::env::var(MANAGED_VLLM_PROCESS_OVERHEAD_ENV)
            .ok()
            .as_deref(),
    )?;
    managed_vllm_memory_report_with_overhead(
        model_path,
        device_ids,
        model_id,
        replica_id,
        cuda_graphs,
        process_overhead_bytes,
    )
}

/// The per-device process charge: `PROCESS_OVERHEAD_BYTES` unless the operator
/// set another amount.
pub(super) fn managed_vllm_process_overhead_bytes(
    configured: Option<&str>,
) -> Result<usize, String> {
    let Some(raw) = configured.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(PROCESS_OVERHEAD_BYTES);
    };
    if raw == "0" {
        return Ok(0);
    }
    kapsl_engine_core::runtime::memory::parse_cuda_memory_limit(raw).ok_or_else(|| {
        format!(
            "invalid byte size `{raw}` for {MANAGED_VLLM_PROCESS_OVERHEAD_ENV}; use a byte count or a k/m/g suffix"
        )
    })
}

pub(super) fn managed_vllm_memory_report_with_overhead(
    model_path: &Path,
    device_ids: &[usize],
    model_id: u32,
    replica_id: u32,
    cuda_graphs: bool,
    process_overhead_bytes: usize,
) -> Result<MemoryReport, String> {
    if device_ids.is_empty() {
        return Err("managed vLLM memory reporting requires at least one CUDA device".to_string());
    }
    // PackageLoader exposes the manifest's primary model file, while vLLM
    // consumes the complete Hugging Face directory beside that file. Accept
    // either representation so preliminary admission and the real backend
    // load estimate the same weights.
    let model_root = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent().unwrap_or(model_path)
    };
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
        let bytes = usize::try_from(metadata.len()).map_err(|_| {
            format!(
                "model shard {} is too large for this host",
                entry.path().display()
            )
        })?;
        weight_bytes = weight_bytes.checked_add(bytes).ok_or_else(|| {
            format!(
                "SafeTensors weight bytes overflowed for model directory {}",
                model_root.display()
            )
        })?;
    }
    if weight_bytes == 0 {
        return Err(format!(
            "managed vLLM model directory {} contains no .safetensors weights",
            model_root.display()
        ));
    }
    let per_device_weights = weight_bytes
        .checked_add(device_ids.len() - 1)
        .ok_or_else(|| "managed vLLM per-device weight rounding overflowed".to_string())?
        / device_ids.len();
    let workspace_bytes = (per_device_weights / 8).max(256 * 1024 * 1024);
    let cuda_graph_bytes = cuda_graphs.then(|| managed_vllm_cuda_graph_bytes(model_root));
    let mut allocations = Vec::with_capacity(device_ids.len() * 4);
    for &device_id in device_ids {
        allocations.push(MemoryAllocation {
            allocation_id: format!("managed-vllm:{model_id}:{replica_id}:weights:{device_id}"),
            domain: MemoryDomain::Cuda { device_id },
            class: MemoryAllocationClass::PersistentWeights,
            source: MemoryAllocationSource::BackendManaged,
            bytes: per_device_weights,
        });
        allocations.push(MemoryAllocation {
            allocation_id: format!("managed-vllm:{model_id}:{replica_id}:workspace:{device_id}"),
            domain: MemoryDomain::Cuda { device_id },
            class: MemoryAllocationClass::TransientWorkspace,
            source: MemoryAllocationSource::BackendManaged,
            bytes: workspace_bytes,
        });
        if let Some(bytes) = cuda_graph_bytes {
            // The graph pool lives as long as the vLLM process.
            allocations.push(MemoryAllocation {
                allocation_id: format!(
                    "managed-vllm:{model_id}:{replica_id}:cuda-graphs:{device_id}"
                ),
                domain: MemoryDomain::Cuda { device_id },
                class: MemoryAllocationClass::ModelSession,
                source: MemoryAllocationSource::BackendManaged,
                bytes,
            });
        }
        if process_overhead_bytes > 0 {
            // Every tensor-parallel rank is a process with a CUDA context of
            // its own on its device.
            allocations.push(MemoryAllocation {
                allocation_id: format!("managed-vllm:{model_id}:{replica_id}:process:{device_id}"),
                domain: MemoryDomain::Cuda { device_id },
                class: MemoryAllocationClass::ModelSession,
                source: MemoryAllocationSource::BackendManaged,
                bytes: process_overhead_bytes,
            });
        }
    }
    Ok(MemoryReport { allocations })
}

/// CUDA graph memory to charge on each device of a compiled launch, from the
/// decoder depth in the model directory's config.json. Every tensor-parallel
/// rank captures graphs for every layer, so the charge does not shrink with
/// the rank count.
pub(crate) fn managed_vllm_cuda_graph_bytes(model_root: &Path) -> usize {
    match managed_vllm_decoder_layers(model_root) {
        Some(layers) => layers
            .saturating_mul(CUDA_GRAPH_BYTES_PER_LAYER)
            .max(CUDA_GRAPH_MIN_BYTES),
        None => CUDA_GRAPH_UNKNOWN_DEPTH_BYTES,
    }
}

/// Decoder layer count from a Hugging Face config.json, including the text
/// model of a multimodal config.
fn managed_vllm_decoder_layers(model_root: &Path) -> Option<usize> {
    let raw = std::fs::read_to_string(model_root.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let layers_in = |object: &serde_json::Value| {
        ["num_hidden_layers", "n_layer", "num_layers", "n_layers"]
            .iter()
            .find_map(|key| object.get(*key).and_then(serde_json::Value::as_u64))
            .filter(|layers| *layers > 0)
            .and_then(|layers| usize::try_from(layers).ok())
    };
    layers_in(&config).or_else(|| {
        ["text_config", "llm_config", "language_config"]
            .iter()
            .find_map(|key| config.get(*key).and_then(layers_in))
    })
}

/// The largest CUDA graph capture figure vLLM logged ("Graph capturing
/// finished in N secs, took X GiB"), one line per worker. vLLM measures it as
/// the drop in free device memory while it captures, so another process
/// allocating at the same time inflates it.
pub(super) fn logged_cuda_graph_bytes(log: &str) -> Option<usize> {
    const MARKER: &str = "Graph capturing finished in ";
    log.lines()
        .filter_map(|line| {
            let rest = &line[line.find(MARKER)? + MARKER.len()..];
            let mut words = rest[rest.find("took ")? + "took ".len()..].split_whitespace();
            let gib = words.next()?.parse::<f64>().ok()?;
            let unit = words.next()?;
            (unit.starts_with("GiB") && gib.is_finite() && gib >= 0.0)
                .then(|| (gib * (1024.0 * 1024.0 * 1024.0)).round() as usize)
        })
        .max()
}

/// Managed vLLM's answers to the startup admission.
pub struct ManagedVllmPreflight;

impl ManagedPreflight for ManagedVllmPreflight {
    fn validate_launch_policy(&self, manifest: &Manifest) -> Result<(), String> {
        validate_managed_vllm_launch_policy(manifest)
    }

    fn memory_report(
        &self,
        manifest: &Manifest,
        model_path: &Path,
        device_ids: &[usize],
        model_id: u32,
        replica_id: u32,
    ) -> Result<MemoryReport, String> {
        let cuda_graphs = managed_vllm_uses_cuda_graphs(manifest)?;
        managed_vllm_memory_report(model_path, device_ids, model_id, replica_id, cuda_graphs)
    }
}
