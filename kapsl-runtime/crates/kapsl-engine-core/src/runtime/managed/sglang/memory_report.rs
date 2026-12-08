//! What a managed SGLang server needs in memory: the KV geometry read
//! from the model's config, its weight bytes, and the static report
//! admitted at load.

use crate::runtime::managed::sglang::{KV_ELEMENT_BYTES, KV_PADDING_TOKENS};
use kapsl_engine_api::{
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain, MemoryReport,
};
use serde::Deserialize;
use std::path::Path;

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
pub(super) struct SglangKvGeometry {
    pub(super) layers: u64,
    pub(super) kv_heads: u64,
    pub(super) head_dim: u64,
    /// Bytes of one token in one K or V buffer.
    pub(super) row_bytes: u64,
    /// Bytes of one token over every buffer.
    pub(super) bytes_per_token: u64,
    pub(super) max_position_embeddings: Option<u64>,
}

impl SglangKvGeometry {
    /// One stripe per K and per V buffer.
    pub(super) fn stripe_count(&self) -> u64 {
        2 * self.layers
    }
}

/// Device bytes one token occupies in SGLang's multi-head-attention KV pool:
/// a K and a V vector per layer and KV head.
pub(super) fn kv_bytes_per_token(model_root: &Path) -> Result<u64, String> {
    sglang_kv_geometry(model_root).map(|geometry| geometry.bytes_per_token)
}

pub(super) fn sglang_kv_geometry(model_root: &Path) -> Result<SglangKvGeometry, String> {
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
pub(super) fn kv_pool_claim_bytes(pool_tokens: u64, bytes_per_token: u64) -> Result<u64, String> {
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
pub(super) fn managed_sglang_memory_report(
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
