//! KV pools whose memory the engine that started this process owns: the
//! pools of a pack the engine runs in a process of its own.
//!
//! The pool registers with the engine's KV control plane as the replica's
//! KV participant. What it registers describes the blocks of the
//! `kapsl-kv-native` v1 extension: one block holds K and V of one layer for
//! a block's tokens, and the pool's first blocks hold the block table.

use super::KvPoolGeometry;
use crate::native::imported_kv::CurrentImportedPool;
use cudarc::driver::CudaStream;
use kapsl_engine_core::runtime::kv::{EngineKvConnection, ImportedKvPoolRequest, KvSegmentMapper};
use kapsl_engine_core::runtime::memory::{ElasticKvBeforeRelease, ElasticKvGeometry, LiveResize};
use kapsl_kv_abi::{
    KvAdapterProfile, KvCacheGeometry, KvCacheGroup, KvCachePolicy, KvElementType, KvLayerId,
    KvMemoryDomain, KvShard, KvTensorLayout, KvTopology, KAPSL_KV_ABI_VERSION,
};
use sha2::{Digest, Sha256};
use std::sync::Arc;

/// The layout of a `kapsl-kv-native` v1 block, in the KV ABI's words.
const NATIVE_LAYOUT: &str = "kapsl-kv-native-v1";

/// Who the pools of one replica register as, and where they register.
pub(crate) struct ImportedKvSpec {
    pub(crate) connection: EngineKvConnection,
    /// The pack's backend name, which the engine announced.
    pub(crate) backend: String,
    pub(crate) profile: KvAdapterProfile,
    pub(crate) model_fingerprint: String,
    /// Where the replica's engine finds the pool the pack holds.
    pub(crate) current: Arc<CurrentImportedPool>,
}

impl ImportedKvSpec {
    /// The request of a pool for `geometry` on `device_id`, whose blocks are
    /// `blocks`.
    pub(super) fn request(
        &self,
        device_id: usize,
        geometry: &KvPoolGeometry,
        blocks: ElasticKvGeometry,
        before_release: ElasticKvBeforeRelease,
    ) -> Result<ImportedKvPoolRequest, String> {
        let narrow = |value: usize, what: &str| {
            u32::try_from(value).map_err(|_| format!("shared KV {what} exceed the KV ABI"))
        };
        let block_size_tokens = narrow(geometry.block_size_tokens, "block sizes")?;
        let head_dim = narrow(geometry.head_dim, "head dimensions")?;
        let topology = KvTopology {
            abi_version: KAPSL_KV_ABI_VERSION,
            model_fingerprint: self.model_fingerprint.clone(),
            shard: KvShard::default(),
            cache_groups: vec![KvCacheGroup {
                group_id: format!("{}.group.0", self.backend),
                layers: (0..narrow(geometry.num_layers, "layers")?)
                    .map(KvLayerId::indexed)
                    .collect(),
                geometry: KvCacheGeometry::PagedAttention {
                    block_size_tokens,
                    kv_heads: narrow(geometry.num_kv_heads, "heads")?,
                    key_head_dim: head_dim,
                    value_head_dim: head_dim,
                    element_type: KvElementType::F16,
                    layout: KvTensorLayout::BackendNative {
                        layout_id: NATIVE_LAYOUT.to_string(),
                    },
                },
                policy: KvCachePolicy::FullAttention,
            }],
        };
        Ok(ImportedKvPoolRequest {
            control_endpoint: self.connection.control_endpoint.clone(),
            participant_base: self.connection.participant_base.clone(),
            lease_ttl: self.connection.lease_ttl,
            backend: self.backend.clone(),
            model_fingerprint: self.model_fingerprint.clone(),
            profile: self.profile.clone(),
            geometry_digest: geometry_digest(&self.backend, geometry, &blocks),
            memory_domain: KvMemoryDomain::Cuda {
                device_id: narrow(device_id, "device ids")?,
            },
            topology,
            tokens_per_block: block_size_tokens,
            geometry: blocks,
            fixed_size: self.connection.live_resize == LiveResize::Off,
            before_release: Some(before_release),
        })
    }
}

/// `sha256:` over what a pool registers with. The engine hands it back with
/// the memory it sets aside, and keeps it with the pool.
fn geometry_digest(backend: &str, geometry: &KvPoolGeometry, blocks: &ElasticKvGeometry) -> String {
    let described = format!(
        "{NATIVE_LAYOUT}|{backend}|tokens={}|layers={}|heads={}|head_dim={}|element={}|\
         block_bytes={}|blocks={}|reserved={}",
        geometry.block_size_tokens,
        geometry.num_layers,
        geometry.num_kv_heads,
        geometry.head_dim,
        geometry.element_bytes,
        blocks.bytes_per_block,
        blocks.max_blocks,
        blocks.reserved_blocks,
    );
    format!("sha256:{:x}", Sha256::digest(described.as_bytes()))
}

/// Reserve the address range of a pool of `virtual_bytes` on `device`, into
/// which the engine's segments are mapped.
pub(super) fn reserve_mapper(
    device: &Arc<CudaStream>,
    virtual_bytes: usize,
) -> Result<Box<dyn KvSegmentMapper>, String> {
    let _ = (device, virtual_bytes);
    Err("mapping KV memory another process exports needs kapsl-hal 0.4.1".to_string())
}
