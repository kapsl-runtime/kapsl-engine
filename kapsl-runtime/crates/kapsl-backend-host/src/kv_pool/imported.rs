//! KV pools whose memory the engine that started this process owns: the
//! pools of a pack the engine runs in a process of its own.
//!
//! The pool registers with the engine's KV control plane as the replica's
//! KV participant. What it registers describes the blocks of the
//! `kapsl-kv-native` v1 extension: one block holds K and V of one layer for
//! a block's tokens, and the pool's first blocks hold the block table.

use super::KvPoolGeometry;
use crate::native::imported_kv::CurrentImportedPool;
use cudarc::driver::{result, sys, CudaStream};
use kapsl_engine_core::runtime::kv::{EngineKvConnection, ImportedKvPoolRequest, KvSegmentMapper};
use kapsl_engine_core::runtime::memory::{ElasticKvBeforeRelease, ElasticKvGeometry, LiveResize};
use kapsl_hal::gpu_vmm_import::GpuVmmImport;
use kapsl_kv_abi::{
    KvAdapterProfile, KvCacheGeometry, KvCacheGroup, KvCachePolicy, KvElementType, KvLayerId,
    KvMemoryDomain, KvShard, KvTensorLayout, KvTopology, KAPSL_KV_ABI_VERSION,
};
use sha2::{Digest, Sha256};
use std::os::fd::BorrowedFd;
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
    let import = GpuVmmImport::reserve(Arc::clone(device), virtual_bytes)
        .map_err(|error| format!("reserve the addresses of a KV pool the engine owns: {error}"))?;
    let base = import
        .base_ptr()
        .map_err(|error| format!("read the base of a KV pool the engine owns: {error}"))?
        as usize;
    Ok(Box::new(ImportedRange {
        import,
        device: Arc::clone(device),
        base,
    }))
}

/// The address range of one pool, onto which the engine's segments are
/// mapped: they are memory the engine process created and exported.
struct ImportedRange {
    import: GpuVmmImport,
    device: Arc<CudaStream>,
    base: usize,
}

impl KvSegmentMapper for ImportedRange {
    fn base_address(&self) -> usize {
        self.base
    }

    fn map(
        &self,
        handle: BorrowedFd<'_>,
        offset_bytes: usize,
        length_bytes: usize,
    ) -> Result<(), String> {
        self.import
            .map_segment(handle, offset_bytes, length_bytes)
            .map_err(|error| format!("map KV memory the engine handed over: {error}"))
    }

    fn zero(&self, ranges: &[(usize, usize)]) -> Result<(), String> {
        self.device
            .context()
            .bind_to_thread()
            .map_err(|error| format!("bind CUDA device to clear KV blocks: {error}"))?;
        for (offset, bytes) in ranges {
            // SAFETY: the pool passes ranges inside its mapped segments,
            // and the blocks in them are not handed out until this
            // returns.
            unsafe {
                result::memset_d8_async(
                    (self.base + *offset) as sys::CUdeviceptr,
                    0,
                    *bytes,
                    self.device.cu_stream(),
                )
            }
            .map_err(|error| format!("clear KV blocks: {error}"))?;
        }
        self.device
            .synchronize()
            .map_err(|error| format!("wait for cleared KV blocks: {error}"))
    }

    unsafe fn unmap_tail(&self, target_bytes: usize) -> Result<(), String> {
        // SAFETY: the caller's contract; the import synchronizes the
        // device context before it unmaps.
        unsafe { self.import.unmap_tail_after_fence(target_bytes) }
            .map_err(|error| format!("unmap the tail of a KV pool: {error}"))
    }

    unsafe fn release(&self) -> Result<(), String> {
        // SAFETY: the caller's contract.
        unsafe { self.import.release_after_fence() }
            .map_err(|error| format!("release a KV pool: {error}"))
    }
}
