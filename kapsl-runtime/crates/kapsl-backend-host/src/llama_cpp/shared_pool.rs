//! Runtime-owned CUDA KV-pool callbacks for lazy llama.cpp backend packs.
//!
//! Nothing ownership-bearing crosses the pack boundary. The pack receives a
//! device pointer, block-table geometry, and C callbacks. The pools are the
//! engine's own ([`crate::kv_pool`]): their memory and every reservation's
//! bookkeeping stay in the engine, attributed to the model/replica in the
//! process-wide `GpuDevicePool`, from the device's fixed arena or, with
//! `metadata.serving.llama_cpp.live_resize`, from the model's own elastic
//! pool.

use kapsl_backend_abi::*;
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(feature = "gpu-device-pool")]
mod cuda {
    use super::*;
    use crate::kv_pool::{KvPoolGeometry, KvPoolHost, SharedKvPool};
    use kapsl_engine_core::runtime::memory::gpu_pool::GpuDevicePool;
    use kapsl_engine_core::runtime::memory::{ElasticKvPolicy, ElasticKvPools, GGUF_POOL_BACKEND};
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};

    /// Core-side state behind a shared-pool pack's host callbacks: the
    /// replica's pool host and the pools the pack holds.
    pub(crate) struct LlamaCppSharedPoolHost {
        pools: KvPoolHost,
        live_pools: Mutex<HashSet<usize>>,
    }

    impl LlamaCppSharedPoolHost {
        /// A host whose KV comes from the device's arena. Refuses a device
        /// that has no runtime-owned arena; does not require (or create) this
        /// model's admission.
        pub(crate) fn new(
            regions: &Arc<GpuDevicePool>,
            device_id: usize,
            model_id: u32,
            replica_id: u32,
        ) -> Result<Self, String> {
            KvPoolHost::arena(regions, GGUF_POOL_BACKEND, device_id, model_id, replica_id)
                .map(Self::serving)
        }

        /// A host whose KV blocks and block table live in the model's own
        /// elastic pool of `pools`. It takes nothing from the device's arena
        /// and does not need one.
        pub(crate) fn elastic(
            regions: &Arc<GpuDevicePool>,
            pools: Arc<ElasticKvPools>,
            policy: ElasticKvPolicy,
            device_id: usize,
            model_id: u32,
            replica_id: u32,
        ) -> Self {
            Self::serving(KvPoolHost::elastic(
                regions, pools, policy, device_id, model_id, replica_id,
            ))
        }

        fn serving(pools: KvPoolHost) -> Self {
            Self {
                pools,
                live_pools: Mutex::new(HashSet::new()),
            }
        }

        pub(crate) fn callbacks(&mut self) -> KapslLlamaHostCallbacksV1 {
            KapslLlamaHostCallbacksV1 {
                struct_size: std::mem::size_of::<KapslLlamaHostCallbacksV1>() as u32,
                user_data: (self as *mut Self).cast(),
                log: Some(super::host_log_bridge),
                create_shared_pool: Some(create_shared_pool),
                destroy_shared_pool: Some(destroy_shared_pool),
                shared_pool_bytes: Some(shared_pool_bytes),
            }
        }

        fn register(&self, pool: *mut SharedKvPool) {
            self.live_pools
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(pool as usize);
        }

        fn unregister(&self, pool: *mut c_void) -> bool {
            self.live_pools
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .remove(&(pool as usize))
        }

        fn contains(&self, pool: *mut c_void) -> bool {
            self.live_pools
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .contains(&(pool as usize))
        }
    }

    impl Drop for LlamaCppSharedPoolHost {
        fn drop(&mut self) {
            let live: Vec<usize> = self
                .live_pools
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .drain()
                .collect();
            for pointer in live {
                log::error!(
                    "llama.cpp pack did not destroy runtime shared pool before host shutdown"
                );
                // SAFETY: only pointers allocated and registered below enter this set.
                unsafe { drop(Box::from_raw(pointer as *mut SharedKvPool)) };
            }
        }
    }

    fn geometry_of(geometry: &KapslSharedPoolGeometryV1) -> Result<KvPoolGeometry, String> {
        if geometry.struct_size < std::mem::size_of::<KapslSharedPoolGeometryV1>() as u32 {
            return Err("shared KV geometry is smaller than ABI v1".to_string());
        }
        KvPoolGeometry::checked(
            geometry.device_id,
            geometry.requested_blocks,
            geometry.block_size_tokens,
            geometry.num_layers,
            geometry.num_kv_heads,
            geometry.key_head_dim,
            geometry.value_head_dim,
            geometry.element_bytes,
            geometry.max_blocks_per_sequence,
            geometry.max_sequences,
        )
    }

    unsafe fn host<'a>(user_data: *mut c_void) -> Option<&'a LlamaCppSharedPoolHost> {
        if user_data.is_null() {
            None
        } else {
            // SAFETY: PackInstance retains this host until pack shutdown returns.
            Some(unsafe { &*(user_data as *const LlamaCppSharedPoolHost) })
        }
    }

    unsafe fn pool<'a>(pool_context: *mut c_void) -> Option<&'a SharedKvPool> {
        if pool_context.is_null() {
            None
        } else {
            // SAFETY: the pointer remains registered until destroy_shared_pool.
            Some(unsafe { &*(pool_context as *const SharedKvPool) })
        }
    }

    unsafe extern "C" fn create_shared_pool(
        user_data: *mut c_void,
        geometry: *const KapslSharedPoolGeometryV1,
        descriptor_out: *mut KapslSharedPoolDescriptorV1,
        error_out: *mut KapslOwnedBuffer,
    ) -> i32 {
        catch_unwind(AssertUnwindSafe(|| {
            if !error_out.is_null() {
                // Host callbacks cannot transfer a core allocation to the pack's
                // `free_buffer`; errors are logged and returned as status only.
                unsafe { *error_out = KapslOwnedBuffer::empty() };
            }
            let Some(host) = (unsafe { host(user_data) }) else {
                return KAPSL_STATUS_INVALID_ARGUMENT;
            };
            if geometry.is_null() || descriptor_out.is_null() {
                return KAPSL_STATUS_INVALID_ARGUMENT;
            }
            let geometry = unsafe { &*geometry };
            let shared = match geometry_of(geometry)
                .and_then(|checked| SharedKvPool::new(&host.pools, &checked))
            {
                Ok(shared) => Box::new(shared),
                Err(error) => {
                    log::error!("create llama.cpp runtime shared pool: {error}");
                    return KAPSL_STATUS_BACKEND_ERROR;
                }
            };
            let sequence_stride = match (geometry.num_layers as u64)
                .checked_mul(geometry.max_blocks_per_sequence as u64)
                .and_then(|value| u32::try_from(value).ok())
            {
                Some(value) => value,
                None => return KAPSL_STATUS_INVALID_ARGUMENT,
            };
            let pointer = Box::into_raw(shared);
            let shared = unsafe { &*pointer };
            let descriptor = KapslSharedPoolDescriptorV1 {
                struct_size: std::mem::size_of::<KapslSharedPoolDescriptorV1>() as u32,
                pool_context: pointer.cast(),
                device_base: shared.device_base(),
                addressable_blocks: u64::try_from(shared.addressable_blocks()).unwrap_or(u64::MAX),
                block_table_device: shared.table_pointer(),
                block_table_layer_stride: geometry.max_blocks_per_sequence,
                block_table_sequence_stride: sequence_stride,
                sequence_slots: geometry.max_sequences,
                reserve: Some(reserve),
                reserve_sequence: Some(reserve_sequence),
                commit_sequences: Some(commit_sequences),
                release: Some(release),
                touch: Some(touch),
            };
            host.register(pointer);
            unsafe { *descriptor_out = descriptor };
            // The pack's own kapsl-llm log records stay inside the pack (it
            // installs no logger), so its `[gguf] kv_path=...` line never
            // reaches this log. Name the KV path here, where it is decided.
            log::info!(
                "llama.cpp pack attached runtime-owned shared KV pool: kv_path=shared-kv device={} model={} replica={} cap_blocks={} addressable_blocks={} live_resize={}",
                host.pools.device_id(),
                host.pools.model_id(),
                host.pools.replica_id(),
                shared.cap_blocks(),
                shared.addressable_blocks(),
                shared.is_elastic(),
            );
            KAPSL_STATUS_OK
        }))
        .unwrap_or(KAPSL_STATUS_PANIC)
    }

    unsafe extern "C" fn destroy_shared_pool(user_data: *mut c_void, pool_context: *mut c_void) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let Some(host) = (unsafe { host(user_data) }) else {
                return;
            };
            if !pool_context.is_null() && host.unregister(pool_context) {
                // SAFETY: unregister proves this is a live Box allocated above.
                unsafe { drop(Box::from_raw(pool_context as *mut SharedKvPool)) };
            }
        }));
    }

    unsafe extern "C" fn shared_pool_bytes(
        user_data: *mut c_void,
        pool_context: *mut c_void,
    ) -> u64 {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(host) = (unsafe { host(user_data) }) else {
                return 0;
            };
            if !host.contains(pool_context) {
                return 0;
            }
            unsafe { pool(pool_context) }
                .map(SharedKvPool::bytes)
                .unwrap_or(0)
        }))
        .unwrap_or(0)
    }

    unsafe fn write_reservation_outputs(
        shared: &SharedKvPool,
        logical_blocks: u32,
        block_table_device_out: *mut *mut u32,
        blocks_out: *mut u32,
    ) -> u32 {
        if block_table_device_out.is_null() || blocks_out.is_null() {
            return 0;
        }
        unsafe {
            *block_table_device_out = shared.table_pointer();
            *blocks_out = logical_blocks;
        }
        1
    }

    unsafe extern "C" fn reserve(
        pool_context: *mut c_void,
        session_id: u64,
        tokens_needed: u32,
        block_table_device_out: *mut *mut u32,
        blocks_out: *mut u32,
    ) -> u32 {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(shared) = (unsafe { pool(pool_context) }) else {
                return 0;
            };
            match shared.reserve(session_id, 0, tokens_needed, true) {
                Ok(logical) => unsafe {
                    write_reservation_outputs(shared, logical, block_table_device_out, blocks_out)
                },
                Err(error) => {
                    log::warn!("llama.cpp shared KV reservation rejected: {error}");
                    0
                }
            }
        }))
        .unwrap_or(0)
    }

    unsafe extern "C" fn reserve_sequence(
        pool_context: *mut c_void,
        sequence_id: u64,
        tokens_needed: u32,
        block_table_device_out: *mut *mut u32,
        blocks_out: *mut u32,
    ) -> u32 {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(shared) = (unsafe { pool(pool_context) }) else {
                return 0;
            };
            let slot = match usize::try_from(sequence_id) {
                Ok(slot) => slot,
                Err(_) => return 0,
            };
            match shared.reserve(sequence_id, slot, tokens_needed, false) {
                Ok(logical) => unsafe {
                    write_reservation_outputs(shared, logical, block_table_device_out, blocks_out)
                },
                Err(error) => {
                    log::warn!("llama.cpp shared KV sequence reservation rejected: {error}");
                    0
                }
            }
        }))
        .unwrap_or(0)
    }

    unsafe extern "C" fn commit_sequences(
        pool_context: *mut c_void,
        block_table_device_out: *mut *mut u32,
    ) -> u32 {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(shared) = (unsafe { pool(pool_context) }) else {
                return 0;
            };
            if block_table_device_out.is_null() {
                return 0;
            }
            if let Err(error) = shared.commit_sequences() {
                log::error!("commit llama.cpp shared KV sequences: {error}");
                return 0;
            }
            unsafe { *block_table_device_out = shared.table_pointer() };
            1
        }))
        .unwrap_or(0)
    }

    unsafe extern "C" fn release(pool_context: *mut c_void, sequence_id: u64) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if let Some(shared) = unsafe { pool(pool_context) } {
                shared.release(sequence_id);
            }
        }));
    }

    unsafe extern "C" fn touch(pool_context: *mut c_void, sequence_id: u64) -> u32 {
        catch_unwind(AssertUnwindSafe(|| {
            unsafe { pool(pool_context) }
                .map(|shared| u32::from(shared.contains(sequence_id)))
                .unwrap_or(0)
        }))
        .unwrap_or(0)
    }
}

#[cfg(feature = "gpu-device-pool")]
pub(crate) use cuda::LlamaCppSharedPoolHost;

// Kept in this module so both the basic and shared callback tables use exactly
// the same log routing without making the CUDA host type visible elsewhere.
pub(crate) unsafe extern "C" fn host_log_bridge(
    _user_data: *mut c_void,
    level: u32,
    message: KapslSlice,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Some(bytes) = (unsafe { message.as_bytes() }) else {
            return;
        };
        let message = String::from_utf8_lossy(bytes);
        match level {
            KAPSL_LOG_ERROR => log::error!("[llama-pack] {message}"),
            KAPSL_LOG_WARN => log::warn!("[llama-pack] {message}"),
            KAPSL_LOG_DEBUG => log::debug!("[llama-pack] {message}"),
            KAPSL_LOG_TRACE => log::trace!("[llama-pack] {message}"),
            _ => log::info!("[llama-pack] {message}"),
        }
    }));
}
