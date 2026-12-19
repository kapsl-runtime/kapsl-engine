//! The `kapsl-kv-native` v1 host extension: KV pools the engine owns, for an
//! in-process pack that takes its KV memory from the engine.
//!
//! A pack finds the extension through the backend ABI's host-extension
//! query. One host serves one model replica on one device. Pools are made
//! only during a model lifecycle call, after the load was admitted, and a
//! reservation is accepted only for a request the engine has in flight on
//! this replica and has not cancelled. Nothing the engine owns crosses the
//! boundary: the pack gets device addresses, block-table geometry and
//! opaque pool ids that are never reused in this process.

use crate::kv_pool::KvPoolGeometry;
use kapsl_engine_api::CancellationToken;
use kapsl_kv_abi::native::*;
use std::collections::HashMap;
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Pool ids are unique for the life of the process: a stale id never names
/// a later pool.
static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// One KV pool as the extension serves it.
pub(crate) trait NativeKvPool: Send + Sync {
    /// Device address of block 0.
    fn device_base(&self) -> *mut c_void;
    /// Blocks the pack may address above the base.
    fn addressable_blocks(&self) -> usize;
    /// Device address of the block table.
    fn table_pointer(&self) -> *mut u32;
    /// Grow `sequence_id`, in `slot`, to hold `tokens_needed` tokens; its
    /// logical blocks.
    fn reserve(
        &self,
        sequence_id: u64,
        slot: usize,
        tokens_needed: u32,
        upload: bool,
    ) -> Result<u32, String>;
    /// Bring the device table up to date.
    fn commit_sequences(&self) -> Result<(), String>;
    fn release(&self, sequence_id: u64);
    fn contains(&self, sequence_id: u64) -> bool;
    /// Bytes the pack's memory report carries for the pool.
    fn bytes(&self) -> u64;
}

/// Makes the KV pools of one model replica.
pub(crate) trait NativeKvPools: Send + Sync {
    fn device_id(&self) -> usize;
    fn model_id(&self) -> u32;
    fn replica_id(&self) -> u32;
    fn create(&self, geometry: &KvPoolGeometry) -> Result<Arc<dyn NativeKvPool>, String>;
}

#[cfg(feature = "gpu-device-pool")]
mod cuda {
    use super::*;
    use crate::kv_pool::{KvPoolHost, SharedKvPool};

    impl NativeKvPool for SharedKvPool {
        fn device_base(&self) -> *mut c_void {
            SharedKvPool::device_base(self)
        }

        fn addressable_blocks(&self) -> usize {
            SharedKvPool::addressable_blocks(self)
        }

        fn table_pointer(&self) -> *mut u32 {
            SharedKvPool::table_pointer(self)
        }

        fn reserve(
            &self,
            sequence_id: u64,
            slot: usize,
            tokens_needed: u32,
            upload: bool,
        ) -> Result<u32, String> {
            SharedKvPool::reserve(self, sequence_id, slot, tokens_needed, upload)
        }

        fn commit_sequences(&self) -> Result<(), String> {
            SharedKvPool::commit_sequences(self)
        }

        fn release(&self, sequence_id: u64) {
            SharedKvPool::release(self, sequence_id)
        }

        fn contains(&self, sequence_id: u64) -> bool {
            SharedKvPool::contains(self, sequence_id)
        }

        fn bytes(&self) -> u64 {
            SharedKvPool::bytes(self)
        }
    }

    impl NativeKvPools for KvPoolHost {
        fn device_id(&self) -> usize {
            KvPoolHost::device_id(self)
        }

        fn model_id(&self) -> u32 {
            KvPoolHost::model_id(self)
        }

        fn replica_id(&self) -> u32 {
            KvPoolHost::replica_id(self)
        }

        fn create(&self, geometry: &KvPoolGeometry) -> Result<Arc<dyn NativeKvPool>, String> {
            let pool = SharedKvPool::new(self, geometry)?;
            log::info!(
                "pack attached an engine-owned KV pool: kv_path=shared-kv device={} model={} replica={} cap_blocks={} addressable_blocks={} live_resize={}",
                geometry.device_id,
                self.model_id(),
                self.replica_id(),
                pool.cap_blocks(),
                pool.addressable_blocks(),
                pool.is_elastic(),
            );
            Ok(Arc::new(pool))
        }
    }
}

/// A pool the pack holds, with its slot count.
struct LivePool {
    pool: Arc<dyn NativeKvPool>,
    sequence_slots: usize,
}

/// What the replica is doing: whether a model lifecycle call is under way,
/// and the requests in flight.
#[derive(Default)]
struct Calls {
    model_calls: usize,
    requests: HashMap<u64, Option<CancellationToken>>,
}

struct State {
    pools: Box<dyn NativeKvPools>,
    live: Mutex<HashMap<u64, LivePool>>,
    calls: Mutex<Calls>,
}

impl State {
    fn live(&self) -> MutexGuard<'_, HashMap<u64, LivePool>> {
        self.live
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn calls(&self) -> MutexGuard<'_, Calls> {
        self.calls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn pool(&self, pool_id: u64) -> Result<(Arc<dyn NativeKvPool>, usize), i32> {
        self.live()
            .get(&pool_id)
            .map(|live| (Arc::clone(&live.pool), live.sequence_slots))
            .ok_or_else(|| {
                log::warn!("native KV call names pool {pool_id}, which this replica does not hold");
                KAPSL_KV_STATUS_INVALID_ARGUMENT
            })
    }
}

/// The `kapsl-kv-native` v1 table of one model replica and the state behind
/// it. It must outlive the pack's shutdown.
pub(crate) struct NativeKvHost {
    table: Box<KapslNativeKvHostV1>,
    state: Arc<State>,
}

// SAFETY: the table holds a pointer to `state`, which this value owns, and
// immutable function pointers; the state synchronizes itself.
unsafe impl Send for NativeKvHost {}
unsafe impl Sync for NativeKvHost {}

impl NativeKvHost {
    pub(crate) fn new(pools: Box<dyn NativeKvPools>) -> Result<Self, String> {
        let device_id = u32::try_from(pools.device_id())
            .map_err(|_| "device id exceeds the native KV ABI".to_string())?;
        let (model_id, replica_id) = (pools.model_id(), pools.replica_id());
        let state = Arc::new(State {
            pools,
            live: Mutex::new(HashMap::new()),
            calls: Mutex::new(Calls::default()),
        });
        let table = Box::new(KapslNativeKvHostV1 {
            struct_size: std::mem::size_of::<KapslNativeKvHostV1>() as u32,
            abi_version: KAPSL_NATIVE_KV_VERSION,
            device_id,
            model_id,
            replica_id,
            reserved: 0,
            user_data: Arc::as_ptr(&state) as *mut c_void,
            create_pool: Some(create_pool),
            reserve: Some(reserve),
            commit: Some(commit),
            release: Some(release),
            touch: Some(touch),
            pool_bytes: Some(pool_bytes),
            destroy_pool: Some(destroy_pool),
        });
        Ok(Self { table, state })
    }

    /// The table a pack is given for `kapsl-kv-native` v1.
    pub(crate) fn table(&self) -> *const KapslNativeKvHostV1 {
        &*self.table
    }

    /// Mark a model lifecycle call, during which the pack may make pools,
    /// until the returned value is dropped.
    pub(crate) fn begin_model_call(&self) -> NativeKvCall {
        self.state.calls().model_calls += 1;
        NativeKvCall {
            state: Arc::clone(&self.state),
            model_call: true,
            requests: Vec::new(),
        }
    }

    /// Mark `requests` in flight, so the pack may reserve KV for them,
    /// until the returned value is dropped.
    pub(crate) fn begin_requests(
        &self,
        requests: &[(u64, Option<CancellationToken>)],
    ) -> NativeKvCall {
        let mut calls = self.state.calls();
        for (id, cancellation) in requests {
            calls.requests.insert(*id, cancellation.clone());
        }
        NativeKvCall {
            state: Arc::clone(&self.state),
            model_call: false,
            requests: requests.iter().map(|(id, _)| *id).collect(),
        }
    }
}

impl Drop for NativeKvHost {
    fn drop(&mut self) {
        let left = std::mem::take(&mut *self.state.live());
        if !left.is_empty() {
            log::error!(
                "a pack returned from shutdown holding {} engine-owned KV pool(s); releasing them",
                left.len()
            );
        }
    }
}

/// A model call or requests in flight, marked until this is dropped.
pub(crate) struct NativeKvCall {
    state: Arc<State>,
    model_call: bool,
    requests: Vec<u64>,
}

impl Drop for NativeKvCall {
    fn drop(&mut self) {
        let mut calls = self.state.calls();
        if self.model_call {
            calls.model_calls = calls.model_calls.saturating_sub(1);
        }
        for id in &self.requests {
            calls.requests.remove(id);
        }
    }
}

/// Run a callback body, turning a panic into the ABI's status.
fn guarded(body: impl FnOnce() -> Result<(), i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => KAPSL_KV_STATUS_OK,
        Ok(Err(status)) => status,
        Err(_) => KAPSL_KV_STATUS_PANIC,
    }
}

/// The state behind a table's `user_data`.
///
/// # Safety
/// `user_data` is null or the pointer a [`NativeKvHost`] put in its table,
/// which outlives every call into it.
unsafe fn state<'a>(user_data: *mut c_void) -> Result<&'a State, i32> {
    if user_data.is_null() {
        Err(KAPSL_KV_STATUS_INVALID_ARGUMENT)
    } else {
        // SAFETY: see above.
        Ok(unsafe { &*(user_data as *const State) })
    }
}

fn invalid(message: impl std::fmt::Display) -> i32 {
    log::warn!("native KV call refused: {message}");
    KAPSL_KV_STATUS_INVALID_ARGUMENT
}

unsafe extern "C" fn create_pool(
    user_data: *mut c_void,
    geometry: *const KapslKvGeometryV1,
    pool_out: *mut KapslKvPoolV1,
) -> i32 {
    guarded(|| {
        // SAFETY: the table's user data.
        let state = unsafe { state(user_data) }?;
        if geometry.is_null() || pool_out.is_null() {
            return Err(invalid("pool creation without geometry or output"));
        }
        // SAFETY: checked non-null; the adapter owns it for this call.
        let wire = unsafe { &*geometry };
        if !wire.is_well_formed() {
            return Err(invalid("malformed KV geometry"));
        }
        if state.calls().model_calls == 0 {
            return Err(invalid(
                "a KV pool is made only while the engine loads the model",
            ));
        }
        let geometry = KvPoolGeometry::checked(
            wire.device_id,
            wire.requested_blocks,
            wire.block_size_tokens,
            wire.num_layers,
            wire.num_kv_heads,
            wire.key_head_dim,
            wire.value_head_dim,
            wire.element_bytes,
            wire.max_blocks_per_sequence,
            wire.max_sequences,
        )
        .map_err(|error| {
            log::warn!("native KV pool refused: {error}");
            KAPSL_KV_STATUS_UNSUPPORTED
        })?;
        if geometry.device_id != state.pools.device_id() {
            return Err(invalid(format!(
                "KV geometry names device {}, but this host serves device {}",
                geometry.device_id,
                state.pools.device_id()
            )));
        }
        let narrow = |value: usize| u32::try_from(value).map_err(|_| invalid("KV geometry"));
        let layer_stride = narrow(geometry.max_blocks_per_sequence)?;
        let sequence_stride = narrow(
            geometry
                .sequence_stride()
                .ok_or_else(|| invalid("KV block table stride"))?,
        )?;
        let sequence_slots = narrow(geometry.max_sequences)?;
        let pool = state.pools.create(&geometry).map_err(|error| {
            log::error!("create engine-owned KV pool: {error}");
            KAPSL_KV_STATUS_BACKEND_ERROR
        })?;
        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        let out = KapslKvPoolV1 {
            struct_size: std::mem::size_of::<KapslKvPoolV1>() as u32,
            reserved: 0,
            pool_id,
            device_base: pool.device_base(),
            addressable_blocks: u64::try_from(pool.addressable_blocks()).unwrap_or(u64::MAX),
            block_table_device: pool.table_pointer(),
            block_table_layer_stride: layer_stride,
            block_table_sequence_stride: sequence_stride,
            sequence_slots,
            reserved_tail: 0,
        };
        if !out.is_well_formed() {
            log::error!("engine-owned KV pool {pool_id} has no device memory");
            return Err(KAPSL_KV_STATUS_BACKEND_ERROR);
        }
        state.live().insert(
            pool_id,
            LivePool {
                pool,
                sequence_slots: geometry.max_sequences,
            },
        );
        // SAFETY: checked non-null; written only on success.
        unsafe { *pool_out = out };
        Ok(())
    })
}

unsafe extern "C" fn reserve(
    user_data: *mut c_void,
    pool_id: u64,
    request: *const KapslKvReserveRequestV1,
    reservation_out: *mut KapslKvReservationV1,
) -> i32 {
    guarded(|| {
        // SAFETY: the table's user data.
        let state = unsafe { state(user_data) }?;
        if request.is_null() || reservation_out.is_null() {
            return Err(invalid("reservation without request or output"));
        }
        // SAFETY: checked non-null; the adapter owns it for this call.
        let request = unsafe { &*request };
        if !request.is_well_formed() {
            return Err(invalid("malformed KV reservation"));
        }
        let owner = (state.pools.model_id(), state.pools.replica_id());
        if (request.model_id, request.replica_id) != owner {
            return Err(invalid(format!(
                "reservation for model {} replica {} on the host of model {} replica {}",
                request.model_id, request.replica_id, owner.0, owner.1
            )));
        }
        match state.calls().requests.get(&request.request_id) {
            None => {
                return Err(invalid(format!(
                    "request {} is not in flight on this replica",
                    request.request_id
                )))
            }
            Some(Some(token)) if token.is_cancelled() => return Err(KAPSL_KV_STATUS_CANCELLED),
            Some(_) => {}
        }
        let (pool, slots) = state.pool(pool_id)?;
        let slot = request.sequence_slot as usize;
        if slot >= slots {
            return Err(invalid(format!(
                "sequence slot {slot} of a pool with {slots} slots"
            )));
        }
        let upload = request.flags & KAPSL_KV_RESERVE_UPLOAD != 0;
        let logical_blocks = pool
            .reserve(request.sequence_id, slot, request.tokens_needed, upload)
            .map_err(|error| {
                log::warn!("native KV reservation refused: {error}");
                KAPSL_KV_STATUS_BACKEND_ERROR
            })?;
        // SAFETY: checked non-null; written only on success.
        unsafe {
            *reservation_out = KapslKvReservationV1 {
                struct_size: std::mem::size_of::<KapslKvReservationV1>() as u32,
                logical_blocks,
                block_table_device: pool.table_pointer(),
            }
        };
        Ok(())
    })
}

unsafe extern "C" fn commit(
    user_data: *mut c_void,
    pool_id: u64,
    block_table_device_out: *mut *mut u32,
) -> i32 {
    guarded(|| {
        // SAFETY: the table's user data.
        let state = unsafe { state(user_data) }?;
        if block_table_device_out.is_null() {
            return Err(invalid("commit without output"));
        }
        let (pool, _) = state.pool(pool_id)?;
        pool.commit_sequences().map_err(|error| {
            log::error!("commit native KV sequences: {error}");
            KAPSL_KV_STATUS_BACKEND_ERROR
        })?;
        // SAFETY: checked non-null; written only on success.
        unsafe { *block_table_device_out = pool.table_pointer() };
        Ok(())
    })
}

unsafe extern "C" fn release(user_data: *mut c_void, pool_id: u64, sequence_id: u64) -> i32 {
    guarded(|| {
        // SAFETY: the table's user data.
        let state = unsafe { state(user_data) }?;
        state.pool(pool_id)?.0.release(sequence_id);
        Ok(())
    })
}

unsafe extern "C" fn touch(user_data: *mut c_void, pool_id: u64, sequence_id: u64) -> i32 {
    guarded(|| {
        // SAFETY: the table's user data.
        let state = unsafe { state(user_data) }?;
        if state.pool(pool_id)?.0.contains(sequence_id) {
            Ok(())
        } else {
            Err(KAPSL_KV_STATUS_INVALID_ARGUMENT)
        }
    })
}

unsafe extern "C" fn pool_bytes(user_data: *mut c_void, pool_id: u64, bytes_out: *mut u64) -> i32 {
    guarded(|| {
        // SAFETY: the table's user data.
        let state = unsafe { state(user_data) }?;
        if bytes_out.is_null() {
            return Err(invalid("pool bytes without output"));
        }
        let bytes = state.pool(pool_id)?.0.bytes();
        // SAFETY: checked non-null.
        unsafe { *bytes_out = bytes };
        Ok(())
    })
}

unsafe extern "C" fn destroy_pool(user_data: *mut c_void, pool_id: u64) -> i32 {
    guarded(|| {
        // SAFETY: the table's user data.
        let state = unsafe { state(user_data) }?;
        // The pool frees its memory once the last call holding it returns.
        match state.live().remove(&pool_id) {
            Some(_) => Ok(()),
            None => Err(invalid(format!("destroy of unknown KV pool {pool_id}"))),
        }
    })
}

#[cfg(test)]
mod tests;
