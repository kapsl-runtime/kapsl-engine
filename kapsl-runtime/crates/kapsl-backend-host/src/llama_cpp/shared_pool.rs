//! Runtime-owned CUDA KV-pool callbacks for lazy llama.cpp backend packs.
//!
//! Nothing ownership-bearing crosses the pack boundary. The pack receives a
//! device pointer, block-table geometry, and C callbacks. All allocations and
//! reservation bookkeeping remain in Kapsl core and are attributed to the
//! model/replica in the process-wide `GpuDevicePool`.
//!
//! The KV blocks behind that pointer come from the device's fixed arena, or,
//! with `metadata.serving.llama_cpp.live_resize`, from the model's own
//! elastic pool in Kapsl core, which maps and unmaps GPU memory as sequences
//! come and go. The pack sees no difference: block `n` is `n` block sizes
//! above the base either way. An elastic pool also holds the block table, in
//! its first blocks, so such a model takes nothing from the arena and loads
//! on a device that has none.

use kapsl_backend_abi::*;
#[cfg(any(feature = "gpu-device-pool", test))]
use std::collections::HashMap;
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[derive(Debug, Default)]
#[cfg(any(feature = "gpu-device-pool", test))]
struct SequenceReservation {
    layers: Vec<Vec<u32>>,
    logical_blocks: usize,
}

/// CPU-side ownership and block-table mirror. Kept independent of CUDA so the
/// grow/release invariants can be certified on every CI runner.
#[derive(Debug)]
#[cfg(any(feature = "gpu-device-pool", test))]
struct ReservationBook {
    num_layers: usize,
    max_blocks_per_sequence: usize,
    sequence_slots: usize,
    sequences: HashMap<u64, SequenceReservation>,
    slot_owners: Vec<Option<u64>>,
    combined_host: Vec<u32>,
    dirty: bool,
}

#[cfg(any(feature = "gpu-device-pool", test))]
impl ReservationBook {
    fn new(num_layers: usize, max_blocks_per_sequence: usize, sequence_slots: usize) -> Self {
        let sequence_slots = sequence_slots.max(1);
        let sequence_stride = num_layers.saturating_mul(max_blocks_per_sequence);
        Self {
            num_layers,
            max_blocks_per_sequence,
            sequence_slots,
            sequences: HashMap::new(),
            slot_owners: vec![None; sequence_slots],
            combined_host: vec![0; sequence_slots.saturating_mul(sequence_stride)],
            dirty: true,
        }
    }

    fn sequence_stride(&self) -> usize {
        self.num_layers.saturating_mul(self.max_blocks_per_sequence)
    }

    fn growth_blocks(&self, sequence_id: u64, logical_blocks: usize) -> Result<usize, String> {
        if logical_blocks == 0 || logical_blocks > self.max_blocks_per_sequence {
            return Err(format!(
                "logical block request {logical_blocks} exceeds per-sequence limit {}",
                self.max_blocks_per_sequence
            ));
        }
        let current = self
            .sequences
            .get(&sequence_id)
            .map(|reservation| reservation.logical_blocks)
            .unwrap_or(0);
        if logical_blocks < current {
            return Err(format!(
                "shared KV reservations are grow-only: sequence {sequence_id} owns {current} blocks, requested {logical_blocks}"
            ));
        }
        logical_blocks
            .saturating_sub(current)
            .checked_mul(self.num_layers)
            .ok_or_else(|| "shared KV growth size overflow".to_string())
    }

    fn logical_blocks(&self, sequence_id: u64) -> usize {
        self.sequences
            .get(&sequence_id)
            .map(|reservation| reservation.logical_blocks)
            .unwrap_or(0)
    }

    fn commit_growth(
        &mut self,
        sequence_id: u64,
        slot: usize,
        logical_blocks: usize,
        fresh_blocks: Vec<u32>,
    ) -> Result<(), String> {
        if slot >= self.sequence_slots {
            return Err(format!(
                "sequence slot {slot} exceeds slot count {}",
                self.sequence_slots
            ));
        }
        if let Some(owner) = self.slot_owners[slot] {
            if owner != sequence_id {
                return Err(format!(
                    "sequence slot {slot} is still owned by sequence {owner}"
                ));
            }
        }
        if let Some(existing) = self
            .slot_owners
            .iter()
            .position(|owner| *owner == Some(sequence_id))
        {
            if existing != slot {
                return Err(format!(
                    "sequence {sequence_id} already owns slot {existing}, cannot move it to slot {slot}"
                ));
            }
        }
        let required = self.growth_blocks(sequence_id, logical_blocks)?;
        if fresh_blocks.len() != required {
            return Err(format!(
                "shared KV growth supplied {} blocks, expected {required}",
                fresh_blocks.len()
            ));
        }

        let sequence_stride = self.sequence_stride();
        let reservation =
            self.sequences
                .entry(sequence_id)
                .or_insert_with(|| SequenceReservation {
                    layers: vec![Vec::new(); self.num_layers],
                    logical_blocks: 0,
                });
        let previous = reservation.logical_blocks;
        let delta = logical_blocks.saturating_sub(previous);
        for layer in 0..self.num_layers {
            let start = layer.saturating_mul(delta);
            reservation.layers[layer]
                .extend_from_slice(&fresh_blocks[start..start.saturating_add(delta)]);
        }
        reservation.logical_blocks = logical_blocks;
        self.slot_owners[slot] = Some(sequence_id);

        let sequence_base = slot.saturating_mul(sequence_stride);
        for layer in 0..self.num_layers {
            let layer_base = sequence_base + layer.saturating_mul(self.max_blocks_per_sequence);
            self.combined_host[layer_base..layer_base + logical_blocks]
                .copy_from_slice(&reservation.layers[layer][..logical_blocks]);
        }
        self.dirty = true;
        Ok(())
    }

    fn rollback_growth(&mut self, sequence_id: u64, slot: usize, previous: usize) -> Vec<u32> {
        let Some(reservation) = self.sequences.get_mut(&sequence_id) else {
            return Vec::new();
        };
        let current = reservation.logical_blocks;
        if previous >= current {
            return Vec::new();
        }
        let mut released = Vec::new();
        for layer in &mut reservation.layers {
            released.extend(layer.drain(previous..));
        }
        reservation.logical_blocks = previous;

        let sequence_base =
            slot.saturating_mul(self.num_layers.saturating_mul(self.max_blocks_per_sequence));
        for layer in 0..self.num_layers {
            let layer_base = sequence_base + layer.saturating_mul(self.max_blocks_per_sequence);
            self.combined_host[layer_base + previous..layer_base + current].fill(0);
        }
        if previous == 0 {
            self.sequences.remove(&sequence_id);
            if self.slot_owners.get(slot) == Some(&Some(sequence_id)) {
                self.slot_owners[slot] = None;
            }
        }
        self.dirty = true;
        released
    }

    fn release(&mut self, sequence_id: u64) -> Vec<u32> {
        let Some(reservation) = self.sequences.remove(&sequence_id) else {
            return Vec::new();
        };
        if let Some(slot) = self
            .slot_owners
            .iter()
            .position(|owner| *owner == Some(sequence_id))
        {
            self.slot_owners[slot] = None;
            let start = slot.saturating_mul(self.sequence_stride());
            let end = start.saturating_add(self.sequence_stride());
            self.combined_host[start..end].fill(0);
            self.dirty = true;
        }
        reservation.layers.into_iter().flatten().collect()
    }

    #[cfg(feature = "gpu-device-pool")]
    fn contains(&self, sequence_id: u64) -> bool {
        self.sequences.contains_key(&sequence_id)
    }
}

/// Where the block table sits when it lives in the model's elastic pool.
/// Block 0 belongs to no sequence: table entries that are not reserved name
/// it, so it must stay mapped and no sequence may write to it. The table
/// takes the blocks after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(any(feature = "gpu-device-pool", test))]
struct PoolTableLayout {
    table_blocks: usize,
}

#[cfg(any(feature = "gpu-device-pool", test))]
impl PoolTableLayout {
    fn new(table_bytes: usize, bytes_per_block: usize) -> Self {
        Self {
            table_blocks: table_bytes.div_ceil(bytes_per_block.max(1)),
        }
    }

    /// Blocks no sequence may own: block 0 and the table's.
    fn reserved_blocks(&self) -> usize {
        self.table_blocks.saturating_add(1)
    }

    /// The pool must have handed out exactly its lowest blocks, in order:
    /// the table is one run of memory that starts at block 1.
    fn check(&self, blocks: &[u32]) -> Result<(), String> {
        let lowest = blocks.len() == self.reserved_blocks()
            && blocks
                .iter()
                .enumerate()
                .all(|(index, block)| *block as usize == index);
        if lowest {
            Ok(())
        } else {
            Err(format!(
                "elastic KV pool did not hand out its first {} blocks for the block table",
                self.reserved_blocks()
            ))
        }
    }
}

#[cfg(feature = "gpu-device-pool")]
mod cuda {
    use super::*;
    use cudarc::driver::{result, sys, CudaStream};
    use kapsl_engine_core::runtime::memory::gpu_pool::{
        GpuAllocationLease, GpuDevicePool, GpuRegionLease, LocalArenaBinding,
    };
    use kapsl_engine_core::runtime::memory::{
        ElasticKvBeforeRelease, ElasticKvGeometry, ElasticKvPolicy, ElasticKvPool, ElasticKvPools,
        ElasticKvRequest, GGUF_POOL_BACKEND,
    };
    use kapsl_hal::gpu_arena::{GpuKvPoolView, PoolAllocationClass, PoolOwner};
    use kapsl_hal::gpu_arena_region::GpuArenaRegion;
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

    /// Where a model's KV blocks and its block table come from.
    enum KvSource {
        /// The device's fixed arena, bound when the host is built and leased
        /// once load admission has admitted the model.
        Arena(LocalArenaBinding),
        /// The model's own elastic pool (`live_resize`). Nothing comes from
        /// the arena, so the device needs none.
        Elastic {
            regions: Arc<GpuDevicePool>,
            pools: Arc<ElasticKvPools>,
            policy: ElasticKvPolicy,
        },
    }

    /// Core-side state behind a shared-pool pack's host callbacks.
    ///
    /// A pack instance is constructed before its load is admitted (load
    /// admission uses the plan the constructed instance reports), so the host
    /// only binds the device's arena here. The pack asks for its KV pool from
    /// inside `load_model`, after admission, and each shared pool leases the
    /// arena, or creates the model's elastic pool, then.
    pub(crate) struct LlamaCppSharedPoolHost {
        kv: KvSource,
        device_id: usize,
        model_id: u32,
        replica_id: u32,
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
            let owner = PoolOwner::new(
                GGUF_POOL_BACKEND,
                model_id,
                replica_id,
                PoolAllocationClass::KvCache,
            );
            let arena = regions.bind_local_arena(owner).map_err(|error| {
                format!(
                    "llama.cpp CUDA pack requires the runtime-owned pool for device {device_id}: {error}"
                )
            })?;
            Ok(Self {
                kv: KvSource::Arena(arena),
                device_id,
                model_id,
                replica_id,
                live_pools: Mutex::new(HashSet::new()),
            })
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
            Self {
                kv: KvSource::Elastic {
                    regions: Arc::clone(regions),
                    pools,
                    policy,
                },
                device_id,
                model_id,
                replica_id,
                live_pools: Mutex::new(HashSet::new()),
            }
        }

        /// Lease the arena for this model/replica's KV. Refused unless load
        /// admission has admitted the workload, and for a model whose KV
        /// lives in its own elastic pool.
        pub(crate) fn lease_arena(&self) -> Result<GpuRegionLease, String> {
            match &self.kv {
                KvSource::Arena(arena) => arena.acquire(),
                KvSource::Elastic { .. } => Err(
                    "this model's KV lives in its own elastic pool, not in the device arena"
                        .to_string(),
                ),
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

        fn register(&self, pool: *mut RuntimeSharedPool) {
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
                unsafe { drop(Box::from_raw(pointer as *mut RuntimeSharedPool)) };
            }
        }
    }

    /// Where a shared pool's KV blocks come from. Either way block `n` lies
    /// `n` block sizes above the base the pack was given.
    enum KvBlocks {
        /// The device's fixed arena.
        Arena {
            arena: Arc<GpuArenaRegion>,
            view: GpuKvPoolView,
        },
        /// The model's own pool, mapped as sequences need it (`live_resize`).
        /// Its first `reserved_blocks` hold the block table, not KV.
        Elastic {
            pool: Arc<ElasticKvPool>,
            reserved_blocks: usize,
        },
    }

    impl KvBlocks {
        /// Device address of block 0.
        fn device_base(&self) -> *mut c_void {
            match self {
                Self::Arena { arena, .. } => arena.base_ptr(),
                Self::Elastic { pool, .. } => pool.base_address() as *mut c_void,
            }
        }

        /// Blocks sequences may hold at most.
        fn cap_blocks(&self) -> usize {
            match self {
                Self::Arena { view, .. } => view.total_blocks(),
                Self::Elastic {
                    pool,
                    reserved_blocks,
                } => pool.max_blocks().saturating_sub(*reserved_blocks),
            }
        }

        /// Blocks the pack may address above the base.
        fn addressable_blocks(&self) -> usize {
            match self {
                Self::Arena { view, .. } => view.addressable_blocks(),
                Self::Elastic { pool, .. } => pool.max_blocks(),
            }
        }

        /// Take `count` blocks, or none.
        fn allocate(&self, count: usize) -> Result<Vec<u32>, String> {
            match self {
                Self::Arena { view, .. } => {
                    let mut fresh = Vec::with_capacity(count);
                    for _ in 0..count {
                        match view.alloc_block() {
                            Ok(block) => fresh.push(block),
                            Err(error) => {
                                for block in fresh {
                                    view.free_block(block);
                                }
                                return Err(format!("reserve runtime shared KV block: {error}"));
                            }
                        }
                    }
                    Ok(fresh)
                }
                Self::Elastic { pool, .. } => pool.allocate(count),
            }
        }

        fn free(&self, blocks: &[u32]) {
            match self {
                Self::Arena { view, .. } => {
                    for block in blocks {
                        view.free_block(*block);
                    }
                }
                Self::Elastic { pool, .. } => pool.free(blocks),
            }
        }

        /// KV bytes the pack's memory report carries. An elastic pool charges
        /// the memory authority itself, so the report must not repeat them.
        fn reported_bytes(&self) -> usize {
            match self {
                Self::Arena { view, .. } => view.used_bytes(),
                Self::Elastic { .. } => 0,
            }
        }
    }

    impl Drop for KvBlocks {
        fn drop(&mut self) {
            if let Self::Elastic { pool, .. } = self {
                // SAFETY: destroy_shared_pool follows the pack's completion
                // contract; failed construction has not exposed the pool.
                if let Err(error) = unsafe { pool.release_after_fence() } {
                    log::error!("failed to release llama.cpp elastic KV pool: {error}");
                }
            }
        }
    }

    /// Device memory that holds the block table.
    enum TableStorage {
        /// Its own allocation in the device arena.
        Arena(Option<GpuAllocationLease>),
        /// Blocks of the model's elastic pool, at an address known once that
        /// pool exists. The pool owns the memory and frees it with the rest.
        Pool(OnceLock<usize>),
    }

    /// The device block table and its CPU mirror.
    struct BlockTable {
        device: Arc<CudaStream>,
        storage: TableStorage,
        bytes: usize,
        book: Mutex<ReservationBook>,
    }

    impl BlockTable {
        fn book(&self) -> MutexGuard<'_, ReservationBook> {
            self.book
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }

        /// Device address of the table; null while it has none.
        fn pointer(&self) -> *mut u32 {
            let address = match &self.storage {
                TableStorage::Arena(allocation) => allocation
                    .as_ref()
                    .map(|allocation| allocation.pointer().unwrap_or(0) as usize)
                    .unwrap_or(0),
                TableStorage::Pool(address) => address.get().copied().unwrap_or(0),
            };
            address as *mut u32
        }

        /// Put a table that lives in an elastic pool at its address there.
        fn place(&self, address: usize) {
            if let TableStorage::Pool(slot) = &self.storage {
                let _ = slot.set(address);
            }
        }

        /// Table bytes the pack's memory report carries: none for a table in
        /// an elastic pool, which charges the memory authority for all it maps.
        fn reported_bytes(&self) -> usize {
            match &self.storage {
                TableStorage::Arena(_) => self.bytes,
                TableStorage::Pool(_) => 0,
            }
        }

        fn upload_locked(&self, book: &mut ReservationBook) -> Result<(), String> {
            let device_ptr = self.pointer() as usize as sys::CUdeviceptr;
            if device_ptr == 0 {
                return Err("runtime shared KV block table has no device memory".to_string());
            }
            self.device
                .context()
                .bind_to_thread()
                .map_err(|error| format!("bind CUDA device for shared KV table upload: {error}"))?;
            // SAFETY: the table's memory holds at least combined_host.len()
            // u32s and the synchronous copy completes before return.
            unsafe { result::memcpy_htod_sync(device_ptr, &book.combined_host) }
                .map_err(|error| format!("upload runtime shared KV block table: {error}"))?;
            book.dirty = false;
            Ok(())
        }

        /// Copy the CPU mirror to the device.
        fn upload(&self) -> Result<(), String> {
            self.upload_locked(&mut self.book())
        }

        /// Copy the CPU mirror to the device if it changed since the last
        /// copy, so the device names no block the mirror has given back.
        fn upload_if_dirty(&self) -> Result<(), String> {
            let mut book = self.book();
            if book.dirty {
                self.upload_locked(&mut book)?;
            }
            Ok(())
        }
    }

    impl Drop for BlockTable {
        fn drop(&mut self) {
            if let TableStorage::Arena(allocation) = &mut self.storage {
                if let Some(allocation) = allocation.take() {
                    // SAFETY: destroy_shared_pool follows the pack's completion
                    // contract; failed construction has not exposed this table.
                    if let Err(error) = unsafe { allocation.release_after_fence() } {
                        log::error!("failed to release llama.cpp shared KV block table: {error}");
                    }
                }
            }
        }
    }

    struct RuntimeSharedPool {
        blocks: KvBlocks,
        table: Arc<BlockTable>,
        block_size_tokens: usize,
    }

    impl RuntimeSharedPool {
        fn new(
            host: &LlamaCppSharedPoolHost,
            geometry: &KapslSharedPoolGeometryV1,
        ) -> Result<Self, String> {
            validate_geometry(host, geometry)?;
            let requested_blocks = usize::try_from(geometry.requested_blocks)
                .map_err(|_| "requested shared KV blocks exceed this platform".to_string())?;
            let block_size_tokens = geometry.block_size_tokens as usize;
            let num_layers = geometry.num_layers as usize;
            let num_kv_heads = geometry.num_kv_heads as usize;
            let head_dim = geometry.key_head_dim as usize;
            let max_blocks_per_sequence = geometry.max_blocks_per_sequence as usize;
            let sequence_slots = (geometry.max_sequences as usize).max(1);
            let table_bytes = sequence_slots
                .checked_mul(num_layers)
                .and_then(|value| value.checked_mul(max_blocks_per_sequence))
                .and_then(|entries| entries.checked_mul(std::mem::size_of::<u32>()))
                .ok_or_else(|| "shared KV block-table size overflow".to_string())?;
            let new_table = |device: &Arc<CudaStream>, storage: TableStorage| {
                Arc::new(BlockTable {
                    device: Arc::clone(device),
                    storage,
                    bytes: table_bytes,
                    book: Mutex::new(ReservationBook::new(
                        num_layers,
                        max_blocks_per_sequence,
                        sequence_slots,
                    )),
                })
            };

            let (blocks, table) = match &host.kv {
                KvSource::Arena(binding) => {
                    // The pack creates its KV pool during load_model, after
                    // load admission admitted this model/replica, so the
                    // lease's admission check applies here as it does to
                    // every local request.
                    let region = host
                        .lease_arena()
                        .map_err(|error| format!("lease runtime shared KV arena: {error}"))?;
                    let arena = Arc::clone(region.arena()?);
                    let owner = binding.owner();
                    let view = GpuKvPoolView::from_device_pool(
                        Arc::clone(&arena),
                        owner,
                        requested_blocks,
                        block_size_tokens,
                        num_kv_heads,
                        head_dim,
                    )
                    .map_err(|error| format!("create runtime shared KV view: {error}"))?;
                    if view.total_blocks() < num_layers {
                        return Err(format!(
                            "runtime shared KV view has {} blocks, but {num_layers} are required for one logical block",
                            view.total_blocks()
                        ));
                    }
                    let allocation = region
                        .allocate(
                            owner.with_class(PoolAllocationClass::BlockTable),
                            table_bytes,
                            std::mem::align_of::<u32>(),
                        )
                        .map_err(|error| {
                            format!("allocate runtime shared KV block table: {error}")
                        })?;
                    let table = new_table(arena.device(), TableStorage::Arena(Some(allocation)));
                    (KvBlocks::Arena { arena, view }, table)
                }
                KvSource::Elastic {
                    regions,
                    pools,
                    policy,
                } => {
                    // The arena view's block size: K and V, f16 elements.
                    let bytes_per_block = 2usize
                        .checked_mul(num_kv_heads)
                        .and_then(|bytes| bytes.checked_mul(block_size_tokens))
                        .and_then(|bytes| bytes.checked_mul(head_dim))
                        .and_then(|bytes| bytes.checked_mul(geometry.element_bytes as usize))
                        .ok_or_else(|| "shared KV block size overflow".to_string())?;
                    let layout = PoolTableLayout::new(table_bytes, bytes_per_block);
                    let max_blocks = requested_blocks
                        .checked_add(layout.reserved_blocks())
                        .ok_or_else(|| "shared KV block count overflow".to_string())?;
                    let table = new_table(regions.device(), TableStorage::Pool(OnceLock::new()));
                    // Before the pool unmaps a tail, the device table must
                    // stop naming the blocks of sequences that have ended.
                    let before_release: ElasticKvBeforeRelease = {
                        let table = Arc::clone(&table);
                        Box::new(move || table.upload_if_dirty())
                    };
                    let pool = pools.create_cuda(ElasticKvRequest {
                        device_id: host.device_id,
                        model_id: host.model_id,
                        replica_id: host.replica_id,
                        geometry: ElasticKvGeometry {
                            bytes_per_block,
                            max_blocks,
                            // The table and one logical block of one sequence
                            // always fit, and always stay mapped.
                            floor_blocks: layout.reserved_blocks().saturating_add(num_layers),
                        },
                        policy: *policy,
                        before_release: Some(before_release),
                    })?;
                    let table_address = pool.base_address().saturating_add(bytes_per_block);
                    // From here a failure releases the pool.
                    let blocks = KvBlocks::Elastic {
                        pool,
                        reserved_blocks: layout.reserved_blocks(),
                    };
                    // A new pool hands out its lowest blocks first: block 0,
                    // which no sequence may own, then the table's.
                    layout.check(&blocks.allocate(layout.reserved_blocks())?)?;
                    table.place(table_address);
                    (blocks, table)
                }
            };
            let pool = Self {
                blocks,
                table,
                block_size_tokens,
            };
            pool.table.upload()?;
            Ok(pool)
        }

        fn reserve(
            &self,
            sequence_id: u64,
            slot: usize,
            tokens_needed: u32,
            upload: bool,
        ) -> Result<u32, String> {
            let logical_blocks = (tokens_needed as usize)
                .div_ceil(self.block_size_tokens)
                .max(1);
            let (previous, required) = {
                let book = self.table.book();
                (
                    book.logical_blocks(sequence_id),
                    book.growth_blocks(sequence_id, logical_blocks)?,
                )
            };
            // The book is not held here: an elastic pool may map memory, and
            // its shrink takes the book after its own lock.
            let fresh = self.blocks.allocate(required)?;
            let commit =
                self.table
                    .book()
                    .commit_growth(sequence_id, slot, logical_blocks, fresh.clone());
            if let Err(error) = commit {
                self.blocks.free(&fresh);
                return Err(error);
            }
            if upload {
                if let Err(error) = self.table.upload() {
                    let released = self
                        .table
                        .book()
                        .rollback_growth(sequence_id, slot, previous);
                    self.blocks.free(&released);
                    return Err(error);
                }
            }
            u32::try_from(logical_blocks)
                .map_err(|_| "logical block count exceeds ABI v1".to_string())
        }

        fn commit_sequences(&self) -> Result<(), String> {
            self.table.upload_if_dirty()
        }

        fn release(&self, sequence_id: u64) {
            let blocks = self.table.book().release(sequence_id);
            self.blocks.free(&blocks);
        }

        fn bytes(&self) -> u64 {
            u64::try_from(
                self.blocks
                    .reported_bytes()
                    .saturating_add(self.table.reported_bytes()),
            )
            .unwrap_or(u64::MAX)
        }
    }

    fn validate_geometry(
        host: &LlamaCppSharedPoolHost,
        geometry: &KapslSharedPoolGeometryV1,
    ) -> Result<(), String> {
        if geometry.struct_size < std::mem::size_of::<KapslSharedPoolGeometryV1>() as u32 {
            return Err("shared KV geometry is smaller than ABI v1".to_string());
        }
        if geometry.device_id as usize != host.device_id {
            return Err(format!(
                "shared KV geometry requested device {}, host owns device {}",
                geometry.device_id, host.device_id
            ));
        }
        if geometry.requested_blocks == 0
            || geometry.block_size_tokens == 0
            || geometry.num_layers == 0
            || geometry.num_kv_heads == 0
            || geometry.key_head_dim == 0
            || geometry.max_blocks_per_sequence == 0
            || geometry.max_sequences == 0
        {
            return Err("shared KV geometry contains a zero dimension".to_string());
        }
        if geometry.key_head_dim != geometry.value_head_dim {
            return Err(format!(
                "shared KV requires equal K/V head dimensions, got {}/{}",
                geometry.key_head_dim, geometry.value_head_dim
            ));
        }
        if geometry.element_bytes != 2 {
            return Err(format!(
                "shared KV ABI v1 requires f16 elements, got {} bytes",
                geometry.element_bytes
            ));
        }
        Ok(())
    }

    unsafe fn host<'a>(user_data: *mut c_void) -> Option<&'a LlamaCppSharedPoolHost> {
        if user_data.is_null() {
            None
        } else {
            // SAFETY: PackInstance retains this host until pack shutdown returns.
            Some(unsafe { &*(user_data as *const LlamaCppSharedPoolHost) })
        }
    }

    unsafe fn pool<'a>(pool_context: *mut c_void) -> Option<&'a RuntimeSharedPool> {
        if pool_context.is_null() {
            None
        } else {
            // SAFETY: the pointer remains registered until destroy_shared_pool.
            Some(unsafe { &*(pool_context as *const RuntimeSharedPool) })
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
            let shared = match RuntimeSharedPool::new(host, geometry) {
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
                device_base: shared.blocks.device_base(),
                addressable_blocks: u64::try_from(shared.blocks.addressable_blocks())
                    .unwrap_or(u64::MAX),
                block_table_device: shared.table.pointer(),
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
                host.device_id,
                host.model_id,
                host.replica_id,
                shared.blocks.cap_blocks(),
                shared.blocks.addressable_blocks(),
                matches!(shared.blocks, KvBlocks::Elastic { .. }),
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
                unsafe { drop(Box::from_raw(pool_context as *mut RuntimeSharedPool)) };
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
                .map(RuntimeSharedPool::bytes)
                .unwrap_or(0)
        }))
        .unwrap_or(0)
    }

    unsafe fn write_reservation_outputs(
        shared: &RuntimeSharedPool,
        logical_blocks: u32,
        block_table_device_out: *mut *mut u32,
        blocks_out: *mut u32,
    ) -> u32 {
        if block_table_device_out.is_null() || blocks_out.is_null() {
            return 0;
        }
        unsafe {
            *block_table_device_out = shared.table.pointer();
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
            unsafe { *block_table_device_out = shared.table.pointer() };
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
                .map(|shared| u32::from(shared.table.book().contains(sequence_id)))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_grow_without_replacing_live_blocks() {
        let mut book = ReservationBook::new(2, 4, 2);
        assert_eq!(book.growth_blocks(0, 1).unwrap(), 2);
        book.commit_growth(0, 0, 1, vec![10, 20]).unwrap();
        assert_eq!(book.growth_blocks(0, 3).unwrap(), 4);
        book.commit_growth(0, 0, 3, vec![11, 12, 21, 22]).unwrap();

        assert_eq!(&book.combined_host[0..3], &[10, 11, 12]);
        assert_eq!(&book.combined_host[4..7], &[20, 21, 22]);
        assert!(book.growth_blocks(0, 2).is_err());
    }

    #[test]
    fn sequence_slots_are_disjoint_and_release_clears_one_slot() {
        let mut book = ReservationBook::new(2, 3, 2);
        book.commit_growth(0, 0, 1, vec![1, 2]).unwrap();
        book.commit_growth(1, 1, 2, vec![3, 4, 5, 6]).unwrap();
        assert_eq!(&book.combined_host[6..8], &[3, 4]);
        assert_eq!(&book.combined_host[9..11], &[5, 6]);

        let released = book.release(0);
        assert_eq!(released, vec![1, 2]);
        assert_eq!(&book.combined_host[0..6], &[0; 6]);
        assert_eq!(&book.combined_host[6..8], &[3, 4]);
    }

    #[test]
    fn failed_or_cross_owned_growth_cannot_mutate_the_table() {
        let mut book = ReservationBook::new(1, 2, 2);
        book.commit_growth(7, 0, 1, vec![42]).unwrap();
        let before = book.combined_host.clone();
        assert!(book.commit_growth(8, 0, 1, vec![43]).is_err());
        assert!(book.commit_growth(7, 0, 2, Vec::new()).is_err());
        assert!(book.commit_growth(7, 1, 1, Vec::new()).is_err());
        assert_eq!(book.combined_host, before);
    }

    /// The v0.3.0 stable gate: ORT model 0 is admitted on the automatic pool,
    /// then GGUF model 1's signed llama-cpp/cuda12 pack instance is built.
    /// Construction precedes the model's load admission, so building the host
    /// must not need it; the KV lease, taken from load_model, still does.
    #[cfg(feature = "gpu-device-pool")]
    #[test]
    fn shared_pool_pack_host_is_built_before_its_load_admission() {
        use kapsl_engine_core::runtime::memory::gpu_pool::fixture::{
            pool_with_admission_arena, GATE_ORT_GUARANTEED_BYTES, GATE_POOL_BYTES,
        };
        use kapsl_engine_core::runtime::memory::{GGUF_POOL_BACKEND, ONNX_POOL_BACKEND};
        use kapsl_hal::gpu_arena::{PoolAllocationClass, PoolOwner};

        let (regions, _arena, admissions) = pool_with_admission_arena(0, GATE_POOL_BYTES);
        admissions.admit(
            PoolOwner::new(
                ONNX_POOL_BACKEND,
                0,
                0,
                PoolAllocationClass::PersistentWeights,
            ),
            GATE_ORT_GUARANTEED_BYTES,
        );
        let host = LlamaCppSharedPoolHost::new(&regions, 0, 1, 0)
            .expect("the GGUF pack instance is constructed before its load admission");
        let refused = host
            .lease_arena()
            .err()
            .expect("the KV lease needs admission");
        assert!(refused.contains("admitted"), "{refused}");

        // What load admission (DeviceMemoryManager::admit_pool) does next.
        admissions.admit(
            PoolOwner::new(
                GGUF_POOL_BACKEND,
                1,
                0,
                PoolAllocationClass::PersistentWeights,
            ),
            GATE_POOL_BYTES / 4,
        );
        let lease = host
            .lease_arena()
            .expect("an admitted model's KV pool leases the arena");
        let table = lease
            .allocate(
                PoolOwner::new(GGUF_POOL_BACKEND, 1, 0, PoolAllocationClass::BlockTable),
                4096,
                std::mem::align_of::<u32>(),
            )
            .expect("block table");
        unsafe { table.release_after_fence().unwrap() };
    }

    /// Two GGUF models on the pack: each is built before admission and each
    /// leases only on its own admission, never on the other's.
    #[cfg(feature = "gpu-device-pool")]
    #[test]
    fn shared_pool_pack_hosts_lease_only_on_their_own_admission() {
        use kapsl_engine_core::runtime::memory::gpu_pool::fixture::{
            pool_with_admission_arena, GATE_POOL_BYTES,
        };
        use kapsl_engine_core::runtime::memory::GGUF_POOL_BACKEND;
        use kapsl_hal::gpu_arena::{PoolAllocationClass, PoolOwner};

        let (regions, _arena, admissions) = pool_with_admission_arena(0, GATE_POOL_BYTES);
        let first = LlamaCppSharedPoolHost::new(&regions, 0, 1, 0).unwrap();
        let second = LlamaCppSharedPoolHost::new(&regions, 0, 2, 0).unwrap();
        admissions.admit(
            PoolOwner::new(
                GGUF_POOL_BACKEND,
                2,
                0,
                PoolAllocationClass::PersistentWeights,
            ),
            GATE_POOL_BYTES / 4,
        );
        assert!(second.lease_arena().is_ok());
        assert!(first.lease_arena().is_err());
        admissions.admit(
            PoolOwner::new(
                GGUF_POOL_BACKEND,
                1,
                0,
                PoolAllocationClass::PersistentWeights,
            ),
            GATE_POOL_BYTES / 4,
        );
        assert!(first.lease_arena().is_ok());
    }

    #[cfg(feature = "gpu-device-pool")]
    #[test]
    fn shared_pool_pack_host_refuses_a_device_without_a_runtime_pool() {
        use kapsl_engine_core::runtime::memory::gpu_pool::fixture::{
            pool_with_admission_arena, GATE_POOL_BYTES,
        };

        let (regions, arena, _admissions) = pool_with_admission_arena(0, GATE_POOL_BYTES);
        assert!(regions.retire_arena(&arena).unwrap());
        let error = LlamaCppSharedPoolHost::new(&regions, 0, 1, 0)
            .err()
            .expect("no pool, no shared-pool pack");
        assert!(
            error.contains("requires the runtime-owned pool for device 0"),
            "{error}"
        );
    }

    /// A model with `live_resize` keeps its KV and its block table in its own
    /// elastic pool, so its host is built on a device that has no arena, and
    /// it never leases one.
    #[cfg(feature = "gpu-device-pool")]
    #[test]
    fn an_elastic_pack_host_needs_no_runtime_pool_on_the_device() {
        use kapsl_engine_core::runtime::memory::gpu_pool::fixture::{
            pool_with_admission_arena, GATE_POOL_BYTES,
        };
        use kapsl_engine_core::runtime::memory::ElasticKvPolicy;
        use kapsl_engine_core::runtime::resources::RuntimeResources;
        use std::sync::Arc;

        let (regions, arena, _admissions) = pool_with_admission_arena(0, GATE_POOL_BYTES);
        assert!(regions.retire_arena(&arena).unwrap());
        let resources = RuntimeResources::new(
            &kapsl_hal::device::DeviceInfo {
                cpu_cores: 1,
                total_memory: 1 << 30,
                os_type: "test".to_string(),
                os_release: "test".to_string(),
                has_cuda: false,
                has_metal: false,
                has_rocm: false,
                has_directml: false,
                devices: Vec::new(),
            },
            crate::SignedBackendPacks::shared(),
        )
        .unwrap();
        let host = LlamaCppSharedPoolHost::elastic(
            &regions,
            Arc::clone(resources.elastic_kv()),
            ElasticKvPolicy::default(),
            0,
            1,
            0,
        );
        let refused = host.lease_arena().err().expect("no arena lease");
        assert!(refused.contains("its own elastic pool"), "{refused}");
    }

    #[test]
    fn a_pool_held_block_table_follows_an_empty_block_zero() {
        // 4 sequences x 32 layers x 512 blocks x 4 bytes = 256 KiB of table
        // in 64 KiB blocks, after block 0.
        let layout = PoolTableLayout::new(4 * 32 * 512 * 4, 64 * 1024);
        assert_eq!(layout.reserved_blocks(), 5);
        assert!(layout.check(&[0, 1, 2, 3, 4]).is_ok());

        // A table smaller than a block still takes one, and a partly used
        // block is taken whole.
        assert_eq!(PoolTableLayout::new(1, 4096).reserved_blocks(), 2);
        assert_eq!(PoolTableLayout::new(4097, 4096).reserved_blocks(), 3);

        // Anything but the lowest blocks in order is not one run of memory
        // starting at block 1.
        for blocks in [&[0u32, 1, 2, 3][..], &[1, 2, 3, 4, 5], &[0, 1, 2, 4, 3]] {
            let error = layout.check(blocks).unwrap_err();
            assert!(error.contains("first 5 blocks"), "{error}");
        }
    }

    #[test]
    fn failed_upload_growth_can_be_rolled_back_without_losing_live_blocks() {
        let mut book = ReservationBook::new(2, 4, 1);
        book.commit_growth(5, 0, 1, vec![10, 20]).unwrap();
        book.commit_growth(5, 0, 3, vec![11, 12, 21, 22]).unwrap();

        assert_eq!(book.rollback_growth(5, 0, 1), vec![11, 12, 21, 22]);
        assert_eq!(book.logical_blocks(5), 1);
        assert_eq!(&book.combined_host[0..4], &[10, 0, 0, 0]);
        assert_eq!(&book.combined_host[4..8], &[20, 0, 0, 0]);
    }
}
