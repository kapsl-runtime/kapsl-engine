//! The CUDA side of the engine's KV pools: arena, elastic or imported
//! blocks, the device block table, and the reservations of one pool.

#[cfg(unix)]
use super::imported::{reserve_mapper, ImportedKvSpec};
use super::{KvPoolGeometry, PoolTableLayout, ReservationBook};
use cudarc::driver::{result, sys, CudaStream};
#[cfg(unix)]
use kapsl_engine_core::runtime::kv::ImportedKvPool;
use kapsl_engine_core::runtime::memory::gpu_pool::{
    GpuAllocationLease, GpuDevicePool, GpuRegionLease, LocalArenaBinding,
};
use kapsl_engine_core::runtime::memory::{
    ElasticKvBeforeRelease, ElasticKvGeometry, ElasticKvPolicy, ElasticKvPool, ElasticKvPools,
    ElasticKvRequest,
};
use kapsl_hal::gpu_arena::{GpuKvPoolView, PoolAllocationClass, PoolOwner};
use kapsl_hal::gpu_arena_region::GpuArenaRegion;
use kapsl_hal::pool_backend::PoolBackend;
use std::ffi::c_void;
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
    /// Memory the engine that started this process maps and hands over:
    /// the pack runs in a process of its own. Nothing comes from a pool
    /// of this process.
    #[cfg(unix)]
    Imported {
        device: Arc<CudaStream>,
        spec: ImportedKvSpec,
    },
}

/// Where one model replica's KV pools take their memory from.
///
/// A pack instance is constructed before its load is admitted (load
/// admission uses the plan the constructed instance reports), so this only
/// binds the device's arena. The pack asks for its KV pool from inside its
/// model load, after admission, and each pool leases the arena, or creates
/// the model's elastic pool, then.
pub(crate) struct KvPoolHost {
    kv: KvSource,
    device_id: usize,
    model_id: u32,
    replica_id: u32,
}

impl KvPoolHost {
    /// Pools whose KV comes from the device's arena, leased under the
    /// label `backend` the model was admitted with. Refuses a device that
    /// has no runtime-owned arena; does not require (or create) this
    /// model's admission.
    pub(crate) fn arena(
        regions: &Arc<GpuDevicePool>,
        backend: PoolBackend,
        device_id: usize,
        model_id: u32,
        replica_id: u32,
    ) -> Result<Self, String> {
        let owner = PoolOwner::new(backend, model_id, replica_id, PoolAllocationClass::KvCache);
        let arena = regions.bind_local_arena(owner).map_err(|error| {
            format!(
                "a pack whose KV comes from the engine requires the runtime-owned pool for device {device_id}: {error}"
            )
        })?;
        Ok(Self {
            kv: KvSource::Arena(arena),
            device_id,
            model_id,
            replica_id,
        })
    }

    /// Pools whose KV blocks and block table live in the model's own
    /// elastic pool of `pools`. They take nothing from the device's arena,
    /// which need not exist.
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
        }
    }

    /// Pools whose memory the engine that started this process maps on
    /// `device`, and hands over through its KV control plane, as `spec`
    /// says.
    #[cfg(unix)]
    pub(crate) fn imported(
        device: Arc<CudaStream>,
        spec: ImportedKvSpec,
        device_id: usize,
        model_id: u32,
        replica_id: u32,
    ) -> Self {
        Self {
            kv: KvSource::Imported { device, spec },
            device_id,
            model_id,
            replica_id,
        }
    }

    pub(crate) fn device_id(&self) -> usize {
        self.device_id
    }

    pub(crate) fn model_id(&self) -> u32 {
        self.model_id
    }

    pub(crate) fn replica_id(&self) -> u32 {
        self.replica_id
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
            #[cfg(unix)]
            KvSource::Imported { .. } => Err(
                "this model's KV memory comes from the engine that started this process"
                    .to_string(),
            ),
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
    /// Blocks the engine that started this process maps for it. Its
    /// first `reserved_blocks` hold the block table, not KV.
    #[cfg(unix)]
    Imported {
        pool: Arc<ImportedKvPool>,
        reserved_blocks: usize,
    },
}

impl KvBlocks {
    /// Device address of block 0.
    fn device_base(&self) -> *mut c_void {
        match self {
            Self::Arena { arena, .. } => arena.base_ptr(),
            Self::Elastic { pool, .. } => pool.base_address() as *mut c_void,
            #[cfg(unix)]
            Self::Imported { pool, .. } => pool.base_address() as *mut c_void,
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
            #[cfg(unix)]
            Self::Imported {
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
            #[cfg(unix)]
            Self::Imported { pool, .. } => pool.max_blocks(),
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
            #[cfg(unix)]
            Self::Imported { pool, .. } => pool.allocate(count),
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
            #[cfg(unix)]
            Self::Imported { pool, .. } => pool.free(blocks),
        }
    }

    /// KV bytes the pack's memory report carries. An elastic pool charges
    /// the memory authority itself, and the engine's KV control plane
    /// charges an imported one, so the report must not repeat them.
    fn reported_bytes(&self) -> usize {
        match self {
            Self::Arena { view, .. } => view.used_bytes(),
            Self::Elastic { .. } => 0,
            #[cfg(unix)]
            Self::Imported { .. } => 0,
        }
    }
}

impl Drop for KvBlocks {
    fn drop(&mut self) {
        // SAFETY (both): a pool is destroyed only after the pack's
        // completion contract; failed construction has not exposed the
        // pool.
        let released = match self {
            Self::Arena { .. } => return,
            Self::Elastic { pool, .. } => unsafe { pool.release_after_fence() },
            #[cfg(unix)]
            Self::Imported { pool, .. } => unsafe { pool.release_after_fence() },
        };
        if let Err(error) = released {
            log::error!("failed to release a KV pool: {error}");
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
                .map(|allocation| allocation.pointer().unwrap_or(0))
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
        // SAFETY: the table's memory holds at least the mirror's u32s and
        // the synchronous copy completes before return.
        unsafe { result::memcpy_htod_sync(device_ptr, book.table()) }
            .map_err(|error| format!("upload runtime shared KV block table: {error}"))?;
        book.mark_uploaded();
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
        if book.is_dirty() {
            self.upload_locked(&mut book)?;
        }
        Ok(())
    }
}

impl Drop for BlockTable {
    fn drop(&mut self) {
        if let TableStorage::Arena(allocation) = &mut self.storage {
            if let Some(allocation) = allocation.take() {
                // SAFETY: a pool is destroyed only after the pack's completion
                // contract; failed construction has not exposed this table.
                if let Err(error) = unsafe { allocation.release_after_fence() } {
                    log::error!("failed to release a shared KV block table: {error}");
                }
            }
        }
    }
}

/// The blocks of a pool whose first blocks hold the block table: its
/// layout, and the geometry to ask the pool for.
fn table_in_pool(
    geometry: &KvPoolGeometry,
    table_bytes: usize,
    sequence_slots: usize,
) -> Result<(PoolTableLayout, ElasticKvGeometry), String> {
    // The arena view's block size: K and V.
    let bytes_per_block = 2usize
        .checked_mul(geometry.num_kv_heads)
        .and_then(|bytes| bytes.checked_mul(geometry.block_size_tokens))
        .and_then(|bytes| bytes.checked_mul(geometry.head_dim))
        .and_then(|bytes| bytes.checked_mul(geometry.element_bytes))
        .ok_or_else(|| "shared KV block size overflow".to_string())?;
    let layout = PoolTableLayout::new(table_bytes, bytes_per_block);
    let max_blocks = geometry
        .requested_blocks
        .checked_add(layout.reserved_blocks())
        .ok_or_else(|| "shared KV block count overflow".to_string())?;
    let pooled = ElasticKvGeometry {
        bytes_per_block,
        max_blocks,
        // The table and one logical block of one sequence always fit, and
        // always stay mapped.
        floor_blocks: layout.reserved_blocks().saturating_add(geometry.num_layers),
        reserved_blocks: layout.reserved_blocks(),
        max_sequences: sequence_slots,
    };
    Ok((layout, pooled))
}

/// Before a pool unmaps a tail, the device table must stop naming the
/// blocks of sequences that have ended.
fn upload_before_release(table: &Arc<BlockTable>) -> ElasticKvBeforeRelease {
    let table = Arc::clone(table);
    Box::new(move || table.upload_if_dirty())
}

/// Put the table in a new pool. A new pool hands out its lowest blocks
/// first: block 0, which no sequence may own, then the table's.
fn place_table(
    blocks: &KvBlocks,
    layout: &PoolTableLayout,
    table: &BlockTable,
    bytes_per_block: usize,
) -> Result<(), String> {
    layout.check(&blocks.allocate(layout.reserved_blocks())?)?;
    table.place((blocks.device_base() as usize).saturating_add(bytes_per_block));
    Ok(())
}

/// One KV pool of one model replica: its blocks, its device block table
/// and the reservations of its sequences.
pub(crate) struct SharedKvPool {
    blocks: KvBlocks,
    table: Arc<BlockTable>,
    block_size_tokens: usize,
}

// SAFETY: the pool's device memory and table are only touched through the
// table's mutex or the arena's and elastic pool's own synchronization; the
// raw device addresses it holds are not dereferenced on the host.
unsafe impl Send for SharedKvPool {}
unsafe impl Sync for SharedKvPool {}

impl SharedKvPool {
    /// A pool of `geometry` for the replica `host` serves.
    pub(crate) fn new(host: &KvPoolHost, geometry: &KvPoolGeometry) -> Result<Self, String> {
        if geometry.device_id != host.device_id {
            return Err(format!(
                "shared KV geometry requested device {}, host owns device {}",
                geometry.device_id, host.device_id
            ));
        }
        let requested_blocks = geometry.requested_blocks;
        let block_size_tokens = geometry.block_size_tokens;
        let num_layers = geometry.num_layers;
        let num_kv_heads = geometry.num_kv_heads;
        let head_dim = geometry.head_dim;
        let max_blocks_per_sequence = geometry.max_blocks_per_sequence;
        let sequence_slots = geometry.max_sequences.max(1);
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
                // The pack creates its KV pool during its model load, after
                // load admission admitted this model/replica, so the lease's
                // admission check applies here as it does to every local
                // request.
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
                    .map_err(|error| format!("allocate runtime shared KV block table: {error}"))?;
                let table = new_table(arena.device(), TableStorage::Arena(Some(allocation)));
                (KvBlocks::Arena { arena, view }, table)
            }
            KvSource::Elastic {
                regions,
                pools,
                policy,
            } => {
                let (layout, pooled) = table_in_pool(geometry, table_bytes, sequence_slots)?;
                let table = new_table(regions.device(), TableStorage::Pool(OnceLock::new()));
                let pool = pools.create_cuda(ElasticKvRequest {
                    device_id: host.device_id,
                    model_id: host.model_id,
                    replica_id: host.replica_id,
                    geometry: pooled,
                    policy: *policy,
                    before_release: Some(upload_before_release(&table)),
                })?;
                // From here a failure releases the pool.
                let blocks = KvBlocks::Elastic {
                    pool,
                    reserved_blocks: layout.reserved_blocks(),
                };
                place_table(&blocks, &layout, &table, pooled.bytes_per_block)?;
                (blocks, table)
            }
            #[cfg(unix)]
            KvSource::Imported { device, spec } => {
                let (layout, pooled) = table_in_pool(geometry, table_bytes, sequence_slots)?;
                let table = new_table(device, TableStorage::Pool(OnceLock::new()));
                let request = spec.request(
                    host.device_id,
                    geometry,
                    pooled,
                    upload_before_release(&table),
                )?;
                let pool = ImportedKvPool::attach(request, |virtual_bytes| {
                    reserve_mapper(device, virtual_bytes)
                })?;
                spec.current.set(&pool);
                // From here a failure releases the pool.
                let blocks = KvBlocks::Imported {
                    pool,
                    reserved_blocks: layout.reserved_blocks(),
                };
                place_table(&blocks, &layout, &table, pooled.bytes_per_block)?;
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

    /// Device address of block 0.
    pub(crate) fn device_base(&self) -> *mut c_void {
        self.blocks.device_base()
    }

    /// Blocks the pack may address above the base.
    pub(crate) fn addressable_blocks(&self) -> usize {
        self.blocks.addressable_blocks()
    }

    /// Blocks sequences may hold at most.
    pub(crate) fn cap_blocks(&self) -> usize {
        self.blocks.cap_blocks()
    }

    /// Whether the pool's size follows its use, which a pool whose
    /// memory comes from another process leaves to that process.
    pub(crate) fn is_elastic(&self) -> bool {
        match self.blocks {
            KvBlocks::Arena { .. } => false,
            KvBlocks::Elastic { .. } => true,
            #[cfg(unix)]
            KvBlocks::Imported { .. } => true,
        }
    }

    /// Device address of the block table.
    pub(crate) fn table_pointer(&self) -> *mut u32 {
        self.table.pointer()
    }

    /// Grow `sequence_id`, in `slot`, to hold `tokens_needed` tokens, and
    /// return its logical blocks. With `upload` the device table is updated
    /// before return; otherwise [`Self::commit_sequences`] does it.
    pub(crate) fn reserve(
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
        u32::try_from(logical_blocks).map_err(|_| "logical block count exceeds ABI v1".to_string())
    }

    /// Bring the device table up to date with every reservation so far.
    pub(crate) fn commit_sequences(&self) -> Result<(), String> {
        self.table.upload_if_dirty()
    }

    /// Give back the blocks of `sequence_id`.
    pub(crate) fn release(&self, sequence_id: u64) {
        let blocks = self.table.book().release(sequence_id);
        self.blocks.free(&blocks);
    }

    pub(crate) fn contains(&self, sequence_id: u64) -> bool {
        self.table.book().contains(sequence_id)
    }

    /// Bytes the pack's memory report carries for this pool.
    pub(crate) fn bytes(&self) -> u64 {
        u64::try_from(
            self.blocks
                .reported_bytes()
                .saturating_add(self.table.reported_bytes()),
        )
        .unwrap_or(u64::MAX)
    }
}
