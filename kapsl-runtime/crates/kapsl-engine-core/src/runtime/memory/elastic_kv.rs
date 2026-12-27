//! A KV block pool that maps GPU memory as sequences need it.
//!
//! An in-process backend that addresses its KV cache as fixed-size blocks
//! behind one base pointer normally takes those blocks from the device's
//! fixed arena, which is sized once and never returns memory. An elastic pool
//! reserves address space for the model's worst case instead and maps
//! physical memory behind it in segments:
//!
//! - it starts at a small floor and maps another segment when a reservation
//!   does not fit, after the memory authority granted the bytes;
//! - blocks are handed out lowest first, so live blocks stay packed at the
//!   bottom and the top of the range falls free when sequences end;
//! - a tail segment that no live block reaches is unmapped once it stayed
//!   unused for the policy's idle time, or at once when the reclaim planner
//!   asks, and its charge returns to the authority;
//! - a request that says how much KV it will need has that room mapped and
//!   held until it ends, so a device without room refuses the request before
//!   it starts instead of failing it part-way.
//!
//! The pool knows nothing about the backend that uses it. The backend's host
//! gives it the block geometry and, optionally, a hook that runs before
//! memory is unmapped.
//!
//! Two parts make a pool. `region` maps, charges and unmaps the memory and
//! holds room for requests. A list on top decides what is handed out in it:
//! the blocks here, or byte ranges of any size in `ranges`. `replica` holds
//! all device memory of a model in two pools of byte ranges.

#![cfg_attr(
    not(all(feature = "gpu-device-pool", target_os = "linux")),
    allow(dead_code)
)]

use self::region::{align_up, ElasticRegion, RegionSpec, RegionState};
use crate::runtime::memory::{
    KvGrowthDemand, KvTrimCandidate, MemoryAllocationClass, MemoryAuthority, MemoryClaim,
    MemoryClaimSource, MemoryDomain, MemoryOwner, MemoryPlan,
};
use parking_lot::Mutex;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Notify};

mod ranges;
mod region;
mod replica;
#[cfg(test)]
mod tests;
#[cfg(all(feature = "gpu-device-pool", target_os = "linux"))]
mod vmm;

pub use replica::*;

/// Whether the device of `pool` can hold elastic pools, or why not.
#[cfg(feature = "gpu-device-pool")]
pub(crate) fn try_device(
    pool: &Arc<crate::runtime::memory::gpu_pool::GpuDevicePool>,
) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    return vmm::try_device(pool);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pool;
        Err("elastic KV pools need the Linux CUDA build of this runtime".to_string())
    }
}

/// Default time a mapped tail stays unused before the pool returns it; the
/// same default as the KV coordinator's `shrink_idle_seconds`.
pub const DEFAULT_ELASTIC_KV_SHRINK_IDLE: Duration = Duration::from_secs(60);
/// A pool grows by at least this much, so a long generation does not map a
/// new segment every few tokens.
const MIN_GROWTH_STEP_BYTES: usize = 64 << 20;
/// How soon a request without room looks again when nothing here gave any
/// up: the memory may come from a part of the engine that does not tell.
const ROOM_RECHECK: Duration = Duration::from_millis(250);

/// When an elastic pool gives memory back on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticKvPolicy {
    pub shrink_idle: Duration,
}

impl Default for ElasticKvPolicy {
    fn default() -> Self {
        Self {
            shrink_idle: DEFAULT_ELASTIC_KV_SHRINK_IDLE,
        }
    }
}

/// The blocks a pool serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticKvGeometry {
    pub bytes_per_block: usize,
    /// Blocks the backend can address: its worst case. The pool reserves
    /// address space for all of them and never maps more.
    pub max_blocks: usize,
    /// Blocks that stay mapped for the life of the pool.
    pub floor_blocks: usize,
    /// Blocks the backend's host takes first and keeps for the life of the
    /// pool. No request's KV lies in them.
    pub reserved_blocks: usize,
    /// The most sequences the backend runs at once.
    pub max_sequences: usize,
}

/// Runs before the pool unmaps a tail. The backend's host uses it to make
/// sure nothing on the device still names a block of that tail.
pub type ElasticKvBeforeRelease = Box<dyn Fn() -> Result<(), String> + Send + Sync>;

/// One pool to create.
pub struct ElasticKvRequest {
    pub device_id: usize,
    pub model_id: u32,
    pub replica_id: u32,
    pub geometry: ElasticKvGeometry,
    pub policy: ElasticKvPolicy,
    pub before_release: Option<ElasticKvBeforeRelease>,
}

/// A failed mapping. `backing_retained` says the backing could not undo it,
/// so the bytes it took may still be held and their charge must stay.
#[derive(Debug)]
pub(crate) struct ElasticGrowError {
    pub(crate) message: String,
    pub(crate) backing_retained: bool,
}

/// What a pool maps and unmaps. Offsets and sizes are bytes from the base.
pub(crate) trait ElasticKvBacking: Send + Sync {
    /// Address of byte 0, fixed for the life of the pool.
    fn base_address(&self) -> Result<usize, String>;

    /// Map `[mapped end, target_bytes)` as one zero-filled segment.
    fn grow_to(&self, target_bytes: usize) -> Result<(), ElasticGrowError>;

    /// Zero-fill mapped `(offset, bytes)` ranges and wait for the device.
    fn zero(&self, ranges: &[(usize, usize)]) -> Result<(), String>;

    /// Unmap every segment from `target_bytes` up, after the device finished
    /// the work queued so far. A failed call is retried with the same target.
    ///
    /// # Safety
    /// Nothing may use the tail any more.
    unsafe fn release_tail(&self, target_bytes: usize) -> Result<(), String>;

    /// Unmap everything and give the address range back.
    ///
    /// # Safety
    /// Nothing may use the pool any more.
    unsafe fn release(&self) -> Result<(), String>;
}

struct PoolState {
    region: RegionState,
    /// Free block IDs below `frontier`.
    free: BTreeSet<u32>,
    /// One past the highest live block ID.
    frontier: u32,
}

impl PoolState {
    fn live_blocks(&self) -> usize {
        (self.frontier as usize).saturating_sub(self.free.len())
    }
}

/// Room an admitted request holds in an elastic pool of either kind. It ends
/// when this drops.
pub(crate) type ElasticRoom = Box<dyn Send + Sync>;

/// Room an admitted request holds in a pool until it ends: blocks that stay
/// mapped for it, whatever shrinks the pool meanwhile.
pub(crate) struct ElasticKvRoom {
    pool: Arc<ElasticKvPool>,
    hold: u64,
}

impl Drop for ElasticKvRoom {
    fn drop(&mut self) {
        self.pool.state.lock().region.end_hold(self.hold);
        self.pool.region.spec.room_freed.notify_waiters();
    }
}

/// An elastic KV block pool of one model replica on one device.
pub struct ElasticKvPool {
    region: ElasticRegion,
    bytes_per_block: usize,
    max_blocks: usize,
    reserved_blocks: usize,
    state: Mutex<PoolState>,
}

/// The address space a pool of `geometry` reserves and the floor it maps
/// first, both multiples of `granularity`.
fn pool_extent(geometry: &ElasticKvGeometry, granularity: usize) -> Result<(usize, usize), String> {
    if geometry.bytes_per_block == 0 || geometry.max_blocks == 0 || granularity == 0 {
        return Err("elastic KV pool geometry contains a zero dimension".to_string());
    }
    if u32::try_from(geometry.max_blocks).is_err() {
        return Err(format!(
            "elastic KV pool cannot address {} blocks",
            geometry.max_blocks
        ));
    }
    let overflow = || "elastic KV pool size overflows this platform".to_string();
    let virtual_bytes = geometry
        .max_blocks
        .checked_mul(geometry.bytes_per_block)
        .and_then(|bytes| align_up(bytes, granularity))
        .ok_or_else(overflow)?;
    let floor_bytes = geometry
        .floor_blocks
        .clamp(1, geometry.max_blocks)
        .checked_mul(geometry.bytes_per_block)
        .and_then(|bytes| align_up(bytes, granularity))
        .ok_or_else(overflow)?;
    Ok((virtual_bytes, floor_bytes))
}

impl ElasticKvPool {
    /// The name reclaim uses for this pool.
    pub fn id(&self) -> &str {
        &self.region.spec.id
    }

    /// Device address of block 0. Block `n` starts `n * bytes_per_block`
    /// above it, mapped or not.
    pub fn base_address(&self) -> usize {
        // The floor of a KV pool is at least one block ([`pool_extent`]), so
        // the region read the address when it mapped it.
        self.region
            .base_address()
            .expect("an elastic KV pool maps a floor when it opens")
    }

    pub fn max_blocks(&self) -> usize {
        self.max_blocks
    }

    /// Bytes mapped now.
    pub fn mapped_bytes(&self) -> usize {
        self.state.lock().region.mapped_bytes()
    }

    /// Whole blocks that fit below `bytes`.
    fn blocks_in(&self, bytes: usize) -> u32 {
        (bytes / self.bytes_per_block).min(self.max_blocks) as u32
    }

    fn block_bytes(&self, blocks: u32) -> usize {
        blocks as usize * self.bytes_per_block
    }

    /// Blocks the admitted requests may hold at once, with the host's.
    fn needed_blocks(&self, state: &PoolState) -> usize {
        // Every room is a whole number of blocks.
        let held = self.region.held_bytes(&state.region) / self.bytes_per_block;
        state
            .live_blocks()
            .max(self.reserved_blocks.saturating_add(held))
            .min(self.max_blocks)
    }

    /// Bytes from the base a shrink must leave mapped: live blocks and the
    /// room held for requests.
    fn kept_bytes(&self, state: &PoolState) -> usize {
        self.needed_blocks(state)
            .max(state.frontier as usize)
            .saturating_mul(self.bytes_per_block)
    }

    /// Have the first `blocks` blocks mapped, at most `max_blocks`.
    fn map_blocks(&self, state: &mut PoolState, blocks: usize) -> Result<(), String> {
        let grew = self
            .region
            .map_to(&mut state.region, blocks * self.bytes_per_block)?;
        if grew {
            let mapped = state.region.mapped_bytes();
            log::info!(
                "[{}] {} grew to {} MiB ({} blocks)",
                self.region.spec.tag,
                self.id(),
                mapped >> 20,
                self.blocks_in(mapped)
            );
        }
        Ok(())
    }

    /// Take `count` zero-filled blocks, lowest IDs first, mapping more memory
    /// if they do not fit. Takes none when it cannot take all.
    pub fn allocate(&self, count: usize) -> Result<Vec<u32>, String> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut state = self.state.lock();
        self.region.check_open(&state.region)?;
        let from_frontier = count.saturating_sub(state.free.len());
        let needed_blocks = (state.frontier as usize).saturating_add(from_frontier);
        if needed_blocks > self.max_blocks {
            return Err(format!(
                "{} is exhausted: {count} more blocks exceed its {} blocks",
                self.region.name(),
                self.max_blocks
            ));
        }
        self.map_blocks(&mut state, needed_blocks)?;
        let previous_frontier = state.frontier;
        let mut blocks = Vec::with_capacity(count);
        while blocks.len() < count {
            match state.free.pop_first() {
                Some(block) => blocks.push(block),
                None => break,
            }
        }
        let from_frontier = (count - blocks.len()) as u32;
        blocks.extend(previous_frontier..previous_frontier + from_frontier);
        state.frontier = previous_frontier + from_frontier;

        // IDs are ascending, so neighbours clear as one range.
        let mut ranges = Vec::<(usize, usize)>::new();
        for block in &blocks {
            let offset = self.block_bytes(*block);
            match ranges.last_mut() {
                Some((start, bytes)) if *start + *bytes == offset => {
                    *bytes += self.bytes_per_block;
                }
                _ => ranges.push((offset, self.bytes_per_block)),
            }
        }
        if let Err(error) = self.region.zero(&ranges) {
            state.frontier = previous_frontier;
            state.free.extend(
                blocks
                    .into_iter()
                    .filter(|block| *block < previous_frontier),
            );
            return Err(format!(
                "{} could not clear its blocks: {error}",
                self.region.name()
            ));
        }
        let end = self.block_bytes(state.frontier);
        state.region.note_use(end);
        Ok(blocks)
    }

    /// Hold room for a request that will need `bytes` of blocks, mapping now
    /// what is missing. A device without room refuses here, before the
    /// request starts, and reclaim is asked for the memory. The room stays
    /// the request's until the guard drops.
    pub(crate) fn hold_room(self: &Arc<Self>, bytes: usize) -> Result<ElasticKvRoom, String> {
        let blocks = bytes.div_ceil(self.bytes_per_block).min(self.max_blocks);
        let mut state = self.state.lock();
        self.region.check_open(&state.region)?;
        let hold = state.region.hold(blocks * self.bytes_per_block);
        let needed = self.needed_blocks(&state);
        if let Err(error) = self.map_blocks(&mut state, needed) {
            state.region.end_hold(hold);
            return Err(error);
        }
        Ok(ElasticKvRoom {
            pool: Arc::clone(self),
            hold,
        })
    }

    /// Give blocks back. Their memory stays mapped until a shrink.
    pub fn free(&self, blocks: &[u32]) {
        let mut state = self.state.lock();
        for block in blocks {
            if *block >= state.frontier || !state.free.insert(*block) {
                log::error!(
                    "{} was given back block {block}, which it had not handed out",
                    self.region.name()
                );
            }
        }
        while state
            .frontier
            .checked_sub(1)
            .is_some_and(|top| state.free.remove(&top))
        {
            state.frontier -= 1;
        }
    }

    /// Once per idle window, unmap the tail above what that window used.
    /// Returns the bytes released.
    pub(crate) fn release_idle_tail(&self, now: Instant) -> Result<usize, String> {
        let mut state = self.state.lock();
        let used_end = self.block_bytes(state.frontier);
        let kept = self.kept_bytes(&state);
        self.region
            .release_idle_tail(&mut state.region, now, used_end, kept)
    }

    /// What reclaim could take from this pool now.
    pub(crate) fn trim_candidate(&self, now: Instant) -> Option<KvTrimCandidate> {
        let state = self.state.lock();
        self.region
            .trim_candidate(&state.region, now, self.kept_bytes(&state), |bytes| {
                u64::from(self.blocks_in(bytes))
            })
    }

    /// Unmap down to the largest segment end that holds at most
    /// `target_blocks`, but never below the live blocks and the floor.
    /// Returns the blocks left mapped.
    pub(crate) fn trim_to_blocks(&self, target_blocks: u64) -> Result<u64, String> {
        let mut state = self.state.lock();
        let kept = self.kept_bytes(&state);
        self.region.trim(&mut state.region, kept, |end| {
            u64::from(self.blocks_in(end)) <= target_blocks
        })?;
        let blocks = self.blocks_in(state.region.mapped_bytes());
        state.region.cap_window(self.block_bytes(blocks));
        Ok(u64::from(blocks))
    }

    /// Unmap the whole pool and return its charge. The pool hands out no
    /// block afterwards. A failed release keeps the charge and can be retried.
    ///
    /// # Safety
    /// Nothing may use a block of this pool any more.
    pub unsafe fn release_after_fence(&self) -> Result<(), String> {
        // SAFETY: the caller's contract.
        unsafe { self.region.release(&mut self.state.lock().region) }
    }
}

impl Drop for ElasticKvPool {
    fn drop(&mut self) {
        self.region.abandon(&mut self.state.get_mut().region);
    }
}

/// A pool reclaim can trim, by the ID it gave the planner.
pub(crate) enum TrimmedPool {
    Blocks(Arc<ElasticKvPool>),
    Ranges(Arc<ranges::ElasticRangePool>),
}

impl TrimmedPool {
    /// Trim to `target`, in the unit of the pool's trim offers. Returns what
    /// is left mapped, in the same unit.
    pub(crate) fn trim_to(&self, target: u64) -> Result<u64, String> {
        match self {
            Self::Blocks(pool) => pool.trim_to_blocks(target),
            Self::Ranges(pool) => pool
                .trim_to_bytes(usize::try_from(target).unwrap_or(usize::MAX))
                .map(|bytes| bytes as u64),
        }
    }
}

/// The elastic pools of this process: the KV pools, and the device memory of
/// the replicas that hold all of it in elastic pools.
pub struct ElasticKvPools {
    memory: Arc<MemoryAuthority>,
    pools: Mutex<Vec<Weak<ElasticKvPool>>>,
    replicas: Mutex<Vec<Weak<ElasticReplicaMemory>>>,
    growth_demand: Arc<Mutex<Option<mpsc::Sender<KvGrowthDemand>>>>,
    /// Told whenever a request here ends or a pool gives memory back.
    room_freed: Arc<Notify>,
    next_pool: AtomicU64,
}

impl ElasticKvPools {
    pub(crate) fn new(memory: Arc<MemoryAuthority>) -> Self {
        Self {
            memory,
            pools: Mutex::new(Vec::new()),
            replicas: Mutex::new(Vec::new()),
            growth_demand: Arc::new(Mutex::new(None)),
            room_freed: Arc::new(Notify::new()),
            next_pool: AtomicU64::new(1),
        }
    }

    /// Where pools report a growth the authority refused, so the reclaim
    /// task can free memory for it. Applies to existing and later pools.
    pub fn install_growth_demand(&self, sender: mpsc::Sender<KvGrowthDemand>) {
        *self.growth_demand.lock() = Some(sender);
    }

    fn live(&self) -> Vec<Arc<ElasticKvPool>> {
        let mut pools = self.pools.lock();
        pools.retain(|pool| pool.strong_count() != 0);
        pools.iter().filter_map(Weak::upgrade).collect()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.live().is_empty() && self.live_replicas().is_empty()
    }

    pub(crate) fn find(&self, id: &str) -> Option<TrimmedPool> {
        let blocks = self.live().into_iter().find(|pool| pool.id() == id);
        blocks.map(TrimmedPool::Blocks).or_else(|| {
            self.live_replicas()
                .into_iter()
                .filter_map(|replica| replica.workspace())
                .find(|pool| pool.id() == id)
                .map(TrimmedPool::Ranges)
        })
    }

    /// Whether a pool here holds KV of the model. A refused request of such a
    /// model waits for room. One whose working memory is elastic does not:
    /// a run may also be refused memory part-way, and must not run again.
    pub(crate) fn serves(&self, model_id: u32) -> bool {
        self.live()
            .iter()
            .any(|pool| pool.region.spec.owner.model_id == model_id)
    }

    /// Wait until a request refused for lack of room may find some.
    pub(crate) async fn room_may_be_free(&self) {
        tokio::select! {
            () = self.room_freed.notified() => {}
            () = tokio::time::sleep(ROOM_RECHECK) => {}
        }
    }

    /// Admit the memory a request plans to use where an elastic pool holds
    /// it: KV, and the working memory of its run
    /// ([`ElasticReplicaMemory::hold_run_room`]).
    ///
    /// A backend reports that KV as a runtime-managed claim, which the
    /// memory authority would measure against the device's fixed pool and
    /// reserve beside the bytes the elastic pool maps for the same blocks.
    /// Such a claim leaves the plan here and becomes room held in the pool of
    /// its owner and domain. Returns the rest of the plan and the room, or
    /// `None` when the plan has nothing for a pool.
    ///
    /// Rows of a run's working memory leave the plan also when the replica
    /// has no elastic pools. Its device memory then comes from a pool of a
    /// fixed size, or from a process of its own, which admits it.
    pub(crate) fn hold_request_room(
        &self,
        plan: &MemoryPlan,
    ) -> Result<Option<(MemoryPlan, Vec<ElasticRoom>)>, String> {
        let pools = self.live();
        let pool_of = |claim: &MemoryClaim| {
            let pooled = claim.class == MemoryAllocationClass::KvCache
                && matches!(claim.source, MemoryClaimSource::Runtime { .. });
            pools.iter().find(|pool| {
                let spec = &pool.region.spec;
                pooled && spec.owner == claim.owner && spec.domain == claim.domain
            })
        };
        let run = RunWorkspace::of(plan);
        if run.is_none() && !plan.claims().iter().any(|claim| pool_of(claim).is_some()) {
            return Ok(None);
        }
        let mut rest = MemoryPlan::new();
        let mut room = Vec::<ElasticRoom>::new();
        if let Some(run) = run {
            if let Some(held) = self
                .replica(run.owner)
                .map(|replica| replica.hold_run_room(&run))
                .transpose()?
                .flatten()
            {
                room.push(Box::new(held));
            }
        }
        for claim in plan.claims() {
            if RunWorkspace::is_row(claim) {
                continue;
            }
            match pool_of(claim) {
                Some(pool) if claim.bytes != 0 => {
                    room.push(Box::new(pool.hold_room(claim.bytes)?));
                }
                Some(_) => {}
                None => {
                    rest.push(claim.clone());
                }
            }
        }
        Ok(Some((rest, room)))
    }

    /// What each replica of the model could give back, as
    /// `(replica ID, candidate)`.
    pub(crate) fn trim_candidates(
        &self,
        model_id: u32,
        now: Instant,
    ) -> Vec<(u32, KvTrimCandidate)> {
        let blocks = self
            .live()
            .into_iter()
            .filter(|pool| pool.region.spec.owner.model_id == model_id)
            .filter_map(|pool| {
                pool.trim_candidate(now)
                    .map(|candidate| (pool.region.spec.owner.replica_id, candidate))
            });
        // Only the working memory of a replica is offered. Its weights are
        // in use for as long as it is loaded.
        let ranges = self
            .live_replicas()
            .into_iter()
            .filter(|replica| replica.owner().model_id == model_id)
            .filter_map(|replica| {
                replica
                    .workspace()?
                    .trim_candidate(now)
                    .map(|candidate| (replica.owner().replica_id, candidate))
            });
        blocks.chain(ranges).collect()
    }

    /// Return the tails that stayed unused for their pool's idle time.
    pub(crate) fn release_idle_tails(&self, now: Instant) {
        for pool in self.live() {
            if let Err(error) = pool.release_idle_tail(now) {
                log::warn!("[elastic-kv] idle shrink failed: {error}");
            }
        }
        for replica in self.live_replicas() {
            replica.release_idle_tails(now);
        }
    }

    /// Charge the floor, reserve the address range through `reserve` (which
    /// receives the pool's name and the bytes to reserve), and map the floor.
    fn create(
        &self,
        request: ElasticKvRequest,
        domain: MemoryDomain,
        granularity: usize,
        reserve: impl FnOnce(&str, usize) -> Result<Box<dyn ElasticKvBacking>, String>,
    ) -> Result<Arc<ElasticKvPool>, String> {
        let (virtual_bytes, floor_bytes) = pool_extent(&request.geometry, granularity)?;
        let owner = MemoryOwner::new(request.model_id, request.replica_id);
        let id = format!(
            "elastic-kv:{}:{}:{}:{}",
            request.model_id,
            request.replica_id,
            request.device_id,
            self.next_pool.fetch_add(1, Ordering::Relaxed)
        );
        let spec = RegionSpec {
            noun: "elastic KV pool",
            tag: "elastic-kv",
            id,
            owner,
            domain,
            class: MemoryAllocationClass::KvCache,
            virtual_bytes,
            floor_bytes,
            granularity,
            grows_by_quarter: true,
            rooms_in_use: request.geometry.max_sequences.max(1),
            policy: request.policy,
            before_release: request.before_release,
            growth_demand: Arc::clone(&self.growth_demand),
            room_freed: Arc::clone(&self.room_freed),
        };
        let (region, state) = ElasticRegion::open(&self.memory, spec, reserve)?;
        let pool = Arc::new(ElasticKvPool {
            region,
            bytes_per_block: request.geometry.bytes_per_block,
            max_blocks: request.geometry.max_blocks,
            reserved_blocks: request.geometry.reserved_blocks,
            state: Mutex::new(PoolState {
                region: state,
                free: BTreeSet::new(),
                frontier: 0,
            }),
        });
        self.pools.lock().push(Arc::downgrade(&pool));
        log::info!(
            "[elastic-kv] {} created: {} MiB mapped, up to {} MiB ({} blocks of {} bytes), idle shrink after {}s",
            pool.id(),
            floor_bytes >> 20,
            virtual_bytes >> 20,
            pool.max_blocks,
            pool.bytes_per_block,
            request.policy.shrink_idle.as_secs()
        );
        Ok(pool)
    }

    /// Create a pool on a CUDA device, backed by CUDA virtual memory.
    #[cfg(all(feature = "gpu-device-pool", target_os = "linux"))]
    pub fn create_cuda(&self, request: ElasticKvRequest) -> Result<Arc<ElasticKvPool>, String> {
        let device_id = request.device_id;
        let owner = MemoryOwner::new(request.model_id, request.replica_id);
        let device_pool = self.memory.gpu_device_pool(device_id)?;
        let granularity = vmm::VmmBacking::granularity(&device_pool)?;
        self.create(
            request,
            MemoryDomain::Cuda { device_id },
            granularity,
            |id, virtual_bytes| {
                vmm::VmmBacking::reserve(&device_pool, owner, id, virtual_bytes)
                    .map(|backing| Box::new(backing) as Box<dyn ElasticKvBacking>)
            },
        )
    }

    /// Elastic pools need CUDA virtual memory, which this build does not have.
    #[cfg(not(all(feature = "gpu-device-pool", target_os = "linux")))]
    pub fn create_cuda(&self, request: ElasticKvRequest) -> Result<Arc<ElasticKvPool>, String> {
        let _ = request;
        Err("elastic KV pools need the Linux CUDA build of this runtime".to_string())
    }
}
