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
//!   held before it starts, so a device without room refuses the request
//!   instead of failing it part-way.
//!
//! The pool knows nothing about the backend that uses it. The backend's host
//! gives it the block geometry and, optionally, a hook that runs before
//! memory is unmapped.

#![cfg_attr(
    not(all(feature = "gpu-device-pool", target_os = "linux")),
    allow(dead_code)
)]

use crate::runtime::memory::{
    KvGrowthDemand, KvServing, KvTrimCandidate, MemoryAllocationClass, MemoryAuthority,
    MemoryClaim, MemoryClaimSource, MemoryDomain, MemoryLease, MemoryOwner, MemoryPlan,
};
use kapsl_core::loader::Manifest;
use parking_lot::Mutex;
use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[cfg(test)]
mod tests;
#[cfg(all(feature = "gpu-device-pool", target_os = "linux"))]
mod vmm;

/// Default time a mapped tail stays unused before the pool returns it; the
/// same default as the KV coordinator's `shrink_idle_seconds`.
pub const DEFAULT_ELASTIC_KV_SHRINK_IDLE: Duration = Duration::from_secs(60);
const MAX_SHRINK_IDLE_SECONDS: u64 = 3600;
/// A pool grows by at least this much, so a long generation does not map a
/// new segment every few tokens.
const MIN_GROWTH_STEP_BYTES: usize = 64 << 20;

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

/// Where the elastic-KV switch of a model was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElasticKvSource {
    /// `metadata.serving.kv.live_resize`, the engine's own key.
    Engine,
    /// `metadata.serving.<backend>.live_resize`, as 0.3.2 packages write it.
    BackendSection,
}

impl ElasticKvPolicy {
    /// The policy of `manifest` for a pool of this kind: read from
    /// `metadata.serving.kv.live_resize`, or from the 0.3.2 spelling
    /// `metadata.serving.<backend>.live_resize`. `None` when the switch is
    /// absent or off. A package that sets both is refused.
    ///
    /// A pool of this kind maps memory when a sequence needs it, so of the
    /// switch's thresholds only `shrink_idle_seconds` applies to it.
    pub fn from_manifest(manifest: &Manifest, backend: &str) -> Result<Option<Self>, String> {
        Ok(Self::read(manifest, backend)?.map(|(policy, _)| policy))
    }

    /// [`Self::from_manifest`], with the key the switch was read from.
    pub fn read(
        manifest: &Manifest,
        backend: &str,
    ) -> Result<Option<(Self, ElasticKvSource)>, String> {
        let engine = KvServing::declared(manifest)?;
        let backend_section = Self::from_backend_section(manifest, backend)?;
        match (engine, backend_section) {
            (Some(_), Some(_)) => Err(format!(
                "metadata.serving.kv.live_resize and metadata.serving.{backend}.live_resize are \
                 both set; keep metadata.serving.kv.live_resize"
            )),
            (Some(kv), None) => Ok(kv.live_resize.map(|live_resize| {
                let policy = Self {
                    shrink_idle: live_resize.shrink_idle,
                };
                (policy, ElasticKvSource::Engine)
            })),
            (None, Some(policy)) => {
                Ok(policy.map(|policy| (policy, ElasticKvSource::BackendSection)))
            }
            (None, None) => Ok(None),
        }
    }

    /// Read `metadata.serving.<backend>.live_resize` for a backend that has
    /// no other serving setting: `true`, `false`, or an object with `enabled`
    /// and `shrink_idle_seconds`. The outer `None` when the key is absent,
    /// the inner one when the switch is off.
    fn from_backend_section(
        manifest: &Manifest,
        backend: &str,
    ) -> Result<Option<Option<Self>>, String> {
        let Some(settings) = manifest
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.get("serving"))
            .and_then(|serving| serving.get(backend))
        else {
            return Ok(None);
        };
        let path = format!("metadata.serving.{backend}");
        let settings = settings
            .as_mapping()
            .ok_or_else(|| format!("{path} must be an object"))?;
        let mut policy = None;
        for (key, value) in settings {
            let key = key
                .as_str()
                .ok_or_else(|| format!("{path} keys must be strings"))?;
            if key != "live_resize" {
                return Err(format!(
                    "{path}.{key} is not supported; expected live_resize"
                ));
            }
            policy = Some(Self::parse(value, &format!("{path}.live_resize"))?);
        }
        Ok(policy)
    }

    fn parse(raw: &serde_yaml::Value, path: &str) -> Result<Option<Self>, String> {
        let mut policy = Self::default();
        if let Some(enabled) = raw.as_bool() {
            return Ok(enabled.then_some(policy));
        }
        let object = raw
            .as_mapping()
            .ok_or_else(|| format!("{path} must be a boolean or an object"))?;
        let mut enabled = true;
        for (key, value) in object {
            let key = key
                .as_str()
                .ok_or_else(|| format!("{path} keys must be strings"))?;
            let field = format!("{path}.{key}");
            match key {
                "enabled" => {
                    enabled = value
                        .as_bool()
                        .ok_or_else(|| format!("{field} must be a boolean"))?;
                }
                "shrink_idle_seconds" => {
                    let seconds = value
                        .as_u64()
                        .filter(|seconds| *seconds > 0)
                        .ok_or_else(|| format!("{field} must be a positive integer"))?;
                    if seconds > MAX_SHRINK_IDLE_SECONDS {
                        return Err(format!("{field} must not exceed {MAX_SHRINK_IDLE_SECONDS}"));
                    }
                    policy.shrink_idle = Duration::from_secs(seconds);
                }
                _ => {
                    return Err(format!(
                        "{field} is not supported; expected enabled or shrink_idle_seconds"
                    ));
                }
            }
        }
        if !enabled && object.len() != 1 {
            return Err(format!(
                "{path} cannot configure shrink_idle_seconds when enabled is false"
            ));
        }
        Ok(enabled.then_some(policy))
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

/// Bytes still charged for a tail the backing could not unmap.
#[derive(Debug, Clone, Copy)]
struct PendingCleanup {
    boundary: usize,
    charged_bytes: usize,
}

struct PoolState {
    /// The pool's own charge; `None` once the pool is released.
    lease: Option<MemoryLease>,
    /// End offsets of the mapped segments, ascending. The first is the floor.
    segment_ends: Vec<usize>,
    /// Free block IDs below `frontier`.
    free: BTreeSet<u32>,
    /// One past the highest live block ID.
    frontier: u32,
    last_grew: Option<Instant>,
    window_started: Instant,
    /// Highest `frontier` since `window_started`.
    window_peak: u32,
    /// Room held for admitted requests, oldest first: `(hold, blocks the
    /// request has not taken yet)`.
    held: VecDeque<(u64, u32)>,
    next_hold: u64,
    pending: Option<PendingCleanup>,
    closed: bool,
}

impl PoolState {
    fn mapped_bytes(&self) -> usize {
        self.segment_ends.last().copied().unwrap_or(0)
    }

    fn live_blocks(&self) -> usize {
        (self.frontier as usize).saturating_sub(self.free.len())
    }

    fn held_blocks(&self) -> usize {
        self.held.iter().map(|(_, blocks)| *blocks as usize).sum()
    }

    /// Blocks just handed out come out of the room held for requests. The
    /// pool cannot tell whose blocks they are, so the oldest hold gives
    /// first; the total stays right, and every hold ends with its request.
    fn take_held(&mut self, mut blocks: usize) {
        for (_, held) in self.held.iter_mut() {
            let taken = blocks.min(*held as usize);
            *held -= taken as u32;
            blocks -= taken;
            if blocks == 0 {
                break;
            }
        }
    }
}

/// Room an admitted request holds in a pool until it ends: blocks that stay
/// mapped for it, whatever shrinks the pool meanwhile.
pub(crate) struct ElasticKvRoom {
    pool: Arc<ElasticKvPool>,
    hold: u64,
}

impl Drop for ElasticKvRoom {
    fn drop(&mut self) {
        self.pool
            .state
            .lock()
            .held
            .retain(|(hold, _)| *hold != self.hold);
    }
}

/// An elastic KV block pool of one model replica on one device.
pub struct ElasticKvPool {
    id: String,
    owner: MemoryOwner,
    domain: MemoryDomain,
    bytes_per_block: usize,
    max_blocks: usize,
    virtual_bytes: usize,
    granularity: usize,
    base_address: usize,
    policy: ElasticKvPolicy,
    backing: Box<dyn ElasticKvBacking>,
    before_release: Option<ElasticKvBeforeRelease>,
    growth_demand: Arc<Mutex<Option<mpsc::Sender<KvGrowthDemand>>>>,
    state: Mutex<PoolState>,
}

fn align_up(bytes: usize, granularity: usize) -> Option<usize> {
    bytes.div_ceil(granularity).checked_mul(granularity)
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
        &self.id
    }

    /// Device address of block 0. Block `n` starts `n * bytes_per_block`
    /// above it, mapped or not.
    pub fn base_address(&self) -> usize {
        self.base_address
    }

    pub fn max_blocks(&self) -> usize {
        self.max_blocks
    }

    /// Bytes mapped now.
    pub fn mapped_bytes(&self) -> usize {
        self.state.lock().mapped_bytes()
    }

    fn plan(&self, bytes: usize) -> MemoryPlan {
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::external(
            self.domain.clone(),
            self.owner,
            MemoryAllocationClass::KvCache,
            self.id.clone(),
            bytes,
        ));
        plan
    }

    /// Whole blocks that fit below `bytes`.
    fn blocks_in(&self, bytes: usize) -> u32 {
        (bytes / self.bytes_per_block).min(self.max_blocks) as u32
    }

    fn block_bytes(&self, blocks: u32) -> usize {
        blocks as usize * self.bytes_per_block
    }

    /// The lowest segment end a shrink may reach: live blocks, the room
    /// held for requests and the floor stay mapped.
    fn shrink_floor(&self, state: &PoolState) -> usize {
        let kept_blocks = state
            .live_blocks()
            .saturating_add(state.held_blocks())
            .max(state.frontier as usize);
        let live_end = kept_blocks.saturating_mul(self.bytes_per_block);
        state
            .segment_ends
            .iter()
            .copied()
            .find(|end| *end >= live_end)
            .unwrap_or_else(|| state.mapped_bytes())
    }

    /// Finish an unmap the backing failed earlier, and return its charge.
    fn settle_pending(&self, state: &mut PoolState) -> Result<(), String> {
        let Some(pending) = state.pending else {
            return Ok(());
        };
        // SAFETY: the tail was out of use when the first attempt ran, and no
        // block above the boundary has been handed out since.
        unsafe { self.backing.release_tail(pending.boundary) }.map_err(|error| {
            format!(
                "elastic KV pool {} still holds a tail it could not unmap: {error}",
                self.id
            )
        })?;
        state.pending = None;
        self.return_charge(state, pending.charged_bytes);
        Ok(())
    }

    fn return_charge(&self, state: &mut PoolState, bytes: usize) {
        let Some(lease) = state.lease.as_mut() else {
            return;
        };
        if let Err(error) = lease.shrink_after_external_release(&self.plan(bytes)) {
            log::error!(
                "elastic KV pool {} released {bytes} bytes but could not return their charge: {error}",
                self.id
            );
        }
    }

    /// Map up to at least `least_bytes`, preferring a whole growth step.
    fn grow(&self, state: &mut PoolState, least_bytes: usize) -> Result<(), String> {
        self.settle_pending(state)?;
        let mapped = state.mapped_bytes();
        if least_bytes <= mapped {
            return Ok(());
        }
        let step = (mapped / 4).max(MIN_GROWTH_STEP_BYTES);
        let preferred = align_up(
            least_bytes.max(mapped.saturating_add(step)),
            self.granularity,
        )
        .unwrap_or(self.virtual_bytes)
        .min(self.virtual_bytes);
        let mut targets = vec![preferred];
        if least_bytes < preferred {
            targets.push(least_bytes);
        }
        let mut failure = String::new();
        let mut refused_by_authority = false;
        for target in targets {
            let delta = target - mapped;
            let lease = state
                .lease
                .as_mut()
                .ok_or_else(|| format!("elastic KV pool {} is released", self.id))?;
            if let Err(error) = lease.grow(&self.plan(delta)) {
                failure = error;
                refused_by_authority = true;
                continue;
            }
            match self.backing.grow_to(target) {
                Ok(()) => {
                    lease.commit_capacity();
                    state.segment_ends.push(target);
                    state.last_grew = Some(Instant::now());
                    log::info!(
                        "[elastic-kv] {} grew to {} MiB ({} blocks)",
                        self.id,
                        target >> 20,
                        self.blocks_in(target)
                    );
                    return Ok(());
                }
                Err(error) if error.backing_retained => {
                    // The backing may hold the bytes; the charge stays until
                    // the cleanup succeeds.
                    state.pending = Some(PendingCleanup {
                        boundary: mapped,
                        charged_bytes: delta,
                    });
                    return Err(format!(
                        "elastic KV pool {} could not map {delta} bytes: {}",
                        self.id, error.message
                    ));
                }
                Err(error) => {
                    self.return_charge(state, delta);
                    failure = error.message;
                    refused_by_authority = false;
                }
            }
        }
        let needed = least_bytes - mapped;
        if refused_by_authority {
            // The authority has no room even for the least this request
            // needs. Ask reclaim for it, so a later request can succeed.
            if let Some(sender) = self.growth_demand.lock().as_ref() {
                let _ = sender.try_send(KvGrowthDemand {
                    model_id: self.owner.model_id,
                    bytes: vec![(self.domain.clone(), needed)],
                });
            }
        }
        Err(format!(
            "elastic KV pool {} could not grow by {needed} bytes: {failure}",
            self.id
        ))
    }

    /// Unmap down to `target`, a segment end at or above the shrink floor.
    /// Returns the bytes released.
    fn release_tail_to(&self, state: &mut PoolState, target: usize) -> Result<usize, String> {
        let mapped = state.mapped_bytes();
        if target >= mapped {
            return Ok(0);
        }
        if let Some(before_release) = &self.before_release {
            before_release()?;
        }
        let released = mapped - target;
        // SAFETY: every live block ends at or below `target`, the state lock
        // keeps new blocks from being handed out, the hook above cleared what
        // the backend's host still pointed at, and the backing waits for the
        // device's queued work before it unmaps.
        let result = unsafe { self.backing.release_tail(target) };
        // Either way the tail is no longer usable.
        state.segment_ends.retain(|end| *end <= target);
        match result {
            Ok(()) => {
                self.return_charge(state, released);
                Ok(released)
            }
            Err(error) => {
                state.pending = Some(PendingCleanup {
                    boundary: target,
                    charged_bytes: released,
                });
                Err(format!(
                    "elastic KV pool {} could not unmap {released} bytes: {error}",
                    self.id
                ))
            }
        }
    }

    /// Take `count` zero-filled blocks, lowest IDs first, mapping more memory
    /// if they do not fit. Takes none when it cannot take all.
    pub fn allocate(&self, count: usize) -> Result<Vec<u32>, String> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut state = self.state.lock();
        if state.closed {
            return Err(format!("elastic KV pool {} is released", self.id));
        }
        let from_frontier = count.saturating_sub(state.free.len());
        let needed_blocks = (state.frontier as usize).saturating_add(from_frontier);
        if needed_blocks > self.max_blocks {
            return Err(format!(
                "elastic KV pool {} is exhausted: {count} more blocks exceed its {} blocks",
                self.id, self.max_blocks
            ));
        }
        if needed_blocks > self.blocks_in(state.mapped_bytes()) as usize {
            let least = align_up(needed_blocks * self.bytes_per_block, self.granularity)
                .unwrap_or(self.virtual_bytes)
                .min(self.virtual_bytes);
            self.grow(&mut state, least)?;
        }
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
        if let Err(error) = self.backing.zero(&ranges) {
            state.frontier = previous_frontier;
            state.free.extend(
                blocks
                    .into_iter()
                    .filter(|block| *block < previous_frontier),
            );
            return Err(format!(
                "elastic KV pool {} could not clear its blocks: {error}",
                self.id
            ));
        }
        state.window_peak = state.window_peak.max(state.frontier);
        state.take_held(count);
        Ok(blocks)
    }

    /// Hold room for a request that will need `bytes` of blocks, mapping now
    /// what is missing. A device without room refuses here, before the
    /// request starts, and reclaim is asked for the memory. The room stays
    /// the request's until it takes the blocks or the guard drops.
    pub(crate) fn hold_room(self: &Arc<Self>, bytes: usize) -> Result<ElasticKvRoom, String> {
        let blocks = bytes.div_ceil(self.bytes_per_block).min(self.max_blocks);
        let mut state = self.state.lock();
        if state.closed {
            return Err(format!("elastic KV pool {} is released", self.id));
        }
        // More requests than sequence slots may be admitted at once; the
        // ones that wait for a slot cannot all have room, and need none
        // until a sequence ends.
        let wanted = state
            .live_blocks()
            .saturating_add(state.held_blocks())
            .saturating_add(blocks)
            .min(self.max_blocks);
        if wanted > self.blocks_in(state.mapped_bytes()) as usize {
            let least = align_up(wanted * self.bytes_per_block, self.granularity)
                .unwrap_or(self.virtual_bytes)
                .min(self.virtual_bytes);
            self.grow(&mut state, least)?;
        }
        let hold = state.next_hold;
        state.next_hold += 1;
        state.held.push_back((hold, blocks as u32));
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
                    "elastic KV pool {} was given back block {block}, which it had not handed out",
                    self.id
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
        if state.closed
            || now.saturating_duration_since(state.window_started) < self.policy.shrink_idle
        {
            return Ok(0);
        }
        let peak_end = self.block_bytes(state.window_peak);
        state.window_started = now;
        state.window_peak = state.frontier;
        self.settle_pending(&mut state)?;
        let target = state
            .segment_ends
            .iter()
            .copied()
            .find(|end| *end >= peak_end)
            .unwrap_or_else(|| state.mapped_bytes())
            .max(self.shrink_floor(&state));
        let released = self.release_tail_to(&mut state, target)?;
        if released != 0 {
            log::info!(
                "[elastic-kv] {} returned {} MiB left unused for {}s; {} MiB mapped",
                self.id,
                released >> 20,
                self.policy.shrink_idle.as_secs(),
                state.mapped_bytes() >> 20
            );
        }
        Ok(released)
    }

    /// What reclaim could take from this pool now.
    pub(crate) fn trim_candidate(&self, now: Instant) -> Option<KvTrimCandidate> {
        let state = self.state.lock();
        if state.closed || state.pending.is_some() {
            return None;
        }
        let mapped = state.mapped_bytes();
        let floor = self.shrink_floor(&state);
        (floor < mapped).then(|| KvTrimCandidate {
            participant_id: self.id.clone(),
            current_block_count: u64::from(self.blocks_in(mapped)),
            target_block_count: u64::from(self.blocks_in(floor)),
            alignment_blocks: 1,
            grew_ago: state
                .last_grew
                .map(|grew| now.saturating_duration_since(grew)),
            bytes: vec![(self.domain.clone(), mapped - floor)],
        })
    }

    /// Unmap down to the largest segment end that holds at most
    /// `target_blocks`, but never below the live blocks and the floor.
    /// Returns the blocks left mapped.
    pub(crate) fn trim_to_blocks(&self, target_blocks: u64) -> Result<u64, String> {
        let mut state = self.state.lock();
        if state.closed {
            return Err(format!("elastic KV pool {} is released", self.id));
        }
        self.settle_pending(&mut state)?;
        let floor = self.shrink_floor(&state);
        let target = state
            .segment_ends
            .iter()
            .copied()
            .rfind(|end| *end > floor && u64::from(self.blocks_in(*end)) <= target_blocks)
            .unwrap_or(floor);
        let released = self.release_tail_to(&mut state, target)?;
        let mapped = state.mapped_bytes();
        // The idle window must not count what was just given up as in use.
        state.window_peak = state.window_peak.min(self.blocks_in(mapped));
        log::info!(
            "[elastic-kv] {} gave {} MiB to reclaim; {} MiB mapped",
            self.id,
            released >> 20,
            mapped >> 20
        );
        Ok(u64::from(self.blocks_in(mapped)))
    }

    /// Unmap the whole pool and return its charge. The pool hands out no
    /// block afterwards. A failed release keeps the charge and can be retried.
    ///
    /// # Safety
    /// Nothing may use a block of this pool any more.
    pub unsafe fn release_after_fence(&self) -> Result<(), String> {
        let mut state = self.state.lock();
        state.closed = true;
        if state.lease.is_none() {
            return Ok(());
        }
        // SAFETY: the caller's contract.
        unsafe { self.backing.release() }?;
        state.segment_ends.clear();
        state.pending = None;
        // Dropping the lease returns everything the pool was charged.
        state.lease = None;
        Ok(())
    }
}

impl Drop for ElasticKvPool {
    fn drop(&mut self) {
        if let Some(lease) = self.state.get_mut().lease.take() {
            log::error!(
                "elastic KV pool {} was dropped before its memory was released; its charge stays",
                self.id
            );
            // The backing may still be mapped, so the bytes stay accounted.
            std::mem::forget(lease);
        }
    }
}

/// The elastic KV pools of this process.
pub struct ElasticKvPools {
    memory: Arc<MemoryAuthority>,
    pools: Mutex<Vec<Weak<ElasticKvPool>>>,
    growth_demand: Arc<Mutex<Option<mpsc::Sender<KvGrowthDemand>>>>,
    next_pool: AtomicU64,
}

impl ElasticKvPools {
    pub(crate) fn new(memory: Arc<MemoryAuthority>) -> Self {
        Self {
            memory,
            pools: Mutex::new(Vec::new()),
            growth_demand: Arc::new(Mutex::new(None)),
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
        self.live().is_empty()
    }

    pub(crate) fn find(&self, id: &str) -> Option<Arc<ElasticKvPool>> {
        self.live().into_iter().find(|pool| pool.id == id)
    }

    /// Admit the KV a request plans to use where an elastic pool holds it.
    ///
    /// A backend reports that KV as a runtime-managed claim, which the
    /// memory authority would measure against the device's fixed pool and
    /// reserve beside the bytes the elastic pool maps for the same blocks.
    /// Such a claim leaves the plan here and becomes room held in the pool of
    /// its owner and domain. Returns the rest of the plan and the room, or
    /// `None` when no claim of the plan belongs to a pool.
    pub(crate) fn hold_request_room(
        &self,
        plan: &MemoryPlan,
    ) -> Result<Option<(MemoryPlan, Vec<ElasticKvRoom>)>, String> {
        let pools = self.live();
        if pools.is_empty() {
            return Ok(None);
        }
        let pool_of = |claim: &MemoryClaim| {
            let pooled = claim.class == MemoryAllocationClass::KvCache
                && matches!(claim.source, MemoryClaimSource::Runtime { .. });
            pools
                .iter()
                .find(|pool| pooled && pool.owner == claim.owner && pool.domain == claim.domain)
        };
        if !plan.claims().iter().any(|claim| pool_of(claim).is_some()) {
            return Ok(None);
        }
        let mut rest = MemoryPlan::new();
        let mut room = Vec::new();
        for claim in plan.claims() {
            match pool_of(claim) {
                Some(pool) if claim.bytes != 0 => room.push(pool.hold_room(claim.bytes)?),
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
        self.live()
            .into_iter()
            .filter(|pool| pool.owner.model_id == model_id)
            .filter_map(|pool| {
                pool.trim_candidate(now)
                    .map(|candidate| (pool.owner.replica_id, candidate))
            })
            .collect()
    }

    /// Return the tails that stayed unused for their pool's idle time.
    pub(crate) fn release_idle_tails(&self, now: Instant) {
        for pool in self.live() {
            if let Err(error) = pool.release_idle_tail(now) {
                log::warn!("[elastic-kv] idle shrink failed: {error}");
            }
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
        let mut floor = MemoryPlan::new();
        floor.push(MemoryClaim::external(
            domain.clone(),
            owner,
            MemoryAllocationClass::KvCache,
            id.clone(),
            floor_bytes,
        ));
        let mut lease = self
            .memory
            .admit(&floor)
            .map_err(|error| format!("elastic KV pool {id} has no room for its floor: {error}"))?;
        let backing = reserve(&id, virtual_bytes)?;
        let mapped = backing
            .grow_to(floor_bytes)
            .map_err(|error| error.message)
            .and_then(|()| backing.base_address());
        let base_address = match mapped {
            Ok(base_address) => base_address,
            Err(error) => {
                // SAFETY: no block of this pool has been handed out.
                if let Err(release) = unsafe { backing.release() } {
                    log::error!(
                        "elastic KV pool {id} could not release its backing after a failed start; its charge stays: {release}"
                    );
                    std::mem::forget(lease);
                }
                return Err(format!(
                    "elastic KV pool {id} could not map its floor: {error}"
                ));
            }
        };
        lease.commit_capacity();
        let pool = Arc::new(ElasticKvPool {
            id,
            owner,
            domain,
            bytes_per_block: request.geometry.bytes_per_block,
            max_blocks: request.geometry.max_blocks,
            virtual_bytes,
            granularity,
            base_address,
            policy: request.policy,
            backing,
            before_release: request.before_release,
            growth_demand: Arc::clone(&self.growth_demand),
            state: Mutex::new(PoolState {
                lease: Some(lease),
                segment_ends: vec![floor_bytes],
                free: BTreeSet::new(),
                frontier: 0,
                last_grew: None,
                window_started: Instant::now(),
                window_peak: 0,
                held: VecDeque::new(),
                next_hold: 0,
                pending: None,
                closed: false,
            }),
        });
        self.pools.lock().push(Arc::downgrade(&pool));
        log::info!(
            "[elastic-kv] {} created: {} MiB mapped, up to {} MiB ({} blocks of {} bytes), idle shrink after {}s",
            pool.id,
            floor_bytes >> 20,
            virtual_bytes >> 20,
            pool.max_blocks,
            pool.bytes_per_block,
            pool.policy.shrink_idle.as_secs()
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
