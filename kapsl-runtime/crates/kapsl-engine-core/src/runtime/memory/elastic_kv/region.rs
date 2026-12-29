//! The mapped part of an address range, whatever is handed out in it.
//!
//! A region reserves address space for the worst case and maps physical
//! memory behind it from the bottom up. It owns the charge for what is
//! mapped, the segment ends, the growth, the idle window and the room held
//! for requests.
//!
//! What lies in the mapped part is the business of the list on top: the
//! block list of [`super::ElasticKvPool`], or the byte ranges of
//! [`super::ranges::ElasticRangePool`]. The list tells the region how many
//! bytes from the base must stay mapped. It keeps the [`RegionState`] beside
//! its own state, behind one lock, so that nothing is handed out while a
//! tail is unmapped.

use super::{ElasticKvBacking, ElasticKvBeforeRelease, ElasticKvPolicy, MIN_GROWTH_STEP_BYTES};
use crate::runtime::memory::{
    KvGrowthDemand, KvTrimCandidate, MemoryAllocationClass, MemoryAuthority, MemoryClaim,
    MemoryDomain, MemoryLease, MemoryOwner, MemoryPlan,
};
use parking_lot::Mutex;
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use tokio::sync::{mpsc, Notify};

pub(super) fn align_up(bytes: usize, granularity: usize) -> Option<usize> {
    bytes.div_ceil(granularity).checked_mul(granularity)
}

/// Bytes still charged for a tail the backing could not unmap.
#[derive(Debug, Clone, Copy)]
struct PendingCleanup {
    boundary: usize,
    charged_bytes: usize,
}

/// What a region is and whom it belongs to. Fixed for its life.
pub(super) struct RegionSpec {
    /// What errors call the region, before its ID.
    pub(super) noun: &'static str,
    /// The tag of its log lines.
    pub(super) tag: &'static str,
    pub(super) id: String,
    pub(super) owner: MemoryOwner,
    pub(super) domain: MemoryDomain,
    /// The class its bytes are charged as.
    pub(super) class: MemoryAllocationClass,
    /// The address space, a multiple of `granularity`.
    pub(super) virtual_bytes: usize,
    /// Bytes that stay mapped for the life of the region, a multiple of
    /// `granularity`. Zero lets an idle region give everything back.
    pub(super) floor_bytes: usize,
    pub(super) granularity: usize,
    /// Whether a growth maps at least a quarter of what is mapped already.
    /// Otherwise it maps the least step, for memory that is filled once.
    pub(super) grows_by_quarter: bool,
    /// How many of the rooms held for requests are in use at once.
    pub(super) rooms_in_use: usize,
    pub(super) policy: ElasticKvPolicy,
    pub(super) before_release: Option<ElasticKvBeforeRelease>,
    pub(super) growth_demand: Arc<Mutex<Option<mpsc::Sender<KvGrowthDemand>>>>,
    pub(super) room_freed: Arc<Notify>,
}

pub(super) struct ElasticRegion {
    pub(super) spec: RegionSpec,
    /// Address of byte 0. Known at open when the region maps a floor. A
    /// region without one has no address to ask for until its first
    /// segment is mapped, so it is read then ([`Self::base_address`]).
    base_address: OnceLock<usize>,
    backing: Box<dyn ElasticKvBacking>,
}

/// What changes in a region. The list on top keeps it behind its lock.
pub(super) struct RegionState {
    /// The region's own charge; `None` once the region is released.
    lease: Option<MemoryLease>,
    /// Bytes of the charge that are not mapped yet: what the load of a model
    /// reserved, until the load maps it or ends.
    reserved: usize,
    /// End offsets of the mapped segments, ascending. The first is the floor.
    segment_ends: Vec<usize>,
    last_grew: Option<Instant>,
    window_started: Instant,
    /// Highest end of the memory in use since `window_started`.
    window_peak: usize,
    /// The room of each admitted request until it ends: `(hold, bytes)`.
    held: Vec<(u64, usize)>,
    next_hold: u64,
    pending: Option<PendingCleanup>,
    closed: bool,
}

impl RegionState {
    pub(super) fn mapped_bytes(&self) -> usize {
        self.segment_ends.last().copied().unwrap_or(0)
    }

    /// The lowest segment end that keeps the first `bytes` mapped.
    fn segment_end_for(&self, bytes: usize) -> usize {
        self.segment_ends
            .iter()
            .copied()
            .find(|end| *end >= bytes)
            .unwrap_or_else(|| self.mapped_bytes())
    }

    /// Hold `bytes` for a request until [`Self::end_hold`].
    pub(super) fn hold(&mut self, bytes: usize) -> u64 {
        let hold = self.next_hold;
        self.next_hold += 1;
        self.held.push((hold, bytes));
        hold
    }

    pub(super) fn end_hold(&mut self, hold: u64) {
        self.held.retain(|(held, _)| *held != hold);
    }

    /// Memory up to `end` is in use now.
    pub(super) fn note_use(&mut self, end: usize) {
        self.window_peak = self.window_peak.max(end);
    }

    /// The idle window must not count more than `end` as in use.
    pub(super) fn cap_window(&mut self, end: usize) {
        self.window_peak = self.window_peak.min(end);
    }
}

impl ElasticRegion {
    /// Charge the floor, reserve the address range through `reserve` (which
    /// receives the region's ID and the bytes to reserve), and map the floor.
    pub(super) fn open(
        memory: &Arc<MemoryAuthority>,
        spec: RegionSpec,
        reserve: impl FnOnce(&str, usize) -> Result<Box<dyn ElasticKvBacking>, String>,
    ) -> Result<(Self, RegionState), String> {
        let (noun, floor_bytes) = (spec.noun, spec.floor_bytes);
        let mut lease = memory
            .admit(&spec.plan(floor_bytes))
            .map_err(|error| format!("{noun} {} has no room for its floor: {error}", spec.id))?;
        if spec.class == MemoryAllocationClass::TransientWorkspace {
            lease.mark_working_memory();
        }
        let backing = reserve(&spec.id, spec.virtual_bytes)?;
        let floor = if floor_bytes == 0 {
            Ok(())
        } else {
            backing.grow_to(floor_bytes).map_err(|error| error.message)
        };
        // With no floor nothing is mapped yet, and the backing has no address
        // to give before it is.
        let base = floor.and_then(|()| match floor_bytes {
            0 => Ok(None),
            _ => backing.base_address().map(Some),
        });
        let base_address = match base {
            Ok(base_address) => base_address,
            Err(error) => {
                // SAFETY: nothing in this region has been handed out.
                if let Err(release) = unsafe { backing.release() } {
                    log::error!(
                        "{noun} {} could not release its backing after a failed start; its charge stays: {release}",
                        spec.id
                    );
                    std::mem::forget(lease);
                }
                return Err(format!(
                    "{noun} {} could not map its floor: {error}",
                    spec.id
                ));
            }
        };
        lease.commit_capacity();
        let state = RegionState {
            lease: Some(lease),
            reserved: 0,
            segment_ends: vec![floor_bytes],
            last_grew: None,
            window_started: Instant::now(),
            window_peak: 0,
            held: Vec::new(),
            next_hold: 0,
            pending: None,
            closed: false,
        };
        let region = Self {
            spec,
            base_address: base_address.map_or_else(OnceLock::new, OnceLock::from),
            backing,
        };
        Ok((region, state))
    }

    /// The region as errors name it.
    pub(super) fn name(&self) -> String {
        format!("{} {}", self.spec.noun, self.spec.id)
    }

    /// Address of byte 0, fixed for the life of the region. An error while
    /// nothing of a region without a floor has been mapped; it is kept once
    /// read, so that it stays known when the region gives everything back.
    pub(super) fn base_address(&self) -> Result<usize, String> {
        if let Some(address) = self.base_address.get() {
            return Ok(*address);
        }
        let address = self
            .backing
            .base_address()
            .map_err(|error| format!("{} has no address yet: {error}", self.name()))?;
        Ok(*self.base_address.get_or_init(|| address))
    }

    /// Address of byte 0, mapping the first `bytes` of a region that has
    /// nothing mapped yet to have one.
    pub(super) fn base_address_mapped(
        &self,
        state: &mut RegionState,
        bytes: usize,
    ) -> Result<usize, String> {
        if let Ok(address) = self.base_address() {
            return Ok(address);
        }
        self.map_to(state, bytes)?;
        self.base_address()
    }

    pub(super) fn check_open(&self, state: &RegionState) -> Result<(), String> {
        if state.closed {
            return Err(format!("{} is released", self.name()));
        }
        Ok(())
    }

    /// Bytes the admitted requests may use at once.
    ///
    /// The region cannot tell whose memory the list hands out, so the room
    /// of a request counts in full until the request ends, whatever it has
    /// taken of it. Counting only what is left of it would take one
    /// request's memory out of another's room, and a shrink or a new request
    /// would then take memory the other still needs.
    ///
    /// The backend runs at most `rooms_in_use` requests at once and the
    /// others wait for one to end, so the largest rooms cover any of them.
    pub(super) fn held_bytes(&self, state: &RegionState) -> usize {
        let mut rooms = state
            .held
            .iter()
            .map(|(_, bytes)| *bytes)
            .collect::<Vec<_>>();
        rooms.sort_unstable_by(|left, right| right.cmp(left));
        rooms
            .into_iter()
            .take(self.spec.rooms_in_use)
            .fold(0, usize::saturating_add)
    }

    /// Finish an unmap the backing failed earlier, and return its charge.
    fn settle_pending(&self, state: &mut RegionState) -> Result<(), String> {
        let Some(pending) = state.pending else {
            return Ok(());
        };
        // SAFETY: the tail was out of use when the first attempt ran, and
        // nothing above the boundary has been handed out since.
        unsafe { self.backing.release_tail(pending.boundary) }.map_err(|error| {
            format!(
                "{} still holds a tail it could not unmap: {error}",
                self.name()
            )
        })?;
        state.pending = None;
        self.return_charge(state, pending.charged_bytes);
        Ok(())
    }

    fn return_charge(&self, state: &mut RegionState, bytes: usize) {
        let Some(lease) = state.lease.as_mut() else {
            return;
        };
        if let Err(error) = lease.shrink_after_backend_release(&self.spec.plan(bytes)) {
            log::error!(
                "{} released {bytes} bytes but could not return their charge: {error}",
                self.name()
            );
        }
        // Another region on the device may have room now.
        self.spec.room_freed.notify_waiters();
    }

    /// Charge `bytes` that the region will map soon. Growth takes from them
    /// before it charges more, until [`Self::end_reserve`].
    pub(super) fn reserve(&self, state: &mut RegionState, bytes: usize) -> Result<(), String> {
        self.check_open(state)?;
        if bytes == 0 {
            return Ok(());
        }
        state
            .lease
            .as_mut()
            .ok_or_else(|| format!("{} is released", self.name()))?
            .grow(&self.spec.plan(bytes))
            .map_err(|error| format!("{} could not reserve {bytes} bytes: {error}", self.name()))?;
        state.reserved += bytes;
        Ok(())
    }

    /// Return the charge of reserved bytes that were not mapped.
    pub(super) fn end_reserve(&self, state: &mut RegionState) {
        let unused = std::mem::take(&mut state.reserved);
        if unused != 0 {
            self.return_charge(state, unused);
        }
    }

    /// Have at least the first `bytes` mapped. `bytes` lies within the
    /// address space. Returns whether the region grew.
    pub(super) fn map_to(&self, state: &mut RegionState, bytes: usize) -> Result<bool, String> {
        if bytes <= state.mapped_bytes() {
            return Ok(false);
        }
        let least = align_up(bytes, self.spec.granularity)
            .unwrap_or(self.spec.virtual_bytes)
            .min(self.spec.virtual_bytes);
        self.grow(state, least)?;
        Ok(true)
    }

    /// Map up to at least `least_bytes`, which is more than is mapped now,
    /// preferring a whole growth step.
    fn grow(&self, state: &mut RegionState, least_bytes: usize) -> Result<(), String> {
        self.settle_pending(state)?;
        let mapped = state.mapped_bytes();
        let quarter = if self.spec.grows_by_quarter {
            mapped / 4
        } else {
            0
        };
        let step = quarter.max(MIN_GROWTH_STEP_BYTES);
        let preferred = align_up(
            least_bytes.max(mapped.saturating_add(step)),
            self.spec.granularity,
        )
        .unwrap_or(self.spec.virtual_bytes)
        .min(self.spec.virtual_bytes);
        let mut targets = vec![preferred];
        if least_bytes < preferred {
            targets.push(least_bytes);
        }
        let mut failure = String::new();
        let mut refused_by_authority = false;
        for target in targets {
            let delta = target - mapped;
            // What a load reserved is charged already.
            let from_reserve = delta.min(state.reserved);
            let to_charge = delta - from_reserve;
            let lease = state
                .lease
                .as_mut()
                .ok_or_else(|| format!("{} is released", self.name()))?;
            if to_charge != 0 {
                if let Err(error) = lease.grow(&self.spec.plan(to_charge)) {
                    failure = error;
                    refused_by_authority = true;
                    continue;
                }
            }
            match self.backing.grow_to(target) {
                Ok(()) => {
                    lease.commit_capacity();
                    state.reserved -= from_reserve;
                    state.segment_ends.push(target);
                    state.last_grew = Some(Instant::now());
                    return Ok(());
                }
                Err(error) if error.backing_retained => {
                    // The backing may hold the bytes; the charge stays until
                    // the cleanup succeeds.
                    state.reserved -= from_reserve;
                    state.pending = Some(PendingCleanup {
                        boundary: mapped,
                        charged_bytes: delta,
                    });
                    return Err(format!(
                        "{} could not map {delta} bytes: {}",
                        self.name(),
                        error.message
                    ));
                }
                Err(error) => {
                    if to_charge != 0 {
                        self.return_charge(state, to_charge);
                    }
                    failure = error.message;
                    refused_by_authority = false;
                }
            }
        }
        let needed = least_bytes - mapped;
        if refused_by_authority {
            // The authority has no room even for the least this request
            // needs. Ask reclaim for it, so a later request can succeed.
            if let Some(sender) = self.spec.growth_demand.lock().as_ref() {
                let _ = sender.try_send(KvGrowthDemand {
                    model_id: self.spec.owner.model_id,
                    bytes: vec![(self.spec.domain.clone(), needed)],
                });
            }
        }
        Err(format!(
            "{} could not grow by {needed} bytes: {failure}",
            self.name()
        ))
    }

    /// Fill mapped `(offset, bytes)` ranges with zeros.
    pub(super) fn zero(&self, ranges: &[(usize, usize)]) -> Result<(), String> {
        self.backing.zero(ranges)
    }

    /// Unmap down to `target`, a segment end that keeps everything in use
    /// mapped. Returns the bytes released.
    fn release_tail_to(&self, state: &mut RegionState, target: usize) -> Result<usize, String> {
        let mapped = state.mapped_bytes();
        if target >= mapped {
            return Ok(0);
        }
        if let Some(before_release) = &self.spec.before_release {
            before_release()?;
        }
        let released = mapped - target;
        // SAFETY: the list says that nothing it handed out ends above
        // `target`, its lock keeps it from handing out more, the hook above
        // cleared what the backend's host still pointed at, and the backing
        // waits for the device's queued work before it unmaps.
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
                    "{} could not unmap {released} bytes: {error}",
                    self.name()
                ))
            }
        }
    }

    /// Once per idle window, unmap the tail above what that window used.
    /// Memory is in use up to `used_end`, and the first `kept` bytes, no
    /// fewer than those, stay mapped. Returns the bytes released.
    pub(super) fn release_idle_tail(
        &self,
        state: &mut RegionState,
        now: Instant,
        used_end: usize,
        kept: usize,
    ) -> Result<usize, String> {
        let idle = self.spec.policy.shrink_idle;
        if state.closed || now.saturating_duration_since(state.window_started) < idle {
            return Ok(0);
        }
        let peak_end = state.window_peak;
        state.window_started = now;
        state.window_peak = used_end;
        self.settle_pending(state)?;
        let target = state.segment_end_for(peak_end.max(kept));
        let released = self.release_tail_to(state, target)?;
        if released != 0 {
            log::info!(
                "[{}] {} returned {} MiB left unused for {}s; {} MiB mapped",
                self.spec.tag,
                self.spec.id,
                released >> 20,
                idle.as_secs(),
                state.mapped_bytes() >> 20
            );
        }
        Ok(released)
    }

    /// What reclaim could take now, when the first `kept` bytes stay mapped.
    /// `units` turns mapped bytes into the units the list is trimmed in.
    pub(super) fn trim_candidate(
        &self,
        state: &RegionState,
        now: Instant,
        kept: usize,
        units: impl Fn(usize) -> u64,
    ) -> Option<KvTrimCandidate> {
        if state.closed || state.pending.is_some() {
            return None;
        }
        let mapped = state.mapped_bytes();
        let floor = state.segment_end_for(kept);
        (floor < mapped).then(|| KvTrimCandidate {
            participant_id: self.spec.id.clone(),
            current_block_count: units(mapped),
            target_block_count: units(floor),
            alignment_blocks: 1,
            grew_ago: state
                .last_grew
                .map(|grew| now.saturating_duration_since(grew)),
            bytes: vec![(self.spec.domain.clone(), mapped - floor)],
        })
    }

    /// Unmap down to the largest segment end that `fits` the target, but
    /// never into the first `kept` bytes.
    pub(super) fn trim(
        &self,
        state: &mut RegionState,
        kept: usize,
        fits: impl Fn(usize) -> bool,
    ) -> Result<(), String> {
        self.check_open(state)?;
        self.settle_pending(state)?;
        let floor = state.segment_end_for(kept);
        let target = state
            .segment_ends
            .iter()
            .copied()
            .rfind(|end| *end > floor && fits(*end))
            .unwrap_or(floor);
        let released = self.release_tail_to(state, target)?;
        log::info!(
            "[{}] {} gave {} MiB to reclaim; {} MiB mapped",
            self.spec.tag,
            self.spec.id,
            released >> 20,
            state.mapped_bytes() >> 20
        );
        Ok(())
    }

    /// Unmap everything and return the charge. A failed release keeps the
    /// charge and can be retried; the region is closed either way.
    ///
    /// # Safety
    /// Nothing may use the region any more.
    pub(super) unsafe fn release(&self, state: &mut RegionState) -> Result<(), String> {
        state.closed = true;
        self.end_reserve(state);
        if state.lease.is_none() {
            return Ok(());
        }
        // SAFETY: the caller's contract.
        unsafe { self.backing.release() }?;
        state.segment_ends.clear();
        state.pending = None;
        // Dropping the lease returns everything the region was charged.
        state.lease = None;
        Ok(())
    }

    /// The list goes away. Memory it did not release stays accounted, as the
    /// backing may still be mapped.
    pub(super) fn abandon(&self, state: &mut RegionState) {
        if let Some(lease) = state.lease.take() {
            log::error!(
                "{} was dropped before its memory was released; its charge stays",
                self.name()
            );
            std::mem::forget(lease);
        }
    }
}

impl RegionSpec {
    fn plan(&self, bytes: usize) -> MemoryPlan {
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::external(
            self.domain.clone(),
            self.owner,
            self.class,
            self.id.clone(),
            bytes,
        ));
        plan
    }
}
