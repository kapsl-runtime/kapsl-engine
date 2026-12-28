//! Byte ranges of any size in an elastic region.
//!
//! The block list next door serves a backend that addresses its memory as
//! fixed-size blocks. A backend that asks for allocations of its own sizes
//! gets them here: each at the lowest address with room for it, so that live
//! memory stays packed at the bottom and the top of the region falls free.

use super::region::{align_up, ElasticRegion, RegionSpec, RegionState};
use super::{ElasticKvBacking, ElasticKvPolicy, ElasticKvPools};
use crate::runtime::memory::{KvTrimCandidate, MemoryAllocationClass, MemoryDomain, MemoryOwner};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

#[cfg(test)]
mod tests;

/// One pool of byte ranges to create.
pub(crate) struct ElasticRangeRequest {
    pub(crate) device_id: usize,
    pub(crate) model_id: u32,
    pub(crate) replica_id: u32,
    /// The class the mapped bytes are charged as.
    pub(crate) class: MemoryAllocationClass,
    /// The most the pool may ever map. It reserves address space for it.
    pub(crate) max_bytes: usize,
    /// Bytes that stay mapped for the life of the pool. May be zero.
    pub(crate) floor_bytes: usize,
    /// Whether a growth maps at least a quarter of what is mapped already.
    pub(crate) grows_by_quarter: bool,
    /// The most requests the backend runs at once.
    pub(crate) max_runs: usize,
    pub(crate) policy: ElasticKvPolicy,
}

/// Which offsets are handed out.
#[derive(Default)]
struct RangeList {
    /// Bytes of each live range by its offset.
    live: BTreeMap<usize, usize>,
    /// Bytes of each hole between live ranges by its offset. Holes never
    /// touch each other or `end`.
    holes: BTreeMap<usize, usize>,
    /// Where the highest live range ends.
    end: usize,
}

impl RangeList {
    /// The lowest offset with room for `bytes` whose address, counted from
    /// `base`, is a multiple of `alignment`. It may lie at or above `end`.
    fn place(&self, base: usize, bytes: usize, alignment: usize) -> Option<usize> {
        let aligned = |offset: usize| {
            align_up(base.checked_add(offset)?, alignment).map(|address| address - base)
        };
        self.holes
            .iter()
            .find_map(|(hole, length)| {
                let offset = aligned(*hole)?;
                (offset.checked_add(bytes)? <= hole + length).then_some(offset)
            })
            .or_else(|| aligned(self.end))
    }

    /// Hand out `bytes` at `offset`, a place [`Self::place`] found.
    fn take(&mut self, offset: usize, bytes: usize) {
        let stop = offset + bytes;
        if offset >= self.end {
            if offset > self.end {
                self.holes.insert(self.end, offset - self.end);
            }
            self.end = stop;
        } else if let Some((hole, length)) = self.hole_before(offset + 1) {
            self.holes.remove(&hole);
            if offset > hole {
                self.holes.insert(hole, offset - hole);
            }
            if hole + length > stop {
                self.holes.insert(stop, hole + length - stop);
            }
        }
        self.live.insert(offset, bytes);
    }

    /// Take back the live range at `offset`. Returns its bytes.
    fn give_back(&mut self, offset: usize) -> Option<usize> {
        let bytes = self.live.remove(&offset)?;
        let (mut start, mut stop) = (offset, offset + bytes);
        if let Some((hole, length)) = self.hole_before(offset) {
            if hole + length == offset {
                self.holes.remove(&hole);
                start = hole;
            }
        }
        if let Some(length) = self.holes.remove(&stop) {
            stop += length;
        }
        if stop == self.end {
            self.end = start;
        } else {
            self.holes.insert(start, stop - start);
        }
        Some(bytes)
    }

    /// The highest hole that starts below `offset`.
    fn hole_before(&self, offset: usize) -> Option<(usize, usize)> {
        self.holes
            .range(..offset)
            .next_back()
            .map(|(hole, length)| (*hole, *length))
    }
}

struct RangeState {
    region: RegionState,
    list: RangeList,
}

/// Room an admitted request holds in a pool until it ends.
pub(crate) struct ElasticRangeRoom {
    pool: Arc<ElasticRangePool>,
    hold: u64,
}

impl Drop for ElasticRangeRoom {
    fn drop(&mut self) {
        self.pool.state.lock().region.end_hold(self.hold);
        self.pool.region.spec.room_freed.notify_waiters();
    }
}

/// An elastic pool of byte ranges of one model replica on one device.
pub(crate) struct ElasticRangePool {
    region: ElasticRegion,
    max_bytes: usize,
    state: Mutex<RangeState>,
}

impl ElasticRangePool {
    /// The name reclaim uses for this pool.
    pub(crate) fn id(&self) -> &str {
        &self.region.spec.id
    }

    /// Bytes mapped now.
    pub(crate) fn mapped_bytes(&self) -> usize {
        self.state.lock().region.mapped_bytes()
    }

    /// Bytes from the base a shrink must leave mapped.
    fn kept_bytes(&self, state: &RangeState) -> usize {
        self.region
            .held_bytes(&state.region)
            .min(self.max_bytes)
            .max(state.list.end)
    }

    /// Take `bytes` at an address that is a multiple of `alignment`, a power
    /// of two, mapping more memory if they do not fit. Returns the address.
    /// The memory is not cleared: it may hold what an earlier allocation of
    /// this pool left there.
    pub(crate) fn allocate(&self, bytes: usize, alignment: usize) -> Result<usize, String> {
        if bytes == 0 || !alignment.is_power_of_two() {
            return Err(format!(
                "{} cannot allocate {bytes} bytes aligned to {alignment}",
                self.region.name()
            ));
        }
        let mut state = self.state.lock();
        self.region.check_open(&state.region)?;
        let exhausted = || {
            format!(
                "{} is exhausted: {bytes} more bytes exceed its {} bytes",
                self.region.name(),
                self.max_bytes
            )
        };
        if bytes > self.max_bytes {
            return Err(exhausted());
        }
        let base = self.region.base_address_mapped(&mut state.region, bytes)?;
        let placed = state
            .list
            .place(base, bytes, alignment)
            .and_then(|offset| Some((offset, offset.checked_add(bytes)?)))
            .filter(|(_, stop)| *stop <= self.max_bytes);
        let Some((offset, stop)) = placed else {
            return Err(exhausted());
        };
        self.map_to(&mut state, stop)?;
        state.list.take(offset, bytes);
        let end = state.list.end;
        state.region.note_use(end);
        Ok(base + offset)
    }

    /// Give back the range at `address`. Its memory stays mapped until a
    /// shrink. The caller has waited for the device's work on it, because
    /// the next allocation may get the same address. Returns its bytes.
    pub(crate) fn free(&self, address: usize) -> Result<usize, String> {
        self.region
            .base_address()
            .ok()
            .and_then(|base| address.checked_sub(base))
            .and_then(|offset| self.state.lock().list.give_back(offset))
            .ok_or_else(|| {
                format!(
                    "{} was given back {address:#x}, which it had not handed out",
                    self.region.name()
                )
            })
    }

    /// Hold room for a request that will need `bytes`, mapping now what is
    /// missing. A device without room refuses here, before the request
    /// starts, and reclaim is asked for the memory. The room stays the
    /// request's until the guard drops.
    pub(crate) fn hold_room(self: &Arc<Self>, bytes: usize) -> Result<ElasticRangeRoom, String> {
        let mut state = self.state.lock();
        self.region.check_open(&state.region)?;
        let hold = state.region.hold(bytes.min(self.max_bytes));
        let kept = self.kept_bytes(&state);
        if let Err(error) = self.map_to(&mut state, kept) {
            state.region.end_hold(hold);
            return Err(error);
        }
        Ok(ElasticRangeRoom {
            pool: Arc::clone(self),
            hold,
        })
    }

    /// Charge `bytes` that the pool will map soon, before they are needed.
    /// The pool maps from them until [`Self::end_reserve`].
    pub(crate) fn reserve(&self, bytes: usize) -> Result<(), String> {
        self.region.reserve(&mut self.state.lock().region, bytes)
    }

    /// Return the charge of reserved bytes the pool did not map.
    pub(crate) fn end_reserve(&self) {
        self.region.end_reserve(&mut self.state.lock().region);
    }

    fn map_to(&self, state: &mut RangeState, bytes: usize) -> Result<(), String> {
        if self.region.map_to(&mut state.region, bytes)? {
            log::info!(
                "[{}] {} grew to {} MiB",
                self.region.spec.tag,
                self.id(),
                state.region.mapped_bytes() >> 20
            );
        }
        Ok(())
    }

    /// Once per idle window, unmap the tail above what that window used.
    /// Returns the bytes released.
    pub(crate) fn release_idle_tail(&self, now: Instant) -> Result<usize, String> {
        let mut state = self.state.lock();
        let (used_end, kept) = (state.list.end, self.kept_bytes(&state));
        self.region
            .release_idle_tail(&mut state.region, now, used_end, kept)
    }

    /// What reclaim could take from this pool now. Its blocks are bytes.
    pub(crate) fn trim_candidate(&self, now: Instant) -> Option<KvTrimCandidate> {
        let state = self.state.lock();
        self.region
            .trim_candidate(&state.region, now, self.kept_bytes(&state), |bytes| {
                bytes as u64
            })
    }

    /// Unmap down to the largest segment end at or below `target`, but never
    /// below the live ranges, the room held for requests and the floor.
    /// Returns the bytes left mapped.
    pub(crate) fn trim_to_bytes(&self, target: usize) -> Result<usize, String> {
        let mut state = self.state.lock();
        let kept = self.kept_bytes(&state);
        self.region
            .trim(&mut state.region, kept, |end| end <= target)?;
        let mapped = state.region.mapped_bytes();
        state.region.cap_window(mapped);
        Ok(mapped)
    }

    /// Unmap the whole pool and return its charge. The pool hands out
    /// nothing afterwards. A failed release keeps the charge and can be
    /// retried.
    ///
    /// # Safety
    /// Nothing may use the memory of this pool any more.
    pub(crate) unsafe fn release_after_fence(&self) -> Result<(), String> {
        // SAFETY: the caller's contract.
        unsafe { self.region.release(&mut self.state.lock().region) }
    }
}

impl Drop for ElasticRangePool {
    fn drop(&mut self) {
        self.region.abandon(&mut self.state.get_mut().region);
    }
}

impl ElasticKvPools {
    /// Create a pool of byte ranges. It reports refused growth and freed room
    /// like the KV pools, but it is not one of them: reclaim, the idle
    /// shrink and the admission of requests find it through the replica it
    /// belongs to ([`super::ElasticReplicaMemory`]).
    pub(crate) fn create_ranges(
        &self,
        request: ElasticRangeRequest,
        domain: MemoryDomain,
        granularity: usize,
        reserve: impl FnOnce(&str, usize) -> Result<Box<dyn ElasticKvBacking>, String>,
    ) -> Result<Arc<ElasticRangePool>, String> {
        if request.max_bytes == 0 || granularity == 0 {
            return Err("elastic memory pool size contains a zero dimension".to_string());
        }
        let (virtual_bytes, floor_bytes) = align_up(request.max_bytes, granularity)
            .zip(align_up(
                request.floor_bytes.min(request.max_bytes),
                granularity,
            ))
            .ok_or("elastic memory pool size overflows this platform")?;
        let id = format!(
            "elastic-memory:{}:{}:{}:{}",
            request.model_id,
            request.replica_id,
            request.device_id,
            self.next_pool.fetch_add(1, Ordering::Relaxed)
        );
        let spec = RegionSpec {
            noun: "elastic memory pool",
            tag: "elastic-memory",
            id,
            owner: MemoryOwner::new(request.model_id, request.replica_id),
            domain,
            class: request.class,
            virtual_bytes,
            floor_bytes,
            granularity,
            grows_by_quarter: request.grows_by_quarter,
            rooms_in_use: request.max_runs.max(1),
            policy: request.policy,
            before_release: None,
            growth_demand: Arc::clone(&self.growth_demand),
            room_freed: Arc::clone(&self.room_freed),
        };
        let (region, state) = ElasticRegion::open(&self.memory, spec, reserve)?;
        Ok(Arc::new(ElasticRangePool {
            region,
            max_bytes: request.max_bytes,
            state: Mutex::new(RangeState {
                region: state,
                list: RangeList::default(),
            }),
        }))
    }
}
