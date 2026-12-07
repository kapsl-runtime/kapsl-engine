//! A device pool whose arena enforces load admission as the CUDA arena does,
//! without CUDA. For the tests of this crate and of the crates built on it.

use crate::runtime::memory::gpu_pool::{
    AllocationStorage, GpuDevicePool, GpuRegionLease, RegionStorage,
};
use crate::runtime::memory::gpu_regions::{
    GpuRegionIsolation, GpuRegionKind, GpuRegionRegistry, GpuRegionSource, GpuRegionUsage,
};
use kapsl_hal::gpu_arena::{PoolOwner, PoolWorkload};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

/// An empty pool for device `device_id`, with no CUDA context.
pub(super) fn pool(device_id: usize) -> Arc<GpuDevicePool> {
    Arc::new(GpuDevicePool {
        device_id,
        ordinal: device_id,
        device: None,
        registry: GpuRegionRegistry::new(device_id),
        regions: Mutex::new(BTreeMap::new()),
        next_allocation: AtomicU64::new(1),
    })
}

/// The admission contract of `HalStorage::Arena` without CUDA: a local request
/// needs its workload admitted (any allocation class of the same backend,
/// model and replica), and an allocation must leave every other admitted
/// workload's unmet guarantee free, as `PoolPolicy::available_for` does.
#[derive(Default)]
struct AdmissionState {
    capacity: usize,
    guaranteed: HashMap<PoolWorkload, usize>,
    usage: HashMap<PoolWorkload, usize>,
    live: HashMap<u64, (PoolWorkload, usize)>,
    next_id: u64,
}

impl AdmissionState {
    fn available_for(&self, workload: PoolWorkload) -> usize {
        let used: usize = self.usage.values().sum();
        let unmet_others: usize = self
            .guaranteed
            .iter()
            .filter(|(other, _)| **other != workload)
            .map(|(other, guaranteed)| {
                guaranteed.saturating_sub(self.usage.get(other).copied().unwrap_or(0))
            })
            .sum();
        self.capacity
            .saturating_sub(used)
            .saturating_sub(unmet_others)
    }
}

struct AdmissionArena {
    state: Arc<Mutex<AdmissionState>>,
}

struct AdmissionExtent {
    state: Arc<Mutex<AdmissionState>>,
    id: u64,
    bytes: usize,
}

/// What `DeviceMemoryManager::admit_pool` and `try_finish_release` do to an
/// arena's owners during load admission and unload.
#[derive(Clone)]
pub struct ArenaAdmissions(Arc<Mutex<AdmissionState>>);

impl ArenaAdmissions {
    pub fn admit(&self, owner: PoolOwner, guaranteed_bytes: usize) {
        self.0
            .lock()
            .guaranteed
            .insert(owner.workload(), guaranteed_bytes);
    }
}

impl GpuRegionSource for AdmissionArena {
    fn region_usage(&self) -> Option<GpuRegionUsage> {
        let state = self.state.lock();
        let used: usize = state.usage.values().sum();
        let mut usage = GpuRegionUsage::exported(state.capacity, state.capacity, 0);
        usage.logical_allocated_bytes = Some(used);
        usage.reusable_bytes = Some(state.capacity - used);
        usage.largest_free_range_bytes = usage.reusable_bytes;
        Some(usage)
    }
}

impl RegionStorage for AdmissionArena {
    fn kind(&self) -> GpuRegionKind {
        GpuRegionKind::Arena
    }
    fn fits_local(&self, owner: PoolOwner, bytes: usize, _alignment: usize) -> bool {
        let state = self.state.lock();
        state.guaranteed.contains_key(&owner.workload())
            && (bytes == 0 || state.available_for(owner.workload()) >= bytes)
    }
    fn allocate(
        &self,
        owner: PoolOwner,
        bytes: usize,
        _alignment: usize,
    ) -> Result<Box<dyn AllocationStorage>, String> {
        let mut state = self.state.lock();
        let workload = owner.workload();
        if !state.guaranteed.contains_key(&workload) {
            return Err("allocation owner has no memory admission".into());
        }
        let available = state.available_for(workload);
        if bytes > available {
            return Err(format!(
                "quota exceeded: requested {bytes}, available {available}"
            ));
        }
        state.next_id += 1;
        let id = state.next_id;
        state.live.insert(id, (workload, bytes));
        *state.usage.entry(workload).or_default() += bytes;
        Ok(Box::new(AdmissionExtent {
            state: self.state.clone(),
            id,
            bytes,
        }))
    }
    fn can_retire_arena(&self) -> bool {
        self.state.lock().live.is_empty()
    }
}

impl AllocationStorage for AdmissionExtent {
    fn pointer(&self) -> usize {
        4096 * self.id as usize
    }
    fn bytes(&self) -> usize {
        self.bytes
    }
    fn free_after_fence(&self) -> Result<(), String> {
        let mut state = self.state.lock();
        let (workload, bytes) = state.live.remove(&self.id).ok_or("stale extent")?;
        if let Some(usage) = state.usage.get_mut(&workload) {
            *usage = usage.saturating_sub(bytes);
        }
        Ok(())
    }
}

/// A device pool with one installed local arena that enforces admission as
/// the CUDA arena does. The lease is the manager's own (installation) lease.
pub fn pool_with_admission_arena(
    device_id: usize,
    capacity: usize,
) -> (Arc<GpuDevicePool>, GpuRegionLease, ArenaAdmissions) {
    let pool = pool(device_id);
    let state = Arc::new(Mutex::new(AdmissionState {
        capacity,
        ..AdmissionState::default()
    }));
    let lease = pool.insert(
        GpuRegionIsolation::Local,
        Box::new(AdmissionArena {
            state: state.clone(),
        }),
    );
    (pool, lease, ArenaAdmissions(state))
}

/// The v0.3.0 qualification on an RTX 3090: automatic sizing gave the pool
/// 1,669,332,992 bytes and ORT model 0 was admitted with a quarter of it
/// guaranteed. GGUF model 1 was not admitted yet when its backend asked.
pub const GATE_POOL_BYTES: usize = 1_669_332_992;
pub const GATE_ORT_GUARANTEED_BYTES: usize = GATE_POOL_BYTES / 4;
