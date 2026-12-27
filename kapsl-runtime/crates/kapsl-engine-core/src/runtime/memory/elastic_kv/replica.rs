//! The device memory of a model replica whose backend takes every device
//! allocation from the engine, held in elastic pools.
//!
//! Weights live as long as the model is loaded, and the working memory of a
//! run only as long as the run. They get a pool each: a weight that lies above
//! the working memory would keep all of it mapped.
//!
//! The pools own the charge for what they map. So the model's lease holds
//! nothing for this memory, and what a load plans for it is reserved in the
//! pools, which map from that reserve ([`ElasticReplicaMemory::reserve`]).

use super::ranges::{ElasticRangePool, ElasticRangeRequest, ElasticRangeRoom};
use super::{ElasticKvPolicy, ElasticKvPools};
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryClaim, MemoryClaimSource, MemoryDomain, MemoryOwner, MemoryPlan,
};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::Instant;

#[cfg(test)]
mod tests;

/// What a backend calls the working memory of a run in the report of a
/// request: measured on earlier runs of the same input size, or an estimate.
/// Any pack that takes its device memory from the engine may send them.
const MEASURED_WORKSPACE: &str = "request:device-workspace:measured";
const ESTIMATED_WORKSPACE: &str = "request:device-workspace:estimated";

/// The working memory the requests of one plan need. The backend may stack
/// them into one run, so they are one need.
pub(super) struct RunWorkspace {
    pub(super) owner: MemoryOwner,
    /// All rows together: what one run of all requests may hold.
    total_bytes: usize,
    /// The largest measured row, or zero. A run that has this request in it
    /// holds at least that much.
    measured_bytes: usize,
}

impl RunWorkspace {
    /// Whether `claim` is the working memory of a request's run.
    pub(super) fn is_row(claim: &MemoryClaim) -> bool {
        Self::row_is_measured(claim).is_some()
    }

    fn row_is_measured(claim: &MemoryClaim) -> Option<bool> {
        match &claim.source {
            MemoryClaimSource::Runtime {
                allocation_id: Some(id),
            } if claim.class == MemoryAllocationClass::TransientWorkspace => match id.as_str() {
                MEASURED_WORKSPACE => Some(true),
                ESTIMATED_WORKSPACE => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    /// What the requests of `plan` need, or `None` when no row says so.
    pub(super) fn of(plan: &MemoryPlan) -> Option<Self> {
        let mut need: Option<Self> = None;
        for claim in plan.claims() {
            let Some(measured) = Self::row_is_measured(claim) else {
                continue;
            };
            let need = need.get_or_insert(Self {
                owner: claim.owner,
                total_bytes: 0,
                measured_bytes: 0,
            });
            need.total_bytes = need.total_bytes.saturating_add(claim.bytes);
            if measured {
                need.measured_bytes = need.measured_bytes.max(claim.bytes);
            }
        }
        need
    }
}

/// The elastic device memory of one replica to create.
#[derive(Debug, Clone, Copy)]
pub struct ElasticReplicaRequest {
    pub device_id: usize,
    pub model_id: u32,
    pub replica_id: u32,
    /// The most runs the backend has at once.
    pub max_runs: usize,
    pub policy: ElasticKvPolicy,
}

/// Bytes a load plans for a replica's pools.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ElasticLoadReserve {
    weights: usize,
    workspace: usize,
}

/// One allocation in a replica's pools.
pub struct ElasticAllocation {
    pool: Arc<ElasticRangePool>,
    address: usize,
    bytes: usize,
}

impl ElasticAllocation {
    pub fn address(&self) -> usize {
        self.address
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Give the range back. The caller has waited for the device's work on
    /// it: the next allocation may get the same address.
    pub fn free(&self) -> Result<(), String> {
        self.pool.free(self.address).map(|_| ())
    }
}

type OpenPool =
    Box<dyn Fn(ElasticRangeRequest) -> Result<Arc<ElasticRangePool>, String> + Send + Sync>;

/// The pools of a replica. A pool that could not be released stays, closed,
/// until a retry releases it.
#[derive(Default)]
struct ReplicaPools {
    weights: Option<Arc<ElasticRangePool>>,
    workspace: Option<Arc<ElasticRangePool>>,
}

/// The elastic device memory of one model replica on one device.
pub struct ElasticReplicaMemory {
    request: ElasticReplicaRequest,
    domain: MemoryDomain,
    /// The most each pool may ever map: the budget of the device.
    max_bytes: usize,
    open_pool: OpenPool,
    pools: Mutex<ReplicaPools>,
    /// The size of the last allocation that got no memory.
    refused_bytes: AtomicUsize,
}

impl ElasticReplicaMemory {
    pub(super) fn owner(&self) -> MemoryOwner {
        MemoryOwner::new(self.request.model_id, self.request.replica_id)
    }

    fn pool(
        &self,
        class: MemoryAllocationClass,
        max_runs: usize,
    ) -> Result<Arc<ElasticRangePool>, String> {
        (self.open_pool)(ElasticRangeRequest {
            device_id: self.request.device_id,
            model_id: self.request.model_id,
            replica_id: self.request.replica_id,
            class,
            max_bytes: self.max_bytes,
            floor_bytes: 0,
            // Weights are allocated once. A share of them mapped ahead
            // would only be given back after the idle time.
            grows_by_quarter: class != MemoryAllocationClass::PersistentWeights,
            max_runs,
            policy: self.request.policy,
        })
    }

    /// The weights pool and the working-memory pool. A release closes them
    /// for good, so the next load of the same backend gets new ones.
    fn open(&self) -> Result<(Arc<ElasticRangePool>, Arc<ElasticRangePool>), String> {
        let mut pools = self.pools.lock();
        let weights = match &pools.weights {
            Some(pool) => Arc::clone(pool),
            None => {
                let pool = self.pool(MemoryAllocationClass::PersistentWeights, 1)?;
                pools.weights = Some(Arc::clone(&pool));
                pool
            }
        };
        let workspace = match &pools.workspace {
            Some(pool) => Arc::clone(pool),
            None => {
                let pool = self.pool(
                    MemoryAllocationClass::TransientWorkspace,
                    self.request.max_runs,
                )?;
                pools.workspace = Some(Arc::clone(&pool));
                pool
            }
        };
        Ok((weights, workspace))
    }

    fn opened(&self) -> Vec<Arc<ElasticRangePool>> {
        let pools = self.pools.lock();
        [&pools.weights, &pools.workspace]
            .into_iter()
            .flatten()
            .cloned()
            .collect()
    }

    pub(super) fn workspace(&self) -> Option<Arc<ElasticRangePool>> {
        self.pools.lock().workspace.clone()
    }

    /// Whether there is anything to release.
    pub fn is_open(&self) -> bool {
        !self.opened().is_empty()
    }

    /// Bytes mapped now.
    pub fn mapped_bytes(&self) -> usize {
        self.opened()
            .iter()
            .map(|pool| pool.mapped_bytes())
            .fold(0, usize::saturating_add)
    }

    /// Take `bytes` at an address that is a multiple of `alignment`, a power
    /// of two. The memory is not cleared.
    pub fn allocate(
        &self,
        class: MemoryAllocationClass,
        bytes: usize,
        alignment: usize,
    ) -> Result<ElasticAllocation, String> {
        let (weights, workspace) = self.open()?;
        let pool = if class == MemoryAllocationClass::PersistentWeights {
            weights
        } else {
            workspace
        };
        let address = pool.allocate(bytes, alignment).inspect_err(|_| {
            self.refused_bytes.store(bytes, Ordering::Release);
        })?;
        Ok(ElasticAllocation {
            pool,
            address,
            bytes,
        })
    }

    /// Unmap everything and return the charge. What fails to unmap keeps its
    /// charge and can be retried; until then nothing is allocated from it.
    ///
    /// # Safety
    /// Every allocation was given back, and the device has finished all work
    /// on the memory.
    pub unsafe fn release_after_fence(&self) -> Result<(), String> {
        let mut pools = self.pools.lock();
        let ReplicaPools { weights, workspace } = &mut *pools;
        let mut failure = None;
        for slot in [weights, workspace] {
            let released = match slot {
                // SAFETY: the caller's contract.
                Some(pool) => unsafe { pool.release_after_fence() },
                None => Ok(()),
            };
            match released {
                Ok(()) => *slot = None,
                Err(error) => failure = Some(error),
            }
        }
        failure.map_or(Ok(()), Err)
    }

    /// Take what the pools will hold out of the plan of a load. Returns the
    /// plan that is left for the model's lease, and what to reserve here.
    pub(crate) fn split_load_plan(&self, plan: &MemoryPlan) -> (MemoryPlan, ElasticLoadReserve) {
        let mut rest = MemoryPlan::new();
        let mut reserve = ElasticLoadReserve::default();
        for claim in plan.claims() {
            let pooled = claim.domain == self.domain
                && matches!(claim.source, MemoryClaimSource::Runtime { .. });
            let bytes = match claim.class {
                MemoryAllocationClass::PersistentWeights | MemoryAllocationClass::ModelSession
                    if pooled =>
                {
                    &mut reserve.weights
                }
                MemoryAllocationClass::TransientWorkspace if pooled => &mut reserve.workspace,
                _ => {
                    rest.push(claim.clone());
                    continue;
                }
            };
            *bytes = bytes.saturating_add(claim.bytes);
        }
        (rest, reserve)
    }

    /// Charge what a load plans, before the backend allocates. The pools map
    /// from it, so nothing is charged twice, and a device without room
    /// refuses the load here.
    pub(crate) fn reserve(&self, reserve: ElasticLoadReserve) -> Result<(), String> {
        self.refused_bytes.store(0, Ordering::Release);
        let (weights, workspace) = self.open()?;
        weights.reserve(reserve.weights)?;
        workspace
            .reserve(reserve.workspace)
            .inspect_err(|_| weights.end_reserve())
    }

    /// The load is over: return the charge of what it did not map.
    pub(crate) fn end_reserve(&self) {
        for pool in self.opened() {
            pool.end_reserve();
        }
    }

    /// What the load was refused beyond its plan, if anything.
    pub(crate) fn take_refused(&self) -> Option<Vec<(MemoryDomain, usize)>> {
        match self.refused_bytes.swap(0, Ordering::AcqRel) {
            0 => None,
            bytes => Some(vec![(self.domain.clone(), bytes)]),
        }
    }

    /// Hold room for the run of one or more requests.
    ///
    /// The rows of a batch are added up, because one run may hold all of it.
    /// If the device has no room for that, the largest measured row must
    /// still fit, or the requests are refused: their run would fail part-way.
    /// The rest of a batch, and an estimate, refuse nothing. The run then
    /// maps what it needs as it goes, and reclaim has been asked for room.
    pub(super) fn hold_run_room(
        &self,
        run: &RunWorkspace,
    ) -> Result<Option<ElasticRangeRoom>, String> {
        let Some(pool) = self.workspace().filter(|_| run.total_bytes != 0) else {
            return Ok(None);
        };
        let refusal = match pool.hold_room(run.total_bytes) {
            Ok(room) => return Ok(Some(room)),
            Err(refusal) => refusal,
        };
        if run.measured_bytes == run.total_bytes {
            return Err(refusal);
        }
        if run.measured_bytes != 0 {
            return pool.hold_room(run.measured_bytes).map(Some);
        }
        log::debug!("[elastic-memory] a run starts without the room it may need: {refusal}");
        Ok(None)
    }

    pub(super) fn release_idle_tails(&self, now: Instant) {
        for pool in self.opened() {
            if let Err(error) = pool.release_idle_tail(now) {
                log::warn!("[elastic-memory] idle shrink failed: {error}");
            }
        }
    }
}

impl ElasticKvPools {
    pub(super) fn live_replicas(&self) -> Vec<Arc<ElasticReplicaMemory>> {
        let mut replicas = self.replicas.lock();
        replicas.retain(|replica| replica.strong_count() != 0);
        replicas.iter().filter_map(Weak::upgrade).collect()
    }

    /// The elastic device memory of a replica. The latest one counts: the
    /// one before may still be on its way out.
    pub(crate) fn replica(&self, owner: MemoryOwner) -> Option<Arc<ElasticReplicaMemory>> {
        self.live_replicas()
            .into_iter()
            .rev()
            .find(|replica| replica.owner() == owner)
    }

    /// Open the pools once, so that a device that cannot hold them refuses
    /// the replica before its backend starts.
    fn add_replica(
        &self,
        request: ElasticReplicaRequest,
        domain: MemoryDomain,
        max_bytes: usize,
        open_pool: OpenPool,
    ) -> Result<Arc<ElasticReplicaMemory>, String> {
        let replica = Arc::new(ElasticReplicaMemory {
            request,
            domain,
            max_bytes,
            open_pool,
            pools: Mutex::new(ReplicaPools::default()),
            refused_bytes: AtomicUsize::new(0),
        });
        if let Err(error) = replica.open() {
            // SAFETY: nothing was allocated from the pools.
            if let Err(release) = unsafe { replica.release_after_fence() } {
                log::error!("[elastic-memory] a pool could not be released: {release}");
            }
            return Err(error);
        }
        self.replicas.lock().push(Arc::downgrade(&replica));
        log::info!(
            "[elastic-memory] {} holds its memory on {} in elastic pools of up to {} MiB, idle shrink after {}s",
            replica.owner(),
            replica.domain,
            max_bytes >> 20,
            request.policy.shrink_idle.as_secs()
        );
        Ok(replica)
    }

    /// The elastic device memory of a replica on a CUDA device, backed by
    /// CUDA virtual memory.
    #[cfg(all(feature = "gpu-device-pool", target_os = "linux"))]
    pub fn replica_cuda(
        self: &Arc<Self>,
        request: ElasticReplicaRequest,
    ) -> Result<Arc<ElasticReplicaMemory>, String> {
        use super::vmm::VmmBacking;

        let device_pool = self.memory.gpu_device_pool(request.device_id)?;
        super::try_device(&device_pool)?;
        let granularity = VmmBacking::granularity(&device_pool)?;
        let owner = MemoryOwner::new(request.model_id, request.replica_id);
        let domain = MemoryDomain::Cuda {
            device_id: request.device_id,
        };
        let max_bytes = self.memory.configured_budget_bytes(&domain);
        let pools = Arc::clone(self);
        let pool_domain = domain.clone();
        let open_pool: OpenPool = Box::new(move |request| {
            pools.create_ranges(
                request,
                pool_domain.clone(),
                granularity,
                |id, virtual_bytes| {
                    VmmBacking::reserve(&device_pool, owner, id, virtual_bytes)
                        .map(|backing| Box::new(backing) as Box<dyn super::ElasticKvBacking>)
                },
            )
        });
        self.add_replica(request, domain, max_bytes, open_pool)
    }

    /// Elastic pools need CUDA virtual memory, which this build does not have.
    #[cfg(not(all(feature = "gpu-device-pool", target_os = "linux")))]
    pub fn replica_cuda(
        self: &Arc<Self>,
        request: ElasticReplicaRequest,
    ) -> Result<Arc<ElasticReplicaMemory>, String> {
        let _ = request;
        Err("elastic device memory needs the Linux CUDA build of this runtime".to_string())
    }

    /// For tests: a replica on the host domain whose pools map nothing.
    #[cfg(any(test, feature = "test-util"))]
    pub fn replica_for_test(
        self: &Arc<Self>,
        request: ElasticReplicaRequest,
        max_bytes: usize,
        backing: &ElasticTestBacking,
    ) -> Arc<ElasticReplicaMemory> {
        const GRANULARITY: usize = 2 << 20;

        let pools = Arc::clone(self);
        let backing = backing.clone();
        let open_pool: OpenPool = Box::new(move |request| {
            let backing = TestRange {
                base: backing.next_base(),
                shared: backing.clone(),
                mapped: AtomicUsize::new(0),
            };
            pools.create_ranges(request, MemoryDomain::Host, GRANULARITY, |_, _| {
                Ok(Box::new(backing) as Box<dyn super::ElasticKvBacking>)
            })
        });
        self.add_replica(request, MemoryDomain::Host, max_bytes, open_pool)
            .expect("the test backing holds any pool")
    }
}

/// For tests: what lies behind the pools of [`ElasticKvPools::replica_for_test`].
#[cfg(any(test, feature = "test-util"))]
#[derive(Clone, Default)]
pub struct ElasticTestBacking(Arc<TestBackingState>);

#[cfg(any(test, feature = "test-util"))]
#[derive(Default)]
struct TestBackingState {
    opened: AtomicUsize,
    fail_release: std::sync::atomic::AtomicBool,
}

#[cfg(any(test, feature = "test-util"))]
impl ElasticTestBacking {
    /// Pools opened so far.
    pub fn opened(&self) -> usize {
        self.0.opened.load(Ordering::Acquire)
    }

    /// Whether releasing a pool fails from now on.
    pub fn fail_release(&self, fail: bool) {
        self.0.fail_release.store(fail, Ordering::Release);
    }

    fn next_base(&self) -> usize {
        // Far enough apart that no two pools overlap.
        (1 + self.0.opened.fetch_add(1, Ordering::AcqRel)) << 40
    }
}

#[cfg(any(test, feature = "test-util"))]
struct TestRange {
    shared: ElasticTestBacking,
    base: usize,
    /// Bytes mapped now, which the CUDA backing needs to know its address.
    mapped: AtomicUsize,
}

#[cfg(any(test, feature = "test-util"))]
impl super::ElasticKvBacking for TestRange {
    fn base_address(&self) -> Result<usize, String> {
        // Like the CUDA backing, which has no address while nothing is mapped.
        if self.mapped.load(Ordering::Acquire) == 0 {
            return Err("GPU backing is not ready; initialization or cleanup is incomplete".into());
        }
        Ok(self.base)
    }

    fn grow_to(&self, target_bytes: usize) -> Result<(), super::ElasticGrowError> {
        self.mapped.store(target_bytes, Ordering::Release);
        Ok(())
    }

    fn zero(&self, _ranges: &[(usize, usize)]) -> Result<(), String> {
        Ok(())
    }

    unsafe fn release_tail(&self, target_bytes: usize) -> Result<(), String> {
        self.mapped.store(target_bytes, Ordering::Release);
        Ok(())
    }

    unsafe fn release(&self) -> Result<(), String> {
        if self.shared.0.fail_release.load(Ordering::Acquire) {
            return Err("injected release failure".to_string());
        }
        Ok(())
    }
}
