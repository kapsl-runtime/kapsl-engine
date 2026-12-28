//! Engine-owned allocation governance. Only the physical pool is replaceable
//! in host-only tests; ABI validation, attribution and lifecycle are shared.

use crate::native::kv_native::{NativeKvCall, NativeKvHost};
use crate::native::{host_log, status_engine_error};
use kapsl_backend_abi::*;
use kapsl_engine_api::{CancellationToken, EngineError, MemoryReport};
#[cfg(any(feature = "gpu-device-pool", test))]
use kapsl_engine_core::runtime::memory::{ElasticAllocation, ElasticReplicaMemory};
use kapsl_engine_core::runtime::memory::{
    GovernedHostLease, MemoryAllocationClass as RuntimeMemoryClass, MemoryAuthority, MemoryOwner,
};
use kapsl_engine_core::runtime::model::request_profile::RequestProfile;
use kapsl_engine_core::runtime::model::ElasticDeviceMemory;
use kapsl_engine_core::runtime::resources::RuntimeResources;
use kapsl_kv_abi::native::{KAPSL_NATIVE_KV_EXTENSION_NAME, KAPSL_NATIVE_KV_VERSION};
mod deferred;

use deferred::DeferredFrees;
use std::alloc::Layout;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

// Allocation handles must not alias across instances, even if a pool later
// reuses the same address and size for another model or replica.
static NEXT_ALLOCATION_ID: AtomicU64 = AtomicU64::new(1);

pub(super) trait DeviceAllocation: Send {
    fn pointer(&self) -> usize;
    fn bytes(&self) -> usize;
    // Failure retains ownership and accounting so the caller can retry.
    fn free(&self) -> Result<(), String>;
}

pub(super) trait DeviceAllocator: Send + Sync {
    // Implementations must enforce the instance's admission and aggregate
    // quota across allocation classes, including competing pool owners.
    fn allocate(
        &self,
        class: u32,
        bytes: usize,
        alignment: usize,
    ) -> Result<Box<dyn DeviceAllocation>, String>;
    fn synchronize(&self) -> Result<(), String>;
    /// Bytes mapped by an allocator that grows and shrinks and charges what
    /// it maps itself. `None` for one that hands out memory of a fixed pool,
    /// whose allocations the model's lease is charged for.
    fn elastic_bytes(&self) -> Option<usize> {
        None
    }
    /// Give back what stays mapped without a live allocation. Called when
    /// none is left. A failed call keeps the charge and can be retried.
    fn release(&self) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AllocationScope {
    kind: u32,
    id: u64,
    model_id: u32,
    replica_id: u32,
    request_ids: Vec<u64>,
    operation: u64,
}

struct LiveAllocation {
    storage: Box<dyn DeviceAllocation>,
    memory_kind: u32,
    class: u32,
    scope: Arc<AllocationScope>,
}

struct ActiveRequest {
    operation: u64,
    cancellation: Option<CancellationToken>,
    cancelled: bool,
}

#[derive(Default)]
struct AllocationLedger {
    enabled: bool,
    cleanup_pending: bool,
    model_operation: Option<u64>,
    next_operation: u64,
    requests: HashMap<u64, ActiveRequest>,
    scopes: HashMap<u64, Arc<AllocationScope>>,
    // Inclusive intervals compact sequential retired scope IDs, without
    // keeping per-request metadata forever or permitting ID reuse on reload.
    used_scope_ids: BTreeMap<u64, u64>,
    allocations: HashMap<u64, LiveAllocation>,
    /// Running operations that an elastic allocator had no memory for.
    refused: HashSet<u64>,
}

impl AllocationLedger {
    fn next_operation(&mut self) -> Result<u64, String> {
        self.next_operation = self
            .next_operation
            .checked_add(1)
            .ok_or("native allocation operation IDs exhausted")?;
        Ok(self.next_operation)
    }

    fn remember_scope_id(&mut self, id: u64) -> Result<(), String> {
        let mut start = id;
        let mut end = id;
        if let Some((&left, &right)) = self.used_scope_ids.range(..=id).next_back() {
            if id <= right {
                return Err("native allocation scope ID was already retired".into());
            }
            if right.checked_add(1) == Some(id) {
                start = left;
                self.used_scope_ids.remove(&left);
            }
        }
        if let Some((&left, &right)) = self.used_scope_ids.range(id..).next() {
            if id.checked_add(1) == Some(left) {
                end = right;
                self.used_scope_ids.remove(&left);
            }
        }
        self.used_scope_ids.insert(start, end);
        Ok(())
    }
}

/// What a free does with the memory it gives back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(any(feature = "gpu-device-pool", test)), allow(dead_code))]
pub(super) enum FreePolicy {
    /// Fence the device inside the free, then give the memory back.
    Immediate,
    /// Return at once; the memory goes back after one device fence that began
    /// after the free ([`deferred`]).
    Deferred,
}

pub(super) struct GovernedDeviceHost {
    /// Serves `KAPSL_MEMORY_CUDA`; absent for CPU packs.
    device: Option<Arc<dyn DeviceAllocator>>,
    /// Serves `KAPSL_MEMORY_HOST` when present. Frees still fence `device`,
    /// since device work may be reading host staging memory.
    host_memory: Option<Arc<dyn DeviceAllocator>>,
    device_id: u32,
    model_id: u32,
    replica_id: u32,
    require_scoped: bool,
    request_profile: RequestProfile,
    ledger: Mutex<AllocationLedger>,
    /// The memory frees have given back and a fence has not yet released;
    /// `None` when frees are immediate or there is no device.
    deferred: Option<Arc<DeferredFrees>>,
}

pub(super) struct NativeAllocationCall<'a> {
    host: Option<&'a GovernedDeviceHost>,
    operation: u64,
    /// The same call, marked for the replica's engine-owned KV.
    _kv: Option<NativeKvCall>,
}

impl NativeAllocationCall<'_> {
    /// The error of this call, which the pack ended with `status`.
    ///
    /// The ABI has no status for a lack of memory. When elastic memory
    /// refused an allocation of this call, that is why its run failed, and
    /// the caller may try again later.
    pub(super) fn error(&self, status: i32, message: String) -> EngineError {
        let refused = status == KAPSL_STATUS_BACKEND_ERROR
            && self.host.is_some_and(|host| {
                host.ledger
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .refused
                    .contains(&self.operation)
            });
        match status_engine_error(status, message) {
            EngineError::Backend { message, .. } if refused => EngineError::resource_exhausted(
                format!("the device has no memory left for this call: {message}"),
            ),
            error => error,
        }
    }
}

impl Drop for NativeAllocationCall<'_> {
    fn drop(&mut self) {
        if let Some(host) = self.host {
            let mut ledger = host.ledger.lock().unwrap_or_else(|p| p.into_inner());
            ledger
                .requests
                .retain(|_, request| request.operation != self.operation);
            ledger
                .scopes
                .retain(|_, scope| scope.operation != self.operation);
            ledger.refused.remove(&self.operation);
            if ledger.model_operation == Some(self.operation) {
                ledger.model_operation = None;
            }
            // Request completion retires attribution authority, not memory.
            // Adapters may retain arenas until their matching free or unload.
        }
    }
}

pub(super) struct NativeBackendHost {
    table: Box<KapslBackendHostExtensionsV1>,
    pub(super) allocator: Option<Arc<GovernedDeviceHost>>,
    /// The replica's engine-owned KV pools, which the pack finds through the
    /// table's extension query.
    kv: Option<NativeKvHost>,
}

/// Why a model whose device memory is elastic did not start: the package
/// asked for it, or the engine turns it on where the package says nothing.
fn elastic_refusal(
    declared_by_package: bool,
    device_id: u32,
    backend: &str,
    error: &str,
) -> String {
    let cause = if declared_by_package {
        "the package turns elastic memory on (metadata.serving.kv.live_resize)".to_string()
    } else {
        "elastic memory is on for this model by default (the package can turn it off with metadata.serving.kv.live_resize: false)".to_string()
    };
    format!("{cause}, but device {device_id} cannot hold it for the native {backend} pack: {error}")
}

impl NativeBackendHost {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        resources: &RuntimeResources,
        backend: &str,
        provider: &str,
        device_id: usize,
        model_id: u32,
        replica_id: u32,
        require_governed: bool,
        require_scoped: bool,
        elastic: Option<ElasticDeviceMemory>,
    ) -> Result<Self, String> {
        let device_id = u32::try_from(device_id).map_err(|_| "device ID exceeds native ABI")?;
        if !require_governed {
            return Ok(Self::from_allocator(None));
        }
        let host_memory: Arc<dyn DeviceAllocator> = Arc::new(HostAllocator::new(
            Arc::clone(resources.memory()),
            model_id,
            replica_id,
        ));
        if provider == "cpu" {
            // CPU packs allocate only host memory, so they need no device pool.
            return Ok(Self::with_allocator(
                None,
                Some(host_memory),
                device_id,
                model_id,
                replica_id,
                require_scoped,
            ));
        }
        #[cfg(feature = "gpu-device-pool")]
        {
            let allocator: Arc<dyn DeviceAllocator> = if let Some(elastic) = elastic {
                // It maps its own memory, so it needs no pool on the device.
                let pool = resources.memory().gpu_device_pool(device_id as usize)?;
                let memory = resources
                    .elastic_kv()
                    .replica_cuda(ElasticReplicaRequest {
                        device_id: device_id as usize,
                        model_id,
                        replica_id,
                        max_runs: elastic.max_runs,
                        policy: elastic.policy,
                    })
                    .map_err(|error| {
                        elastic_refusal(elastic.declared_by_package, device_id, backend, &error)
                    })?;
                Arc::new(ElasticAllocator {
                    memory,
                    fence: Box::new(move || synchronize_context(&pool)),
                })
            } else {
                if resources.device_pool(device_id as usize).is_none() {
                    return Err(format!(
                        "native {backend} pack requires governed device memory, but device {device_id} has no runtime-owned pool"
                    ));
                }
                Arc::new(GpuAllocator {
                    pool: resources.memory().gpu_device_pool(device_id as usize)?,
                    // The pack's allocations carry its pack id, under which
                    // the engine admits its model.
                    backend: PoolBackend::named(backend),
                    model_id,
                    replica_id,
                })
            };
            // A device pack's frees do not wait for the fence: it covers the
            // whole context, and a pack that frees dozens of ranges per
            // request would wait for every kernel queued in the process.
            Ok(Self::with_free_policy(
                Some(allocator),
                Some(host_memory),
                device_id,
                model_id,
                replica_id,
                require_scoped,
                FreePolicy::Deferred,
            ))
        }
        #[cfg(not(feature = "gpu-device-pool"))]
        {
            let _ = (backend, host_memory, elastic);
            Err("native pack requires governed device memory, but this runtime was built without GPU pool authority".into())
        }
    }

    pub(super) fn with_allocator(
        device: Option<Arc<dyn DeviceAllocator>>,
        host_memory: Option<Arc<dyn DeviceAllocator>>,
        device_id: u32,
        model_id: u32,
        replica_id: u32,
        require_scoped: bool,
    ) -> Self {
        Self::with_free_policy(
            device,
            host_memory,
            device_id,
            model_id,
            replica_id,
            require_scoped,
            FreePolicy::Immediate,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_free_policy(
        device: Option<Arc<dyn DeviceAllocator>>,
        host_memory: Option<Arc<dyn DeviceAllocator>>,
        device_id: u32,
        model_id: u32,
        replica_id: u32,
        require_scoped: bool,
        policy: FreePolicy,
    ) -> Self {
        let deferred = match (&device, policy) {
            (Some(device), FreePolicy::Deferred) => {
                let device = Arc::clone(device);
                Some(DeferredFrees::new(
                    format!("device-{device_id}-model-{model_id}-replica-{replica_id}"),
                    Box::new(move || device.synchronize()),
                ))
            }
            _ => None,
        };
        Self::from_allocator(Some(Arc::new(GovernedDeviceHost {
            device,
            host_memory,
            device_id,
            model_id,
            replica_id,
            require_scoped,
            request_profile: RequestProfile::new("engine.native.allocator", model_id, replica_id),
            ledger: Mutex::new(AllocationLedger::default()),
            deferred,
        })))
    }

    fn from_allocator(allocator: Option<Arc<GovernedDeviceHost>>) -> Self {
        let base = KapslBackendHostV1 {
            struct_size: std::mem::size_of::<KapslBackendHostV1>() as u32,
            abi_version: KAPSL_BACKEND_ABI_VERSION,
            user_data: allocator
                .as_ref()
                .map_or(std::ptr::null_mut(), |a| Arc::as_ptr(a) as *mut c_void),
            log: Some(host_log),
            allocate_device: allocator
                .as_ref()
                .map(|_| allocate_device as KapslDeviceAllocateFn),
            free_device: allocator.as_ref().map(|_| free_device as KapslDeviceFreeFn),
            synchronize_device: allocator
                .as_ref()
                .map(|_| synchronize_device as KapslDeviceSynchronizeFn),
        };
        let scoped = if allocator.is_some() {
            KapslBackendHostScopedAllocatorV1::new(base, allocate_device_scoped)
        } else {
            // The extension query sits behind the scoped allocator's fields.
            // Without its callbacks a pack sees no scoped allocator.
            KapslBackendHostScopedAllocatorV1 {
                base,
                scoped_allocator_version: KAPSL_SCOPED_DEVICE_ALLOCATOR_VERSION,
                reserved: 0,
                allocate_device_scoped: None,
            }
        };
        let table =
            KapslBackendHostExtensionsV1::new(scoped, std::ptr::null_mut(), query_extension);
        Self {
            table: Box::new(table),
            allocator,
            kv: None,
        }
    }

    /// Offer the pack the replica's engine-owned KV pools.
    pub(super) fn with_native_kv(mut self, kv: Option<NativeKvHost>) -> Self {
        if let Some(kv) = kv {
            self.table.extension_user_data = kv.table() as *mut c_void;
            self.kv = Some(kv);
        }
        self
    }

    pub(super) fn table(&self) -> *const KapslBackendHostV1 {
        &self.table.base.base
    }

    pub(super) fn begin_model_call(&self) -> Result<NativeAllocationCall<'_>, String> {
        let Some(host) = self.allocator.as_deref() else {
            return Ok(NativeAllocationCall {
                host: None,
                operation: 0,
                _kv: self.kv.as_ref().map(NativeKvHost::begin_model_call),
            });
        };
        let mut ledger = host.ledger.lock().unwrap_or_else(|p| p.into_inner());
        if ledger.model_operation.is_some() || !ledger.requests.is_empty() || ledger.cleanup_pending
        {
            return Err(
                "native model lifecycle started with outstanding calls or incomplete cleanup"
                    .into(),
            );
        }
        ledger.enabled = true;
        let operation = ledger.next_operation()?;
        ledger.model_operation = Some(operation);
        Ok(NativeAllocationCall {
            host: Some(host),
            operation,
            _kv: self.kv.as_ref().map(NativeKvHost::begin_model_call),
        })
    }

    pub(super) fn begin_requests(
        &self,
        requests: impl IntoIterator<Item = (u64, Option<CancellationToken>)>,
    ) -> Result<NativeAllocationCall<'_>, EngineError> {
        let requests: Vec<_> = requests.into_iter().collect();
        if requests
            .iter()
            .any(|(_, token)| token.as_ref().is_some_and(CancellationToken::is_cancelled))
        {
            return Err(EngineError::cancelled(
                "native request was cancelled before allocation admission",
            ));
        }
        let kv = self.kv.as_ref();
        let Some(host) = self.allocator.as_deref() else {
            return Ok(NativeAllocationCall {
                host: None,
                operation: 0,
                _kv: kv.map(|kv| kv.begin_requests(&requests)),
            });
        };
        let mut ledger = host.ledger.lock().unwrap_or_else(|p| p.into_inner());
        if !ledger.enabled || ledger.model_operation.is_some() {
            return Err(EngineError::backend(
                "native allocator is outside the loaded lifecycle",
            ));
        }
        let mut unique = HashSet::new();
        if requests.is_empty()
            || requests
                .iter()
                .any(|(id, _)| *id == 0 || !unique.insert(*id) || ledger.requests.contains_key(id))
        {
            return Err(EngineError::backend(
                "invalid native request ownership registration",
            ));
        }
        let operation = ledger.next_operation().map_err(EngineError::backend)?;
        let kv = kv.map(|kv| kv.begin_requests(&requests));
        for (id, cancellation) in requests {
            ledger.requests.insert(
                id,
                ActiveRequest {
                    operation,
                    cancellation,
                    cancelled: false,
                },
            );
        }
        Ok(NativeAllocationCall {
            host: Some(host),
            operation,
            _kv: kv,
        })
    }

    pub(super) fn stop_allocating(&self) {
        if let Some(host) = &self.allocator {
            let mut ledger = host.ledger.lock().unwrap_or_else(|p| p.into_inner());
            ledger.enabled = false;
            ledger.cleanup_pending = true;
        }
    }

    pub(super) fn reclaim(&self) -> Result<(), String> {
        self.allocator
            .as_ref()
            .map_or(Ok(()), |host| host.reclaim())
    }

    pub(super) fn flush_profile(&self) {
        if let Some(host) = &self.allocator {
            host.request_profile.flush(|line| log::info!("{line}"));
        }
    }

    pub(super) fn live_allocations(&self) -> usize {
        self.allocator.as_ref().map_or(0, |host| {
            host.ledger
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .allocations
                .len()
        })
    }

    /// Bytes the instance's elastic device memory has mapped. Zero for one
    /// without.
    pub(super) fn elastic_bytes(&self) -> usize {
        self.allocator
            .as_ref()
            .and_then(|host| host.device.as_ref()?.elastic_bytes())
            .unwrap_or(0)
    }

    pub(super) fn actual_memory(&self, mut report: MemoryReport) -> MemoryReport {
        use kapsl_engine_api::{MemoryAllocationClass as Class, MemoryDomain};
        // Host-only instances own no device rows, so the adapter's stay.
        let Some(host) = self.allocator.as_ref().filter(|host| host.device.is_some()) else {
            return report;
        };
        let domain = MemoryDomain::Cuda {
            device_id: host.device_id as usize,
        };
        // Governed device bytes come from the engine's live ledger. Adapter
        // reports remain authoritative for its other memory domains. Governed
        // host bytes hold their own host leases and are left out, so the
        // model lease never charges them a second time.
        report
            .allocations
            .retain(|allocation| allocation.domain != domain);
        // Elastic memory holds the charge for all it has mapped, so the
        // model's lease must not be charged for the allocations in it.
        if host
            .device
            .as_ref()
            .is_some_and(|device| device.elastic_bytes().is_some())
        {
            return report;
        }
        let ledger = host.ledger.lock().unwrap_or_else(|p| p.into_inner());
        let mut allocations: Vec<_> = ledger
            .allocations
            .iter()
            .filter(|(_, allocation)| allocation.memory_kind == KAPSL_MEMORY_CUDA)
            .collect();
        allocations.sort_by_key(|(id, _)| **id);
        for (id, allocation) in allocations {
            let scope = &allocation.scope;
            let class = match allocation.class {
                KAPSL_ALLOCATION_CLASS_WEIGHTS => Class::PersistentWeights,
                KAPSL_ALLOCATION_CLASS_WORKSPACE => Class::TransientWorkspace,
                KAPSL_ALLOCATION_CLASS_KV => Class::KvCache,
                KAPSL_ALLOCATION_CLASS_REQUEST => Class::RequestTransient,
                _ => Class::ExternallyOwned,
            };
            report.allocations.push(kapsl_engine_api::MemoryAllocation {
                allocation_id: format!("native/device-{}/model-{}/replica-{}/scope-{}-{}/requests-{:?}/allocation-{id}", host.device_id, scope.model_id, scope.replica_id, scope.kind, scope.id, scope.request_ids),
                domain: domain.clone(),
                class,
                source: kapsl_engine_api::MemoryAllocationSource::RuntimeManaged,
                bytes: allocation.storage.bytes(),
            });
        }
        report
    }
}

impl GovernedDeviceHost {
    /// The allocator serving `memory_kind`, if this instance governs it.
    fn allocator_for(&self, memory_kind: u32) -> Option<&Arc<dyn DeviceAllocator>> {
        match memory_kind {
            KAPSL_MEMORY_CUDA => self.device.as_ref(),
            KAPSL_MEMORY_HOST => self.host_memory.as_ref(),
            _ => None,
        }
    }

    /// Waits for device work that may still touch governed memory. Host-only
    /// instances have none to wait for.
    fn fence(&self) -> Result<(), String> {
        if let Some(deferred) = &self.deferred {
            // Tried again while a stream of the context is in capture.
            return deferred.fence();
        }
        self.device
            .as_ref()
            .map_or(Ok(()), |device| device.synchronize())
    }

    pub(super) fn cancel(&self, id: u64) {
        if let Some(request) = self
            .ledger
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .requests
            .get_mut(&id)
        {
            request.cancelled = true;
        }
    }

    unsafe fn allocate_scoped(
        &self,
        request: KapslScopedDeviceAllocationRequestV1,
    ) -> Result<KapslDeviceAllocationV1, String> {
        let mut timing = self.request_profile.start("allocate_scoped", 0);
        if !request.is_well_formed() {
            return Err("malformed scoped device allocation request".into());
        }
        if request.device_id != self.device_id
            || request.scope.model_id != self.model_id
            || request.scope.replica_id != self.replica_id
        {
            return Err("device allocation ownership does not match its backend instance".into());
        }
        timing.mark("validate_header");
        let mut ledger = self.ledger.lock().unwrap_or_else(|p| p.into_inner());
        timing.mark("ledger_lock");
        if !ledger.enabled {
            return Err("native allocator is closed for this lifecycle".into());
        }
        // Bound the borrowed array before dereferencing it, including on
        // 32-bit hosts. The adapter owns readable storage for this callback.
        if request.scope.request_count as usize > ledger.requests.len() {
            return Err("allocation references requests not owned by this instance".into());
        }
        if !request.scope.request_ids.is_null()
            && !(request.scope.request_ids as usize).is_multiple_of(std::mem::align_of::<u64>())
        {
            return Err("allocation request IDs are misaligned".into());
        }
        // SAFETY: cardinality/alignment checked; storage lifetime is the ABI caller's contract.
        let ids =
            unsafe { request.scope.request_ids() }.ok_or("missing allocation request ownership")?;
        let operation = if ids.is_empty() {
            ledger
                .model_operation
                .ok_or("model/replica allocations require an active model lifecycle call")?
        } else {
            let mut unique = HashSet::new();
            let mut operation = None;
            for id in ids {
                if *id == 0 || !unique.insert(*id) {
                    return Err("allocation request IDs must be non-zero and distinct".into());
                }
                let active = ledger
                    .requests
                    .get(id)
                    .ok_or("allocation request is not active in this instance")?;
                if active.cancelled
                    || active
                        .cancellation
                        .as_ref()
                        .is_some_and(CancellationToken::is_cancelled)
                {
                    return Err("allocation request has been cancelled".into());
                }
                if operation.is_some_and(|operation| operation != active.operation) {
                    return Err("allocation batch combines unrelated native dispatches".into());
                }
                operation = Some(active.operation);
            }
            operation.expect("nonempty validated request IDs")
        };
        let scope = AllocationScope {
            kind: request.scope.scope_kind,
            id: request.scope.scope_id,
            model_id: self.model_id,
            replica_id: self.replica_id,
            request_ids: ids.to_vec(),
            operation,
        };
        let scope = if let Some(existing) = ledger.scopes.get(&scope.id) {
            if **existing != scope {
                return Err("allocation scope ID was rebound to different ownership".into());
            }
            Arc::clone(existing)
        } else {
            ledger.remember_scope_id(scope.id)?;
            let scope = Arc::new(scope);
            ledger.scopes.insert(scope.id, Arc::clone(&scope));
            scope
        };
        if scope.request_ids.len() == 1 {
            timing.request_id(scope.request_ids[0]);
        }
        timing.mark("validate_ownership");
        let result = self.allocate_locked(
            &mut ledger,
            scope,
            request.memory_kind,
            request.allocation_class,
            request.bytes,
            request.alignment,
        );
        timing.mark("pool_allocate_and_accounting");
        result
    }

    fn allocate_legacy(
        &self,
        request: KapslDeviceAllocationRequestV1,
    ) -> Result<KapslDeviceAllocationV1, String> {
        if self.require_scoped {
            return Err(
                "backend requires scoped allocation; the legacy callback cannot bypass ownership"
                    .into(),
            );
        }
        if request.reserved != 0
            || request.flags != 0
            || request.device_id != self.device_id
            || request.model_id != self.model_id
            || request.replica_id != self.replica_id
        {
            return Err("invalid legacy device allocation ownership or flags".into());
        }
        let mut ledger = self.ledger.lock().unwrap_or_else(|p| p.into_inner());
        if !ledger.enabled {
            return Err("native allocator is closed for this lifecycle".into());
        }
        let (operation, ids) = if let Some(operation) = ledger.model_operation {
            (operation, Vec::new())
        } else {
            let mut operations = ledger.requests.values().map(|r| r.operation);
            let first = operations
                .next()
                .ok_or("legacy allocation has no active owner")?;
            if operations.any(|operation| operation != first) {
                return Err("legacy allocation has ambiguous request ownership".into());
            }
            if ledger.requests.values().any(|r| {
                r.cancelled
                    || r.cancellation
                        .as_ref()
                        .is_some_and(CancellationToken::is_cancelled)
            }) {
                return Err("legacy allocation request has been cancelled".into());
            }
            (first, ledger.requests.keys().copied().collect::<Vec<_>>())
        };
        let kind = match ids.len() {
            0 => KAPSL_ALLOCATION_SCOPE_REPLICA,
            1 => KAPSL_ALLOCATION_SCOPE_REQUEST,
            _ => KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH,
        };
        // Scope ID zero is diagnostic-only for the legacy ABI. It never enters
        // the adapter's scoped-ID namespace or relaxes the scoped contract.
        let scope = Arc::new(AllocationScope {
            kind,
            id: 0,
            model_id: self.model_id,
            replica_id: self.replica_id,
            request_ids: ids,
            operation,
        });
        self.allocate_locked(
            &mut ledger,
            scope,
            request.memory_kind,
            request.allocation_class,
            request.bytes,
            request.alignment,
        )
    }

    fn allocate_locked(
        &self,
        ledger: &mut AllocationLedger,
        scope: Arc<AllocationScope>,
        memory_kind: u32,
        class: u32,
        bytes: u64,
        alignment: u64,
    ) -> Result<KapslDeviceAllocationV1, String> {
        let supported_class = matches!(
            class,
            KAPSL_ALLOCATION_CLASS_WEIGHTS
                | KAPSL_ALLOCATION_CLASS_WORKSPACE
                | KAPSL_ALLOCATION_CLASS_KV
                | KAPSL_ALLOCATION_CLASS_REQUEST
                | KAPSL_ALLOCATION_CLASS_OTHER
        );
        let Some(allocator) = self.allocator_for(memory_kind).filter(|_| supported_class) else {
            return Err("unsupported device memory kind or allocation class".into());
        };
        let bytes = usize::try_from(bytes).map_err(|_| "allocation bytes exceed this platform")?;
        let alignment =
            usize::try_from(alignment).map_err(|_| "allocation alignment exceeds this platform")?;
        if bytes == 0 || !alignment.is_power_of_two() || bytes.checked_add(alignment - 1).is_none()
        {
            return Err("invalid device allocation size or alignment".into());
        }
        let id = NEXT_ALLOCATION_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| "native allocation IDs exhausted")?;
        let mut allocated = allocator.allocate(class, bytes, alignment);
        if allocated.is_err() {
            // Memory that frees have given back and no fence has released yet
            // is memory this call may need. Release it now, then try again.
            if let Some(deferred) = self.deferred.as_ref().filter(|d| d.has_pending()) {
                match deferred.drain() {
                    Ok(()) => allocated = allocator.allocate(class, bytes, alignment),
                    Err(error) => log::warn!(
                        "native allocation on device {} could not release freed memory first: {error}",
                        self.device_id
                    ),
                }
            }
        }
        let storage = match allocated {
            Ok(storage) => storage,
            Err(error) => {
                if allocator.elastic_bytes().is_some() {
                    ledger.refused.insert(scope.operation);
                }
                return Err(format!(
                    "device {} scope {scope:?}: {error}",
                    self.device_id
                ));
            }
        };
        let allocation = KapslDeviceAllocationV1 {
            struct_size: std::mem::size_of::<KapslDeviceAllocationV1>() as u32,
            reserved: 0,
            allocation_id: id,
            device_ptr: storage.pointer() as *mut c_void,
            granted_bytes: storage.bytes() as u64,
        };
        log::debug!(
            "native governed allocate id={id} device={} class={class} bytes={} scope={scope:?}",
            self.device_id,
            allocation.granted_bytes
        );
        ledger.allocations.insert(
            id,
            LiveAllocation {
                storage,
                memory_kind,
                class,
                scope,
            },
        );
        Ok(allocation)
    }

    fn free(&self, returned: KapslDeviceAllocationV1) -> Result<(), String> {
        let mut timing = self.request_profile.start("free", 0);
        if returned.reserved != 0 || returned.allocation_id == 0 {
            return Err("invalid device free identity".into());
        }
        timing.mark("validate_header");
        let mut ledger = self.ledger.lock().unwrap_or_else(|p| p.into_inner());
        timing.mark("ledger_lock");
        let allocation = ledger
            .allocations
            .get(&returned.allocation_id)
            .ok_or("device free references an unknown allocation ID")?;
        if allocation.storage.pointer() != returned.device_ptr as usize
            || allocation.storage.bytes() as u64 != returned.granted_bytes
        {
            return Err("device free pointer or bytes do not match its allocation ID".into());
        }
        if allocation.scope.request_ids.len() == 1 {
            timing.request_id(allocation.scope.request_ids[0]);
        }
        timing.mark("validate_identity");
        if let Some(deferred) = &self.deferred {
            // The range goes back to its pool only after a fence that begins
            // after this call. The pack is told at once; no lock is held
            // while the device is waited for.
            let allocation = ledger
                .allocations
                .remove(&returned.allocation_id)
                .ok_or("device free references an unknown allocation ID")?;
            drop(ledger);
            timing.mark("remove_from_ledger");
            log::debug!(
                "native governed free deferred id={} device={} class={} bytes={} scope={:?}",
                returned.allocation_id,
                self.device_id,
                allocation.class,
                returned.granted_bytes,
                allocation.scope
            );
            deferred.defer(allocation.storage);
            timing.mark("defer_free");
            return Ok(());
        }
        // A successful free makes the range immediately reusable by another
        // model. Never rely on an adapter's declaration that it synchronized.
        self.fence()?;
        timing.mark("synchronize_before_free");
        allocation.storage.free()?;
        timing.mark("pool_free");
        log::debug!(
            "native governed free id={} device={} class={} bytes={} scope={:?}",
            returned.allocation_id,
            self.device_id,
            allocation.class,
            returned.granted_bytes,
            allocation.scope
        );
        ledger.allocations.remove(&returned.allocation_id);
        timing.mark("log_and_accounting");
        Ok(())
    }

    fn reclaim(&self) -> Result<(), String> {
        let mut ledger = self.ledger.lock().unwrap_or_else(|p| p.into_inner());
        ledger.enabled = false;
        ledger.cleanup_pending = true;
        if !ledger.requests.is_empty() || ledger.model_operation.is_some() {
            return Err("cannot reclaim memory while native calls are active".into());
        }
        // Nothing to wait for without a live allocation.
        if !ledger.allocations.is_empty() {
            self.fence()?;
        }
        let ids: Vec<_> = ledger.allocations.keys().copied().collect();
        let mut failure = None;
        for id in ids {
            let allocation = &ledger.allocations[&id];
            log::warn!(
                "reclaim native allocation id={id} device={} class={} bytes={} scope={:?}",
                self.device_id,
                allocation.class,
                allocation.storage.bytes(),
                allocation.scope
            );
            match allocation.storage.free() {
                Ok(()) => {
                    ledger.allocations.remove(&id);
                }
                Err(error) => {
                    failure = Some(error);
                }
            }
        }
        if failure.is_none() {
            // Memory freed but still waiting for its fence goes back to its
            // pool before the pool itself is given back.
            if let Some(deferred) = &self.deferred {
                failure = deferred.drain().err();
            }
        }
        if failure.is_none() {
            failure = self
                .device
                .as_ref()
                .and_then(|device| device.release().err());
        }
        ledger.cleanup_pending = failure.is_some();
        failure.map_or(Ok(()), Err)
    }
}

impl Drop for GovernedDeviceHost {
    fn drop(&mut self) {
        if let Err(error) = self.reclaim() {
            log::error!("native allocation cleanup failed; unreclaimed ranges remain charged and unavailable: {error}");
            // Retain the pool and allocation tokens when synchronization or a
            // free failed. Reusing or dropping potentially busy storage would
            // violate isolation; process teardown is the terminal boundary.
            let ledger = self.ledger.get_mut().unwrap_or_else(|p| p.into_inner());
            for (_, allocation) in ledger.allocations.drain() {
                std::mem::forget(allocation);
            }
            if let Some(deferred) = &self.deferred {
                deferred.forget_pending();
            }
        }
        if let Some(deferred) = &self.deferred {
            deferred.close();
        }
    }
}

// Read only the size prefix until the caller proves a complete ABI object.
/// The host's extension query. `user_data` is the replica's
/// `kapsl-kv-native` v1 table, or null when its pack's KV is its own; no
/// other extension is offered.
unsafe extern "C" fn query_extension(
    user_data: *mut c_void,
    name: KapslSlice,
    version: u32,
) -> *const c_void {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the adapter lends the name for this call.
        let name = unsafe { name.as_bytes() };
        if name == Some(KAPSL_NATIVE_KV_EXTENSION_NAME) && version == KAPSL_NATIVE_KV_VERSION {
            user_data as *const c_void
        } else {
            std::ptr::null()
        }
    }))
    .unwrap_or(std::ptr::null())
}

unsafe fn read_sized<T: Copy>(pointer: *const T) -> Result<T, String> {
    if pointer.is_null() || !(pointer as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return Err("null or misaligned native allocator argument".into());
    }
    // SAFETY: non-null input storage includes its u32 size prefix by ABI contract.
    if unsafe { pointer.cast::<u32>().read() } < std::mem::size_of::<T>() as u32 {
        return Err("truncated native allocator argument".into());
    }
    // SAFETY: the advertised size covers the complete object.
    Ok(unsafe { pointer.read() })
}

unsafe extern "C" fn allocate_device_scoped(
    user_data: *mut c_void,
    request: *const KapslScopedDeviceAllocationRequestV1,
    out: *mut KapslDeviceAllocationV1,
) -> i32 {
    allocation_callback(user_data, out, |host| {
        // SAFETY: pointers are borrowed for the synchronous host callback.
        unsafe { host.allocate_scoped(read_sized(request)?) }
    })
}

unsafe extern "C" fn allocate_device(
    user_data: *mut c_void,
    request: *const KapslDeviceAllocationRequestV1,
    out: *mut KapslDeviceAllocationV1,
) -> i32 {
    allocation_callback(user_data, out, |host| {
        // SAFETY: request remains borrowed for this callback.
        host.allocate_legacy(unsafe { read_sized(request)? })
    })
}

fn allocation_callback(
    user_data: *mut c_void,
    out: *mut KapslDeviceAllocationV1,
    allocate: impl FnOnce(&GovernedDeviceHost) -> Result<KapslDeviceAllocationV1, String>,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if user_data.is_null()
            || out.is_null()
            || !(out as usize).is_multiple_of(std::mem::align_of::<KapslDeviceAllocationV1>())
        {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: caller supplies a writable output slot and the retained host context.
        unsafe {
            *out = KapslDeviceAllocationV1::empty();
        }
        let host = unsafe { &*user_data.cast::<GovernedDeviceHost>() };
        match allocate(host) {
            Ok(allocation) => {
                unsafe {
                    *out = allocation;
                }
                KAPSL_STATUS_OK
            }
            Err(error) => {
                log::error!(
                    "native governed allocation rejected device={} model={} replica={}: {error}",
                    host.device_id,
                    host.model_id,
                    host.replica_id
                );
                KAPSL_STATUS_BACKEND_ERROR
            }
        }
    }))
    .unwrap_or(KAPSL_STATUS_PANIC)
}

unsafe extern "C" fn free_device(
    user_data: *mut c_void,
    allocation: *const KapslDeviceAllocationV1,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if user_data.is_null() {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        }
        let host = unsafe { &*user_data.cast::<GovernedDeviceHost>() };
        let result = unsafe { read_sized(allocation) }.and_then(|allocation| host.free(allocation));
        match result {
            Ok(()) => KAPSL_STATUS_OK,
            Err(error) => {
                log::error!("native governed free rejected: {error}");
                KAPSL_STATUS_BACKEND_ERROR
            }
        }
    }))
    .unwrap_or(KAPSL_STATUS_PANIC)
}

unsafe extern "C" fn synchronize_device(user_data: *mut c_void, device_id: u32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if user_data.is_null() {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        }
        let host = unsafe { &*user_data.cast::<GovernedDeviceHost>() };
        if device_id != host.device_id {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        }
        let mut timing = host.request_profile.start("synchronize_callback", 0);
        let result = host.fence();
        timing.mark("device_synchronize");
        match result {
            Ok(()) => KAPSL_STATUS_OK,
            Err(error) => {
                log::error!("native device synchronization failed: {error}");
                KAPSL_STATUS_BACKEND_ERROR
            }
        }
    }))
    .unwrap_or(KAPSL_STATUS_PANIC)
}

/// The runtime's name for an allocation class of the ABI.
fn runtime_class(class: u32) -> Option<RuntimeMemoryClass> {
    match class {
        KAPSL_ALLOCATION_CLASS_WEIGHTS => Some(RuntimeMemoryClass::PersistentWeights),
        KAPSL_ALLOCATION_CLASS_WORKSPACE => Some(RuntimeMemoryClass::TransientWorkspace),
        KAPSL_ALLOCATION_CLASS_KV => Some(RuntimeMemoryClass::KvCache),
        KAPSL_ALLOCATION_CLASS_REQUEST => Some(RuntimeMemoryClass::RequestTransient),
        KAPSL_ALLOCATION_CLASS_OTHER => Some(RuntimeMemoryClass::ExternallyOwned),
        _ => None,
    }
}

/// Serves `KAPSL_MEMORY_HOST` from the process heap. Each allocation is
/// admitted against the runtime's host budget before it is made, and its
/// reservation is released only after the memory is.
pub(super) struct HostAllocator {
    memory: Arc<MemoryAuthority>,
    owner: MemoryOwner,
}

impl HostAllocator {
    pub(super) fn new(memory: Arc<MemoryAuthority>, model_id: u32, replica_id: u32) -> Self {
        Self {
            memory,
            owner: MemoryOwner::new(model_id, replica_id),
        }
    }
}

struct HostStorage {
    pointer: usize,
    layout: Layout,
    /// Taken by `free`, so a repeated free is an error, not a double free.
    lease: Mutex<Option<GovernedHostLease>>,
}

impl DeviceAllocator for HostAllocator {
    fn allocate(
        &self,
        class: u32,
        bytes: usize,
        alignment: usize,
    ) -> Result<Box<dyn DeviceAllocation>, String> {
        let class = runtime_class(class).ok_or("unknown host allocation class")?;
        let layout = Layout::from_size_align(bytes, alignment).map_err(|e| e.to_string())?;
        let lease = self.memory.admit_governed_host(self.owner, class, bytes)?;
        // SAFETY: allocate_locked rejects zero-byte requests, so the layout is non-empty.
        let pointer = unsafe { std::alloc::alloc(layout) };
        if pointer.is_null() {
            return Err(format!("host allocation of {bytes} bytes failed"));
        }
        Ok(Box::new(HostStorage {
            pointer: pointer as usize,
            layout,
            lease: Mutex::new(Some(lease)),
        }))
    }

    fn synchronize(&self) -> Result<(), String> {
        Ok(())
    }
}

impl DeviceAllocation for HostStorage {
    fn pointer(&self) -> usize {
        self.pointer
    }
    fn bytes(&self) -> usize {
        self.layout.size()
    }
    fn free(&self) -> Result<(), String> {
        let lease = self
            .lease
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
            .ok_or("host allocation was already freed")?;
        // SAFETY: allocated in HostAllocator::allocate with this layout, and
        // taking the lease above makes this the only free.
        unsafe { std::alloc::dealloc(self.pointer as *mut u8, self.layout) };
        drop(lease);
        Ok(())
    }
}

/// Serves `KAPSL_MEMORY_CUDA` from the replica's own elastic pools.
#[cfg(any(feature = "gpu-device-pool", test))]
struct ElasticAllocator {
    memory: Arc<ElasticReplicaMemory>,
    /// Waits for all device work that may touch the memory.
    fence: Box<dyn Fn() -> Result<(), String> + Send + Sync>,
}

#[cfg(any(feature = "gpu-device-pool", test))]
impl DeviceAllocator for ElasticAllocator {
    fn allocate(
        &self,
        class: u32,
        bytes: usize,
        alignment: usize,
    ) -> Result<Box<dyn DeviceAllocation>, String> {
        let class = runtime_class(class).ok_or("unknown device allocation class")?;
        let allocation = self.memory.allocate(class, bytes, alignment)?;
        Ok(Box::new(allocation))
    }

    fn synchronize(&self) -> Result<(), String> {
        (self.fence)()
    }

    fn elastic_bytes(&self) -> Option<usize> {
        Some(self.memory.mapped_bytes())
    }

    fn release(&self) -> Result<(), String> {
        if !self.memory.is_open() {
            return Ok(());
        }
        self.synchronize()?;
        // SAFETY: the host calls this when no allocation is left, and the
        // device has just finished its work.
        unsafe { self.memory.release_after_fence() }
    }
}

#[cfg(any(feature = "gpu-device-pool", test))]
impl DeviceAllocation for ElasticAllocation {
    fn pointer(&self) -> usize {
        self.address()
    }
    fn bytes(&self) -> usize {
        ElasticAllocation::bytes(self)
    }
    fn free(&self) -> Result<(), String> {
        // GovernedDeviceHost has fenced the device before it frees.
        ElasticAllocation::free(self)
    }
}

#[cfg(feature = "gpu-device-pool")]
use kapsl_engine_core::runtime::memory::gpu_pool::{
    GpuAllocationLease, GpuDevicePool, GpuRegionRequest,
};
#[cfg(feature = "gpu-device-pool")]
use kapsl_engine_core::runtime::memory::ElasticReplicaRequest;
#[cfg(feature = "gpu-device-pool")]
use kapsl_hal::gpu_arena::{PoolAllocationClass, PoolBackend, PoolOwner};

#[cfg(feature = "gpu-device-pool")]
struct GpuAllocator {
    pool: Arc<GpuDevicePool>,
    backend: PoolBackend,
    model_id: u32,
    replica_id: u32,
}

#[cfg(feature = "gpu-device-pool")]
struct GpuStorage {
    allocation: GpuAllocationLease,
}

#[cfg(feature = "gpu-device-pool")]
impl DeviceAllocator for GpuAllocator {
    fn allocate(
        &self,
        class: u32,
        bytes: usize,
        alignment: usize,
    ) -> Result<Box<dyn DeviceAllocation>, String> {
        let class = match class {
            KAPSL_ALLOCATION_CLASS_WEIGHTS => PoolAllocationClass::PersistentWeights,
            KAPSL_ALLOCATION_CLASS_WORKSPACE => PoolAllocationClass::TransientWorkspace,
            KAPSL_ALLOCATION_CLASS_KV => PoolAllocationClass::KvCache,
            KAPSL_ALLOCATION_CLASS_REQUEST => PoolAllocationClass::RequestTransient,
            KAPSL_ALLOCATION_CLASS_OTHER => PoolAllocationClass::ExternallyOwned,
            _ => return Err("unknown device allocation class".into()),
        };
        let owner = PoolOwner::new(self.backend, self.model_id, self.replica_id, class);
        let region = self.pool.acquire_region(GpuRegionRequest::Local {
            owner,
            bytes,
            alignment,
        })?;
        let allocation = region.allocate(owner, bytes, alignment)?;
        Ok(Box::new(GpuStorage { allocation }))
    }

    fn synchronize(&self) -> Result<(), String> {
        synchronize_context(&self.pool)
    }
}

/// Wait for all work in the CUDA context of the device of `pool`.
#[cfg(feature = "gpu-device-pool")]
fn synchronize_context(pool: &GpuDevicePool) -> Result<(), String> {
    pool.device()
        .context()
        .bind_to_thread()
        .map_err(|e| e.to_string())?;
    // The stream's own synchronize waits only for the pool's stream. Native
    // backends may use independent nonblocking streams in this context;
    // every preceding use must finish before governed memory is reusable.
    // SAFETY: bind_to_thread above made the retained pool context current.
    unsafe { cudarc::driver::sys::cuCtxSynchronize() }
        .result()
        .map_err(|e| e.to_string())
}

#[cfg(feature = "gpu-device-pool")]
impl DeviceAllocation for GpuStorage {
    fn pointer(&self) -> usize {
        self.allocation.pointer().unwrap_or(0)
    }
    fn bytes(&self) -> usize {
        self.allocation.bytes()
    }
    fn free(&self) -> Result<(), String> {
        // SAFETY: GovernedDeviceHost fences every CUDA context user before
        // releasing these allocations, including backend nonblocking streams.
        unsafe { self.allocation.release_after_fence() }
    }
}

#[cfg(test)]
pub(super) mod tests;
