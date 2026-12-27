#[cfg(feature = "gpu-device-pool")]
use crate::native::allocator::GpuAllocator;
use crate::native::allocator::{
    AllocationLedger, DeviceAllocation, DeviceAllocator, ElasticAllocator, FreePolicy,
    HostAllocator, NativeBackendHost,
};
use kapsl_backend_abi::*;
use kapsl_engine_api::{CancellationToken, MemoryReport};
#[cfg(feature = "gpu-device-pool")]
use kapsl_engine_core::runtime::memory::gpu_pool::GpuDevicePool;
use kapsl_engine_core::runtime::memory::{
    ElasticKvPolicy, ElasticReplicaMemory, ElasticReplicaRequest, ElasticTestBacking,
    MemoryAllocationClass as RuntimeMemoryClass, MemoryAuthority, MemoryOwner,
};
use kapsl_engine_core::runtime::model::request_profile::RequestProfile;
use kapsl_engine_core::runtime::resources::RuntimeResources;
use std::collections::{BTreeMap, HashMap, HashSet};
#[cfg(feature = "gpu-device-pool")]
use std::ffi::c_void;
#[cfg(feature = "gpu-device-pool")]
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

type Owner = (u32, u32);

#[derive(Default)]
pub(crate) struct FakePool {
    state: Mutex<FakePoolState>,
}

#[derive(Default)]
struct FakePoolState {
    owners: HashMap<Owner, usize>,
    live: HashMap<usize, (Owner, usize)>,
    next: usize,
    syncs: usize,
    synchronized: HashSet<usize>,
    frees: usize,
    fail_sync: bool,
    fail_free: bool,
    panic_allocate: bool,
    /// The first fence waits for this to open.
    gate: Option<Arc<Gate>>,
    /// The next fences fail as if a stream of the context were in capture.
    capture_for: usize,
}

/// Holds a fence until a test lets it go.
#[derive(Default)]
pub(crate) struct Gate {
    open: Mutex<bool>,
    opened: Condvar,
}

impl Gate {
    fn wait(&self) {
        let mut open = self.open.lock().unwrap();
        while !*open {
            open = self.opened.wait(open).unwrap();
        }
    }

    pub(crate) fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.opened.notify_all();
    }
}

const CAPTURE_ERROR: &str = "DriverError(CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, \"operation not permitted when stream is capturing\")";

impl FakePool {
    pub(crate) fn host(
        self: &Arc<Self>,
        model: u32,
        replica: u32,
        quota: usize,
    ) -> NativeBackendHost {
        self.state
            .lock()
            .unwrap()
            .owners
            .insert((model, replica), quota);
        NativeBackendHost::with_allocator(
            Some(Arc::new(FakeAllocator {
                pool: Arc::clone(self),
                owner: (model, replica),
            })),
            None,
            0,
            model,
            replica,
            true,
        )
    }

    /// Like [`Self::host`], with frees that wait for a fence in the background.
    pub(crate) fn host_deferred(
        self: &Arc<Self>,
        model: u32,
        replica: u32,
        quota: usize,
    ) -> NativeBackendHost {
        self.state
            .lock()
            .unwrap()
            .owners
            .insert((model, replica), quota);
        NativeBackendHost::with_free_policy(
            Some(Arc::new(FakeAllocator {
                pool: Arc::clone(self),
                owner: (model, replica),
            })),
            None,
            0,
            model,
            replica,
            true,
            FreePolicy::Deferred,
        )
    }

    /// The first fence of the pool does not end until the gate is opened.
    pub(crate) fn block_first_fence(&self) -> Arc<Gate> {
        let gate = Arc::new(Gate::default());
        self.state.lock().unwrap().gate = Some(Arc::clone(&gate));
        gate
    }

    pub(crate) fn capture_for(&self, fences: usize) {
        self.state.lock().unwrap().capture_for = fences;
    }

    pub(crate) fn fences_started(&self) -> usize {
        self.state.lock().unwrap().syncs
    }

    pub(crate) fn bytes(&self, owner: Owner) -> usize {
        self.state
            .lock()
            .unwrap()
            .live
            .values()
            .filter(|(o, _)| *o == owner)
            .map(|(_, bytes)| bytes)
            .sum()
    }

    pub(crate) fn fail_sync(&self, fail: bool) {
        self.state.lock().unwrap().fail_sync = fail;
    }
}

struct FakeAllocator {
    pool: Arc<FakePool>,
    owner: Owner,
}
struct FakeStorage {
    pool: Arc<FakePool>,
    pointer: usize,
    bytes: usize,
}

impl DeviceAllocator for FakeAllocator {
    fn allocate(
        &self,
        _class: u32,
        bytes: usize,
        alignment: usize,
    ) -> Result<Box<dyn DeviceAllocation>, String> {
        let mut state = self.pool.state.lock().unwrap();
        if state.panic_allocate {
            drop(state);
            panic!("injected allocator panic");
        }
        let quota = *state
            .owners
            .get(&self.owner)
            .ok_or("fake owner has no admission")?;
        let used: usize = state
            .live
            .values()
            .filter(|(owner, _)| *owner == self.owner)
            .map(|(_, bytes)| bytes)
            .sum();
        let total: usize = state.live.values().map(|(_, bytes)| bytes).sum();
        if bytes > quota.saturating_sub(used) || bytes > 4096_usize.saturating_sub(total) {
            return Err("fake pool admission denied".into());
        }
        // No device or heap memory is exposed: adapter tests only use opaque
        // device handles. Deliberately recycle addresses when the pool empties.
        if state.live.is_empty() {
            state.next = 4096;
        }
        let pointer = state.next.next_multiple_of(alignment);
        state.next = pointer + bytes;
        state.synchronized.remove(&pointer);
        state.live.insert(pointer, (self.owner, bytes));
        Ok(Box::new(FakeStorage {
            pool: Arc::clone(&self.pool),
            pointer,
            bytes,
        }))
    }
    fn synchronize(&self) -> Result<(), String> {
        let mut state = self.pool.state.lock().unwrap();
        state.syncs += 1;
        if state.capture_for > 0 {
            state.capture_for -= 1;
            return Err(CAPTURE_ERROR.into());
        }
        if state.fail_sync {
            return Err("injected synchronization failure".into());
        }
        if let Some(gate) = state.gate.take() {
            drop(state);
            gate.wait();
            state = self.pool.state.lock().unwrap();
        }
        state.synchronized = state.live.keys().copied().collect();
        Ok(())
    }
}

impl DeviceAllocation for FakeStorage {
    fn pointer(&self) -> usize {
        self.pointer
    }
    fn bytes(&self) -> usize {
        self.bytes
    }
    fn free(&self) -> Result<(), String> {
        let mut state = self.pool.state.lock().unwrap();
        if state.fail_free {
            return Err("injected free failure".into());
        }
        assert!(
            state.synchronized.remove(&self.pointer),
            "engine must synchronize before each reuse"
        );
        state
            .live
            .remove(&self.pointer)
            .ok_or("invalid fake free")?;
        state.frees += 1;
        Ok(())
    }
}

/// The elastic device memory of replica (7, 2), whose two pools hold at most
/// [`ELASTIC_POOL_BYTES`] each and map nothing.
pub(crate) struct ElasticFixture {
    pub(crate) memory: Arc<ElasticReplicaMemory>,
    pub(crate) backing: ElasticTestBacking,
    fences: Arc<AtomicUsize>,
    _resources: Arc<RuntimeResources>,
}

/// The least a test pool holds: one unit of its mapping.
pub(crate) const ELASTIC_POOL_BYTES: usize = 2 << 20;

impl ElasticFixture {
    pub(crate) fn new() -> Self {
        let resources = RuntimeResources::new(&cpu_host()).unwrap();
        let backing = ElasticTestBacking::default();
        let memory = resources.elastic_kv().replica_for_test(
            ElasticReplicaRequest {
                device_id: 0,
                model_id: 7,
                replica_id: 2,
                max_runs: 2,
                policy: ElasticKvPolicy::default(),
            },
            ELASTIC_POOL_BYTES,
            &backing,
        );
        Self {
            memory,
            backing,
            fences: Arc::default(),
            _resources: resources,
        }
    }

    pub(crate) fn host(&self) -> NativeBackendHost {
        let fences = Arc::clone(&self.fences);
        NativeBackendHost::with_allocator(
            Some(Arc::new(ElasticAllocator {
                memory: Arc::clone(&self.memory),
                fence: Box::new(move || {
                    fences.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }),
            })),
            None,
            0,
            7,
            2,
            true,
        )
    }

    pub(crate) fn host_deferred(&self) -> NativeBackendHost {
        let fences = Arc::clone(&self.fences);
        NativeBackendHost::with_free_policy(
            Some(Arc::new(ElasticAllocator {
                memory: Arc::clone(&self.memory),
                fence: Box::new(move || {
                    fences.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }),
            })),
            None,
            0,
            7,
            2,
            true,
            FreePolicy::Deferred,
        )
    }

    fn fences(&self) -> usize {
        self.fences.load(Ordering::Acquire)
    }
}

fn cpu_host() -> kapsl_hal::device::DeviceInfo {
    kapsl_hal::device::DeviceInfo {
        cpu_cores: 1,
        total_memory: 10 * 1024 * 1024,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: Vec::new(),
    }
}

fn request(kind: u32, id: u64, ids: &[u64]) -> KapslScopedDeviceAllocationRequestV1 {
    KapslScopedDeviceAllocationRequestV1::new(
        0,
        KAPSL_MEMORY_CUDA,
        KAPSL_ALLOCATION_CLASS_WORKSPACE,
        KapslDeviceAllocationScopeV1::new(kind, id, 7, 2, ids),
        128,
        64,
    )
}

fn allocate(
    host: &NativeBackendHost,
    request: &KapslScopedDeviceAllocationRequestV1,
) -> Result<KapslDeviceAllocationV1, i32> {
    let table = &host.table.base;
    let mut result = KapslDeviceAllocationV1::empty();
    let status = unsafe {
        table.allocate_device_scoped.unwrap()(table.base.user_data, request, &mut result)
    };
    if status == KAPSL_STATUS_OK {
        Ok(result)
    } else {
        assert_eq!(result.allocation_id, 0);
        assert!(result.device_ptr.is_null());
        Err(status)
    }
}

fn free(host: &NativeBackendHost, allocation: &KapslDeviceAllocationV1) -> i32 {
    unsafe { host.table.base.base.free_device.unwrap()(host.table.base.base.user_data, allocation) }
}

#[test]
fn extended_table_and_all_scopes_preserve_charge_until_matching_free() {
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 1024);
    let extension = unsafe { KapslBackendHostScopedAllocatorV1::from_base(host.table()) }.unwrap();
    // The host-extension query follows the scoped allocator.
    assert_eq!(
        extension.base.struct_size as usize,
        std::mem::size_of::<KapslBackendHostExtensionsV1>()
    );
    assert_eq!(
        extension.scoped_allocator_version,
        KAPSL_SCOPED_DEVICE_ALLOCATOR_VERSION
    );
    assert!(extension.is_well_formed());
    let model_call = host.begin_model_call().unwrap();
    let model = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).unwrap();
    let replica = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REPLICA, 2, &[])).unwrap();
    drop(model_call);
    let call = host.begin_requests([(11, None), (12, None)]).unwrap();
    let single = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REQUEST, 3, &[11])).unwrap();
    let batch = allocate(
        &host,
        &request(KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH, 4, &[11, 12]),
    )
    .unwrap();
    drop(call);
    assert_eq!(pool.bytes((7, 2)), 512);
    let report = host.actual_memory(MemoryReport::default());
    assert_eq!(report.allocations.len(), 4);
    assert!(report
        .allocations
        .iter()
        .any(|row| row.allocation_id.contains("scope-4-4/requests-[11, 12]")));
    for allocation in [model, replica, single, batch] {
        assert_eq!(free(&host, &allocation), KAPSL_STATUS_OK);
    }
    assert_eq!(pool.bytes((7, 2)), 0);
    assert!(host
        .actual_memory(MemoryReport::default())
        .allocations
        .is_empty());
}

const KIB: usize = 1024;

/// A governed host for owner (7, 2) whose host allocations draw on a
/// `host_budget`-byte authority; each budget group gets half of it.
fn host_memory_host(host_budget: usize) -> (NativeBackendHost, Arc<MemoryAuthority>) {
    let pool = Arc::new(FakePool::default());
    pool.state.lock().unwrap().owners.insert((7, 2), 1024);
    let memory = MemoryAuthority::with_host_budget_for_test(host_budget);
    let host = NativeBackendHost::with_allocator(
        Some(Arc::new(FakeAllocator {
            pool,
            owner: (7, 2),
        })),
        Some(Arc::new(HostAllocator::new(Arc::clone(&memory), 7, 2))),
        0,
        7,
        2,
        true,
    );
    (host, memory)
}

fn host_request(id: u64, bytes: usize) -> KapslScopedDeviceAllocationRequestV1 {
    let mut request = request(KAPSL_ALLOCATION_SCOPE_MODEL, id, &[]);
    request.memory_kind = KAPSL_MEMORY_HOST;
    request.bytes = bytes as u64;
    request
}

fn host_budget_has_room(memory: &Arc<MemoryAuthority>, bytes: usize) -> bool {
    memory
        .admit_governed_host(
            MemoryOwner::new(7, 2),
            RuntimeMemoryClass::TransientWorkspace,
            bytes,
        )
        .is_ok()
}

#[test]
fn governed_host_allocations_are_charged_to_the_host_budget_until_freed() {
    let (host, memory) = host_memory_host(1024 * KIB);
    let _call = host.begin_model_call().unwrap();

    let first = allocate(&host, &host_request(1, 256 * KIB)).unwrap();
    assert!((first.device_ptr as usize).is_multiple_of(64));
    // The engine hands out real, writable host memory.
    unsafe { std::ptr::write_bytes(first.device_ptr.cast::<u8>(), 0xab, 256 * KIB) };
    // 256 KiB of the 512 KiB workspace group is taken.
    assert!(allocate(&host, &host_request(2, 300 * KIB)).is_err());
    assert!(!host_budget_has_room(&memory, 300 * KIB));
    // Host bytes hold their own leases and stay out of the CUDA report.
    assert!(host
        .actual_memory(MemoryReport::default())
        .allocations
        .is_empty());

    assert_eq!(free(&host, &first), KAPSL_STATUS_OK);
    assert_ne!(free(&host, &first), KAPSL_STATUS_OK, "second free");
    assert!(host_budget_has_room(&memory, 300 * KIB));
}

#[test]
fn reclaim_returns_governed_host_memory_to_the_budget() {
    let (host, memory) = host_memory_host(1024 * KIB);
    let call = host.begin_model_call().unwrap();
    allocate(&host, &host_request(1, 400 * KIB)).unwrap();
    drop(call);
    assert!(!host_budget_has_room(&memory, 400 * KIB));

    host.reclaim().unwrap();
    assert_eq!(host.live_allocations(), 0);
    assert!(host_budget_has_room(&memory, 400 * KIB));
}

#[test]
fn host_only_instances_serve_host_memory_without_a_device() {
    let memory = MemoryAuthority::with_host_budget_for_test(1024 * KIB);
    let host = NativeBackendHost::with_allocator(
        None,
        Some(Arc::new(HostAllocator::new(memory, 7, 2))),
        0,
        7,
        2,
        true,
    );
    let _call = host.begin_model_call().unwrap();
    let allocation = allocate(&host, &host_request(1, 64 * KIB)).unwrap();
    assert!(
        allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 2, &[])).is_err(),
        "a host-only instance has no device memory to give"
    );
    let synchronize = host.table.base.base.synchronize_device.unwrap();
    assert_eq!(
        unsafe { synchronize(host.table.base.base.user_data, 0) },
        KAPSL_STATUS_OK
    );

    // With no device allocator, the adapter's own CUDA rows are left alone.
    let adapter = MemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "adapter".to_string(),
            domain: kapsl_engine_api::MemoryDomain::Cuda { device_id: 0 },
            class: kapsl_engine_api::MemoryAllocationClass::KvCache,
            source: kapsl_engine_api::MemoryAllocationSource::RuntimeManaged,
            bytes: 1,
        }],
    };
    assert_eq!(host.actual_memory(adapter.clone()), adapter);
    assert_eq!(free(&host, &allocation), KAPSL_STATUS_OK);
}

#[test]
fn governed_cpu_packs_get_a_host_only_allocator() {
    let resources = RuntimeResources::new(&cpu_host()).unwrap();
    let host =
        NativeBackendHost::new(&resources, "onnx", "cpu", 0, 7, 2, true, true, None).unwrap();
    let governed = host.allocator.as_ref().expect("governed host");
    assert!(governed.device.is_none());
    assert!(governed.host_memory.is_some());
}

#[test]
fn elastic_device_memory_is_fenced_before_reuse_and_keeps_its_own_charge() {
    let fixture = ElasticFixture::new();
    let host = fixture.host();
    let call = host.begin_model_call().unwrap();
    let first = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).unwrap();
    assert_eq!(fixture.fences(), 0);
    assert_eq!(free(&host, &first), KAPSL_STATUS_OK);
    assert_eq!(fixture.fences(), 1);
    // The next allocation gets the same address at once.
    let second = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 2, &[])).unwrap();
    assert_eq!(second.device_ptr, first.device_ptr);
    drop(call);

    // Neither the adapter's rows for the device nor the live allocations are
    // charged to the model's lease.
    let adapter = MemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "adapter".to_string(),
            domain: kapsl_engine_api::MemoryDomain::Cuda { device_id: 0 },
            class: kapsl_engine_api::MemoryAllocationClass::PersistentWeights,
            source: kapsl_engine_api::MemoryAllocationSource::RuntimeManaged,
            bytes: 1,
        }],
    };
    assert_eq!(host.actual_memory(adapter), MemoryReport::default());
    assert_eq!(host.elastic_bytes(), ELASTIC_POOL_BYTES);

    // What the backend left behind is freed, and the pools are unmapped.
    host.reclaim().unwrap();
    assert_eq!(host.live_allocations(), 0);
    assert!(!fixture.memory.is_open());
    assert_eq!(host.elastic_bytes(), 0);
}

#[test]
fn elastic_memory_that_fails_to_unmap_stays_charged_and_blocks_a_reload() {
    let fixture = ElasticFixture::new();
    let host = fixture.host();
    let call = host.begin_model_call().unwrap();
    let allocation = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).unwrap();
    assert_eq!(free(&host, &allocation), KAPSL_STATUS_OK);
    drop(call);

    fixture.backing.fail_release(true);
    assert!(host.reclaim().is_err());
    assert_eq!(host.elastic_bytes(), ELASTIC_POOL_BYTES);
    assert!(host.begin_model_call().is_err());

    fixture.backing.fail_release(false);
    host.reclaim().unwrap();
    assert_eq!(host.elastic_bytes(), 0);
    let _call = host.begin_model_call().unwrap();
    allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 2, &[])).unwrap();
}

#[test]
fn malformed_missing_and_foreign_scopes_never_reach_physical_allocator() {
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 1024);
    drop(host.begin_model_call().unwrap());
    let _call = host.begin_requests([(11, None), (12, None)]).unwrap();
    let ids = [11, 12];
    let valid = request(KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH, 1, &ids);
    let mut invalid = Vec::new();
    macro_rules! invalid { ($field:ident $(.$sub:ident)?, $value:expr) => {{ let mut r = valid; r.$field $(.$sub)? = $value; invalid.push(r); }}; }
    invalid!(struct_size, 4);
    invalid!(scope.struct_size, 4);
    invalid!(device_id, 1);
    invalid!(memory_kind, KAPSL_MEMORY_HOST);
    invalid!(allocation_class, 99);
    invalid!(flags, 1);
    invalid!(reserved, 1);
    invalid!(bytes, 0);
    invalid!(bytes, u64::MAX);
    invalid!(alignment, 0);
    invalid!(alignment, 3);
    invalid!(scope.scope_kind, 99);
    invalid!(scope.scope_id, 0);
    invalid!(scope.model_id, 8);
    invalid!(scope.replica_id, 3);
    invalid!(scope.reserved, 1);
    invalid!(scope.request_count, 0);
    invalid!(scope.request_count, u32::MAX);
    invalid!(scope.request_ids, std::ptr::null());
    invalid!(scope.scope_kind, KAPSL_ALLOCATION_SCOPE_REQUEST);
    for r in invalid {
        assert!(allocate(&host, &r).is_err(), "accepted {r:?}");
    }
    for ids in [[0, 11], [11, 11], [11, 99]] {
        assert!(allocate(
            &host,
            &request(KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH, 2, &ids)
        )
        .is_err());
    }
    assert!(allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 3, &[])).is_err());
    assert_eq!(pool.bytes((7, 2)), 0);
    assert!(pool.state.lock().unwrap().live.is_empty());
}

#[test]
fn truncated_callback_objects_are_rejected_before_reading_the_tail() {
    #[repr(C, align(8))]
    struct Prefix(u32);
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 1024);
    let prefix = Prefix(4);
    let mut result = KapslDeviceAllocationV1::empty();
    unsafe {
        assert_ne!(
            host.table.base.allocate_device_scoped.unwrap()(
                host.table.base.base.user_data,
                (&prefix as *const Prefix).cast(),
                &mut result
            ),
            KAPSL_STATUS_OK
        );
        assert_ne!(
            host.table.base.base.allocate_device.unwrap()(
                host.table.base.base.user_data,
                (&prefix as *const Prefix).cast(),
                &mut result
            ),
            KAPSL_STATUS_OK
        );
        assert_ne!(
            host.table.base.base.free_device.unwrap()(
                host.table.base.base.user_data,
                (&prefix as *const Prefix).cast()
            ),
            KAPSL_STATUS_OK
        );
        assert_ne!(
            host.table.base.allocate_device_scoped.unwrap()(
                host.table.base.base.user_data,
                std::ptr::null(),
                &mut result
            ),
            KAPSL_STATUS_OK
        );
        assert_ne!(
            host.table.base.allocate_device_scoped.unwrap()(
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut result
            ),
            KAPSL_STATUS_OK
        );
        assert_ne!(
            host.table.base.allocate_device_scoped.unwrap()(
                host.table.base.base.user_data,
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            KAPSL_STATUS_OK
        );
    }
}

#[test]
fn scopes_cannot_rebind_retire_then_reappear_or_mix_concurrent_calls() {
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 1024);
    drop(host.begin_model_call().unwrap());
    let first_call = host.begin_requests([(11, None)]).unwrap();
    let second_call = host.begin_requests([(12, None)]).unwrap();
    let allocation = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REQUEST, 1, &[11])).unwrap();
    assert!(allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REQUEST, 1, &[12])).is_err());
    assert!(allocate(
        &host,
        &request(KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH, 2, &[11, 12])
    )
    .is_err());
    drop(first_call);
    assert!(allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REQUEST, 3, &[11])).is_err());
    assert!(allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REQUEST, 1, &[12])).is_err());
    drop(second_call);
    assert_eq!(pool.bytes((7, 2)), 128);
    assert_eq!(free(&host, &allocation), KAPSL_STATUS_OK);
    host.reclaim().unwrap();
    let _load = host.begin_model_call().unwrap();
    assert!(allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).is_err());
}

#[test]
fn cancelled_scopes_stop_allocating_but_remain_freeable() {
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 1024);
    drop(host.begin_model_call().unwrap());
    let token = CancellationToken::new();
    let call = host
        .begin_requests([(11, Some(token.clone())), (12, None)])
        .unwrap();
    let allocation = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REQUEST, 1, &[11])).unwrap();
    token.cancel();
    assert!(allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REQUEST, 2, &[11])).is_err());
    assert!(allocate(
        &host,
        &request(KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH, 3, &[11, 12])
    )
    .is_err());
    host.allocator.as_ref().unwrap().cancel(12);
    assert!(allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REQUEST, 4, &[12])).is_err());
    assert_eq!(free(&host, &allocation), KAPSL_STATUS_OK);
    drop(call);
    host.reclaim().unwrap();
}

#[test]
fn admission_limits_cross_class_usage_and_failed_frees_stay_charged() {
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 128);
    let call = host.begin_model_call().unwrap();
    let allocation = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).unwrap();
    let mut second = request(KAPSL_ALLOCATION_SCOPE_REPLICA, 2, &[]);
    second.allocation_class = KAPSL_ALLOCATION_CLASS_KV;
    assert!(allocate(&host, &second).is_err());
    pool.fail_sync(true);
    assert_ne!(free(&host, &allocation), KAPSL_STATUS_OK);
    assert_eq!(pool.bytes((7, 2)), 128);
    assert_eq!(host.live_allocations(), 1);
    pool.fail_sync(false);
    pool.state.lock().unwrap().fail_free = true;
    assert_ne!(free(&host, &allocation), KAPSL_STATUS_OK);
    assert_eq!(host.live_allocations(), 1);
    pool.state.lock().unwrap().fail_free = false;
    assert_eq!(free(&host, &allocation), KAPSL_STATUS_OK);
    pool.state.lock().unwrap().owners.remove(&(7, 2));
    assert!(allocate(&host, &second).is_err());
    drop(call);
}

#[test]
fn frees_validate_instance_identity_size_pointer_and_reused_addresses() {
    let pool = Arc::new(FakePool::default());
    let first = pool.host(7, 2, 1024);
    let second = pool.host(8, 2, 1024);
    let call = first.begin_model_call().unwrap();
    let allocation = allocate(&first, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).unwrap();
    assert_ne!(free(&second, &allocation), KAPSL_STATUS_OK);
    for invalid in [
        KapslDeviceAllocationV1 {
            device_ptr: std::ptr::null_mut(),
            ..allocation
        },
        KapslDeviceAllocationV1 {
            granted_bytes: 64,
            ..allocation
        },
        KapslDeviceAllocationV1 {
            reserved: 1,
            ..allocation
        },
    ] {
        assert_ne!(free(&first, &invalid), KAPSL_STATUS_OK);
    }
    assert_eq!(free(&first, &allocation), KAPSL_STATUS_OK);
    assert_ne!(free(&first, &allocation), KAPSL_STATUS_OK);
    drop(call);
    let call = second.begin_model_call().unwrap();
    let mut r = request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[]);
    r.scope.model_id = 8;
    let replacement = allocate(&second, &r).unwrap();
    assert_eq!(replacement.device_ptr, allocation.device_ptr);
    assert_ne!(replacement.allocation_id, allocation.allocation_id);
    assert_ne!(free(&second, &allocation), KAPSL_STATUS_OK);
    drop(call);
    second.reclaim().unwrap();
    assert_eq!(pool.bytes((8, 2)), 0);
}

#[test]
fn scoped_adapter_cannot_use_legacy_callback_and_failed_cleanup_can_retry() {
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 1024);
    let call = host.begin_model_call().unwrap();
    let legacy = KapslDeviceAllocationRequestV1 {
        struct_size: std::mem::size_of::<KapslDeviceAllocationRequestV1>() as u32,
        device_id: 0,
        memory_kind: KAPSL_MEMORY_CUDA,
        allocation_class: KAPSL_ALLOCATION_CLASS_WEIGHTS,
        model_id: 7,
        replica_id: 2,
        flags: 0,
        reserved: 0,
        bytes: 128,
        alignment: 64,
    };
    let mut out = KapslDeviceAllocationV1::empty();
    assert_ne!(
        unsafe {
            host.table.base.base.allocate_device.unwrap()(
                host.table.base.base.user_data,
                &legacy,
                &mut out,
            )
        },
        KAPSL_STATUS_OK
    );
    allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).unwrap();
    assert!(host.reclaim().is_err());
    drop(call);
    pool.fail_sync(true);
    assert!(host.reclaim().is_err());
    assert_eq!(host.live_allocations(), 1);
    assert!(host.begin_model_call().is_err());
    pool.fail_sync(false);
    host.reclaim().unwrap();
    assert_eq!(pool.bytes((7, 2)), 0);
    assert!(allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 2, &[])).is_err());
}

#[test]
fn allocator_panics_do_not_unwind_across_the_abi() {
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 1024);
    let call = host.begin_model_call().unwrap();
    pool.state.lock().unwrap().panic_allocate = true;
    assert_eq!(
        allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).unwrap_err(),
        KAPSL_STATUS_PANIC
    );
    pool.state.lock().unwrap().panic_allocate = false;
    drop(call);
    host.reclaim().unwrap();
}

#[test]
fn retired_scope_ids_compact_without_accepting_reuse_or_order_assumptions() {
    let mut ledger = AllocationLedger::default();
    for id in [4, 2, 6, 1, 3, 5] {
        ledger.remember_scope_id(id).unwrap();
    }
    assert_eq!(ledger.used_scope_ids, BTreeMap::from([(1, 6)]));
    for id in 1..=6 {
        assert!(ledger.remember_scope_id(id).is_err());
    }
    ledger.remember_scope_id(u64::MAX).unwrap();
    assert!(ledger.remember_scope_id(u64::MAX).is_err());
}

#[test]
fn synchronize_callback_enforces_device_identity_and_propagates_failure() {
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 1024);
    let synchronize = host.table.base.base.synchronize_device.unwrap();
    let context = host.table.base.base.user_data;
    unsafe {
        assert_eq!(synchronize(context, 1), KAPSL_STATUS_INVALID_ARGUMENT);
        assert_eq!(
            synchronize(std::ptr::null_mut(), 0),
            KAPSL_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(pool.state.lock().unwrap().syncs, 0);
        assert_eq!(synchronize(context, 0), KAPSL_STATUS_OK);
        pool.fail_sync(true);
        assert_eq!(synchronize(context, 0), KAPSL_STATUS_BACKEND_ERROR);
        pool.fail_sync(false);
    }
}

#[test]
fn host_without_a_device_pool_does_not_advertise_allocator_callbacks() {
    let host = NativeBackendHost::from_allocator(None);
    assert!(unsafe { KapslBackendHostScopedAllocatorV1::from_base(host.table()) }.is_none());
    // It still answers extension queries, and offers nothing without KV.
    let extensions = unsafe { KapslBackendHostExtensionsV1::from_base(host.table()) }.unwrap();
    let name = KapslSlice::from_bytes(b"kapsl-kv-native");
    let query = extensions.query_extension.unwrap();
    assert!(unsafe { query(extensions.extension_user_data, name, 1) }.is_null());
    assert!(host.table.base.base.allocate_device.is_none());
    assert!(host.table.base.base.free_device.is_none());
    assert!(host.table.base.base.synchronize_device.is_none());
}

#[test]
fn allocation_profiling_preserves_failed_free_ownership_and_successful_sync() {
    let pool = Arc::new(FakePool::default());
    let mut host = pool.host(7, 2, 1024);
    Arc::get_mut(host.allocator.as_mut().unwrap())
        .unwrap()
        .request_profile = RequestProfile::enabled_for_test("engine.native.allocator", 7, 2);
    drop(host.begin_model_call().unwrap());
    let call = host.begin_requests([(11, None)]).unwrap();
    let allocation = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REQUEST, 1, &[11])).unwrap();
    drop(call);
    pool.fail_sync(true);
    assert_eq!(free(&host, &allocation), KAPSL_STATUS_BACKEND_ERROR);
    assert_eq!(pool.bytes((7, 2)), 128);
    pool.fail_sync(false);
    assert_eq!(free(&host, &allocation), KAPSL_STATUS_OK);
    assert_eq!(pool.bytes((7, 2)), 0);
    let profile = &host.allocator.as_ref().unwrap().request_profile;
    let mut reports = Vec::new();
    profile.flush(|line| {
        reports.push(
            serde_json::from_str::<serde_json::Value>(
                line.strip_prefix("KAPSL_REQUEST_PROFILE ").unwrap(),
            )
            .unwrap(),
        );
    });
    let records = reports[0]["records"].as_array().unwrap();
    assert_eq!(records.len(), 3);
    assert!(records.iter().all(|record| record["request_id"] == 11));
    let successful_free = records
        .iter()
        .find(|record| {
            record["operation"] == "free"
                && record["phases"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|phase| phase["name"] == "pool_free")
        })
        .unwrap();
    assert!(successful_free["phases"]
        .as_array()
        .unwrap()
        .iter()
        .any(|phase| phase["name"] == "synchronize_before_free"));
}

#[cfg(feature = "gpu-device-pool")]
#[test]
#[ignore = "manual CUDA driver regression; hosted PR checks remain CPU-only"]
fn native_context_fence_waits_for_nonblocking_backend_stream() {
    use cudarc::driver::{sys, CudaContext};
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    struct PendingWork {
        release: AtomicBool,
        completed: AtomicBool,
        timed_out: AtomicBool,
    }
    unsafe extern "C" fn pending_work(data: *mut c_void) {
        // SAFETY: the test retains this box until context synchronization below.
        let pending = unsafe { &*data.cast::<PendingWork>() };
        let deadline = Instant::now() + Duration::from_secs(5);
        while !pending.release.load(Ordering::Acquire) {
            if Instant::now() >= deadline {
                pending.timed_out.store(true, Ordering::Release);
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        // CUDA callbacks must not call CUDA APIs; this only signals host state.
        pending.completed.store(true, Ordering::Release);
    }

    let device = CudaContext::new(0).unwrap().default_stream();
    let pool = GpuDevicePool::new(device.clone(), 0);
    let _arena = pool
        .install_arena(Arc::new(
            kapsl_hal::gpu_arena_region::GpuArenaRegion::new(device.clone(), 1024 * 1024).unwrap(),
        ))
        .unwrap();
    let allocator = GpuAllocator {
        pool,
        backend: kapsl_hal::pool_backend::PoolBackend::from_static("mock-pack"),
        model_id: 0,
        replica_id: 0,
    };
    let mut pending = Box::new(PendingWork {
        release: AtomicBool::new(false),
        completed: AtomicBool::new(false),
        timed_out: AtomicBool::new(false),
    });
    // SAFETY: the retained primary context is current. This stream is destroyed
    // only after its callback completes, including when an assertion fails.
    unsafe {
        let mut stream = std::ptr::null_mut();
        sys::cuStreamCreate(
            &mut stream,
            sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
        )
        .result()
        .unwrap();
        let submitted = sys::cuLaunchHostFunc(
            stream,
            Some(pending_work),
            (&mut *pending as *mut PendingWork).cast(),
        )
        .result();
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            submitted.unwrap();
            // Demonstrate the old primitive leaves the backend stream pending.
            device.synchronize().unwrap();
            assert_eq!(
                sys::cuStreamQuery(stream),
                sys::CUresult::CUDA_ERROR_NOT_READY
            );
            assert!(!pending.completed.load(Ordering::Acquire));
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    std::thread::sleep(Duration::from_millis(50));
                    pending.release.store(true, Ordering::Release);
                });
                allocator.synchronize().unwrap();
                assert!(pending.completed.load(Ordering::Acquire));
                assert_eq!(sys::cuStreamQuery(stream), sys::CUresult::CUDA_SUCCESS);
            });
            assert!(!pending.timed_out.load(Ordering::Acquire));
        }));
        pending.release.store(true, Ordering::Release);
        sys::cuCtxSynchronize().result().unwrap();
        sys::cuStreamDestroy_v2(stream).result().unwrap();
        if let Err(panic) = result {
            std::panic::resume_unwind(panic);
        }
    }
}

#[test]
fn a_refused_elastic_start_names_who_turned_elastic_memory_on() {
    use crate::native::allocator::elastic_refusal;
    let set = elastic_refusal(true, 0, "onnx", "no room");
    assert!(
        set.starts_with("the package turns elastic memory on"),
        "{set}"
    );
    assert!(set.ends_with("but device 0 cannot hold it for the native onnx pack: no room"));

    let default = elastic_refusal(false, 1, "onnx", "no room");
    assert!(!default.contains("the package turns"), "{default}");
    assert!(
        default.contains("on for this model by default"),
        "{default}"
    );
    assert!(default.contains("live_resize: false"), "{default}");
    assert!(default.ends_with("but device 1 cannot hold it for the native onnx pack: no room"));
}

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let began = std::time::Instant::now();
    while !done() {
        assert!(
            began.elapsed() < std::time::Duration::from_secs(10),
            "timed out waiting for {what}"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn deferred_host_with_a_live_range(
    pool: &Arc<FakePool>,
    quota: usize,
) -> (NativeBackendHost, KapslDeviceAllocationV1) {
    let host = pool.host_deferred(7, 2, quota);
    let call = host.begin_model_call().unwrap();
    let range = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).unwrap();
    drop(call);
    (host, range)
}

#[test]
fn a_deferred_free_returns_at_once_and_the_charge_stays_until_a_fence_has_run() {
    let pool = Arc::new(FakePool::default());
    let gate = pool.block_first_fence();
    let (host, range) = deferred_host_with_a_live_range(&pool, 1024);
    assert_eq!(free(&host, &range), KAPSL_STATUS_OK);
    // The fence has begun and cannot end. The pack has nothing live, and the
    // memory is still charged, because it is not back in its pool.
    wait_until("the fence to begin", || pool.fences_started() == 1);
    assert_eq!(host.live_allocations(), 0);
    assert_eq!(pool.bytes((7, 2)), 128);
    gate.open();
    wait_until("the release", || pool.bytes((7, 2)) == 0);
    // A second free of the same allocation is an unknown identity.
    assert_eq!(free(&host, &range), KAPSL_STATUS_BACKEND_ERROR);
}

#[test]
fn allocations_go_on_while_a_fence_waits() {
    let pool = Arc::new(FakePool::default());
    let gate = pool.block_first_fence();
    let (host, range) = deferred_host_with_a_live_range(&pool, 1024);
    assert_eq!(free(&host, &range), KAPSL_STATUS_OK);
    wait_until("the fence to begin", || pool.fences_started() == 1);
    // The ledger lock is not held while the device is waited for.
    let call = host.begin_model_call().unwrap();
    let other = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_REPLICA, 2, &[])).unwrap();
    drop(call);
    assert_eq!(pool.bytes((7, 2)), 256);
    assert_eq!(free(&host, &other), KAPSL_STATUS_OK);
    gate.open();
    wait_until("both releases", || pool.bytes((7, 2)) == 0);
}

#[test]
fn a_memory_shortage_releases_what_is_waiting_for_its_fence() {
    let pool = Arc::new(FakePool::default());
    // The worker's fence never ends; the allocation that needs room brings its own.
    let gate = pool.block_first_fence();
    let host = pool.host_deferred(7, 2, 1024);
    let call = host.begin_model_call().unwrap();
    let mut held = Vec::new();
    for id in 1..=8 {
        held.push(allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, id, &[])).unwrap());
    }
    assert!(allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 9, &[])).is_err());
    assert_eq!(free(&host, &held[0]), KAPSL_STATUS_OK);
    wait_until("the worker's fence to begin", || pool.fences_started() == 1);
    let again = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 10, &[]));
    assert!(
        again.is_ok(),
        "the quarantine was not drained for the shortage"
    );
    assert!(pool.fences_started() >= 2);
    gate.open();
    drop(call);
}

#[test]
fn reclaim_releases_what_is_waiting_for_its_fence_before_the_pool_is_given_back() {
    let pool = Arc::new(FakePool::default());
    let gate = pool.block_first_fence();
    let (host, range) = deferred_host_with_a_live_range(&pool, 1024);
    assert_eq!(free(&host, &range), KAPSL_STATUS_OK);
    wait_until("the fence to begin", || pool.fences_started() == 1);
    host.stop_allocating();
    // The worker's fence is still running; reclaim fences for itself.
    host.reclaim().unwrap();
    assert_eq!(pool.bytes((7, 2)), 0);
    gate.open();
}

#[test]
fn a_fence_that_meets_a_capture_does_not_reject_the_free() {
    let pool = Arc::new(FakePool::default());
    pool.capture_for(3);
    let (host, range) = deferred_host_with_a_live_range(&pool, 1024);
    assert_eq!(free(&host, &range), KAPSL_STATUS_OK);
    wait_until("the release after the capture", || pool.bytes((7, 2)) == 0);
    assert!(pool.fences_started() >= 4);
}

#[test]
fn a_capture_that_persists_keeps_the_memory_held_without_failing_the_pack() {
    let pool = Arc::new(FakePool::default());
    pool.capture_for(usize::MAX);
    let (host, range) = deferred_host_with_a_live_range(&pool, 1024);
    assert_eq!(free(&host, &range), KAPSL_STATUS_OK);
    wait_until("the fence to be tried", || pool.fences_started() >= 3);
    // Nothing went back to the pool, and the pack saw no error.
    assert_eq!(pool.bytes((7, 2)), 128);
    assert_eq!(host.live_allocations(), 0);
    // The capture ends: the memory is released.
    pool.capture_for(0);
    wait_until("the release", || pool.bytes((7, 2)) == 0);
}

#[test]
fn the_synchronize_callback_is_tried_again_while_a_stream_is_in_capture() {
    let pool = Arc::new(FakePool::default());
    let host = pool.host_deferred(7, 2, 1024);
    let synchronize = host.table.base.base.synchronize_device.unwrap();
    pool.capture_for(2);
    unsafe {
        assert_eq!(
            synchronize(host.table.base.base.user_data, 0),
            KAPSL_STATUS_OK
        );
    }
    assert_eq!(pool.fences_started(), 3);
}

#[test]
fn elastic_memory_freed_by_a_pack_goes_back_after_a_fence_and_not_before() {
    let fixture = ElasticFixture::new();
    let host = fixture.host_deferred();
    let call = host.begin_model_call().unwrap();
    let range = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).unwrap();
    assert_eq!(free(&host, &range), KAPSL_STATUS_OK);
    wait_until("a fence for the freed range", || fixture.fences() >= 1);
    assert_eq!(host.live_allocations(), 0);
    drop(call);
    host.stop_allocating();
    host.reclaim().unwrap();
}

#[test]
fn an_immediate_free_waits_for_its_fence_and_is_rejected_by_a_capture() {
    // What deferred frees remove: the host without them fences inside the free,
    // so a stream in capture makes the pack's free fail and keeps the range.
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 1024);
    let call = host.begin_model_call().unwrap();
    let range = allocate(&host, &request(KAPSL_ALLOCATION_SCOPE_MODEL, 1, &[])).unwrap();
    drop(call);
    pool.capture_for(1);
    assert_eq!(free(&host, &range), KAPSL_STATUS_BACKEND_ERROR);
    assert_eq!(host.live_allocations(), 1);
    assert_eq!(pool.bytes((7, 2)), 128);
    assert_eq!(free(&host, &range), KAPSL_STATUS_OK);
    assert_eq!(pool.bytes((7, 2)), 0);
}
