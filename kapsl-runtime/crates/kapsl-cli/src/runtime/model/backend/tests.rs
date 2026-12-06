use crate::runtime::memory::{
    MemoryAdmissionFailure, MemoryAllocationClass, MemoryClaim, MemoryDomain, MemoryOwner,
    MemoryPlan, PoolClients,
};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::backend::{
    create_runtime_backend_for_device_with_pool, planned_gguf_report_for_worker,
};
use crate::runtime::model::backend::{
    estimated_model_memory, isolated_reservation_line, isolated_worker_memory_report,
    isolated_worker_report_from_plan, load_runtime_backend, reserve_isolated_worker_memory,
    MemoryTrackedEngine, PreparedBackend,
};
use crate::runtime::model::load_plan::onnx_arena_peak_bytes;
use crate::runtime::resources::RuntimeResources;
use futures::{stream, StreamExt};
#[cfg(feature = "gpu-device-pool")]
use kapsl_core::loader::Manifest;
use kapsl_core::EngineKind;
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineMetrics, EngineStream, InferenceRequest,
    MemoryAllocation, MemoryAllocationClass as EngineMemoryClass, MemoryAllocationSource,
    MemoryDomain as EngineMemoryDomain, MemoryReport, OpenAiWireEndpoint, OpenAiWireFormat,
    OpenAiWireRequest, OpenAiWireResponse, OpenAiWireResponseHead, OpenAiWireStreamResponse,
    RequestMemoryAdmission, TensorDtype,
};
use kapsl_hal::device::DeviceInfo;
use std::path::Path;
#[cfg(feature = "gpu-device-pool")]
use std::path::PathBuf;
#[cfg(feature = "gpu-device-pool")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const MIB: usize = 1024 * 1024;

struct MutableMemoryEngine {
    bytes: Arc<AtomicUsize>,
}

struct DeferredStreamEngine {
    activate: Arc<tokio::sync::Notify>,
    acquired: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

struct WireStreamEngine;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadFailure {
    None,
    Planning,
    Admission,
    Loading,
    Cancellation,
    Reconciliation,
}

struct PoolAwareEngine {
    clients: Arc<PoolClients>,
    events: Arc<std::sync::Mutex<Vec<&'static str>>>,
    failure: LoadFailure,
}

impl PoolAwareEngine {
    fn report(&self, live: bool) -> MemoryReport {
        MemoryReport {
            allocations: [
                ("weights", EngineMemoryClass::PersistentWeights),
                ("scratch", EngineMemoryClass::TransientWorkspace),
            ]
            .into_iter()
            .map(|(id, class)| MemoryAllocation {
                allocation_id: id.to_string(),
                domain: EngineMemoryDomain::Host,
                class,
                source: MemoryAllocationSource::BackendManaged,
                bytes: if self.failure == LoadFailure::Admission
                    || (live && self.failure == LoadFailure::Reconciliation)
                {
                    usize::MAX / 4
                } else {
                    128
                },
            })
            .collect(),
        }
    }
}

impl Drop for PoolAwareEngine {
    fn drop(&mut self) {
        self.events.lock().unwrap().push("destroy");
    }
}

#[async_trait::async_trait]
impl kapsl_engine_api::Engine for PoolAwareEngine {
    fn planned_memory(&self, _path: &Path) -> Result<MemoryReport, EngineError> {
        assert!(
            !self.clients.retire().unwrap(),
            "registration must precede planning"
        );
        self.events.lock().unwrap().push("plan");
        if self.failure == LoadFailure::Planning {
            return Err(EngineError::backend("planned failure"));
        }
        Ok(self.report(false))
    }

    async fn load(&mut self, _path: &Path) -> Result<(), EngineError> {
        assert!(
            !self.clients.retire().unwrap(),
            "registration must survive loading"
        );
        self.events.lock().unwrap().push("load");
        if self.failure == LoadFailure::Cancellation {
            return std::future::pending().await;
        }
        if self.failure == LoadFailure::Loading {
            return Err(EngineError::backend("load failure"));
        }
        Ok(())
    }

    fn actual_memory(&self) -> MemoryReport {
        self.report(true)
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let output = request.input.clone();
        Box::pin(stream::once(async move { Ok(output) }))
    }

    fn unload(&mut self) {
        self.events.lock().unwrap().push("unload");
    }

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

#[tokio::test]
async fn pool_registration_survives_planning_and_releases_after_backend_destruction() {
    use kapsl_engine_api::Engine;
    let file = tempfile::NamedTempFile::new().unwrap();
    for failure in [
        LoadFailure::None,
        LoadFailure::Planning,
        LoadFailure::Admission,
        LoadFailure::Loading,
        LoadFailure::Cancellation,
        LoadFailure::Reconciliation,
    ] {
        let resources = RuntimeResources::new(&device_info()).unwrap();
        let clients = Arc::new(PoolClients::default());
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let cleanup_events = events.clone();
        let client = clients
            .acquire("fake-adapter", || {
                events.lock().unwrap().push("register");
                Ok(Box::new(move || {
                    let mut events = cleanup_events.lock().unwrap();
                    assert_eq!(
                        events.last(),
                        Some(&"destroy"),
                        "allocator outlives backend destructor"
                    );
                    events.push("unregister");
                    Ok(())
                }))
            })
            .unwrap();
        let prepared = PreparedBackend::from(Box::new(PoolAwareEngine {
            clients: clients.clone(),
            events: events.clone(),
            failure,
        }))
        .with_pool_clients(vec![client]);
        let mut loading = Box::pin(load_runtime_backend(
            prepared,
            file.path(),
            &[MemoryDomain::Host],
            &resources,
            61,
            0,
            EngineKind::Native,
            1,
            "fake adapter lifecycle",
        ));
        if failure == LoadFailure::Cancellation {
            assert!(futures::poll!(loading.as_mut()).is_pending());
            assert!(events.lock().unwrap().contains(&"load"));
            assert!(!clients.retire().unwrap());
            drop(loading);
        } else {
            let result = loading.await;
            if failure == LoadFailure::None {
                let mut backend = result.unwrap();
                assert!(!clients.retire().unwrap());
                backend.unload();
                assert!(
                    !clients.retire().unwrap(),
                    "backend can still hold allocator pointers until destruction"
                );
                drop(backend);
            } else {
                assert!(result.is_err(), "{failure:?} should reject loading");
            }
        }
        assert!(clients.retire().unwrap());
        let events = events.lock().unwrap();
        assert_eq!(events.first(), Some(&"register"));
        assert_eq!(&events[events.len() - 2..], &["destroy", "unregister"]);
        if matches!(failure, LoadFailure::Planning | LoadFailure::Admission) {
            assert!(
                !events.contains(&"load"),
                "failure before admission must not load the backend"
            );
        }
        assert!(resources
            .memory()
            .snapshot()
            .rows
            .iter()
            .filter(|row| row.owner == MemoryOwner::new(61, 0))
            .all(|row| row.reserved_bytes == 0));
    }
}

#[cfg(feature = "gpu-device-pool")]
struct PeakThenSettledSwapEngine {
    swapped: AtomicBool,
    post_swap_samples: AtomicUsize,
}

#[cfg(feature = "gpu-device-pool")]
impl PeakThenSettledSwapEngine {
    fn report(bytes: usize) -> MemoryReport {
        MemoryReport {
            allocations: vec![MemoryAllocation {
                allocation_id: "swap:host-weights".to_string(),
                domain: EngineMemoryDomain::Host,
                class: EngineMemoryClass::PersistentWeights,
                source: MemoryAllocationSource::BackendManaged,
                bytes,
            }],
        }
    }
}

impl MutableMemoryEngine {
    fn report(&self) -> MemoryReport {
        MemoryReport {
            allocations: vec![MemoryAllocation {
                allocation_id: "mutable:host-kv".to_string(),
                domain: EngineMemoryDomain::Host,
                class: EngineMemoryClass::KvCache,
                source: MemoryAllocationSource::BackendManaged,
                bytes: self.bytes.load(Ordering::Acquire),
            }],
        }
    }
}

#[async_trait::async_trait]
impl kapsl_engine_api::Engine for MutableMemoryEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn actual_memory(&self) -> MemoryReport {
        self.report()
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let result = Ok(request.input.clone());
        Box::pin(stream::once(async move { result }))
    }

    fn unload(&mut self) {
        self.bytes.store(0, Ordering::Release);
    }

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

#[async_trait::async_trait]
impl kapsl_engine_api::Engine for DeferredStreamEngine {
    fn planned_request_memory(&self, _request: &InferenceRequest) -> MemoryReport {
        MemoryReport {
            allocations: vec![MemoryAllocation {
                allocation_id: "deferred:request".to_string(),
                domain: EngineMemoryDomain::Host,
                class: EngineMemoryClass::RequestTransient,
                source: MemoryAllocationSource::BackendManaged,
                bytes: MIB,
            }],
        }
    }

    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let result = Ok(request.input.clone());
        Box::pin(stream::once(async move { result }))
    }

    fn infer_stream_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> EngineStream {
        let activate = Arc::clone(&self.activate);
        let acquired = Arc::clone(&self.acquired);
        let release = Arc::clone(&self.release);
        let packet = request.input.clone();
        Box::pin(stream::once(async move {
            activate.notified().await;
            let guard = admission.acquire()?;
            acquired.notify_one();
            release.notified().await;
            drop(guard);
            Ok(packet)
        }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

#[async_trait::async_trait]
impl kapsl_engine_api::Engine for WireStreamEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let result = Ok(request.input.clone());
        Box::pin(stream::once(async move { result }))
    }

    fn supports_openai_wire(&self) -> bool {
        true
    }

    fn planned_openai_wire_request_memory(&self, _request: &OpenAiWireRequest) -> MemoryReport {
        MemoryReport {
            allocations: vec![MemoryAllocation {
                allocation_id: "wire:request".to_string(),
                domain: EngineMemoryDomain::Host,
                class: EngineMemoryClass::RequestTransient,
                source: MemoryAllocationSource::BackendManaged,
                bytes: MIB,
            }],
        }
    }

    async fn infer_openai_wire(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, EngineError> {
        Ok(OpenAiWireResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: request.body.clone(),
        })
    }

    async fn infer_openai_wire_stream(
        &self,
        _request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        Ok(OpenAiWireStreamResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: Box::pin(stream::pending()),
        })
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

#[cfg(feature = "gpu-device-pool")]
#[async_trait::async_trait]
impl kapsl_engine_api::Engine for PeakThenSettledSwapEngine {
    fn planned_memory(&self, _model_path: &Path) -> Result<MemoryReport, EngineError> {
        Ok(Self::report(MIB))
    }

    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn actual_memory(&self) -> MemoryReport {
        if !self.swapped.load(Ordering::Acquire) {
            return Self::report(MIB);
        }
        let sample = self.post_swap_samples.fetch_add(1, Ordering::AcqRel);
        Self::report(if sample == 0 { 2 * MIB } else { MIB })
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let result = Ok(request.input.clone());
        Box::pin(stream::once(async move { result }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }

    fn supports_swap(&self) -> bool {
        true
    }

    async fn stage(&self, _path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    async fn swap(&self) -> Result<(), EngineError> {
        self.swapped.store(true, Ordering::Release);
        Ok(())
    }
}

fn device_info() -> DeviceInfo {
    DeviceInfo {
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

#[tokio::test]
async fn live_backend_reports_resize_the_persistent_lease() {
    let resources = RuntimeResources::new(&device_info()).unwrap();
    let owner = MemoryOwner::new(41, 0);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        MIB,
    ));
    let initial = MutableMemoryEngine {
        bytes: Arc::new(AtomicUsize::new(MIB)),
    }
    .report();
    let mut admission = resources
        .memory()
        .begin_load(&plan, EngineKind::OnnxGenerate)
        .await
        .unwrap();
    admission.reconcile(&initial).unwrap();
    let lease = admission.commit();
    let bytes = Arc::new(AtomicUsize::new(MIB));
    let priority = resources.priority().register(owner, 1);
    let engine = MemoryTrackedEngine::new(
        Box::new(MutableMemoryEngine {
            bytes: bytes.clone(),
        }),
        lease,
        resources.clone(),
        owner,
        EngineKind::OnnxGenerate,
        priority,
    );

    bytes.store(2 * MIB, Ordering::Release);
    // Exercise the compatibility path used by the currently pinned
    // monitoring middleware as well as the full report path.
    let _ = engine.actual_external_device_memory();
    let row = resources
        .memory()
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner == owner && row.class == MemoryAllocationClass::KvCache)
        .unwrap();
    assert_eq!(row.reserved_bytes, 2 * MIB);
    assert_eq!(row.observed_bytes, 2 * MIB);

    bytes.store(MIB / 2, Ordering::Release);
    let _ = engine.actual_memory();
    let row = resources
        .memory()
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner == owner && row.class == MemoryAllocationClass::KvCache)
        .unwrap();
    assert_eq!(row.reserved_bytes, MIB / 2);
    assert_eq!(row.committed_bytes, MIB / 2);
    assert_eq!(row.observed_bytes, MIB / 2);
}

#[tokio::test]
async fn deferred_request_lease_tracks_active_slot_not_waiting_stream() {
    let resources = RuntimeResources::new(&device_info()).unwrap();
    let owner = MemoryOwner::new(43, 0);
    let activate = Arc::new(tokio::sync::Notify::new());
    let acquired = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let lease = resources
        .memory()
        .admit(&MemoryPlan::new())
        .expect("empty model lease");
    let priority = resources.priority().register(owner, 1);
    let engine = MemoryTrackedEngine::new(
        Box::new(DeferredStreamEngine {
            activate: Arc::clone(&activate),
            acquired: Arc::clone(&acquired),
            release: Arc::clone(&release),
        }),
        lease,
        resources.clone(),
        owner,
        EngineKind::OnnxGenerate,
        priority,
    );
    let request = InferenceRequest::new(
        BinaryTensorPacket::new(vec![1], TensorDtype::Uint8, vec![1]).unwrap(),
    );
    let mut response = engine.infer_stream(&request);
    let response_task = tokio::spawn(async move { response.next().await });
    tokio::task::yield_now().await;

    assert!(resources
        .memory()
        .snapshot()
        .rows
        .iter()
        .all(|row| row.owner != owner || row.class != MemoryAllocationClass::RequestTransient));

    let acquired_wait = acquired.notified();
    activate.notify_one();
    acquired_wait.await;
    let active_row = resources
        .memory()
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner == owner && row.class == MemoryAllocationClass::RequestTransient)
        .unwrap();
    assert_eq!(active_row.reserved_bytes, MIB);

    release.notify_one();
    let result = response_task.await.unwrap().unwrap().unwrap();
    assert_eq!(result.data, vec![1]);
    assert!(resources
        .memory()
        .snapshot()
        .rows
        .iter()
        .all(|row| row.owner != owner || row.class != MemoryAllocationClass::RequestTransient));
}

#[tokio::test]
async fn openai_wire_delegation_holds_request_lease_until_stream_drop() {
    let resources = RuntimeResources::new(&device_info()).unwrap();
    let owner = MemoryOwner::new(44, 0);
    let lease = resources
        .memory()
        .admit(&MemoryPlan::new())
        .expect("empty model lease");
    let priority = resources.priority().register(owner, 1);
    let engine = MemoryTrackedEngine::new(
        Box::new(WireStreamEngine),
        lease,
        resources.clone(),
        owner,
        EngineKind::OnnxGenerate,
        priority,
    );

    assert!(engine.supports_openai_wire());
    let unary = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        b"wire".to_vec(),
    );
    assert_eq!(
        engine.infer_openai_wire(&unary).await.unwrap().body,
        b"wire"
    );

    let streaming = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        b"stream".to_vec(),
    );
    assert_eq!(
        engine
            .planned_openai_wire_request_memory(&streaming)
            .bytes_for_domain(&EngineMemoryDomain::Host),
        MIB
    );
    let response = engine.infer_openai_wire_stream(&streaming).await.unwrap();
    let active_row = resources
        .memory()
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner == owner && row.class == MemoryAllocationClass::RequestTransient)
        .expect("wire stream should retain its request admission lease");
    assert_eq!(active_row.reserved_bytes, MIB);

    drop(response);
    assert!(resources
        .memory()
        .snapshot()
        .rows
        .iter()
        .all(|row| row.owner != owner || row.class != MemoryAllocationClass::RequestTransient));
}

#[cfg(feature = "gpu-device-pool")]
#[tokio::test]
async fn swap_resamples_and_contracts_activation_peak_before_returning() {
    let resources = RuntimeResources::new(&device_info()).unwrap();
    let owner = MemoryOwner::new(42, 0);
    let backend = PeakThenSettledSwapEngine {
        swapped: AtomicBool::new(false),
        post_swap_samples: AtomicUsize::new(0),
    };
    let initial_report = PeakThenSettledSwapEngine::report(MIB);
    let plan = MemoryPlan::from_backend_report(owner, &initial_report);
    let mut admission = resources
        .memory()
        .begin_load(&plan, EngineKind::Native)
        .await
        .unwrap();
    admission.reconcile(&initial_report).unwrap();
    let lease = admission.commit();
    let priority = resources.priority().register(owner, 1);
    let engine = MemoryTrackedEngine::new(
        Box::new(backend),
        lease,
        resources.clone(),
        owner,
        EngineKind::Native,
        priority,
    );

    engine.stage(Path::new("ignored")).await.unwrap();
    engine.swap().await.unwrap();

    let row = resources
        .memory()
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner == owner && row.class == MemoryAllocationClass::PersistentWeights)
        .unwrap();
    assert_eq!(row.reserved_bytes, MIB);
    assert_eq!(row.committed_bytes, MIB);
    assert_eq!(row.observed_bytes, MIB);
}

fn roomy_host_info() -> DeviceInfo {
    let mut info = device_info();
    // `total_memory` is in KiB: 64 GiB.
    info.total_memory = 64 * 1024 * 1024;
    info
}

#[test]
fn isolated_worker_report_charges_weights_and_workspace_per_cuda_device() {
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(400 * MIB as u64).unwrap();
    let domains = [
        MemoryDomain::Cuda { device_id: 0 },
        MemoryDomain::Cuda { device_id: 1 },
    ];
    let report =
        isolated_worker_memory_report(file.path(), &domains, 9, 0, EngineKind::Native, 1, false)
            .unwrap();
    assert_eq!(report.allocations.len(), 4);
    let estimate = estimated_model_memory(file.path()).unwrap();
    let weights: Vec<_> = report
        .allocations
        .iter()
        .filter(|a| a.class == EngineMemoryClass::PersistentWeights)
        .collect();
    assert_eq!(weights.len(), 2);
    assert!(weights.iter().all(|a| a.bytes == estimate.session_bytes));
    assert!(weights
        .iter()
        .all(|a| a.source == MemoryAllocationSource::BackendManaged));
    let ids: std::collections::HashSet<_> = report
        .allocations
        .iter()
        .map(|a| &a.allocation_id)
        .collect();
    assert_eq!(
        ids.len(),
        4,
        "allocation ids are unique per device and kind"
    );
}

#[test]
fn an_isolated_onnx_worker_on_orts_arena_is_leased_at_the_same_peak_plan_as_in_process() {
    // ResNet-50, 4 sessions: the in-process claim is raised to this peak, and the
    // worker's arena reaches it too, so the parent's lease must not be the
    // 1.25 x file estimate.
    let model = 102_576_593usize;
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(model as u64).unwrap();
    let domains = [MemoryDomain::Cuda { device_id: 0 }, MemoryDomain::Host];
    let total = |report: &MemoryReport, host: bool| {
        report
            .allocations
            .iter()
            .filter(|a| matches!(a.domain, kapsl_engine_api::MemoryDomain::Host) == host)
            .map(|a| a.bytes)
            .sum::<usize>()
    };
    let onnx = isolated_worker_memory_report(
        file.path(),
        &domains,
        9,
        0,
        EngineKind::OnnxClassify,
        4,
        false,
    )
    .unwrap();
    assert_eq!(
        total(&onnx, false),
        onnx_arena_peak_bytes(model, 4),
        "CUDA lease equals the in-process peak plan"
    );
    // Same split as `raise_onnx_arena_claims_to_peak`: weights for every session.
    let weights = onnx
        .allocations
        .iter()
        .find(|a| {
            a.class == EngineMemoryClass::PersistentWeights
                && !matches!(a.domain, kapsl_engine_api::MemoryDomain::Host)
        })
        .unwrap();
    assert_eq!(weights.bytes, model * 4);
    // The host row of the same worker keeps the plain estimate.
    let estimate = estimated_model_memory(file.path()).unwrap();
    assert_eq!(
        total(&onnx, true),
        estimate.session_bytes + estimate.workspace_bytes
    );
    // A pipeline mesh shares one model copy out over its CUDA devices.
    let two = [
        MemoryDomain::Cuda { device_id: 0 },
        MemoryDomain::Cuda { device_id: 1 },
    ];
    let sharded =
        isolated_worker_memory_report(file.path(), &two, 9, 0, EngineKind::OnnxClassify, 4, true)
            .unwrap();
    assert_eq!(
        total(&sharded, false),
        2 * onnx_arena_peak_bytes(model.div_ceil(2), 4)
    );
    // Kinds that are not held (GGUF, native) keep the estimate on CUDA.
    let gguf = isolated_worker_memory_report(
        file.path(),
        &domains,
        9,
        0,
        EngineKind::GgufGenerate,
        4,
        false,
    )
    .unwrap();
    assert_eq!(
        total(&gguf, false),
        estimate.session_bytes + estimate.workspace_bytes
    );
}

// Run 9, check m: a 491,400,032 B Qwen GGUF. The file-size estimate held
// 882,685,496 B for its worker while an in-process load of the same model
// planned 2,030,401,376 B (weights, compute buffers and llama.cpp's native KV,
// which the backend plans when no runtime pool owns the KV).
const QWEN_FILE: usize = 491_400_032;
const QWEN_SCRATCH: usize = 703_727_104;
const QWEN_NATIVE_KV: usize = 835_274_240;

fn gguf_plan(device_ids: &[usize], with_host: bool) -> MemoryReport {
    use kapsl_engine_api::{
        MemoryAllocation, MemoryAllocationClass as C, MemoryAllocationSource as Source,
        MemoryDomain as D,
    };
    let row = |domain: D, class: C, source: Source, bytes: usize, id: &str| MemoryAllocation {
        allocation_id: id.to_string(),
        domain,
        class,
        source,
        bytes,
    };
    let mut allocations = Vec::new();
    for &device_id in device_ids {
        let cuda = || D::Cuda { device_id };
        allocations.push(row(
            cuda(),
            C::PersistentWeights,
            Source::BackendManaged,
            QWEN_FILE,
            "w",
        ));
        allocations.push(row(
            cuda(),
            C::TransientWorkspace,
            Source::BackendManaged,
            QWEN_SCRATCH,
            "s",
        ));
        allocations.push(row(
            cuda(),
            C::KvCache,
            Source::BackendManaged,
            QWEN_NATIVE_KV,
            "kv",
        ));
    }
    if with_host {
        allocations.push(row(
            D::Host,
            C::ModelSession,
            Source::BackendManaged,
            93_592_576,
            "h",
        ));
    }
    // A pool-owned KV row is the runtime's, never the parent's to charge for a child.
    allocations.push(row(
        D::Cuda {
            device_id: device_ids[0],
        },
        C::KvCache,
        Source::RuntimeManaged,
        0,
        "pool-kv",
    ));
    MemoryReport { allocations }
}

fn cuda_total(report: &MemoryReport, device_id: usize) -> usize {
    report
        .allocations
        .iter()
        .filter(|a| a.domain == kapsl_engine_api::MemoryDomain::Cuda { device_id })
        .map(|a| a.bytes)
        .sum()
}

#[test]
fn an_isolated_gguf_worker_is_leased_at_the_in_process_plan() {
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(QWEN_FILE as u64).unwrap();
    let domains = [MemoryDomain::Cuda { device_id: 0 }];
    // What the file-size estimate held in run 9.
    let estimate = isolated_worker_memory_report(
        file.path(),
        &domains,
        1,
        0,
        EngineKind::GgufGenerate,
        1,
        false,
    )
    .unwrap();
    assert_eq!(cuda_total(&estimate, 0), 882_685_496);

    let planned = gguf_plan(&[0], true);
    let (report, notes) = isolated_worker_report_from_plan(&planned, &estimate, &domains, 1, 0);
    assert!(notes.is_empty(), "nothing fell back: {notes:?}");
    assert_eq!(cuda_total(&report, 0), 2_030_401_376, "the in-process plan");
    assert!(
        cuda_total(&report, 0) > cuda_total(&estimate, 0),
        "KV and compute buffers are no longer left out"
    );
    // Only the worker's own domain, only what a backend manages itself.
    assert!(report.allocations.iter().all(|a| a.domain
        == kapsl_engine_api::MemoryDomain::Cuda { device_id: 0 }
        && a.source == kapsl_engine_api::MemoryAllocationSource::BackendManaged
        && a.allocation_id.starts_with("isolated-worker:1:0:cuda:0:")));
    // One row per class, with distinct ids (the ledger keys on them).
    let ids: std::collections::HashSet<_> = report
        .allocations
        .iter()
        .map(|a| a.allocation_id.clone())
        .collect();
    assert_eq!(ids.len(), report.allocations.len());
}

#[test]
fn an_isolated_gguf_report_follows_the_devices_the_worker_uses() {
    let planned = gguf_plan(&[0, 1], true);
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(QWEN_FILE as u64).unwrap();
    let both = [
        MemoryDomain::Cuda { device_id: 0 },
        MemoryDomain::Cuda { device_id: 1 },
        MemoryDomain::Host,
    ];
    let estimate_for = |domains: &[MemoryDomain]| {
        isolated_worker_memory_report(
            file.path(),
            domains,
            2,
            1,
            EngineKind::GgufGenerate,
            1,
            false,
        )
        .unwrap()
    };
    let (report, notes) =
        isolated_worker_report_from_plan(&planned, &estimate_for(&both), &both, 2, 1);
    // The plan's single host row is a model row; its workspace comes from the estimate.
    assert_eq!(
        notes,
        vec!["host workspace from the file-size estimate".to_string()]
    );
    assert_eq!(cuda_total(&report, 0), 2_030_401_376);
    assert_eq!(cuda_total(&report, 1), 2_030_401_376);
    assert!(report
        .allocations
        .iter()
        .any(|a| a.domain == kapsl_engine_api::MemoryDomain::Host));
    let one = [MemoryDomain::Cuda { device_id: 1 }];
    let (only_one, _) = isolated_worker_report_from_plan(&planned, &estimate_for(&one), &one, 2, 1);
    assert_eq!(cuda_total(&only_one, 0), 0, "device 0 is not the worker's");
    assert_eq!(cuda_total(&only_one, 1), 2_030_401_376);
}

#[test]
fn a_worker_domain_the_plan_leaves_empty_takes_the_estimate_rows() {
    // The plan places everything on cuda:0; the worker also uses cuda:1 (another ordinal,
    // or `KAPSL_GGUF_N_GPU_LAYERS=0`). An empty domain would get runtime-managed CUDA
    // claims from the authority, which are refused without an admitted pool workload.
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(QWEN_FILE as u64).unwrap();
    let domains = [
        MemoryDomain::Cuda { device_id: 0 },
        MemoryDomain::Cuda { device_id: 1 },
    ];
    let estimate = isolated_worker_memory_report(
        file.path(),
        &domains,
        3,
        0,
        EngineKind::GgufGenerate,
        1,
        false,
    )
    .unwrap();
    let planned = gguf_plan(&[0], false);
    let (report, notes) = isolated_worker_report_from_plan(&planned, &estimate, &domains, 3, 0);
    assert_eq!(
        cuda_total(&report, 0),
        2_030_401_376,
        "the planned device keeps its plan"
    );
    assert_eq!(
        cuda_total(&report, 1),
        cuda_total(&estimate, 1),
        "the empty device takes the estimate"
    );
    assert_eq!(notes.len(), 2, "a note per missing row: {notes:?}");
    assert!(notes.iter().all(|note| note.starts_with("cuda:1 ")));
    // Every worker domain now has a model row and a workspace row.
    for device_id in [0usize, 1] {
        let domain = kapsl_engine_api::MemoryDomain::Cuda { device_id };
        assert!(report.allocations.iter().any(|a| a.domain == domain
            && a.class == kapsl_engine_api::MemoryAllocationClass::PersistentWeights));
        assert!(report.allocations.iter().any(|a| a.domain == domain
            && a.class == kapsl_engine_api::MemoryAllocationClass::TransientWorkspace));
    }
}

#[test]
fn a_plan_that_only_holds_host_rows_leaves_a_cuda_worker_on_the_estimate() {
    // Every layer on the CPU: the backend plans host rows only, whatever the worker's domain.
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(QWEN_FILE as u64).unwrap();
    let domains = [MemoryDomain::Cuda { device_id: 0 }];
    let estimate = isolated_worker_memory_report(
        file.path(),
        &domains,
        4,
        0,
        EngineKind::GgufGenerate,
        1,
        false,
    )
    .unwrap();
    let host_only = MemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "h".into(),
            domain: kapsl_engine_api::MemoryDomain::Host,
            class: kapsl_engine_api::MemoryAllocationClass::ModelSession,
            source: kapsl_engine_api::MemoryAllocationSource::BackendManaged,
            bytes: QWEN_FILE,
        }],
    };
    let (report, notes) = isolated_worker_report_from_plan(&host_only, &estimate, &domains, 4, 0);
    assert_eq!(cuda_total(&report, 0), cuda_total(&estimate, 0));
    assert_eq!(notes.len(), 2, "{notes:?}");
    assert!(report
        .allocations
        .iter()
        .all(|a| a.domain == kapsl_engine_api::MemoryDomain::Cuda { device_id: 0 }));
}

#[test]
fn the_reservation_line_says_where_the_bytes_came_from() {
    let planned = gguf_plan(&[0], false);
    let domains = [MemoryDomain::Cuda { device_id: 0 }];
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(QWEN_FILE as u64).unwrap();
    let estimate = isolated_worker_memory_report(
        file.path(),
        &domains,
        5,
        2,
        EngineKind::GgufGenerate,
        1,
        false,
    )
    .unwrap();
    let (report, notes) = isolated_worker_report_from_plan(&planned, &estimate, &domains, 5, 2);
    let line = isolated_reservation_line(5, 2, "planned", &report, &notes);
    assert!(line.starts_with("[memory-authority] isolated worker 5/2 reservation: source=planned total=2030401376 rows=["), "{line}");
    assert!(
        line.contains("cuda:0:persistentweights=491400032"),
        "{line}"
    );
    assert!(
        line.contains("cuda:0:transientworkspace=703727104"),
        "{line}"
    );
    assert!(line.contains("cuda:0:kvcache=835274240"), "{line}");
    assert!(line.ends_with("notes=[]"), "{line}");
    let fallback = isolated_reservation_line(
        5,
        2,
        "estimate",
        &estimate,
        &["planning on cuda:0 failed (stat GGUF model)".to_string()],
    );
    assert!(fallback.contains("source=estimate"), "{fallback}");
    assert!(
        fallback.contains("notes=[planning on cuda:0 failed (stat GGUF model)]"),
        "{fallback}"
    );
}

#[tokio::test]
async fn a_planned_isolated_worker_is_leased_at_the_plan_and_released_with_it() {
    let resources = RuntimeResources::new(&roomy_host_info()).unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(64 * MIB as u64).unwrap();
    let owner = MemoryOwner::new(73, 0);
    let used = |resources: &Arc<RuntimeResources>| {
        resources
            .memory()
            .snapshot()
            .rows
            .iter()
            .filter(|row| row.owner == owner)
            .map(|row| row.reserved_bytes.max(row.committed_bytes))
            .sum::<usize>()
    };
    // A host-domain plan: a 300 MiB session row and a 700 MiB workspace row.
    let planned = MemoryReport {
        allocations: vec![
            kapsl_engine_api::MemoryAllocation {
                allocation_id: "w".into(),
                domain: kapsl_engine_api::MemoryDomain::Host,
                class: kapsl_engine_api::MemoryAllocationClass::ModelSession,
                source: kapsl_engine_api::MemoryAllocationSource::BackendManaged,
                bytes: 300 * MIB,
            },
            kapsl_engine_api::MemoryAllocation {
                allocation_id: "s".into(),
                domain: kapsl_engine_api::MemoryDomain::Host,
                class: kapsl_engine_api::MemoryAllocationClass::TransientWorkspace,
                source: kapsl_engine_api::MemoryAllocationSource::BackendManaged,
                bytes: 700 * MIB,
            },
        ],
    };
    let memory = reserve_isolated_worker_memory(
        file.path(),
        &[MemoryDomain::Host],
        &resources,
        73,
        0,
        EngineKind::GgufGenerate,
        1,
        false,
        1,
        Ok(&planned),
    )
    .await
    .expect("fits");
    assert_eq!(
        used(&resources),
        1000 * MIB,
        "the lease is the plan, not the file estimate"
    );
    drop(memory);
    assert_eq!(used(&resources), 0);
}

#[tokio::test]
async fn an_isolated_worker_holds_a_parent_lease_until_it_exits() {
    let resources = RuntimeResources::new(&roomy_host_info()).unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(64 * MIB as u64).unwrap();
    let owner = MemoryOwner::new(71, 0);
    let host_used = |resources: &Arc<RuntimeResources>| {
        resources
            .memory()
            .snapshot()
            .rows
            .iter()
            .filter(|row| row.owner == owner)
            .map(|row| row.reserved_bytes.max(row.committed_bytes))
            .sum::<usize>()
    };
    assert_eq!(host_used(&resources), 0);
    let memory = reserve_isolated_worker_memory(
        file.path(),
        &[MemoryDomain::Host],
        &resources,
        71,
        0,
        EngineKind::Native,
        1,
        false,
        1,
        Err("test: no plan"),
    )
    .await
    .expect("a 64 MiB model fits a 64 GiB host");
    let estimate = estimated_model_memory(file.path()).unwrap();
    assert!(
        host_used(&resources) >= estimate.session_bytes,
        "the parent now charges the worker's weights: {}",
        host_used(&resources)
    );
    drop(memory);
    assert_eq!(host_used(&resources), 0, "released when the worker is gone");
}

#[tokio::test]
async fn an_isolated_worker_that_does_not_fit_is_denied_before_spawning() {
    // A 9 GiB (sparse) model plans 11+ GiB on a 10 GiB host.
    let resources = RuntimeResources::new(&device_info()).unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(9 * 1024 * MIB as u64).unwrap();
    let error = reserve_isolated_worker_memory(
        file.path(),
        &[MemoryDomain::Host],
        &resources,
        72,
        0,
        EngineKind::Native,
        1,
        false,
        1,
        Err("test: no plan"),
    )
    .await
    .err()
    .expect("denied");
    assert!(
        error.downcast_ref::<MemoryAdmissionFailure>().is_some(),
        "typed, so the API answers 409 and the arbiter may reclaim: {error}"
    );
}

// ---- real-GGUF checks of the planning backend the parent builds for an isolated worker (opt-in)
//
//   KAPSL_GGUF_N_GPU_LAYERS=0 KAPSL_TEST_GGUF=/path/qwen2.5-0.5b-instruct-q4_k_m.gguf \
//     cargo test -p kapsl --features gpu-device-pool real_gguf_planning -- --ignored --test-threads=1 --nocapture
#[cfg(feature = "gpu-device-pool")]
fn real_gguf() -> PathBuf {
    PathBuf::from(std::env::var("KAPSL_TEST_GGUF").expect("set KAPSL_TEST_GGUF to a .gguf path"))
}

#[cfg(feature = "gpu-device-pool")]
fn gguf_manifest() -> Manifest {
    serde_json::from_value(serde_json::json!({
        "project_name": "qwen-test",
        "framework": "gguf",
        "version": "1.0.0",
        "created_at": "2026-11-22",
        "model_file": "model.gguf",
        "hardware_requirements": { "preferred_provider": "cpu" },
    }))
    .expect("a GGUF manifest")
}

#[cfg(feature = "gpu-device-pool")]
fn backend_managed_total(report: &MemoryReport, domain: &kapsl_engine_api::MemoryDomain) -> usize {
    report
        .allocations
        .iter()
        .filter(|a| {
            &a.domain == domain
                && a.source == kapsl_engine_api::MemoryAllocationSource::BackendManaged
        })
        .map(|a| a.bytes)
        .sum()
}

#[cfg(feature = "gpu-device-pool")]
#[tokio::test]
#[ignore = "needs KAPSL_TEST_GGUF (real GGUF, CPU)"]
async fn real_gguf_planning_a_cpu_isolated_worker_is_leased_at_its_backends_planned_memory() {
    let path = real_gguf();
    let info = roomy_host_info();
    let resources = RuntimeResources::new(&info).unwrap();
    let manifest = gguf_manifest();
    // What the backend itself plans for an in-process load (built without a pool, as the worker is).
    let direct = create_runtime_backend_for_device_with_pool(
        &manifest, None, "cpu", 0, &info, None, &resources, 7, 0, false,
    )
    .expect("a GGUF backend is built on the CPU")
    .planned_memory(&path)
    .expect("planned_memory on a real GGUF");
    let host = kapsl_engine_api::MemoryDomain::Host;
    let direct_host = backend_managed_total(&direct, &host);
    eprintln!(
        "planned_memory rows: {:?}",
        direct
            .allocations
            .iter()
            .map(|a| (
                format!("{:?}", a.domain),
                format!("{:?}", a.class),
                a.source,
                a.bytes
            ))
            .collect::<Vec<_>>()
    );
    assert!(
        direct_host > 0,
        "the backend plans host memory for a CPU GGUF"
    );

    // The helper (no CUDA domain: the host is planned once) returns the same plan.
    let domains = [MemoryDomain::Host];
    let planned = planned_gguf_report_for_worker(
        &manifest, None, &domains, &info, None, &resources, 7, 0, &path,
    )
    .expect("planned_gguf_report_for_worker on a real GGUF");
    assert_eq!(backend_managed_total(&planned, &host), direct_host);

    // The reservation it becomes equals that plan to the byte (nothing fell back) ...
    let estimate =
        isolated_worker_memory_report(&path, &domains, 7, 0, EngineKind::GgufGenerate, 1, false)
            .unwrap();
    let (report, notes) = isolated_worker_report_from_plan(&planned, &estimate, &domains, 7, 0);
    eprintln!(
        "{}",
        isolated_reservation_line(7, 0, "planned", &report, &notes)
    );
    let reserved: usize = report.allocations.iter().map(|a| a.bytes).sum();
    let from_plan = estimate_notes_free(&notes, reserved, direct_host, &estimate);
    assert!(
        from_plan,
        "reserved {reserved} B, backend planned {direct_host} B, notes {notes:?}"
    );

    // ... and so does the lease the authority holds, released with the worker.
    let owner = MemoryOwner::new(7, 0);
    let used = |resources: &Arc<RuntimeResources>| {
        resources
            .memory()
            .snapshot()
            .rows
            .iter()
            .filter(|row| row.owner == owner)
            .map(|row| row.reserved_bytes.max(row.committed_bytes))
            .sum::<usize>()
    };
    let lease = reserve_isolated_worker_memory(
        &path,
        &domains,
        &resources,
        7,
        0,
        EngineKind::GgufGenerate,
        1,
        false,
        1,
        Ok(&planned),
    )
    .await
    .expect("a 0.5B model fits a 64 GiB host");
    assert_eq!(used(&resources), reserved, "the lease is the reservation");
    drop(lease);
    assert_eq!(used(&resources), 0);
}

/// The reservation equals the backend's plan when no row fell back; when the plan lacked a workspace
/// row the estimate filled exactly that row.
#[cfg(feature = "gpu-device-pool")]
fn estimate_notes_free(
    notes: &[String],
    reserved: usize,
    planned_host: usize,
    estimate: &MemoryReport,
) -> bool {
    if notes.is_empty() {
        return reserved == planned_host;
    }
    let ws: usize = estimate
        .allocations
        .iter()
        .filter(|a| a.class == kapsl_engine_api::MemoryAllocationClass::TransientWorkspace)
        .map(|a| a.bytes)
        .sum();
    notes.len() == 1 && reserved == planned_host + ws
}

#[cfg(feature = "gpu-device-pool")]
#[test]
#[ignore = "needs KAPSL_TEST_GGUF (real GGUF, CPU)"]
fn real_gguf_planning_a_cuda_worker_on_a_cpu_build_falls_back_to_the_estimate_per_domain() {
    let path = real_gguf();
    let info = roomy_host_info();
    let resources = RuntimeResources::new(&info).unwrap();
    let manifest = gguf_manifest();
    let domains = [MemoryDomain::Cuda { device_id: 0 }];
    let estimate =
        isolated_worker_memory_report(&path, &domains, 8, 0, EngineKind::GgufGenerate, 1, false)
            .unwrap();
    let cuda = kapsl_engine_api::MemoryDomain::Cuda { device_id: 0 };
    match planned_gguf_report_for_worker(
        &manifest, None, &domains, &info, None, &resources, 8, 0, &path,
    ) {
        Err(reason) => {
            eprintln!("planning refused (warning logged): {reason}");
            assert!(!reason.is_empty());
        }
        Ok(planned) => {
            // A CPU build places nothing on a CUDA ordinal: the domain must not be left empty.
            let (report, notes) =
                isolated_worker_report_from_plan(&planned, &estimate, &domains, 8, 0);
            eprintln!(
                "{}",
                isolated_reservation_line(8, 0, "planned+estimate", &report, &notes)
            );
            assert_eq!(
                backend_managed_total(&report, &cuda),
                backend_managed_total(&estimate, &cuda),
                "a CUDA worker domain with no planned rows reserves the estimate (notes {notes:?})"
            );
            assert!(!notes.is_empty());
        }
    }
}

#[cfg(feature = "gpu-device-pool")]
#[test]
#[ignore = "needs KAPSL_TEST_GGUF (real GGUF, CPU)"]
fn real_gguf_planning_a_model_that_cannot_be_planned_keeps_the_estimate() {
    let real = real_gguf();
    let info = roomy_host_info();
    let resources = RuntimeResources::new(&info).unwrap();
    let manifest = gguf_manifest();
    // `planned_memory` stats the file: a path that is gone cannot be planned.
    let gone = real.with_file_name("no-such-model.gguf");
    let err = planned_gguf_report_for_worker(
        &manifest,
        None,
        &[MemoryDomain::Host],
        &info,
        None,
        &resources,
        9,
        0,
        &gone,
    )
    .expect_err("a missing model cannot be planned");
    assert!(err.contains("planning on cpu:0 failed"), "{err}");
    // A model that is not GGUF is not planned from a backend at all.
    let mut onnx = gguf_manifest();
    onnx.framework = "onnx".to_string();
    let err = planned_gguf_report_for_worker(
        &onnx,
        None,
        &[MemoryDomain::Host],
        &info,
        None,
        &resources,
        9,
        0,
        &real,
    )
    .expect_err("not GGUF");
    assert!(err.contains("not a GGUF model"), "{err}");
    // The reservation then reports the estimate, and says why.
    let estimate = isolated_worker_memory_report(
        &real,
        &[MemoryDomain::Host],
        9,
        0,
        EngineKind::GgufGenerate,
        1,
        false,
    )
    .unwrap();
    let line = isolated_reservation_line(9, 0, "estimate", &estimate, &[err]);
    assert!(
        line.contains("source=estimate") && line.contains("notes=[not a GGUF model"),
        "{line}"
    );
}
