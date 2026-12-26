//! A loaded backend and its memory lease: pool registrations, live
//! reports, request leases and swap.

use crate::runtime::memory::{
    ElasticAllocation, ElasticKvPolicy, ElasticKvPool, ElasticReplicaMemory, ElasticReplicaRequest,
    ElasticTestBacking, MemoryAdmissionFailure, MemoryAllocationClass, MemoryClaim, MemoryDomain,
    MemoryOwner, MemoryPlan,
};
use crate::runtime::model::backend::tests::{device_info, MIB};
use crate::runtime::model::backend::{
    load_runtime_backend, MemoryTrackedEngine, PoolUse, PreparedBackend,
};
use crate::runtime::resources::RuntimeResources;
use futures::{stream, StreamExt};
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineMetrics, EngineStream, InferenceRequest,
    MemoryAllocation, MemoryAllocationClass as EngineMemoryClass, MemoryAllocationSource,
    MemoryDomain as EngineMemoryDomain, MemoryReport, OpenAiWireEndpoint, OpenAiWireFormat,
    OpenAiWireRequest, OpenAiWireResponse, OpenAiWireResponseHead, OpenAiWireStreamResponse,
    RequestMemoryAdmission, TensorDtype,
};
use kapsl_hal::pool_backend::PoolBackend;
use std::path::Path;
#[cfg(feature = "gpu-device-pool")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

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

struct LifecycleEngine {
    events: Arc<std::sync::Mutex<Vec<&'static str>>>,
    failure: LoadFailure,
}

impl LifecycleEngine {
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

impl Drop for LifecycleEngine {
    fn drop(&mut self) {
        self.events.lock().unwrap().push("destroy");
    }
}

#[async_trait::async_trait]
impl kapsl_engine_api::Engine for LifecycleEngine {
    fn planned_memory(&self, _path: &Path) -> Result<MemoryReport, EngineError> {
        self.events.lock().unwrap().push("plan");
        if self.failure == LoadFailure::Planning {
            return Err(EngineError::backend("planned failure"));
        }
        Ok(self.report(false))
    }

    async fn load(&mut self, _path: &Path) -> Result<(), EngineError> {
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
async fn every_load_outcome_destroys_the_backend_and_releases_its_memory() {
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
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let prepared = PreparedBackend::from(Box::new(LifecycleEngine {
            events: events.clone(),
            failure,
        }));
        let mut loading = Box::pin(load_runtime_backend(
            prepared,
            file.path(),
            &[MemoryDomain::Host],
            &resources,
            61,
            0,
            1,
            "fake adapter lifecycle",
        ));
        if failure == LoadFailure::Cancellation {
            assert!(futures::poll!(loading.as_mut()).is_pending());
            assert!(events.lock().unwrap().contains(&"load"));
            drop(loading);
        } else {
            let result = loading.await;
            if failure == LoadFailure::None {
                let mut backend = result.unwrap();
                backend.unload();
                assert!(!events.lock().unwrap().contains(&"destroy"));
                drop(backend);
            } else {
                assert!(result.is_err(), "{failure:?} should reject loading");
            }
        }
        let events = events.lock().unwrap();
        assert_eq!(events.first(), Some(&"plan"));
        assert_eq!(events.last(), Some(&"destroy"));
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
        .begin_load(&plan, Some(PoolBackend::from_static("fake")))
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

/// A backend pack's model is admitted to the device pool as the pack's use
/// of the pool says (#443). The pool refuses every allocation of a model it
/// did not admit, so a pack that allocates all its device memory there is
/// admitted whatever its plan names.
#[test]
fn a_load_admits_its_model_to_the_device_pool_when_the_backend_draws_from_it() {
    let engine = || {
        PreparedBackend::from(Box::new(MutableMemoryEngine {
            bytes: Arc::new(AtomicUsize::new(MIB)),
        }))
    };
    let row = |domain, source, bytes| MemoryReport {
        allocations: vec![MemoryAllocation {
            allocation_id: "row".to_string(),
            domain,
            class: EngineMemoryClass::ModelSession,
            source,
            bytes,
        }],
    };
    let cuda = EngineMemoryDomain::Cuda { device_id: 0 };
    // What the ONNX pack plans for any model but a text generator.
    let host_only = row(
        EngineMemoryDomain::Host,
        MemoryAllocationSource::BackendManaged,
        MIB,
    );
    // llama.cpp leaves its KV to the runtime and says so without bytes. Its
    // weights are its own.
    let runtime_kv = row(cuda.clone(), MemoryAllocationSource::RuntimeManaged, 0);
    let own_weights = row(cuda, MemoryAllocationSource::BackendManaged, MIB);
    let label = PoolBackend::from_static("fake");
    // Whether each plan admits the model to the pool, under the pack's label.
    let admitted = |backend: PreparedBackend| {
        [&host_only, &runtime_kv, &own_weights].map(|plan| match backend.pool_admission(plan) {
            Some(admitted_as) => {
                assert_eq!(admitted_as, label);
                true
            }
            None => false,
        })
    };

    let pack = |pool_use| engine().with_pack_pool(label, pool_use);
    assert_eq!(admitted(pack(PoolUse::Always)), [true, true, true]);
    assert_eq!(admitted(pack(PoolUse::AsPlanned)), [false, true, false]);
    assert_eq!(admitted(pack(PoolUse::Never)), [false, false, false]);

    // A backend that names no pool label takes nothing from the pool.
    assert_eq!(admitted(engine()), [false, false, false]);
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
        .begin_load(&plan, Some(PoolBackend::from_static("fake")))
        .await
        .unwrap();
    admission.reconcile(&initial_report).unwrap();
    let lease = admission.commit();
    let priority = resources.priority().register(owner, 1);
    let engine =
        MemoryTrackedEngine::new(Box::new(backend), lease, resources.clone(), owner, priority);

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

/// A backend whose KV lives in an elastic pool: it reports the KV a request
/// will use, and records what the pool and the authority hold while one runs.
struct ElasticKvEngine {
    resources: Arc<RuntimeResources>,
    pool: Arc<ElasticKvPool>,
    owner: MemoryOwner,
    /// `(bytes the pool has mapped, KV bytes the authority holds)`.
    seen: Arc<std::sync::Mutex<Option<(usize, usize)>>>,
}

#[async_trait::async_trait]
impl kapsl_engine_api::Engine for ElasticKvEngine {
    fn planned_request_memory(&self, _request: &InferenceRequest) -> MemoryReport {
        MemoryReport {
            allocations: vec![MemoryAllocation {
                allocation_id: "gguf:request-kv".to_string(),
                domain: EngineMemoryDomain::Host,
                class: EngineMemoryClass::KvCache,
                source: MemoryAllocationSource::RuntimeManaged,
                bytes: 20 * MIB,
            }],
        }
    }

    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        let held = self
            .resources
            .memory()
            .snapshot()
            .rows
            .iter()
            .filter(|row| row.owner == self.owner && row.class == MemoryAllocationClass::KvCache)
            .map(|row| row.reserved_bytes.max(row.committed_bytes))
            .sum();
        *self.seen.lock().unwrap() = Some((self.pool.mapped_bytes(), held));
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
}

/// KV in an elastic pool is admitted by the pool: the request's room is
/// mapped before the backend runs, and the authority is not asked for the
/// same bytes a second time.
#[tokio::test]
async fn a_request_holds_its_kv_room_in_the_models_elastic_pool() {
    let resources = RuntimeResources::new(&device_info()).unwrap();
    let owner = MemoryOwner::new(44, 0);
    let pool = resources.elastic_kv().create_for_test(44, 0, 256, 4);
    let seen = Arc::new(std::sync::Mutex::new(None));
    let lease = resources
        .memory()
        .admit(&MemoryPlan::new())
        .expect("empty model lease");
    let priority = resources.priority().register(owner, 1);
    let engine = MemoryTrackedEngine::new(
        Box::new(ElasticKvEngine {
            resources: resources.clone(),
            pool: Arc::clone(&pool),
            owner,
            seen: Arc::clone(&seen),
        }),
        lease,
        resources.clone(),
        owner,
        priority,
    );
    let request = InferenceRequest::new(
        BinaryTensorPacket::new(vec![1], TensorDtype::Uint8, vec![1]).unwrap(),
    );
    assert_eq!(pool.mapped_bytes(), 4 * MIB);
    engine.infer(&request).unwrap();

    // 20 MiB of room did not fit the 4 MiB floor, so the pool mapped a
    // growth step before the backend ran, and that is all the authority
    // holds: the request's own claim was not reserved beside it.
    assert_eq!(*seen.lock().unwrap(), Some((68 * MIB, 68 * MIB)));
    // The room ended with the request, so reclaim can have it back.
    assert_eq!(pool.trim_to_blocks(0).unwrap(), 4);
    // SAFETY: the fake backing maps nothing.
    unsafe { pool.release_after_fence() }.unwrap();
}

/// A backend whose device memory all comes from elastic pools. Its plan has
/// 100 MiB of weights and 50 MiB of working memory; its load takes `weights`.
struct ElasticMemoryEngine {
    memory: Arc<ElasticReplicaMemory>,
    resources: Arc<RuntimeResources>,
    weights: usize,
    live: Vec<ElasticAllocation>,
    /// The bytes the authority held for the replica as each load started.
    seen: Arc<std::sync::Mutex<Vec<usize>>>,
}

const ELASTIC_OWNER: (u32, u32) = (45, 0);

/// The bytes the authority has reserved for the replica of
/// [`ElasticMemoryEngine`].
fn elastic_charge(resources: &RuntimeResources) -> usize {
    resources
        .memory()
        .snapshot()
        .rows
        .iter()
        .filter(|row| row.owner == MemoryOwner::new(ELASTIC_OWNER.0, ELASTIC_OWNER.1))
        .map(|row| row.reserved_bytes)
        .sum()
}

#[async_trait::async_trait]
impl kapsl_engine_api::Engine for ElasticMemoryEngine {
    fn planned_memory(&self, _path: &Path) -> Result<MemoryReport, EngineError> {
        Ok(MemoryReport {
            allocations: [
                ("weights", EngineMemoryClass::PersistentWeights, 100 * MIB),
                ("work", EngineMemoryClass::TransientWorkspace, 50 * MIB),
            ]
            .into_iter()
            .map(|(id, class, bytes)| MemoryAllocation {
                allocation_id: id.to_string(),
                domain: EngineMemoryDomain::Host,
                class,
                source: MemoryAllocationSource::RuntimeManaged,
                bytes,
            })
            .collect(),
        })
    }

    async fn load(&mut self, _path: &Path) -> Result<(), EngineError> {
        self.seen
            .lock()
            .unwrap()
            .push(elastic_charge(&self.resources));
        let weights = self
            .memory
            .allocate(MemoryAllocationClass::PersistentWeights, self.weights, 256)
            .map_err(EngineError::resource_exhausted)?;
        self.live.push(weights);
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let result = Ok(request.input.clone());
        Box::pin(stream::once(async move { result }))
    }

    fn unload(&mut self) {
        for allocation in self.live.drain(..) {
            allocation.free().unwrap();
        }
        // SAFETY: the test backing maps nothing.
        unsafe { self.memory.release_after_fence() }.unwrap();
    }

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

/// The plan of a load is charged once, in the pools, and what the load did
/// not map is given back. A load the pools refuse is a memory denial that
/// names what was missing beyond the plan.
#[tokio::test]
async fn a_load_with_elastic_memory_is_charged_once_and_its_refusal_is_a_denial() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let resources = RuntimeResources::new(&device_info()).unwrap();
    let pool_bytes = 128 * MIB;
    let memory = resources.elastic_kv().replica_for_test(
        ElasticReplicaRequest {
            device_id: 0,
            model_id: ELASTIC_OWNER.0,
            replica_id: ELASTIC_OWNER.1,
            max_runs: 1,
            policy: ElasticKvPolicy::default(),
        },
        pool_bytes,
        &ElasticTestBacking::default(),
    );
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let domains = [MemoryDomain::Host];
    let load = |weights: usize| {
        let backend = PreparedBackend::from(Box::new(ElasticMemoryEngine {
            memory: Arc::clone(&memory),
            resources: resources.clone(),
            weights,
            live: Vec::new(),
            seen: Arc::clone(&seen),
        }))
        .with_elastic_memory();
        load_runtime_backend(
            backend,
            file.path(),
            &domains,
            &resources,
            ELASTIC_OWNER.0,
            ELASTIC_OWNER.1,
            1,
            "elastic load",
        )
    };

    let refused = load(200 * MIB).await.err().expect("the pool is too small");
    let failure = refused.downcast_ref::<MemoryAdmissionFailure>().unwrap();
    assert_eq!(
        failure.requested_bytes(),
        [(MemoryDomain::Host, (100 + 50 + 200) * MIB)]
    );
    assert_eq!(elastic_charge(&resources), 0);

    let mut backend = load(80 * MIB).await.unwrap();
    assert_eq!(memory.mapped_bytes(), 80 * MIB);
    assert_eq!(elastic_charge(&resources), 80 * MIB);
    backend.unload();
    drop(backend);
    assert_eq!(elastic_charge(&resources), 0);

    // The plan was held as each load started, and only once.
    assert_eq!(*seen.lock().unwrap(), [150 * MIB, 150 * MIB]);
}
