use crate::runtime::model::{IdleReloadError, IdleReloader, ModelManager};
use crate::runtime::resources::{ModelTelemetry, ResourcePressure, RuntimePressureState};
use crate::runtime::serving::admission::{
    AdmittedPriority, LatencyBudget, DEFAULT_LATENCY_SLOTS_PER_CALLER,
};
use crate::runtime::serving::inference::{
    validate_openai_wire_generation_cap, InferenceService, StartGate, StartGateSettings,
    StartRefused,
};
use crate::runtime::serving::priority::RequestLoad;
use futures::StreamExt;
use kapsl_auth::ApiCaller;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, EngineMetrics, InferenceRequest, OpenAiWireRequest,
    OpenAiWireStreamResponse,
};
use kapsl_scheduler::{Priority, ReplicaPool, Scheduler};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::runtime::memory::StoppedFor;
use crate::runtime::model::{IdleUnloadConfig, LoadedModel, Preempted};
use crate::runtime::resources::RuntimePressureConfig;
use kapsl_auth::ApiPrincipal;
use kapsl_core::{ModelInfo, ModelRegistry};
use kapsl_engine_api::{Engine, EngineHandle, OpenAiWireEndpoint, OpenAiWireFormat, TensorDtype};
use parking_lot::Mutex;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicUsize};

const MODEL_ID: u32 = 7;

#[test]
fn wire_pressure_validation_requires_every_authored_limit_to_fit() {
    let request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        br#"{"max_tokens":8,"max_completion_tokens":8}"#.to_vec(),
    );
    validate_openai_wire_generation_cap(&request, 8).unwrap();

    let oversized = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        br#"{"max_tokens":8,"max_completion_tokens":9}"#.to_vec(),
    );
    assert!(validate_openai_wire_generation_cap(&oversized, 8).is_err());

    let unbounded = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        br#"{"model":"test"}"#.to_vec(),
    );
    assert!(validate_openai_wire_generation_cap(&unbounded, 8).is_err());
}

struct RecordingEngine {
    max_new_tokens: Arc<Mutex<Option<u32>>>,
}

struct PendingWireEngine {
    entered: Arc<tokio::sync::Notify>,
}

#[async_trait::async_trait]
impl Engine for RecordingEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        *self.max_new_tokens.lock() = request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.max_new_tokens);
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
        Box::pin(futures::stream::once({
            let packet = request.input.clone();
            async move { Ok(packet) }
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
impl Engine for PendingWireEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
        let packet = request.input.clone();
        Box::pin(futures::stream::once(async move { Ok(packet) }))
    }

    fn supports_openai_wire(&self) -> bool {
        true
    }

    async fn infer_openai_wire_stream(
        &self,
        _request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        self.entered.notify_one();
        std::future::pending().await
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

fn pressure_config() -> Arc<RuntimePressureConfig> {
    Arc::new(RuntimePressureConfig {
        memory_conserve_ratio: 0.8,
        memory_emergency_ratio: 0.9,
        gpu_util_conserve_ratio: 0.8,
        gpu_util_emergency_ratio: Some(0.9),
        gpu_mem_conserve_ratio: 0.8,
        gpu_mem_emergency_ratio: 0.9,
        conserve_max_new_tokens: Some(11),
        emergency_max_new_tokens: Some(5),
    })
}

fn service(state: Arc<AtomicU8>) -> (Arc<InferenceService>, Arc<Mutex<Option<u32>>>) {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    let seen_cap = Arc::new(Mutex::new(None));
    let engine: EngineHandle = Arc::new(RecordingEngine {
        max_new_tokens: seen_cap.clone(),
    });
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/test/model"),
        Arc::new(pool),
        vec![],
    );
    let pressure = ResourcePressure::new(state, pressure_config());
    let service = InferenceService::new(models, pressure, Arc::new(ModelTelemetry::default()));
    (service, seen_cap)
}

#[tokio::test]
async fn dropping_wire_stream_start_cancels_before_upstream_headers() {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    let entered = Arc::new(tokio::sync::Notify::new());
    let engine: EngineHandle = Arc::new(PendingWireEngine {
        entered: entered.clone(),
    });
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/test/wire-model"),
        Arc::new(pool),
        vec![],
    );
    let pressure = ResourcePressure::new(
        Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
        pressure_config(),
    );
    let service = InferenceService::new(models, pressure, Arc::new(ModelTelemetry::default()));
    let cancellation = kapsl_engine_api::CancellationToken::new();
    let mut request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        br#"{"max_completion_tokens":8}"#.to_vec(),
    );
    request.cancellation = Some(cancellation.clone());

    let operation = tokio::spawn({
        let service = service.clone();
        async move {
            service
                .infer_openai_wire_stream(
                    MODEL_ID,
                    request,
                    admitted(Priority::LatencyCritical),
                    false,
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(1), entered.notified())
        .await
        .expect("wire engine should start waiting for headers");
    operation.abort();
    let _ = operation.await;
    assert!(
        cancellation.is_cancelled(),
        "dropping stream start must cancel queued/upstream work"
    );
}

/// The caller of a local native request that presented no credential.
fn local_caller() -> ApiCaller {
    ApiCaller::for_tests(ApiPrincipal::from_authorization(None), false, false)
}

/// An admission outside any caller's budget.
fn admitted(priority: Priority) -> AdmittedPriority {
    AdmittedPriority::unbudgeted(priority)
}

fn request(max_new_tokens: u32) -> InferenceRequest {
    InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Uint8,
        data: vec![1],
    })
    .with_metadata(kapsl_engine_api::RequestMetadata {
        max_new_tokens: Some(max_new_tokens),
        ..kapsl_engine_api::RequestMetadata::default()
    })
}

#[tokio::test]
async fn transport_and_direct_calls_share_pressure_policy() {
    let state = Arc::new(AtomicU8::new(RuntimePressureState::Emergency as u8));
    let (service, seen_cap) = service(state.clone());
    let transport = service
        .scheduler_for_transport(&local_caller(), MODEL_ID)
        .expect("transport scheduler");

    let error = transport
        .infer(&request(99), Priority::Throughput, false)
        .await
        .expect_err("emergency throughput must be shed");
    assert!(matches!(error, EngineError::ResourceExhausted { .. }));
    assert_eq!(*seen_cap.lock(), None);

    state.store(RuntimePressureState::Conserve as u8, Ordering::Relaxed);
    service
        .infer(MODEL_ID, request(99), admitted(Priority::Throughput), false)
        .await
        .expect("conserve mode should clamp and serve");
    assert_eq!(*seen_cap.lock(), Some(11));
}

#[tokio::test]
async fn dropping_a_service_stream_cancels_generation() {
    let state = Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8));
    let (service, _) = service(state);
    let cancellation = kapsl_engine_api::CancellationToken::new();
    let mut request = request(10);
    request.cancellation = Some(cancellation.clone());

    let stream = service
        .infer_stream(
            MODEL_ID,
            request,
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect("start stream");
    assert!(!cancellation.is_cancelled());
    drop(stream);
    assert!(cancellation.is_cancelled());
}

/// Records whether `infer` ran on a Rayon thread, which, unlike Tokio's
/// threads, is unnamed. Only the scheduler's CPU pool runs on Rayon.
struct ThreadRecordingEngine {
    ran_on_cpu_pool: Arc<Mutex<Option<bool>>>,
}

#[async_trait::async_trait]
impl Engine for ThreadRecordingEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        *self.ran_on_cpu_pool.lock() = Some(std::thread::current().name().is_none());
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
        let packet = request.input.clone();
        Box::pin(futures::stream::once(async move { Ok(packet) }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

fn force_cpu_service(allow: bool) -> (Arc<InferenceService>, Arc<Mutex<Option<bool>>>) {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    let ran_on_cpu_pool = Arc::new(Mutex::new(None));
    let engine: EngineHandle = Arc::new(ThreadRecordingEngine {
        ran_on_cpu_pool: ran_on_cpu_pool.clone(),
    });
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/test/model"),
        Arc::new(pool),
        vec![],
    );
    let pressure = ResourcePressure::new(
        Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
        pressure_config(),
    );
    let service = Arc::new(InferenceService {
        models,
        pressure,
        telemetry: Arc::new(ModelTelemetry::default()),
        metrics: None,
        allow_client_force_cpu: allow,
        latency_budget: LatencyBudget::new(DEFAULT_LATENCY_SLOTS_PER_CALLER),
        idle_reloader: None,
        elastic_kv: None,
    });
    (service, ran_on_cpu_pool)
}

fn force_cpu_request() -> InferenceRequest {
    let mut request = request(10);
    request.metadata.as_mut().unwrap().force_cpu = Some(true);
    request
}

#[tokio::test]
async fn client_force_cpu_is_ignored_unless_the_operator_allows_it() {
    let (service, ran_on_cpu_pool) = force_cpu_service(false);
    service
        .infer(
            MODEL_ID,
            force_cpu_request(),
            admitted(Priority::Throughput),
            false,
        )
        .await
        .unwrap();
    assert_eq!(*ran_on_cpu_pool.lock(), Some(false), "metadata flag");

    let transport = service
        .scheduler_for_transport(&local_caller(), MODEL_ID)
        .unwrap();
    transport
        .infer(&request(10), Priority::Throughput, true)
        .await
        .unwrap();
    assert_eq!(*ran_on_cpu_pool.lock(), Some(false), "transport flag");

    let (service, ran_on_cpu_pool) = force_cpu_service(true);
    service
        .infer(
            MODEL_ID,
            force_cpu_request(),
            admitted(Priority::Throughput),
            false,
        )
        .await
        .unwrap();
    assert_eq!(*ran_on_cpu_pool.lock(), Some(true), "operator allowed");
}

#[tokio::test]
async fn an_open_stream_counts_as_in_flight_until_dropped() {
    let state = Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8));
    let (service, _) = service(state);
    let activity = service.models.activity(MODEL_ID).expect("loaded");

    let stream = service
        .infer_stream(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect("start stream");
    assert_eq!(activity.in_flight(), 1);

    drop(stream);
    assert_eq!(activity.in_flight(), 0);
}

#[tokio::test]
async fn requests_are_refused_while_the_idle_unloader_holds_the_model() {
    let state = Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8));
    let (service, _) = service(state);
    let activity = service.models.activity(MODEL_ID).expect("loaded");
    assert!(activity.try_claim_idle(Duration::ZERO, Instant::now()));

    let error = service
        .infer(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect_err("a model being unloaded must not accept requests");
    assert!(matches!(error, EngineError::ModelNotLoaded));
    assert_eq!(activity.in_flight(), 0);

    activity.release_idle_claim();
    service
        .infer(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect("a released claim reopens the model");
    assert_eq!(activity.in_flight(), 0);
}

/// A service whose model the idle unloader stopped, with idle reload on.
/// `reload` decides how the reload a request triggers ends.
fn idle_unloaded_service(
    reload: Result<(), IdleReloadError>,
) -> (Arc<InferenceService>, Arc<ModelManager>, Arc<AtomicUsize>) {
    let registry = Arc::new(ModelRegistry::new());
    registry.register(ModelInfo::new(
        MODEL_ID,
        "model".to_string(),
        "1".to_string(),
        "onnx".to_string(),
        "cpu".to_string(),
        "basic".to_string(),
        "/test/model".to_string(),
    ));
    let models = ModelManager::new(registry);
    models.configure_idle_unload(IdleUnloadConfig {
        reload_on_request: true,
        ..IdleUnloadConfig::default()
    });
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/test/model"),
        Arc::new(ReplicaPool::new()),
        vec![],
    );
    models.begin_idle_unload(MODEL_ID);
    models.stop_runtime(MODEL_ID);

    let loads = Arc::new(AtomicUsize::new(0));
    let reloader = IdleReloader::new(models.clone(), Duration::from_secs(10), {
        let loads = loads.clone();
        move |_,
              _,
              _|
              -> futures::future::BoxFuture<'static, Result<LoadedModel, IdleReloadError>> {
            loads.fetch_add(1, Ordering::SeqCst);
            let reload = reload.clone();
            Box::pin(async move {
                reload.map(|()| {
                    let engine: EngineHandle = Arc::new(RecordingEngine {
                        max_new_tokens: Arc::new(Mutex::new(None)),
                    });
                    let scheduler =
                        Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
                    let pool = ReplicaPool::new();
                    pool.add_replica(0, scheduler);
                    (Arc::new(pool), Vec::new())
                })
            })
        }
    });
    let pressure = ResourcePressure::new(
        Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
        pressure_config(),
    );
    let service = InferenceService::new_with_idle_reloader(
        models.clone(),
        pressure,
        Arc::new(ModelTelemetry::default()),
        reloader,
    );
    (service, models, loads)
}

#[tokio::test]
async fn a_request_for_an_idle_unloaded_model_reloads_it_first() {
    let (service, models, loads) = idle_unloaded_service(Ok(()));
    assert!(!models.contains_pool(MODEL_ID));
    // The transports still resolve the model, so their requests reload it too.
    let transport = service
        .scheduler_for_transport(&local_caller(), MODEL_ID)
        .expect("an idle-unloaded model stays addressable");
    assert!(
        transport.is_healthy(),
        "it can take a request, which reloads it"
    );
    assert!(service
        .scheduler_snapshot(&local_caller())
        .contains_key(&MODEL_ID));

    transport
        .infer(&request(10), Priority::LatencyCritical, false)
        .await
        .expect("the request reloads the model and is served");
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(models.contains_pool(MODEL_ID));
    assert!(!models.is_idle_unloaded(MODEL_ID));

    service
        .infer(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect("the loaded model serves without another reload");
    let stream = service
        .infer_stream(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect("start stream");
    drop(stream);
    assert_eq!(loads.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_denied_reload_reaches_the_caller_with_its_reason() {
    let denied = IdleReloadError::MemoryUnavailable {
        message: "the memory is in use by a training job".to_string(),
    };
    let (service, models, loads) = idle_unloaded_service(Err(denied.clone()));

    assert_eq!(service.ensure_loaded(MODEL_ID).await, Err(denied));
    let error = service
        .infer(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect_err("the model's memory is in use");
    assert!(matches!(error, EngineError::ResourceExhausted { .. }));
    assert!(error.to_string().contains("training job"), "{error}");
    // One load attempt served both requests: the second failed fast.
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(models.reloads_on_request(MODEL_ID));
    assert!(!models.contains_pool(MODEL_ID));
}

#[tokio::test]
async fn without_idle_reload_a_stopped_model_is_not_loaded_again() {
    let state = Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8));
    let (service, _) = service(state);
    service.models.begin_idle_unload(MODEL_ID);
    service.models.stop_runtime(MODEL_ID);

    assert_eq!(
        service.ensure_loaded(MODEL_ID).await,
        Err(IdleReloadError::NotLoaded)
    );
    let error = service
        .infer(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect_err("nothing reloads the model");
    assert!(matches!(error, EngineError::ModelNotLoaded));
    assert!(service
        .scheduler_for_transport(&local_caller(), MODEL_ID)
        .is_none());
}

fn stopped_for_model_nine() -> Preempted {
    Preempted {
        stopped_for: StoppedFor::Model(9),
        held: Vec::new(),
    }
}

#[tokio::test]
async fn no_request_reloads_a_model_that_is_stopped_for_a_higher_weight() {
    // Idle reload is on, and would load the model again if it were idle.
    let (service, models, loads) = idle_unloaded_service(Ok(()));
    models.begin_preemption(MODEL_ID, stopped_for_model_nine());
    models.stop_runtime(MODEL_ID);

    let refusal = service
        .ensure_loaded(MODEL_ID)
        .await
        .expect_err("stopped for model 9");
    assert!(matches!(refusal, IdleReloadError::Preempted { .. }));
    assert_eq!(refusal.retry_after_seconds(), Some(15));
    assert!(
        refusal.to_string().contains("room for model 9"),
        "{refusal}"
    );
    let error = service
        .infer(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect_err("stopped for model 9");
    assert!(matches!(error, EngineError::ResourceExhausted { .. }));
    assert!(error.to_string().contains("room for model 9"), "{error}");
    assert_eq!(loads.load(Ordering::SeqCst), 0);
    assert!(!models.contains_pool(MODEL_ID));
    // A native transport still finds the model, and gets the same answer.
    assert!(service
        .scheduler_for_transport(&local_caller(), MODEL_ID)
        .is_some());
}

#[tokio::test]
async fn a_model_stopped_for_pressure_is_refused_with_a_retry_hint() {
    // Before #572 such a model was marked idle-unloaded: without idle
    // reload it answered "not loaded", and with it a request loaded it
    // straight back into the pressure.
    let (service, models, loads) = idle_unloaded_service(Ok(()));
    models.begin_preemption(
        MODEL_ID,
        Preempted {
            stopped_for: StoppedFor::Pressure,
            held: Vec::new(),
        },
    );
    models.stop_runtime(MODEL_ID);

    assert_eq!(models.stopped_for(MODEL_ID), Some(StoppedFor::Pressure));
    assert_eq!(
        models.preempted_by(MODEL_ID),
        None,
        "no model took its room"
    );
    let refusal = service
        .ensure_loaded(MODEL_ID)
        .await
        .expect_err("stopped for pressure");
    assert!(matches!(refusal, IdleReloadError::Preempted { .. }));
    assert_eq!(refusal.retry_after_seconds(), Some(15));
    assert!(refusal.to_string().contains("memory pressure"), "{refusal}");
    let error = service
        .infer(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect_err("stopped for pressure");
    assert!(matches!(error, EngineError::ResourceExhausted { .. }));
    assert_eq!(loads.load(Ordering::SeqCst), 0);
    assert!(models
        .preempted_models()
        .iter()
        .any(|(model_id, _)| *model_id == MODEL_ID));
}

/// Runs until its request is cancelled, like a long generation.
struct UntilCancelledEngine {
    entered: Arc<tokio::sync::Notify>,
}

#[async_trait::async_trait]
impl Engine for UntilCancelledEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.entered.notify_one();
        let Some(cancellation) = request.cancellation.clone() else {
            return Err(EngineError::backend("the request carries no cancellation"));
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !cancellation.is_cancelled() {
            if Instant::now() > deadline {
                return Err(EngineError::backend("the request was never cancelled"));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(EngineError::cancelled("cancelled"))
    }

    fn infer_stream(&self, request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
        let packet = request.input.clone();
        Box::pin(futures::stream::once(async move { Ok(packet) }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_that_a_drain_cancels_fails_with_the_reason_its_model_was_stopped() {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    let entered = Arc::new(tokio::sync::Notify::new());
    let engine: EngineHandle = Arc::new(UntilCancelledEngine {
        entered: entered.clone(),
    });
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/test/model"),
        Arc::new(pool),
        vec![],
    );
    let pressure = ResourcePressure::new(
        Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
        pressure_config(),
    );
    let service = InferenceService::new(
        models.clone(),
        pressure,
        Arc::new(ModelTelemetry::default()),
    );
    let running = tokio::spawn({
        let service = service.clone();
        async move {
            service
                .infer(
                    MODEL_ID,
                    request(10),
                    admitted(Priority::LatencyCritical),
                    false,
                )
                .await
        }
    });
    entered.notified().await;

    // The drain closes the model: a new request is refused with the reason
    // and the one that runs goes on.
    let activity = models.activity(MODEL_ID).expect("loaded");
    models.begin_preemption(MODEL_ID, stopped_for_model_nine());
    activity.close_to_new_requests();
    let refused = service
        .infer(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect_err("closed to new requests");
    assert!(matches!(refused, EngineError::ResourceExhausted { .. }));
    assert!(
        refused.to_string().contains("room for model 9"),
        "{refused}"
    );
    assert_eq!(activity.in_flight(), 1);

    // The grace period ends.
    assert_eq!(activity.cancel_in_flight(), 1);
    assert!(activity.wait_until_quiet(Duration::from_secs(10)).await);
    let error = running
        .await
        .expect("the request task ended")
        .expect_err("cancelled by the drain");
    assert!(
        matches!(error, EngineError::ResourceExhausted { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("room for model 9"), "{error}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_that_gets_no_turn_within_the_wait_is_refused_with_a_hint() {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    let entered = Arc::new(tokio::sync::Notify::new());
    let engine: EngineHandle = Arc::new(UntilCancelledEngine {
        entered: entered.clone(),
    });
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/test/model"),
        Arc::new(pool),
        vec![],
    );
    models.set_start_gate(
        MODEL_ID,
        Some(StartGate::new(
            MODEL_ID,
            StartGateSettings {
                max_wait: Duration::from_millis(200),
                max_in_flight: Some(1),
            },
            64,
        )),
    );
    let pressure = ResourcePressure::new(
        Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
        pressure_config(),
    );
    let service = InferenceService::new(
        models.clone(),
        pressure,
        Arc::new(ModelTelemetry::default()),
    );
    let run_until_cancelled = |token: kapsl_engine_api::CancellationToken| {
        let service = service.clone();
        let mut request = request(10);
        request.cancellation = Some(token);
        tokio::spawn(async move {
            service
                .infer(MODEL_ID, request, admitted(Priority::Throughput), false)
                .await
        })
    };

    // One request holds the only turn.
    let first = kapsl_engine_api::CancellationToken::new();
    let running = run_until_cancelled(first.clone());
    entered.notified().await;

    let refused = service
        .infer(
            MODEL_ID,
            request(10),
            admitted(Priority::LatencyCritical),
            false,
        )
        .await
        .expect_err("no turn within 200 ms");
    let refusal = StartRefused::of(&refused).expect("refused at the gate");
    assert_eq!(
        (refusal.model_id, refusal.running, refusal.ahead),
        (MODEL_ID, 1, 0)
    );
    assert!(refusal.waited >= Duration::from_millis(200));
    assert!(refusal.retry_after_seconds >= 1);
    assert!(refused.is_overloaded());

    // The turn comes back when the request ends.
    first.cancel();
    running
        .await
        .expect("the request task ended")
        .expect_err("cancelled");
    let next = kapsl_engine_api::CancellationToken::new();
    let served = run_until_cancelled(next.clone());
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("the next request got the turn");
    next.cancel();
    let _ = served.await;

    // Without a gate nothing waits for a turn.
    models.set_start_gate(MODEL_ID, None);
    let third = kapsl_engine_api::CancellationToken::new();
    let held = run_until_cancelled(third.clone());
    entered.notified().await;
    let free = kapsl_engine_api::CancellationToken::new();
    let beside = run_until_cancelled(free.clone());
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !beside.is_finished(),
        "it waits in the scheduler, not refused"
    );
    third.cancel();
    free.cancel();
    let _ = (held.await, beside.await);
}

#[tokio::test]
async fn transport_lookup_tracks_model_lifecycle() {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    let pressure = ResourcePressure::new(
        Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
        pressure_config(),
    );
    let service = InferenceService::new(
        models.clone(),
        pressure,
        Arc::new(ModelTelemetry::default()),
    );
    assert!(service
        .scheduler_for_transport(&local_caller(), MODEL_ID)
        .is_none());

    let engine: EngineHandle = Arc::new(RecordingEngine {
        max_new_tokens: Arc::new(Mutex::new(None)),
    });
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/test/model"),
        Arc::new(pool),
        vec![],
    );
    assert!(service
        .scheduler_for_transport(&local_caller(), MODEL_ID)
        .is_some());
    assert!(service
        .scheduler_snapshot(&local_caller())
        .contains_key(&MODEL_ID));

    models.stop_runtime(MODEL_ID);
    assert!(service
        .scheduler_for_transport(&local_caller(), MODEL_ID)
        .is_none());
    assert!(!service
        .scheduler_snapshot(&local_caller())
        .contains_key(&MODEL_ID));
}

#[tokio::test]
async fn transport_scheduler_scopes_every_operation_to_its_principal() {
    let (service, sessions) = super::test_support::session_recording_service();
    let wire = |format| {
        OpenAiWireRequest::new(
            OpenAiWireEndpoint::ChatCompletions,
            format,
            br#"{"max_completion_tokens":8}"#.to_vec(),
        )
        .with_session_id("chat")
    };
    let callers = [None, Some("key-a"), Some("key-b")].map(|credential| {
        ApiCaller::for_tests(ApiPrincipal::from_authorization(credential), false, false)
    });

    for caller in &callers {
        let transport = service
            .scheduler_for_transport(caller, MODEL_ID)
            .expect("transport scheduler");
        transport
            .infer(
                &request(10).with_session_id("chat"),
                Priority::Throughput,
                false,
            )
            .await
            .unwrap();
        let mut stream = transport
            .infer_stream(
                request(10).with_session_id("chat"),
                Priority::Throughput,
                false,
            )
            .await
            .unwrap();
        while stream.next().await.is_some() {}
        transport
            .infer_openai_wire(wire(OpenAiWireFormat::Json), Priority::Throughput, false)
            .await
            .unwrap();
        let mut response = transport
            .infer_openai_wire_stream(
                wire(OpenAiWireFormat::ServerSentEvents),
                Priority::Throughput,
                false,
            )
            .await
            .unwrap();
        while response.body.next().await.is_some() {}
        // A request without a session id has none, whoever sent it.
        transport
            .infer(&request(10), Priority::Throughput, false)
            .await
            .unwrap();
    }

    let scoped: Vec<Option<String>> = callers
        .iter()
        .map(|caller| caller.scope_session_id(Some("chat")))
        .collect();
    assert!(scoped.iter().all(Option::is_some));
    assert_ne!(scoped[0], scoped[1]);
    assert_ne!(scoped[1], scoped[2]);
    assert_ne!(scoped[0], scoped[2]);
    let expected: Vec<Option<String>> = scoped
        .iter()
        .flat_map(|key| [key.clone(), key.clone(), key.clone(), key.clone(), None])
        .collect();
    assert_eq!(*sessions.lock(), expected);
}

/// A caller with an API credential of its own.
fn identified_caller(token: &str, may_raise: bool) -> ApiCaller {
    ApiCaller::for_tests(
        ApiPrincipal::from_authorization(Some(token)),
        true,
        may_raise,
    )
}

/// Eight rows: bulk work by the automatic rules.
fn bulk_request() -> InferenceRequest {
    InferenceRequest::new(BinaryTensorPacket {
        shape: vec![8, 1],
        dtype: TensorDtype::Uint8,
        data: vec![1; 8],
    })
}

#[tokio::test]
async fn a_caller_past_its_latency_budget_is_served_as_throughput_until_a_slot_frees() {
    let state = Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8));
    let (service, _) = service(state);
    let caller = identified_caller("key-a", false);
    let small = RequestLoad::items(1);
    let next = |caller: &ApiCaller| {
        service
            .priority_for_request(caller, &request(10), small)
            .priority()
    };

    let held: Vec<_> = (1..DEFAULT_LATENCY_SLOTS_PER_CALLER)
        .map(|_| service.priority_for_request(&caller, &request(10), small))
        .collect();
    assert!(held
        .iter()
        .all(|admitted| admitted.priority() == Priority::LatencyCritical));
    let last =
        service.priority_for_request(&caller, &request(10), RequestLoad::generation(true, None));
    assert_eq!(last.priority(), Priority::LatencyCritical);
    let mut stream = service
        .infer_stream(MODEL_ID, request(10), last, false)
        .await
        .expect("start stream");

    assert_eq!(next(&caller), Priority::Throughput, "all slots in use");
    assert_eq!(
        next(&identified_caller("key-b", false)),
        Priority::LatencyCritical,
        "another caller has its own budget"
    );
    // A stream read to its end keeps its slot until it is dropped, as
    // when the client disconnects.
    while stream.next().await.is_some() {}
    assert_eq!(next(&caller), Priority::Throughput);
    drop(stream);
    let freed = service.priority_for_request(&caller, &request(10), small);
    assert_eq!(freed.priority(), Priority::LatencyCritical);
    service
        .infer(MODEL_ID, request(10), freed, false)
        .await
        .expect("served");
    assert_eq!(
        next(&caller),
        Priority::LatencyCritical,
        "a finished request gives its slot back"
    );

    // A caller without an identity of its own has no budget.
    let local = local_caller();
    let unbudgeted: Vec<_> = (0..DEFAULT_LATENCY_SLOTS_PER_CALLER * 2)
        .map(|_| service.priority_for_request(&local, &request(10), small))
        .collect();
    assert!(unbudgeted
        .iter()
        .all(|admitted| admitted.priority() == Priority::LatencyCritical));
    drop(held);
}

#[tokio::test]
async fn a_native_raise_counts_only_for_callers_that_may_raise() {
    // Emergency pressure rejects throughput, so being served shows the
    // latency-critical queue.
    let state = Arc::new(AtomicU8::new(RuntimePressureState::Emergency as u8));
    let (service, _) = service(state);
    fn shed<T>(result: Result<T, EngineError>) -> bool {
        matches!(result, Err(EngineError::ResourceExhausted { .. }))
    }

    let unentitled = service
        .scheduler_for_transport(&identified_caller("key-a", false), MODEL_ID)
        .expect("transport scheduler");
    assert!(shed(
        unentitled
            .infer(&bulk_request(), Priority::LatencyCritical, false)
            .await
    ));
    unentitled
        .infer(&request(10), Priority::LatencyCritical, false)
        .await
        .expect("small work is latency-critical anyway");

    let entitled = service
        .scheduler_for_transport(&identified_caller("key-b", true), MODEL_ID)
        .expect("transport scheduler");
    entitled
        .infer(&bulk_request(), Priority::LatencyCritical, false)
        .await
        .expect("an entitled raise");
    assert!(shed(
        entitled
            .infer(&request(10), Priority::Throughput, false)
            .await
    ));
    // A stream's latency-critical default is not a raise, even for an
    // entitled caller: bulk work stays throughput.
    assert!(shed(
        entitled
            .infer_stream(bulk_request(), Priority::LatencyCritical, false)
            .await
            .map(|_| ())
    ));
}
