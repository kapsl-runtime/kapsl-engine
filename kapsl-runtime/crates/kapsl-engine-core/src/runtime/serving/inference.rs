//! In-process inference dispatch and scheduler adaptation.

use crate::runtime::env::ALLOW_CLIENT_FORCE_CPU_ENV;
use crate::runtime::model::{IdleReloadError, IdleReloader, ModelActivityGuard, ModelManager};
use crate::runtime::resources::{ModelTelemetry, ResourcePressure, RuntimePressureState};
#[cfg(any(test, feature = "test-util"))]
use crate::runtime::serving::admission::DEFAULT_LATENCY_SLOTS_PER_CALLER;
use crate::runtime::serving::admission::{AdmittedPriority, LatencyBudget};
use crate::runtime::serving::priority::{
    native_priority, openai_wire_priority, request_priority, RequestLoad,
};
use futures::StreamExt;
use kapsl_auth::ApiCaller;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, EngineMetrics, EngineModelInfo, InferenceRequest,
    OpenAiWireRequest, OpenAiWireResponse, OpenAiWireStreamResponse,
};
use kapsl_scheduler::{Priority, ReplicaPool, ReplicaScheduler, Scheduler};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

type InferenceStream =
    Pin<Box<dyn futures::Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>>;

/// One runtime inference boundary shared by HTTP, OpenAI, and native
/// transports. Protocol adapters decode requests and responses; this service
/// owns live scheduler lookup and execution policy.
pub struct InferenceService {
    models: Arc<ModelManager>,
    pressure: Arc<ResourcePressure>,
    telemetry: Arc<ModelTelemetry>,
    metrics: Option<kapsl_monitor::metrics::KapslMetrics>,
    /// `force_cpu` always comes from a client (request metadata or a
    /// transport frame) and skips GPU queueing, so it is honoured only when
    /// the operator sets `KAPSL_ALLOW_CLIENT_FORCE_CPU`.
    allow_client_force_cpu: bool,
    /// Latency-critical requests in flight, per caller with an API
    /// credential of its own.
    latency_budget: Arc<LatencyBudget>,
    /// Present when idle-unloaded models reload on the next request.
    idle_reloader: Option<Arc<IdleReloader>>,
}

impl InferenceService {
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(
        models: Arc<ModelManager>,
        pressure: Arc<ResourcePressure>,
        telemetry: Arc<ModelTelemetry>,
    ) -> Arc<Self> {
        Arc::new(Self {
            models,
            pressure,
            telemetry,
            metrics: None,
            allow_client_force_cpu: false,
            latency_budget: LatencyBudget::new(DEFAULT_LATENCY_SLOTS_PER_CALLER),
            idle_reloader: None,
        })
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn new_with_idle_reloader(
        models: Arc<ModelManager>,
        pressure: Arc<ResourcePressure>,
        telemetry: Arc<ModelTelemetry>,
        idle_reloader: Arc<IdleReloader>,
    ) -> Arc<Self> {
        Arc::new(Self {
            models,
            pressure,
            telemetry,
            metrics: None,
            allow_client_force_cpu: false,
            latency_budget: LatencyBudget::new(DEFAULT_LATENCY_SLOTS_PER_CALLER),
            idle_reloader: Some(idle_reloader),
        })
    }

    /// `latency_slots_per_caller` is how many latency-critical requests one
    /// caller with its own API credential may have in flight across all
    /// models before the next is served as throughput; 0 means no limit.
    pub fn new_with_metrics(
        models: Arc<ModelManager>,
        pressure: Arc<ResourcePressure>,
        telemetry: Arc<ModelTelemetry>,
        metrics: kapsl_monitor::metrics::KapslMetrics,
        allow_client_force_cpu: bool,
        latency_slots_per_caller: usize,
        idle_reloader: Option<Arc<IdleReloader>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            models,
            pressure,
            telemetry,
            metrics: Some(metrics),
            allow_client_force_cpu,
            latency_budget: LatencyBudget::new(latency_slots_per_caller),
            idle_reloader,
        })
    }

    /// Make sure the model is loaded before a route inspects its pool,
    /// reloading it when the idle unloader stopped it and idle reload is on.
    /// The inference methods below do this themselves; routes call it first
    /// so they can answer a failed reload with their own error shape.
    pub async fn ensure_loaded(&self, model_id: u32) -> Result<(), IdleReloadError> {
        if self.models.contains_pool(model_id) {
            return Ok(());
        }
        match &self.idle_reloader {
            Some(reloader) => reloader.wake(model_id).await,
            None => Err(IdleReloadError::NotLoaded),
        }
    }

    pub fn observe_managed_vllm_ingress(&self, model: &str, mode: &'static str, elapsed: Duration) {
        if let Some(metrics) = &self.metrics {
            metrics
                .managed_vllm
                .bridge_stage_seconds
                .with_label_values(&[model, "ingress", mode, "ingress_parse_validation"])
                .observe(elapsed.as_secs_f64());
        }
    }

    /// The scheduler queue `caller` gets for `request`: its explicit
    /// priority, when the caller may choose it, and deadline, then the
    /// caller's `load` (see [`request_priority`]); then admission to
    /// latency-critical within the caller's budget. Hold the result until
    /// the request is finished: the inference methods take it.
    pub fn priority_for_request(
        &self,
        caller: &ApiCaller,
        request: &InferenceRequest,
        load: RequestLoad,
    ) -> AdmittedPriority {
        let priority =
            request_priority(request.metadata.as_ref(), load, caller.may_raise_priority());
        self.latency_budget.admit(caller, priority)
    }

    /// The scheduler queue `caller` gets for an OpenAI wire request.
    pub fn priority_for_openai_wire(
        &self,
        caller: &ApiCaller,
        metadata: Option<&kapsl_engine_api::OpenAiWireMetadata>,
        load: RequestLoad,
    ) -> AdmittedPriority {
        let priority = openai_wire_priority(metadata, load, caller.may_raise_priority());
        self.latency_budget.admit(caller, priority)
    }

    /// Resolve the current generation cap before the OpenAI route serializes
    /// its normalized upstream body. This keeps pressure policy in front of
    /// the wire fast path without forcing a second JSON decode/encode cycle.
    pub fn openai_wire_generation_cap(
        &self,
        priority: Priority,
    ) -> Result<Option<u32>, EngineError> {
        self.enforce_openai_wire_pressure(priority)
    }

    pub async fn infer(
        &self,
        model_id: u32,
        mut request: InferenceRequest,
        admitted: AdmittedPriority,
        force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        let priority = admitted.priority();
        let (pool, _activity) = self.ready_pool(model_id).await?;
        self.apply_pressure_policy(&mut request, priority)?;
        let force_cpu = self.permit_force_cpu(effective_force_cpu(&request, force_cpu));
        let cancellation = request
            .cancellation
            .get_or_insert_with(kapsl_engine_api::CancellationToken::new)
            .clone();
        let _cancel_on_drop = CancelOnDrop(cancellation.clone());
        let timeout_ms = request_timeout_ms(&request);
        let started = Instant::now();
        let infer = pool.infer(&request, priority, force_cpu);
        let result = if let Some(timeout_ms) = timeout_ms {
            match tokio::time::timeout(Duration::from_millis(timeout_ms), infer).await {
                Ok(result) => result,
                Err(_) => {
                    cancellation.cancel();
                    Err(EngineError::timeout(format!(
                        "Inference timed out after {timeout_ms}ms"
                    )))
                }
            }
        } else {
            infer.await
        };

        if result.is_ok() {
            self.telemetry
                .latency_samples
                .write()
                .entry(model_id)
                .or_default()
                .record(started.elapsed().as_secs_f64() * 1000.0);
        }
        result
    }

    pub async fn infer_stream(
        &self,
        model_id: u32,
        mut request: InferenceRequest,
        admitted: AdmittedPriority,
        force_cpu: bool,
    ) -> Result<InferenceStream, EngineError> {
        let priority = admitted.priority();
        let (pool, activity) = self.ready_pool(model_id).await?;
        self.apply_pressure_policy(&mut request, priority)?;
        let force_cpu = self.permit_force_cpu(effective_force_cpu(&request, force_cpu));
        let cancellation = request
            .cancellation
            .get_or_insert_with(kapsl_engine_api::CancellationToken::new)
            .clone();
        let timeout_ms = request_timeout_ms(&request);
        let start = pool.infer_stream(request, priority, force_cpu);
        let stream = if let Some(timeout_ms) = timeout_ms {
            match tokio::time::timeout(Duration::from_millis(timeout_ms), start).await {
                Ok(result) => result?,
                Err(_) => {
                    cancellation.cancel();
                    return Err(EngineError::timeout(format!(
                        "Inference stream did not start within {timeout_ms}ms"
                    )));
                }
            }
        } else {
            start.await?
        };

        let guard = CancelOnDrop(cancellation);
        Ok(Box::pin(stream.map(move |item| {
            let _hold = (&guard, &activity, &admitted);
            item
        })))
    }

    pub async fn infer_openai_wire(
        &self,
        model_id: u32,
        mut request: OpenAiWireRequest,
        admitted: AdmittedPriority,
        force_cpu: bool,
    ) -> Result<OpenAiWireResponse, EngineError> {
        let priority = admitted.priority();
        let (pool, _activity) = self.ready_pool(model_id).await?;
        if let Some(cap) = self.enforce_openai_wire_pressure(priority)? {
            validate_openai_wire_generation_cap(&request, cap)?;
        }
        let force_cpu = self.permit_force_cpu(force_cpu);
        let cancellation = request
            .cancellation
            .get_or_insert_with(kapsl_engine_api::CancellationToken::new)
            .clone();
        let _cancel_on_drop = CancelOnDrop(cancellation.clone());
        let timeout_ms = openai_wire_timeout_ms(&request);
        let started = Instant::now();
        let infer = pool.infer_openai_wire(request, priority, force_cpu);
        let result = if let Some(timeout_ms) = timeout_ms {
            match tokio::time::timeout(Duration::from_millis(timeout_ms), infer).await {
                Ok(result) => result,
                Err(_) => {
                    cancellation.cancel();
                    Err(EngineError::timeout(format!(
                        "OpenAI inference timed out after {timeout_ms}ms"
                    )))
                }
            }
        } else {
            infer.await
        };

        if result.is_ok() {
            self.telemetry
                .latency_samples
                .write()
                .entry(model_id)
                .or_default()
                .record(started.elapsed().as_secs_f64() * 1000.0);
        }
        result
    }

    pub async fn infer_openai_wire_stream(
        &self,
        model_id: u32,
        mut request: OpenAiWireRequest,
        admitted: AdmittedPriority,
        force_cpu: bool,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        let priority = admitted.priority();
        let (pool, activity) = self.ready_pool(model_id).await?;
        if let Some(cap) = self.enforce_openai_wire_pressure(priority)? {
            validate_openai_wire_generation_cap(&request, cap)?;
        }
        let force_cpu = self.permit_force_cpu(force_cpu);
        let cancellation = request
            .cancellation
            .get_or_insert_with(kapsl_engine_api::CancellationToken::new)
            .clone();
        let guard = CancelOnDrop(cancellation.clone());
        let timeout_ms = openai_wire_timeout_ms(&request);
        let start = pool.infer_openai_wire_stream(request, priority, force_cpu);
        let response = if let Some(timeout_ms) = timeout_ms {
            match tokio::time::timeout(Duration::from_millis(timeout_ms), start).await {
                Ok(result) => result?,
                Err(_) => {
                    cancellation.cancel();
                    return Err(EngineError::timeout(format!(
                        "OpenAI inference stream did not start within {timeout_ms}ms"
                    )));
                }
            }
        } else {
            start.await?
        };

        Ok(OpenAiWireStreamResponse {
            head: response.head,
            body: Box::pin(response.body.map(move |item| {
                let _hold = (&guard, &activity, &admitted);
                item
            })),
        })
    }

    /// Dynamic adapter used by socket/TCP/SHM. The returned scheduler serves
    /// requests as `caller`, the caller the transport's authorization
    /// issued: it scopes their session ids to its principal, decides their
    /// queue as for the other transports, applies this service's policy and
    /// re-resolves the live pool at execution time.
    pub fn scheduler_for_transport(
        self: &Arc<Self>,
        caller: &ApiCaller,
        model_id: u32,
    ) -> Option<Arc<dyn ReplicaScheduler + Send + Sync>> {
        self.models.can_serve(model_id).then(|| {
            Arc::new(InferenceServiceScheduler {
                service: self.clone(),
                model_id,
                caller: caller.clone(),
            }) as Arc<dyn ReplicaScheduler + Send + Sync>
        })
    }

    pub fn scheduler_snapshot(
        self: &Arc<Self>,
        caller: &ApiCaller,
    ) -> HashMap<u32, Arc<dyn ReplicaScheduler + Send + Sync>> {
        self.models
            .servable_model_ids()
            .into_iter()
            .filter_map(|model_id| {
                self.scheduler_for_transport(caller, model_id)
                    .map(|scheduler| (model_id, scheduler))
            })
            .collect()
    }

    /// Resolve the live pool and count the request as in flight for idle
    /// unloading. Callers hold the guard until the request, including any
    /// response stream, is finished.
    ///
    /// With idle reload on, a model the idle unloader stopped (or is stopping
    /// right now) is loaded again first, and the request waits for that.
    async fn ready_pool(
        &self,
        model_id: u32,
    ) -> Result<(Arc<ReplicaPool<Scheduler>>, ModelActivityGuard), EngineError> {
        // The second pass covers a model that was stopped again between its
        // reload and this lookup.
        for _ in 0..2 {
            if let Some((pool, activity)) = self.models.pool_for_request(model_id) {
                if !pool.is_healthy() {
                    return Err(EngineError::overloaded("Model pool is overloaded"));
                }
                return Ok((pool, activity));
            }
            let Some(reloader) = &self.idle_reloader else {
                break;
            };
            reloader
                .wake(model_id)
                .await
                .map_err(IdleReloadError::into_engine_error)?;
        }
        Err(EngineError::ModelNotLoaded)
    }

    fn apply_pressure_policy(
        &self,
        request: &mut InferenceRequest,
        priority: Priority,
    ) -> Result<(), EngineError> {
        let pressure_state =
            RuntimePressureState::from_u8(self.pressure.state().load(Ordering::Relaxed));
        if pressure_state == RuntimePressureState::Emergency
            && matches!(priority, Priority::Throughput)
        {
            return Err(EngineError::resource_exhausted(format!(
                "runtime pressure {}: throughput requests are temporarily rejected",
                pressure_state.as_str()
            )));
        }
        if let Some(cap) = self.pressure.config().max_new_tokens_cap(pressure_state) {
            let metadata = request
                .metadata
                .get_or_insert_with(kapsl_engine_api::RequestMetadata::default);
            metadata.max_new_tokens = Some(
                metadata
                    .max_new_tokens
                    .map(|existing| existing.min(cap))
                    .unwrap_or(cap),
            );
        }
        Ok(())
    }

    fn enforce_openai_wire_pressure(&self, priority: Priority) -> Result<Option<u32>, EngineError> {
        let pressure_state =
            RuntimePressureState::from_u8(self.pressure.state().load(Ordering::Relaxed));
        if pressure_state == RuntimePressureState::Emergency
            && matches!(priority, Priority::Throughput)
        {
            return Err(EngineError::resource_exhausted(format!(
                "runtime pressure {}: throughput requests are temporarily rejected",
                pressure_state.as_str()
            )));
        }
        Ok(self.pressure.config().max_new_tokens_cap(pressure_state))
    }
}

struct CancelOnDrop(kapsl_engine_api::CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

fn request_timeout_ms(request: &InferenceRequest) -> Option<u64> {
    request
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.timeout_ms)
        .filter(|timeout_ms| *timeout_ms > 0)
}

fn openai_wire_timeout_ms(request: &OpenAiWireRequest) -> Option<u64> {
    request
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.timeout_ms)
        .filter(|timeout_ms| *timeout_ms > 0)
}

fn validate_openai_wire_generation_cap(
    request: &OpenAiWireRequest,
    cap: u32,
) -> Result<(), EngineError> {
    let body: serde_json::Value = serde_json::from_slice(&request.body).map_err(|error| {
        EngineError::invalid_input(format!(
            "OpenAI wire request body is not valid JSON while applying runtime pressure policy: {error}"
        ))
    })?;
    let object = body.as_object().ok_or_else(|| {
        EngineError::invalid_input("OpenAI wire request body must be a JSON object")
    })?;
    let mut bounded = false;
    for field in ["max_tokens", "max_completion_tokens"] {
        let Some(value) = object.get(field) else {
            continue;
        };
        let value = value.as_u64().ok_or_else(|| {
            EngineError::invalid_input(format!(
                "OpenAI wire field '{field}' must be an unsigned integer under runtime pressure"
            ))
        })?;
        if value > u64::from(cap) {
            return Err(EngineError::resource_exhausted(format!(
                "OpenAI wire field '{field}' requests {value} tokens, above the current runtime pressure cap of {cap}"
            )));
        }
        bounded = true;
    }
    if !bounded {
        return Err(EngineError::resource_exhausted(format!(
            "OpenAI wire request does not carry a generation limit under the current runtime pressure cap of {cap}"
        )));
    }
    Ok(())
}

impl InferenceService {
    fn permit_force_cpu(&self, requested: bool) -> bool {
        if requested && !self.allow_client_force_cpu {
            log::debug!(
                "ignoring client force_cpu; set {ALLOW_CLIENT_FORCE_CPU_ENV}=1 to honour it"
            );
        }
        requested && self.allow_client_force_cpu
    }
}

fn effective_force_cpu(request: &InferenceRequest, adapter_force_cpu: bool) -> bool {
    adapter_force_cpu
        || request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.force_cpu)
            .unwrap_or(false)
}

struct InferenceServiceScheduler {
    service: Arc<InferenceService>,
    model_id: u32,
    /// The caller every request through this scheduler is served as. A
    /// client's session id is scoped to its principal before the request is
    /// dispatched, as the HTTP, gRPC and MCP adapters do with theirs, and the
    /// queue the transport chose is checked against what the caller may ask
    /// for (see [`native_priority`]).
    caller: ApiCaller,
}

impl InferenceServiceScheduler {
    /// The queue for a request the transport put in `requested`.
    fn admit(
        &self,
        requested: Priority,
        explicit: Option<u8>,
        timeout_ms: Option<u64>,
        load: RequestLoad,
    ) -> AdmittedPriority {
        let priority = native_priority(
            requested,
            explicit,
            timeout_ms,
            load,
            self.caller.may_raise_priority(),
        );
        self.service.latency_budget.admit(&self.caller, priority)
    }

    fn admit_request(
        &self,
        request: &InferenceRequest,
        requested: Priority,
        streaming: bool,
    ) -> AdmittedPriority {
        let metadata = request.metadata.as_ref();
        self.admit(
            requested,
            metadata.and_then(|metadata| metadata.priority),
            metadata.and_then(|metadata| metadata.timeout_ms),
            RequestLoad::of_request(request, streaming),
        )
    }

    /// An OpenAI wire request's body is not decoded here, so only its
    /// metadata and whether it streams count.
    fn admit_wire(
        &self,
        request: &OpenAiWireRequest,
        requested: Priority,
        streaming: bool,
    ) -> AdmittedPriority {
        let metadata = request.metadata.as_ref();
        self.admit(
            requested,
            metadata.and_then(|metadata| metadata.priority),
            metadata.and_then(|metadata| metadata.timeout_ms),
            RequestLoad::generation(streaming, None),
        )
    }
}

#[async_trait::async_trait]
impl ReplicaScheduler for InferenceServiceScheduler {
    fn get_queue_depth(&self) -> (usize, usize) {
        self.service
            .models
            .pool(self.model_id)
            .map(|pool| pool.get_queue_depth())
            .unwrap_or_default()
    }

    fn is_healthy(&self) -> bool {
        match self.service.models.pool(self.model_id) {
            Some(pool) => pool.is_healthy(),
            // Stopped for being idle with reload on request: it can take a
            // request, which loads it again.
            None => self.service.models.reloads_on_request(self.model_id),
        }
    }

    fn get_metrics(&self) -> EngineMetrics {
        self.service
            .models
            .pool(self.model_id)
            .map(|pool| pool.get_metrics())
            .unwrap_or_default()
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        self.service
            .models
            .pool(self.model_id)
            .and_then(|pool| pool.model_info())
    }

    async fn infer(
        &self,
        request: &InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        let mut request = request.clone();
        request.session_id = self.caller.scope_session_id(request.session_id.as_deref());
        let admitted = self.admit_request(&request, priority, false);
        self.service
            .infer(self.model_id, request, admitted, force_cpu)
            .await
    }

    async fn infer_openai_wire(
        &self,
        mut request: OpenAiWireRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<OpenAiWireResponse, EngineError> {
        request.session_id = self.caller.scope_session_id(request.session_id.as_deref());
        let admitted = self.admit_wire(&request, priority, false);
        self.service
            .infer_openai_wire(self.model_id, request, admitted, force_cpu)
            .await
    }

    async fn infer_openai_wire_stream(
        &self,
        mut request: OpenAiWireRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        request.session_id = self.caller.scope_session_id(request.session_id.as_deref());
        let admitted = self.admit_wire(&request, priority, true);
        self.service
            .infer_openai_wire_stream(self.model_id, request, admitted, force_cpu)
            .await
    }

    async fn infer_stream(
        &self,
        mut request: InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<InferenceStream, EngineError> {
        request.session_id = self.caller.scope_session_id(request.session_id.as_deref());
        let admitted = self.admit_request(&request, priority, true);
        self.service
            .infer_stream(self.model_id, request, admitted, force_cpu)
            .await
    }
}

/// A service over one model whose engine records the session id of every
/// request it serves. The native transport adapter's tests use it too.
#[cfg(any(test, feature = "test-util"))]
pub mod test_support {
    use super::InferenceService;
    use crate::runtime::model::ModelManager;
    use crate::runtime::resources::{
        ModelTelemetry, ResourcePressure, RuntimePressureConfig, RuntimePressureState,
    };
    use kapsl_core::ModelRegistry;
    use kapsl_engine_api::{
        BinaryTensorPacket, Engine, EngineError, EngineHandle, EngineMetrics, InferenceRequest,
        OpenAiWireRequest, OpenAiWireResponse, OpenAiWireResponseHead, OpenAiWireStreamResponse,
    };
    use kapsl_scheduler::{ReplicaPool, Scheduler};
    use parking_lot::Mutex;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicU8;
    use std::sync::Arc;

    pub const MODEL_ID: u32 = 7;

    pub(crate) type SeenSessions = Arc<Mutex<Vec<Option<String>>>>;

    struct SessionRecordingEngine {
        sessions: SeenSessions,
    }

    #[async_trait::async_trait]
    impl Engine for SessionRecordingEngine {
        async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
            Ok(())
        }

        fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
            self.sessions.lock().push(request.session_id.clone());
            Ok(request.input.clone())
        }

        fn infer_stream(&self, request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
            self.sessions.lock().push(request.session_id.clone());
            let packet = request.input.clone();
            Box::pin(futures::stream::once(async move { Ok(packet) }))
        }

        fn supports_openai_wire(&self) -> bool {
            true
        }

        async fn infer_openai_wire(
            &self,
            request: &OpenAiWireRequest,
        ) -> Result<OpenAiWireResponse, EngineError> {
            self.sessions.lock().push(request.session_id.clone());
            Ok(OpenAiWireResponse {
                head: OpenAiWireResponseHead::new(200, Vec::new())?,
                body: b"{}".to_vec(),
            })
        }

        async fn infer_openai_wire_stream(
            &self,
            request: &OpenAiWireRequest,
        ) -> Result<OpenAiWireStreamResponse, EngineError> {
            self.sessions.lock().push(request.session_id.clone());
            Ok(OpenAiWireStreamResponse {
                head: OpenAiWireResponseHead::new(200, Vec::new())?,
                body: Box::pin(futures::stream::empty()),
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

    pub fn session_recording_service() -> (Arc<InferenceService>, SeenSessions) {
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));
        let sessions = SeenSessions::default();
        let engine: EngineHandle = Arc::new(SessionRecordingEngine {
            sessions: sessions.clone(),
        });
        let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
        let pool = ReplicaPool::new();
        pool.add_replica(0, scheduler);
        models.install_loaded(
            MODEL_ID,
            PathBuf::from("/test/session-model"),
            Arc::new(pool),
            vec![],
        );
        let pressure = ResourcePressure::new(
            Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
            Arc::new(RuntimePressureConfig {
                memory_conserve_ratio: 0.8,
                memory_emergency_ratio: 0.9,
                gpu_util_conserve_ratio: 0.8,
                gpu_util_emergency_ratio: 0.9,
                gpu_mem_conserve_ratio: 0.8,
                gpu_mem_emergency_ratio: 0.9,
                conserve_max_new_tokens: Some(11),
                emergency_max_new_tokens: Some(5),
            }),
        );
        let service = InferenceService::new(models, pressure, Arc::new(ModelTelemetry::default()));
        (service, sessions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::model::{IdleUnloadConfig, LoadedModel};
    use crate::runtime::resources::RuntimePressureConfig;
    use kapsl_auth::ApiPrincipal;
    use kapsl_core::{ModelInfo, ModelRegistry};
    use kapsl_engine_api::{
        Engine, EngineHandle, OpenAiWireEndpoint, OpenAiWireFormat, TensorDtype,
    };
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
            gpu_util_emergency_ratio: 0.9,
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
            move |_, _, _| -> futures::future::BoxFuture<'static, Result<LoadedModel, IdleReloadError>> {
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
        let last = service.priority_for_request(
            &caller,
            &request(10),
            RequestLoad::generation(true, None),
        );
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
}
