//! In-process inference dispatch and scheduler adaptation.

use crate::runtime::env::ALLOW_CLIENT_FORCE_CPU_ENV;
use crate::runtime::memory::ElasticKvPools;
use crate::runtime::model::{IdleReloadError, IdleReloader, ModelActivityGuard, ModelManager};
use crate::runtime::resources::{ModelTelemetry, ResourcePressure, RuntimePressureState};
#[cfg(any(test, feature = "test-util"))]
use crate::runtime::serving::admission::DEFAULT_LATENCY_SLOTS_PER_CALLER;
use crate::runtime::serving::admission::{AdmittedPriority, LatencyBudget};
use crate::runtime::serving::priority::{openai_wire_priority, request_priority, RequestLoad};
use futures::StreamExt;
use kapsl_auth::ApiCaller;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, InferenceRequest, OpenAiWireRequest, OpenAiWireResponse,
    OpenAiWireStreamResponse,
};
use kapsl_scheduler::{Priority, ReplicaPool, ReplicaScheduler, Scheduler};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod kv_room;
mod scheduler;
mod start_gate;
use kv_room::{KvRoomWait, KV_ROOM_WAIT};
use scheduler::*;
pub use start_gate::{StartGate, StartGateSettings, StartPermit, StartRefused};

type InferenceStream =
    Pin<Box<dyn futures::Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>>;

/// `error`, unless a drain ended the request: then the reason its model was
/// stopped, which tells the caller more than the cancellation does.
fn error_after_drain(
    models: &ModelManager,
    model_id: u32,
    activity: &ModelActivityGuard,
    error: EngineError,
) -> EngineError {
    if !activity.drained() {
        return error;
    }
    match models.preempted_by(model_id) {
        Some(by_model) => IdleReloadError::preempted(model_id, by_model).into_engine_error(),
        None => EngineError::resource_exhausted(format!(
            "model {model_id} was stopped to make room for a model with a higher priority \
             weight. Retry later."
        )),
    }
}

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
    /// The engine's elastic KV pools: a request of a model in one of them
    /// waits for memory instead of being refused at once.
    elastic_kv: Option<Arc<ElasticKvPools>>,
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
            elastic_kv: None,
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
            elastic_kv: None,
        })
    }

    /// `latency_slots_per_caller` is how many latency-critical requests one
    /// caller with its own API credential may have in flight across all
    /// models before the next is served as throughput; 0 means no limit.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_metrics(
        models: Arc<ModelManager>,
        pressure: Arc<ResourcePressure>,
        telemetry: Arc<ModelTelemetry>,
        metrics: kapsl_monitor::metrics::KapslMetrics,
        allow_client_force_cpu: bool,
        latency_slots_per_caller: usize,
        idle_reloader: Option<Arc<IdleReloader>>,
        elastic_kv: Arc<ElasticKvPools>,
    ) -> Arc<Self> {
        Arc::new(Self {
            models,
            pressure,
            telemetry,
            metrics: Some(metrics),
            allow_client_force_cpu,
            latency_budget: LatencyBudget::new(latency_slots_per_caller),
            idle_reloader,
            elastic_kv: Some(elastic_kv),
        })
    }

    /// Make sure the model is loaded before a route inspects its pool,
    /// reloading it when the idle unloader stopped it and idle reload is on.
    /// The inference methods below do this themselves; routes call it first
    /// so they can answer a failed reload with their own error shape.
    ///
    /// A model that is stopped for a higher priority weight, or is being
    /// drained for one, is refused with that reason at once: the runtime
    /// loads it again by itself, and a reload for this request would only be
    /// refused.
    pub async fn ensure_loaded(&self, model_id: u32) -> Result<(), IdleReloadError> {
        if let Some(by_model) = self.models.preempted_by(model_id) {
            return Err(IdleReloadError::preempted(model_id, by_model));
        }
        if self.models.contains_pool(model_id) {
            return Ok(());
        }
        match &self.idle_reloader {
            Some(reloader) => reloader.wake(model_id).await,
            None => Err(IdleReloadError::NotLoaded),
        }
    }

    /// Record how long the ingress of an OpenAI request took before it was
    /// relayed to `backend`, a backend that takes the OpenAI wire.
    pub fn observe_openai_wire_ingress(
        &self,
        backend: &str,
        model: &str,
        mode: &'static str,
        elapsed: Duration,
    ) {
        if let Some(metrics) = &self.metrics {
            metrics
                .managed_backend
                .bridge_stage_seconds
                .with_label_values(&[backend, model, "ingress", mode, "ingress_parse_validation"])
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
        let (pool, mut activity) = self.ready_pool(model_id).await?;
        self.apply_pressure_policy(&mut request, priority)?;
        let force_cpu = self.permit_force_cpu(effective_force_cpu(&request, force_cpu));
        let cancellation = request
            .cancellation
            .get_or_insert_with(kapsl_engine_api::CancellationToken::new)
            .clone();
        activity.cancel_on_drain(&cancellation);
        let _cancel_on_drop = CancelOnDrop(cancellation.clone());
        let timeout_ms = request_timeout_ms(&request);
        let started = Instant::now();
        let _turn = self
            .take_turn(model_id, &pool, priority, &cancellation)
            .await
            .map_err(|error| error_after_drain(&self.models, model_id, &activity, error))?;
        let kv_room = self.kv_room_wait(model_id, timeout_ms, &cancellation);
        let infer = KvRoomWait::run(kv_room.as_ref(), || {
            pool.infer(&request, priority, force_cpu)
        });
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
        let result =
            result.map_err(|error| error_after_drain(&self.models, model_id, &activity, error));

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
        let (pool, mut activity) = self.ready_pool(model_id).await?;
        self.apply_pressure_policy(&mut request, priority)?;
        let force_cpu = self.permit_force_cpu(effective_force_cpu(&request, force_cpu));
        let cancellation = request
            .cancellation
            .get_or_insert_with(kapsl_engine_api::CancellationToken::new)
            .clone();
        activity.cancel_on_drain(&cancellation);
        let turn = self
            .take_turn(model_id, &pool, priority, &cancellation)
            .await
            .map_err(|error| error_after_drain(&self.models, model_id, &activity, error))?;
        let timeout_ms = request_timeout_ms(&request);
        let kv_room = self
            .kv_room_wait(model_id, timeout_ms, &cancellation)
            .map(|wait| (wait, request.clone()));
        let start = pool.infer_stream(request, priority, force_cpu);
        let started = if let Some(timeout_ms) = timeout_ms {
            match tokio::time::timeout(Duration::from_millis(timeout_ms), start).await {
                Ok(result) => result,
                Err(_) => {
                    cancellation.cancel();
                    return Err(EngineError::timeout(format!(
                        "Inference stream did not start within {timeout_ms}ms"
                    )));
                }
            }
        } else {
            start.await
        };
        let stream =
            started.map_err(|error| error_after_drain(&self.models, model_id, &activity, error))?;
        let stream = match kv_room {
            Some((wait, request)) => {
                let pool = Arc::clone(&pool);
                wait.relay(stream, move || {
                    let (pool, request) = (Arc::clone(&pool), request.clone());
                    async move { pool.infer_stream(request, priority, force_cpu).await }
                })
            }
            None => stream,
        };

        let guard = CancelOnDrop(cancellation);
        let models = Arc::clone(&self.models);
        Ok(Box::pin(stream.map(move |item| {
            let _hold = (&guard, &admitted, &turn);
            item.map_err(|error| error_after_drain(&models, model_id, &activity, error))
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
        let (pool, mut activity) = self.ready_pool(model_id).await?;
        if let Some(cap) = self.enforce_openai_wire_pressure(priority)? {
            validate_openai_wire_generation_cap(&request, cap)?;
        }
        let force_cpu = self.permit_force_cpu(force_cpu);
        let cancellation = request
            .cancellation
            .get_or_insert_with(kapsl_engine_api::CancellationToken::new)
            .clone();
        activity.cancel_on_drain(&cancellation);
        let _cancel_on_drop = CancelOnDrop(cancellation.clone());
        let timeout_ms = openai_wire_timeout_ms(&request);
        let started = Instant::now();
        let _turn = self
            .take_turn(model_id, &pool, priority, &cancellation)
            .await
            .map_err(|error| error_after_drain(&self.models, model_id, &activity, error))?;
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
        let result =
            result.map_err(|error| error_after_drain(&self.models, model_id, &activity, error));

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
        let (pool, mut activity) = self.ready_pool(model_id).await?;
        if let Some(cap) = self.enforce_openai_wire_pressure(priority)? {
            validate_openai_wire_generation_cap(&request, cap)?;
        }
        let force_cpu = self.permit_force_cpu(force_cpu);
        let cancellation = request
            .cancellation
            .get_or_insert_with(kapsl_engine_api::CancellationToken::new)
            .clone();
        activity.cancel_on_drain(&cancellation);
        let guard = CancelOnDrop(cancellation.clone());
        let turn = self
            .take_turn(model_id, &pool, priority, &cancellation)
            .await
            .map_err(|error| error_after_drain(&self.models, model_id, &activity, error))?;
        let timeout_ms = openai_wire_timeout_ms(&request);
        let start = pool.infer_openai_wire_stream(request, priority, force_cpu);
        let started = if let Some(timeout_ms) = timeout_ms {
            match tokio::time::timeout(Duration::from_millis(timeout_ms), start).await {
                Ok(result) => result,
                Err(_) => {
                    cancellation.cancel();
                    return Err(EngineError::timeout(format!(
                        "OpenAI inference stream did not start within {timeout_ms}ms"
                    )));
                }
            }
        } else {
            start.await
        };
        let response =
            started.map_err(|error| error_after_drain(&self.models, model_id, &activity, error))?;

        let models = Arc::clone(&self.models);
        Ok(OpenAiWireStreamResponse {
            head: response.head,
            body: Box::pin(response.body.map(move |item| {
                let _hold = (&guard, &admitted, &turn);
                item.map_err(|error| error_after_drain(&models, model_id, &activity, error))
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
    /// Take a turn at the model's start gate, when the operator gave it one
    /// (see [`StartGate`]): a request that gets none within the wait is
    /// refused with an [`EngineError::Overloaded`] whose source is a
    /// [`StartRefused`]. Hold the permit until the response, a stream
    /// included, has ended.
    async fn take_turn(
        &self,
        model_id: u32,
        pool: &ReplicaPool<Scheduler>,
        priority: Priority,
        cancellation: &kapsl_engine_api::CancellationToken,
    ) -> Result<Option<StartPermit>, EngineError> {
        let Some(gate) = self.models.start_gate(model_id) else {
            return Ok(None);
        };
        let replicas = pool.get_healthy_replica_count();
        tokio::select! {
            entered = gate.enter(priority, replicas) => {
                entered.map(Some).map_err(StartRefused::into_engine_error)
            }
            () = cancellation.cancelled() => Err(EngineError::cancelled(
                "the request was cancelled while it waited for its turn",
            )),
        }
    }

    /// The wait for KV memory of a request of `model_id`, when its KV lives
    /// in an elastic pool of the engine.
    fn kv_room_wait(
        &self,
        model_id: u32,
        timeout_ms: Option<u64>,
        cancellation: &kapsl_engine_api::CancellationToken,
    ) -> Option<KvRoomWait> {
        KvRoomWait::new(
            self.elastic_kv.as_ref(),
            model_id,
            KV_ROOM_WAIT,
            timeout_ms,
            cancellation,
        )
    }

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
            // Being drained, or stopped, for a higher weight: no request
            // loads it again.
            if let Some(by_model) = self.models.preempted_by(model_id) {
                return Err(IdleReloadError::preempted(model_id, by_model).into_engine_error());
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
                gpu_util_emergency_ratio: Some(0.9),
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
mod tests;
