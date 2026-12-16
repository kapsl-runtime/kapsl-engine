//! The engine of one replica on a managed pack. It knows no backend: every
//! `Engine` method is a command to the replica's adapter.
//!
//! The runtime admits memory, the adapter uses it. A model is loaded with the
//! plan the adapter gave as the limits of its grant, and every request is
//! dispatched with the plan the adapter gave for it. What a request holds in
//! the engine, its admitted memory and its place when the pack serves one
//! request at a time, is released when the adapter has answered the request
//! completely, and not when the caller stops waiting.

use super::channel::{ChannelError, Hold, StreamEvent};
use super::session::{blocking, AdapterSession};
use crate::DEFAULT_REQUEST_TIMEOUT;
use futures::{stream, Stream, StreamExt};
use kapsl_engine_api::{
    BatchingMode, BatchingPolicy, BinaryTensorPacket, CancellationToken, Engine, EngineError,
    EngineMetrics, EngineModelInfo, EngineStream, InferenceRequest, MemoryReport, OpenAiWireFormat,
    OpenAiWireRequest, OpenAiWireResponse, OpenAiWireStreamResponse, RequestMemoryAdmission,
};
use kapsl_managed_abi::{Admission, Command, Input, Output, Request, Response};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// How old a sampled report may be before the adapter is asked again. The
/// runtime reads the reports far more often than they change.
const SAMPLE_MAX_AGE: Duration = Duration::from_secs(1);
/// How often a blocked caller looks at its request's cancellation.
const CANCEL_POLL: Duration = Duration::from_millis(20);
/// Plans the runtime asked for and never dispatched are dropped beyond this.
const MAX_REMEMBERED_PLANS: usize = 1024;

/// A value the adapter reported, and when.
struct Sampled<T> {
    value: T,
    taken: Option<Instant>,
}

impl<T> Sampled<T> {
    fn never(value: T) -> Self {
        Self { value, taken: None }
    }

    fn is_fresh(&self) -> bool {
        self.taken
            .is_some_and(|taken| taken.elapsed() < SAMPLE_MAX_AGE)
    }
}

struct ReplicaState {
    /// The plan the runtime admitted the model with: the limits of its load.
    planned: Option<MemoryReport>,
    loaded: bool,
    /// The engine stopped the replica, or is stopping it.
    stopped: bool,
    actual: Sampled<MemoryReport>,
    metrics: Sampled<EngineMetrics>,
    /// The error is the message of the failed health check.
    health: Sampled<Result<(), String>>,
    model_info: Option<EngineModelInfo>,
    batching: BatchingPolicy,
}

/// The adapter's plan for one request, under the id the request is
/// dispatched with.
struct PlannedRequest {
    request_id: u64,
    report: MemoryReport,
}

/// The runtime asks for a request's plan and dispatches the request in two
/// calls that share only the request itself, so a plan is found again by the
/// request's address and size.
type PlanKey = (usize, usize);

fn tensor_key(request: &InferenceRequest) -> PlanKey {
    (
        std::ptr::from_ref(request) as usize,
        request.input.data.len(),
    )
}

fn wire_key(request: &OpenAiWireRequest) -> PlanKey {
    (std::ptr::from_ref(request) as usize, request.body.len())
}

/// The request as the adapter gets it. Client credentials never reach a
/// backend.
fn tensor_input(request: &InferenceRequest) -> Input {
    let mut request = request.clone();
    if let Some(metadata) = &mut request.metadata {
        metadata.auth_token = None;
    }
    Input::Tensors(request)
}

fn request_deadline(timeout_ms: Option<u64>) -> Duration {
    timeout_ms
        .filter(|timeout_ms| *timeout_ms > 0)
        .map_or(DEFAULT_REQUEST_TIMEOUT, Duration::from_millis)
}

fn tensor_deadline(request: &InferenceRequest) -> Duration {
    request_deadline(
        request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.timeout_ms),
    )
}

fn wire_deadline(request: &OpenAiWireRequest) -> Duration {
    request_deadline(
        request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.timeout_ms),
    )
}

/// An admission for a caller that dispatches without the runtime's memory
/// accounting.
fn unmetered() -> RequestMemoryAdmission {
    RequestMemoryAdmission::new(|| Ok(()))
}

/// One replica of a model on a managed pack: its adapter and what the engine
/// knows about it. The replica's engine and the pack host share it.
pub(crate) struct ManagedReplica {
    session: AdapterSession,
    model_id: u32,
    state: Mutex<ReplicaState>,
    /// A plan, or why the adapter gave none, until its request is dispatched.
    plans: Mutex<HashMap<PlanKey, Result<PlannedRequest, ChannelError>>>,
    /// One place for a pack that serves one request at a time.
    slot: Option<Arc<Semaphore>>,
    next_request: AtomicU64,
    next_grant: AtomicU64,
}

impl ManagedReplica {
    /// `session` is initialized: the adapter knows its devices, the model
    /// package and its settings.
    pub(crate) fn new(session: AdapterSession, model_id: u32) -> Arc<Self> {
        let slot = (!session.descriptor().capabilities.concurrent_inference)
            .then(|| Arc::new(Semaphore::new(1)));
        Arc::new(Self {
            session,
            model_id,
            state: Mutex::new(ReplicaState {
                planned: None,
                loaded: false,
                stopped: false,
                actual: Sampled::never(MemoryReport::default()),
                metrics: Sampled::never(EngineMetrics::default()),
                health: Sampled::never(Ok(())),
                model_info: None,
                batching: BatchingPolicy::none(),
            }),
            plans: Mutex::new(HashMap::new()),
            slot,
            next_request: AtomicU64::new(1),
            next_grant: AtomicU64::new(1),
        })
    }

    pub(crate) fn model_id(&self) -> u32 {
        self.model_id
    }

    pub(crate) fn label(&self) -> &str {
        self.session.label()
    }

    /// Unload the model, shut the adapter down and stop its process group.
    ///
    /// Returns whether the group is proven gone; only then is the replica's
    /// memory known to be free. Stopping a stopped replica finds it gone.
    pub(crate) fn stop(&self) -> bool {
        let was_loaded = {
            let mut state = self.state.lock();
            state.stopped = true;
            std::mem::replace(&mut state.loaded, false)
        };
        if was_loaded && self.session.channel().closed_reason().is_none() {
            // The adapter waits for its requests and frees the model before
            // it answers. One that does not answer is stopped all the same.
            if let Err(error) = self.session.unload() {
                log::warn!("unload before stopping the adapter failed: {error}");
            }
        }
        let gone = self.session.stop();
        if gone {
            self.state.lock().actual = Sampled::never(MemoryReport::default());
        }
        gone
    }

    fn grant(&self, request_ids: Vec<u64>, limits: MemoryReport) -> Admission {
        let owner = self.session.channel().owner();
        Admission {
            grant_id: format!(
                "{}-grant-{}",
                owner.instance_id,
                self.next_grant.fetch_add(1, Ordering::Relaxed)
            ),
            request_ids,
            limits,
        }
    }

    async fn load(&self, model_path: &Path) -> Result<(), EngineError> {
        let planned = self.state.lock().planned.clone();
        let limits = match planned {
            Some(report) => report,
            None => self.planned_memory(model_path)?,
        };
        self.session
            .load(model_path, self.grant(Vec::new(), limits))
            .await?;
        // The model serves. What the runtime reads on every request is read
        // from the adapter once.
        let batching = self.session.batching_policy()?;
        let model_info = self.session.model_info()?;
        let actual = self.session.actual_memory()?;
        let mut state = self.state.lock();
        state.loaded = true;
        state.batching = batching;
        state.model_info = Some(model_info);
        state.actual = Sampled {
            value: actual,
            taken: Some(Instant::now()),
        };
        Ok(())
    }

    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        let report = self.session.planned_memory(model_path)?;
        self.state.lock().planned = Some(report.clone());
        Ok(report)
    }

    fn next_request_id(&self) -> u64 {
        self.next_request.fetch_add(1, Ordering::Relaxed)
    }

    /// Ask the adapter for the plan of a request the runtime is about to
    /// admit, and keep the answer for the dispatch.
    fn plan_for_admission(&self, key: PlanKey, input: Input) -> MemoryReport {
        let request_id = self.next_request_id();
        let planned = self
            .session
            .planned_request_memory(Request { request_id, input })
            .map(|report| PlannedRequest { request_id, report });
        // Without a plan nothing is admitted, and the dispatch fails with
        // the adapter's reason.
        let report = planned
            .as_ref()
            .map(|planned| planned.report.clone())
            .unwrap_or_default();
        let mut plans = self.plans.lock();
        if plans.len() >= MAX_REMEMBERED_PLANS {
            plans.clear();
        }
        plans.insert(key, planned);
        report
    }

    /// The plan the runtime admitted the request with. `None` for a request
    /// that is dispatched without the runtime having asked.
    fn admitted_plan(&self, key: PlanKey) -> Result<Option<PlannedRequest>, EngineError> {
        self.plans
            .lock()
            .remove(&key)
            .transpose()
            .map_err(|error| self.session.engine_error(error))
    }

    fn plan_now(&self, input: Input) -> Result<PlannedRequest, EngineError> {
        let request_id = self.next_request_id();
        self.session
            .planned_request_memory(Request { request_id, input })
            .map(|report| PlannedRequest { request_id, report })
            .map_err(|error| self.session.engine_error(error))
    }

    async fn plan_now_async(&self, input: Input) -> Result<PlannedRequest, EngineError> {
        let request_id = self.next_request_id();
        self.session
            .planned_request_memory_async(Request { request_id, input })
            .await
            .map(|report| PlannedRequest { request_id, report })
            .map_err(|error| self.session.engine_error(error))
    }

    fn slot_blocking(&self) -> Option<OwnedSemaphorePermit> {
        let slot = Arc::clone(self.slot.as_ref()?);
        // The semaphore is never closed.
        blocking(|| futures::executor::block_on(slot.acquire_owned())).ok()
    }

    async fn slot(&self) -> Option<OwnedSemaphorePermit> {
        let slot = Arc::clone(self.slot.as_ref()?);
        slot.acquire_owned().await.ok()
    }

    /// Dispatch a command that has one answer and wait for it on this
    /// thread, cancelling the requests when `cancellation` fires or the
    /// deadline passes.
    fn run(
        &self,
        command: Command,
        request_ids: &[u64],
        deadline: Duration,
        cancellation: Option<&CancellationToken>,
        hold: Hold,
    ) -> Result<Response, EngineError> {
        blocking(|| {
            let call = self
                .session
                .channel()
                .begin(command, Some(hold))
                .map_err(|error| self.session.engine_error(error))?;
            let started = Instant::now();
            let mut cancellation = cancellation;
            loop {
                let remaining = deadline.saturating_sub(started.elapsed());
                let step = if cancellation.is_some() {
                    remaining.min(CANCEL_POLL)
                } else {
                    remaining
                };
                if let Some(answer) = call.wait(step) {
                    return answer.map_err(|error| self.session.engine_error(error));
                }
                if started.elapsed() >= deadline {
                    self.session.cancel(request_ids.to_vec());
                    return Err(self.session.engine_error(call.timed_out(deadline)));
                }
                if cancellation.is_some_and(CancellationToken::is_cancelled) {
                    // The adapter ends the request with its own answer.
                    cancellation = None;
                    self.session.cancel(request_ids.to_vec());
                }
            }
        })
    }

    fn infer_tensors(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<BinaryTensorPacket, EngineError> {
        if request
            .cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(EngineError::cancelled(format!(
                "{}: the request was cancelled before dispatch",
                self.label()
            )));
        }
        let planned = match self.admitted_plan(tensor_key(request))? {
            Some(planned) => planned,
            None => self.plan_now(tensor_input(request))?,
        };
        let slot = self.slot_blocking();
        let memory = admission.acquire()?;
        let request_id = planned.request_id;
        let command = Command::Infer {
            request: Request {
                request_id,
                input: tensor_input(request),
            },
            admission: self.grant(vec![request_id], planned.report),
        };
        let response = self.run(
            command,
            &[request_id],
            tensor_deadline(request),
            request.cancellation.as_ref(),
            Box::new((memory, slot)),
        )?;
        match response {
            Response::Result { result } => self.tensor(result.output),
            _ => Err(self.session.wrong_answer()),
        }
    }

    fn infer_tensor_batch(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        let mut limits = MemoryReport::default();
        let mut request_ids = Vec::with_capacity(requests.len());
        let mut batch = Vec::with_capacity(requests.len());
        let mut deadline = Duration::ZERO;
        for request in requests {
            let planned = match self.admitted_plan(tensor_key(request))? {
                Some(planned) => planned,
                None => self.plan_now(tensor_input(request))?,
            };
            // One grant covers the batch, and its allocation ids are unique.
            for mut allocation in planned.report.allocations {
                allocation.allocation_id =
                    format!("{}/{}", planned.request_id, allocation.allocation_id);
                limits.allocations.push(allocation);
            }
            request_ids.push(planned.request_id);
            batch.push(Request {
                request_id: planned.request_id,
                input: tensor_input(request),
            });
            deadline = deadline.max(tensor_deadline(request));
        }
        let slot = self.slot_blocking();
        let command = Command::InferBatch {
            requests: batch,
            admission: self.grant(request_ids.clone(), limits),
        };
        match self.run(command, &request_ids, deadline, None, Box::new(slot))? {
            Response::BatchResult { results } => results
                .into_iter()
                .map(|result| self.tensor(result.output))
                .collect(),
            _ => Err(self.session.wrong_answer()),
        }
    }

    fn tensor(&self, output: Output) -> Result<BinaryTensorPacket, EngineError> {
        match output {
            Output::Tensor(packet) => Ok(packet),
            _ => Err(self.session.wrong_answer()),
        }
    }

    fn require_wire(
        &self,
        request: &OpenAiWireRequest,
        format: OpenAiWireFormat,
    ) -> Result<(), EngineError> {
        if !self.session.descriptor().capabilities.openai_wire {
            return Err(EngineError::backend(format!(
                "{} does not serve OpenAI requests as they are",
                self.label()
            )));
        }
        if request.format != format {
            return Err(EngineError::invalid_input(format!(
                "{}: a {} OpenAI request needs the {format:?} format",
                self.label(),
                if format == OpenAiWireFormat::Json {
                    "unary"
                } else {
                    "streamed"
                },
            )));
        }
        request.validate(usize::MAX)
    }

    async fn infer_wire(
        &self,
        request: &OpenAiWireRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.require_wire(request, OpenAiWireFormat::Json)?;
        let planned = match self.admitted_plan(wire_key(request))? {
            Some(planned) => planned,
            None => {
                self.plan_now_async(Input::OpenaiWire(request.clone()))
                    .await?
            }
        };
        let slot = self.slot().await;
        let memory = admission.acquire()?;
        let request_id = planned.request_id;
        let command = Command::Infer {
            request: Request {
                request_id,
                input: Input::OpenaiWire(request.clone()),
            },
            admission: self.grant(vec![request_id], planned.report),
        };
        // A caller that stops waiting, by its deadline or by going away,
        // cancels the request.
        let mut unanswered = Unanswered {
            session: &self.session,
            request_id,
            cancel_sent: false,
        };
        let answer = self.session.channel().call_async(
            command,
            wire_deadline(request),
            Some(Box::new((memory, slot))),
        );
        tokio::pin!(answer);
        let answer = match &request.cancellation {
            Some(cancellation) => tokio::select! {
                answer = &mut answer => answer,
                () = cancellation.cancelled() => {
                    // The adapter ends the request with its own answer.
                    unanswered.cancel();
                    answer.await
                }
            },
            None => answer.await,
        };
        if !matches!(answer, Err(ChannelError::TimedOut { .. })) {
            unanswered.cancel_sent = true;
        }
        drop(unanswered);
        match answer.map_err(|error| self.session.engine_error(error))? {
            Response::Result { result } => match result.output {
                Output::OpenaiWire(response) => Ok(response),
                _ => Err(self.session.wrong_answer()),
            },
            _ => Err(self.session.wrong_answer()),
        }
    }

    /// Open a stream. `planned` is the plan the runtime admitted the request
    /// with, if it asked for one.
    async fn open_stream(
        self: Arc<Self>,
        planned: Result<Option<PlannedRequest>, EngineError>,
        input: Input,
        admission: RequestMemoryAdmission,
        cancellation: Option<CancellationToken>,
        deadline: Duration,
    ) -> Result<StreamRun, EngineError> {
        if !self.session.descriptor().capabilities.streaming {
            return Err(EngineError::backend(format!(
                "{} does not stream",
                self.label()
            )));
        }
        let planned = match planned? {
            Some(planned) => planned,
            None => self.plan_now_async(input.clone()).await?,
        };
        let slot = self.slot().await;
        let memory = admission.acquire()?;
        let request_id = planned.request_id;
        let command = Command::InferStream {
            request: Request { request_id, input },
            admission: self.grant(vec![request_id], planned.report),
        };
        let events = self
            .session
            .channel()
            .stream(command, Some(Box::new((memory, slot))))
            .map_err(|error| self.session.engine_error(error))?;
        Ok(StreamRun {
            events,
            replica: self,
            request_id,
            cancellation,
            deadline: tokio::time::Instant::now() + deadline,
            cancel_sent: false,
            finished: false,
        })
    }

    /// The model's live memory. A report that cannot be read leaves the last
    /// one in place: a failure never reports memory as free.
    fn actual_memory(&self) -> MemoryReport {
        {
            let mut state = self.state.lock();
            if !state.loaded || state.actual.is_fresh() {
                return state.actual.value.clone();
            }
            // Other callers use the last report while this one asks.
            state.actual.taken = Some(Instant::now());
        }
        let report = self.session.actual_memory();
        let mut state = self.state.lock();
        if let (Ok(report), true) = (report, state.loaded) {
            state.actual.value = report;
        }
        state.actual.value.clone()
    }

    fn metrics(&self) -> EngineMetrics {
        {
            let mut state = self.state.lock();
            if state.metrics.is_fresh() {
                return state.metrics.value.clone();
            }
            state.metrics.taken = Some(Instant::now());
        }
        let metrics = self.session.metrics();
        let mut state = self.state.lock();
        if let Ok(metrics) = metrics {
            state.metrics.value = metrics;
        }
        state.metrics.value.clone()
    }

    fn health(&self) -> Result<(), EngineError> {
        if let Some(reason) = self.session.channel().closed_reason() {
            return Err(self.session.engine_error(ChannelError::Closed(reason)));
        }
        {
            let mut state = self.state.lock();
            if state.stopped {
                return Err(EngineError::backend(format!(
                    "{} was stopped",
                    self.label()
                )));
            }
            if state.health.is_fresh() {
                return state.health.value.clone().map_err(EngineError::backend);
            }
            state.health.taken = Some(Instant::now());
        }
        let health = self.session.health();
        self.state.lock().health.value = health.clone();
        health.map_err(EngineError::backend)
    }
}

/// A dispatched request with one answer, until the caller has that answer.
struct Unanswered<'a> {
    session: &'a AdapterSession,
    request_id: u64,
    cancel_sent: bool,
}

impl Unanswered<'_> {
    fn cancel(&mut self) {
        if !self.cancel_sent {
            self.cancel_sent = true;
            self.session.cancel(vec![self.request_id]);
        }
    }
}

impl Drop for Unanswered<'_> {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// One open stream of a replica.
struct StreamRun {
    events: UnboundedReceiver<StreamEvent>,
    replica: Arc<ManagedReplica>,
    request_id: u64,
    cancellation: Option<CancellationToken>,
    deadline: tokio::time::Instant,
    cancel_sent: bool,
    finished: bool,
}

impl StreamRun {
    fn cancel(&mut self) {
        if !self.cancel_sent {
            self.cancel_sent = true;
            self.replica.session.cancel(vec![self.request_id]);
        }
    }

    /// The next output of the stream. `None` after its end.
    async fn next(&mut self) -> Option<Result<Output, EngineError>> {
        loop {
            if self.finished {
                return None;
            }
            let cancellation = self.cancellation.clone().filter(|_| !self.cancel_sent);
            let cancelled = async move {
                match cancellation {
                    Some(cancellation) => cancellation.cancelled().await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                event = self.events.recv() => {
                    return match event {
                        Some(StreamEvent::Chunk(output)) => Some(Ok(output)),
                        Some(StreamEvent::End(None)) => {
                            self.finished = true;
                            None
                        }
                        Some(StreamEvent::End(Some(error))) => {
                            self.finished = true;
                            Some(Err(self.replica.session.engine_error(error)))
                        }
                        None => {
                            self.finished = true;
                            Some(Err(EngineError::backend(format!(
                                "{}: the adapter connection was dropped",
                                self.replica.label()
                            ))))
                        }
                    };
                }
                // The adapter ends the stream with its own event.
                () = cancelled => self.cancel(),
                () = tokio::time::sleep_until(self.deadline) => {
                    self.cancel();
                    self.finished = true;
                    return Some(Err(EngineError::timeout(format!(
                        "{}: the stream did not end within its deadline",
                        self.replica.label()
                    ))));
                }
            }
        }
    }

    fn tensors(self) -> impl Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send {
        stream::unfold(self, |mut run| async move {
            let item = run.next().await?;
            let item = item.and_then(|output| run.replica.tensor(output));
            Some((item, run))
        })
    }

    fn wire_body(self) -> impl Stream<Item = Result<Vec<u8>, EngineError>> + Send {
        stream::unfold(self, |mut run| async move {
            let item = run.next().await?;
            let item = item.and_then(|output| match output {
                Output::OpenaiChunk(bytes) => Ok(bytes),
                _ => Err(run.replica.session.wrong_answer()),
            });
            Some((item, run))
        })
    }
}

impl Drop for StreamRun {
    /// A consumer that goes away cancels its request. What the request holds
    /// stays held until the adapter has ended the stream.
    fn drop(&mut self) {
        if !self.finished {
            self.cancel();
        }
    }
}

/// The `Engine` of one replica on a managed pack.
pub(crate) struct ManagedPackEngine {
    replica: Arc<ManagedReplica>,
}

impl ManagedPackEngine {
    pub(crate) fn new(replica: Arc<ManagedReplica>) -> Self {
        Self { replica }
    }
}

#[async_trait::async_trait]
impl Engine for ManagedPackEngine {
    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        self.replica.planned_memory(model_path)
    }

    async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        self.replica.load(model_path).await
    }

    fn actual_memory(&self) -> MemoryReport {
        self.replica.actual_memory()
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        self.replica
            .plan_for_admission(tensor_key(request), tensor_input(request))
    }

    fn infer_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<BinaryTensorPacket, EngineError> {
        self.replica.infer_tensors(request, admission)
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.replica.infer_tensors(request, unmetered())
    }

    fn supports_openai_wire(&self) -> bool {
        self.replica.session.descriptor().capabilities.openai_wire
    }

    fn planned_openai_wire_request_memory(&self, request: &OpenAiWireRequest) -> MemoryReport {
        self.replica
            .plan_for_admission(wire_key(request), Input::OpenaiWire(request.clone()))
    }

    async fn infer_openai_wire_with_memory_admission(
        &self,
        request: &OpenAiWireRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.replica.infer_wire(request, admission).await
    }

    async fn infer_openai_wire(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.replica.infer_wire(request, unmetered()).await
    }

    async fn infer_openai_wire_stream_with_memory_admission(
        &self,
        request: &OpenAiWireRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        let replica = &self.replica;
        replica.require_wire(request, OpenAiWireFormat::ServerSentEvents)?;
        let mut run = Arc::clone(replica)
            .open_stream(
                replica.admitted_plan(wire_key(request)),
                Input::OpenaiWire(request.clone()),
                admission,
                request.cancellation.clone(),
                wire_deadline(request),
            )
            .await?;
        // The head comes first, so the route can answer with the backend's
        // status before it commits to a body.
        let head = match run.next().await {
            Some(Ok(Output::OpenaiHead(head))) => head,
            Some(Err(error)) => return Err(error),
            Some(Ok(_)) | None => return Err(replica.session.wrong_answer()),
        };
        Ok(OpenAiWireStreamResponse {
            head,
            body: Box::pin(run.wire_body()),
        })
    }

    async fn infer_openai_wire_stream(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        self.infer_openai_wire_stream_with_memory_admission(request, unmetered())
            .await
    }

    fn infer_batch(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        if requests.len() > 1 && self.replica.session.descriptor().capabilities.batching {
            self.replica.infer_tensor_batch(requests)
        } else {
            requests.iter().map(|request| self.infer(request)).collect()
        }
    }

    fn max_batch(&self) -> usize {
        let policy = self.batching_policy();
        if policy.mode == BatchingMode::RequestCoalescing {
            policy.max_requests.max(1)
        } else {
            1
        }
    }

    fn self_batches(&self) -> bool {
        matches!(
            self.batching_policy().mode,
            BatchingMode::Continuous | BatchingMode::Delegated
        )
    }

    fn batching_policy(&self) -> BatchingPolicy {
        self.replica.state.lock().batching
    }

    fn infer_stream_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> EngineStream {
        let replica = Arc::clone(&self.replica);
        let planned = replica.admitted_plan(tensor_key(request));
        let input = tensor_input(request);
        let cancellation = request.cancellation.clone();
        let deadline = tensor_deadline(request);
        // The stream is opened when it is first polled: this call must not
        // wait for the adapter.
        let open = async move {
            match replica
                .open_stream(planned, input, admission, cancellation, deadline)
                .await
            {
                Ok(run) => Box::pin(run.tensors()) as EngineStream,
                Err(error) => Box::pin(stream::once(async move { Err(error) })) as EngineStream,
            }
        };
        Box::pin(stream::once(open).flatten())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        self.infer_stream_with_memory_admission(request, unmetered())
    }

    fn unload(&mut self) {
        self.replica.stop();
    }

    fn metrics(&self) -> EngineMetrics {
        self.replica.metrics()
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        self.replica.state.lock().model_info.clone()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        self.replica.health()
    }
}

impl Drop for ManagedPackEngine {
    fn drop(&mut self) {
        self.replica.stop();
    }
}
