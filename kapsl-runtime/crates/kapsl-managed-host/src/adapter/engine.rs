//! The engine of one replica on a managed pack. It knows no backend: every
//! `Engine` method is a command to the replica's adapter of the moment.
//!
//! The runtime admits memory, the adapter uses it. A model is loaded with the
//! plan the adapter gave as the limits of its grant, and every request is
//! dispatched with the plan the adapter gave for it. What a request holds in
//! the engine, its admitted memory and its place when the pack serves one
//! request at a time, is released when the adapter has answered the request
//! completely, and not when the caller stops waiting.

use super::channel::{ChannelError, Hold, StreamEvent};
use super::gauges::{Relay, Stage};
use super::replica::ManagedReplica;
use super::session::{blocking, AdapterSession};
use crate::DEFAULT_REQUEST_TIMEOUT;
use futures::{stream, Stream, StreamExt};
use kapsl_engine_api::{
    BatchingMode, BatchingPolicy, BinaryTensorPacket, CancellationToken, Engine, EngineError,
    EngineMetrics, EngineModelInfo, EngineStream, InferenceRequest, KvBackendCapabilities,
    KvTopology, MemoryReport, OpenAiWireFormat, OpenAiWireRequest, OpenAiWireResponse,
    OpenAiWireStreamResponse, RequestMemoryAdmission,
};
use kapsl_engine_core::runtime::serving::one_string_text_shape;
use kapsl_managed_abi::{Command, Input, Output, Request, Response};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::OwnedSemaphorePermit;

/// How often a blocked caller looks at its request's cancellation.
const CANCEL_POLL: Duration = Duration::from_millis(20);
/// Plans the runtime asked for and never dispatched are dropped beyond this.
const MAX_REMEMBERED_PLANS: usize = 1024;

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
/// backend, and a prompt sent as one string is passed by its byte length.
fn tensor_input(request: &InferenceRequest) -> Input {
    let mut request = request.clone();
    if let Some(metadata) = &mut request.metadata {
        metadata.auth_token = None;
    }
    let tensors = std::iter::once(&mut request.input).chain(
        request
            .additional_inputs
            .iter_mut()
            .map(|input| &mut input.tensor),
    );
    for packet in tensors {
        if let Some(shape) = one_string_text_shape(packet) {
            packet.shape = shape;
        }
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

/// The plans the runtime asked for, each until its request is dispatched: a
/// plan, or why there is none.
#[derive(Default)]
struct Plans(Mutex<HashMap<PlanKey, Result<PlannedRequest, EngineError>>>);

fn tensor(session: &AdapterSession, output: Output) -> Result<BinaryTensorPacket, EngineError> {
    match output {
        Output::Tensor(packet) => Ok(packet),
        _ => Err(session.wrong_answer()),
    }
}

/// The requests of one replica: each is planned by the adapter, admitted by
/// the runtime and dispatched to the adapter of the moment.
struct Requests {
    replica: Arc<ManagedReplica>,
    plans: Plans,
}

impl Requests {
    fn label(&self) -> &str {
        self.replica.label()
    }

    /// Ask the adapter for the plan of a request the runtime is about to
    /// admit, and keep the answer for the dispatch.
    fn plan_for_admission(&self, key: PlanKey, input: Input) -> MemoryReport {
        let planned = self.plan_now(input);
        // Without a plan nothing is admitted, and the dispatch fails with
        // the reason there is none.
        let report = planned
            .as_ref()
            .map(|planned| planned.report.clone())
            .unwrap_or_default();
        let mut plans = self.plans.0.lock();
        if plans.len() >= MAX_REMEMBERED_PLANS {
            plans.clear();
        }
        plans.insert(key, planned);
        report
    }

    /// The plan the runtime admitted the request with. `None` for a request
    /// that is dispatched without the runtime having asked.
    fn admitted_plan(&self, key: PlanKey) -> Result<Option<PlannedRequest>, EngineError> {
        self.plans.0.lock().remove(&key).transpose()
    }

    fn plan_now(&self, input: Input) -> Result<PlannedRequest, EngineError> {
        let session = self.replica.serving()?;
        let request_id = self.replica.next_request_id();
        let relay = Relay::of(&input);
        let started = Instant::now();
        let planned = session
            .planned_request_memory(Request { request_id, input })
            .map(|report| PlannedRequest { request_id, report })
            .map_err(|error| self.replica.failed(&session, error));
        self.timed(relay, Stage::Plan, started);
        planned
    }

    async fn plan_now_async(&self, input: Input) -> Result<PlannedRequest, EngineError> {
        let session = self.replica.serving()?;
        let request_id = self.replica.next_request_id();
        let relay = Relay::of(&input);
        let started = Instant::now();
        let planned = session
            .planned_request_memory_async(Request { request_id, input })
            .await
            .map(|report| PlannedRequest { request_id, report })
            .map_err(|error| self.replica.failed(&session, error));
        self.timed(relay, Stage::Plan, started);
        planned
    }

    /// Record the time from `started` to now in `stage`.
    fn timed(&self, relay: Relay, stage: Stage, started: Instant) {
        self.replica.gauges().timed(relay, stage, started.elapsed());
    }

    fn slot_blocking(&self, relay: Relay) -> Option<OwnedSemaphorePermit> {
        let slot = Arc::clone(self.replica.slot.as_ref()?);
        let started = Instant::now();
        // The semaphore is never closed.
        let permit = blocking(|| futures::executor::block_on(slot.acquire_owned())).ok();
        self.timed(relay, Stage::SlotWait, started);
        permit
    }

    async fn slot(&self, relay: Relay) -> Option<OwnedSemaphorePermit> {
        let slot = Arc::clone(self.replica.slot.as_ref()?);
        let started = Instant::now();
        let permit = slot.acquire_owned().await.ok();
        self.timed(relay, Stage::SlotWait, started);
        permit
    }

    /// Dispatch a command of tensor requests that has one answer and wait
    /// for it on this thread, cancelling the requests when `cancellation`
    /// fires or the deadline passes.
    fn run(
        &self,
        session: &AdapterSession,
        command: Command,
        request_ids: &[u64],
        deadline: Duration,
        cancellation: Option<&CancellationToken>,
        hold: Hold,
    ) -> Result<Response, EngineError> {
        let replica = &self.replica;
        blocking(|| {
            let call = session
                .channel()
                .begin(command, Some(hold))
                .map_err(|error| replica.failed(session, error))?;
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
                    return answer.map_err(|error| replica.failed(session, error));
                }
                if started.elapsed() >= deadline {
                    replica.cancel(session, request_ids.to_vec());
                    return Err(session.engine_error(call.timed_out(deadline)));
                }
                if cancellation.is_some_and(CancellationToken::is_cancelled) {
                    // The adapter ends the request with its own answer.
                    cancellation = None;
                    replica.cancel_for_caller(session, request_ids.to_vec(), Relay::Tensor);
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
        let slot = self.slot_blocking(Relay::Tensor);
        // The adapter of the moment: it may have been replaced while the
        // request waited for its turn.
        let session = self.replica.serving()?;
        let memory = admission.acquire()?;
        let request_id = planned.request_id;
        let in_flight = self.replica.in_flight(&[request_id]);
        let command = Command::Infer {
            request: Request {
                request_id,
                input: tensor_input(request),
            },
            admission: self
                .replica
                .grant(&session, vec![request_id], planned.report),
        };
        self.replica.gauges().relayed(Relay::Tensor, false, 1);
        let dispatched = Instant::now();
        let response = self.run(
            &session,
            command,
            &[request_id],
            tensor_deadline(request),
            request.cancellation.as_ref(),
            Box::new((memory, slot, in_flight)),
        )?;
        self.timed(Relay::Tensor, Stage::Answer, dispatched);
        match response {
            Response::Result { result } => tensor(&session, result.output),
            _ => Err(session.wrong_answer()),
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
        let slot = self.slot_blocking(Relay::Tensor);
        let session = self.replica.serving()?;
        let in_flight = self.replica.in_flight(&request_ids);
        let command = Command::InferBatch {
            requests: batch,
            admission: self.replica.grant(&session, request_ids.clone(), limits),
        };
        self.replica
            .gauges()
            .relayed(Relay::Tensor, false, request_ids.len());
        let response = self.run(
            &session,
            command,
            &request_ids,
            deadline,
            None,
            Box::new((slot, in_flight)),
        )?;
        match response {
            Response::BatchResult { results } => results
                .into_iter()
                .map(|result| tensor(&session, result.output))
                .collect(),
            _ => Err(session.wrong_answer()),
        }
    }

    fn require_wire(
        &self,
        request: &OpenAiWireRequest,
        format: OpenAiWireFormat,
    ) -> Result<(), EngineError> {
        if !self.replica.capabilities().openai_wire {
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
        let slot = self.slot(Relay::Wire).await;
        let session = self.replica.serving()?;
        let memory = admission.acquire()?;
        let request_id = planned.request_id;
        let in_flight = self.replica.in_flight(&[request_id]);
        let command = Command::Infer {
            request: Request {
                request_id,
                input: Input::OpenaiWire(request.clone()),
            },
            admission: self
                .replica
                .grant(&session, vec![request_id], planned.report),
        };
        // A caller that stops waiting, by its deadline or by going away,
        // cancels the request.
        let mut unanswered = Unanswered {
            replica: &self.replica,
            session: &session,
            request_id,
            settled: false,
        };
        self.replica.gauges().relayed(Relay::Wire, false, 1);
        let dispatched = Instant::now();
        let answer = session.channel().call_async(
            command,
            wire_deadline(request),
            Some(Box::new((memory, slot, in_flight))),
        );
        tokio::pin!(answer);
        let answer = match &request.cancellation {
            Some(cancellation) => tokio::select! {
                answer = &mut answer => answer,
                () = cancellation.cancelled() => {
                    // The adapter ends the request with its own answer.
                    unanswered.abandon();
                    answer.await
                }
            },
            None => answer.await,
        };
        self.timed(Relay::Wire, Stage::Answer, dispatched);
        if matches!(answer, Err(ChannelError::TimedOut { .. })) {
            unanswered.expire();
        } else {
            unanswered.settled = true;
        }
        drop(unanswered);
        match answer.map_err(|error| self.replica.failed(&session, error))? {
            Response::Result { result } => match result.output {
                Output::OpenaiWire(response) => Ok(response),
                _ => Err(session.wrong_answer()),
            },
            _ => Err(session.wrong_answer()),
        }
    }

    /// Open a stream. `planned` is the plan the runtime admitted the request
    /// with, if it asked for one.
    async fn open_stream(
        &self,
        planned: Result<Option<PlannedRequest>, EngineError>,
        input: Input,
        admission: RequestMemoryAdmission,
        cancellation: Option<CancellationToken>,
        deadline: Duration,
    ) -> Result<StreamRun, EngineError> {
        if !self.replica.capabilities().streaming {
            return Err(EngineError::backend(format!(
                "{} does not stream",
                self.label()
            )));
        }
        let planned = match planned? {
            Some(planned) => planned,
            None => self.plan_now_async(input.clone()).await?,
        };
        let relay = Relay::of(&input);
        let slot = self.slot(relay).await;
        let session = self.replica.serving()?;
        let memory = admission.acquire()?;
        let request_id = planned.request_id;
        let in_flight = self.replica.in_flight(&[request_id]);
        let command = Command::InferStream {
            request: Request { request_id, input },
            admission: self
                .replica
                .grant(&session, vec![request_id], planned.report),
        };
        let events = session
            .channel()
            .stream(command, Some(Box::new((memory, slot, in_flight))))
            .map_err(|error| self.replica.failed(&session, error))?;
        self.replica.gauges().relayed(relay, true, 1);
        Ok(StreamRun {
            opened: Instant::now(),
            events,
            replica: Arc::clone(&self.replica),
            session,
            request_id,
            relay,
            cancellation,
            deadline: tokio::time::Instant::now() + deadline,
            cancel_sent: false,
            finished: false,
        })
    }
}

/// A dispatched OpenAI request with one answer, until the caller has that
/// answer. A caller that goes away before then cancels the request.
struct Unanswered<'a> {
    replica: &'a ManagedReplica,
    session: &'a AdapterSession,
    request_id: u64,
    /// The caller has the answer, or the adapter was told to stop.
    settled: bool,
}

impl Unanswered<'_> {
    /// The caller stopped waiting for the answer.
    fn abandon(&mut self) {
        if !std::mem::replace(&mut self.settled, true) {
            self.replica
                .cancel_for_caller(self.session, vec![self.request_id], Relay::Wire);
        }
    }

    /// The deadline passed before the answer came.
    fn expire(&mut self) {
        if !std::mem::replace(&mut self.settled, true) {
            self.replica.cancel(self.session, vec![self.request_id]);
        }
    }
}

impl Drop for Unanswered<'_> {
    fn drop(&mut self) {
        self.abandon();
    }
}

/// One open stream of a replica.
struct StreamRun {
    events: UnboundedReceiver<StreamEvent>,
    replica: Arc<ManagedReplica>,
    /// The adapter the stream was opened on.
    session: Arc<AdapterSession>,
    request_id: u64,
    relay: Relay,
    cancellation: Option<CancellationToken>,
    deadline: tokio::time::Instant,
    /// When the stream was dispatched.
    opened: Instant,
    cancel_sent: bool,
    finished: bool,
}

impl StreamRun {
    /// Tell the adapter to end the stream: `by_caller` when its consumer
    /// stopped waiting for it, and not its deadline.
    fn cancel(&mut self, by_caller: bool) {
        if !self.cancel_sent {
            self.cancel_sent = true;
            let request_ids = vec![self.request_id];
            if by_caller {
                self.replica
                    .cancel_for_caller(&self.session, request_ids, self.relay);
            } else {
                self.replica.cancel(&self.session, request_ids);
            }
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
                            Some(Err(self.replica.failed(&self.session, error)))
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
                () = cancelled => self.cancel(true),
                () = tokio::time::sleep_until(self.deadline) => {
                    self.cancel(false);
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
            let item = item.and_then(|output| tensor(&run.session, output));
            Some((item, run))
        })
    }

    fn wire_body(self) -> impl Stream<Item = Result<Vec<u8>, EngineError>> + Send {
        stream::unfold(self, |mut run| async move {
            let item = run.next().await?;
            let item = item.and_then(|output| match output {
                Output::OpenaiChunk(bytes) => Ok(bytes),
                _ => Err(run.session.wrong_answer()),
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
            self.cancel(true);
        }
    }
}

/// The `Engine` of one replica on a managed pack.
pub(crate) struct ManagedPackEngine {
    requests: Arc<Requests>,
}

impl ManagedPackEngine {
    pub(crate) fn new(replica: Arc<ManagedReplica>) -> Self {
        Self {
            requests: Arc::new(Requests {
                replica,
                plans: Plans::default(),
            }),
        }
    }

    fn replica(&self) -> &ManagedReplica {
        &self.requests.replica
    }
}

#[async_trait::async_trait]
impl Engine for ManagedPackEngine {
    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        self.replica().planned_memory(model_path)
    }

    async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        self.replica().load(model_path).await
    }

    fn actual_memory(&self) -> MemoryReport {
        self.replica().actual_memory()
    }

    fn kv_capabilities(&self) -> KvBackendCapabilities {
        let state = self.replica().state.lock();
        match &state.kv {
            Some((capabilities, _)) => capabilities.clone(),
            None => KvBackendCapabilities::unmanaged(),
        }
    }

    fn kv_topology(&self) -> Option<KvTopology> {
        let state = self.replica().state.lock();
        state.kv.as_ref().and_then(|(_, topology)| topology.clone())
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        self.requests
            .plan_for_admission(tensor_key(request), tensor_input(request))
    }

    fn infer_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<BinaryTensorPacket, EngineError> {
        self.requests.infer_tensors(request, admission)
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.requests.infer_tensors(request, unmetered())
    }

    fn supports_openai_wire(&self) -> bool {
        self.replica().capabilities().openai_wire
    }

    fn planned_openai_wire_request_memory(&self, request: &OpenAiWireRequest) -> MemoryReport {
        self.requests
            .plan_for_admission(wire_key(request), Input::OpenaiWire(request.clone()))
    }

    async fn infer_openai_wire_with_memory_admission(
        &self,
        request: &OpenAiWireRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.requests.infer_wire(request, admission).await
    }

    async fn infer_openai_wire(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.requests.infer_wire(request, unmetered()).await
    }

    async fn infer_openai_wire_stream_with_memory_admission(
        &self,
        request: &OpenAiWireRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        let requests = &self.requests;
        requests.require_wire(request, OpenAiWireFormat::ServerSentEvents)?;
        let mut run = requests
            .open_stream(
                requests.admitted_plan(wire_key(request)),
                Input::OpenaiWire(request.clone()),
                admission,
                request.cancellation.clone(),
                wire_deadline(request),
            )
            .await?;
        // The head comes first, so the route can answer with the backend's
        // status before it commits to a body.
        let head = run.next().await;
        run.replica
            .gauges()
            .timed(run.relay, Stage::StreamHead, run.opened.elapsed());
        let head = match head {
            Some(Ok(Output::OpenaiHead(head))) => head,
            Some(Err(error)) => return Err(error),
            Some(Ok(_)) | None => return Err(run.session.wrong_answer()),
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
        if requests.len() > 1 && self.replica().capabilities().batching {
            self.requests.infer_tensor_batch(requests)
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
        self.replica().state.lock().batching
    }

    fn infer_stream_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> EngineStream {
        let requests = Arc::clone(&self.requests);
        let planned = requests.admitted_plan(tensor_key(request));
        let input = tensor_input(request);
        let cancellation = request.cancellation.clone();
        let deadline = tensor_deadline(request);
        // The stream is opened when it is first polled: this call must not
        // wait for the adapter.
        let open = async move {
            match requests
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
        self.replica().stop();
    }

    fn metrics(&self) -> EngineMetrics {
        self.replica().metrics()
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        self.replica().state.lock().model_info.clone()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        self.replica().health()
    }
}

impl Drop for ManagedPackEngine {
    fn drop(&mut self) {
        self.replica().stop();
    }
}

#[cfg(test)]
mod tests {
    use super::tensor_input;
    use kapsl_engine_api::{
        BinaryTensorPacket, InferenceRequest, NamedTensor, RequestMetadata, TensorDtype,
    };
    use kapsl_managed_abi::Input;

    fn text(shape: Vec<i64>, text: &[u8]) -> BinaryTensorPacket {
        BinaryTensorPacket {
            shape,
            dtype: TensorDtype::Utf8,
            data: text.to_vec(),
        }
    }

    #[test]
    fn the_adapter_gets_a_one_string_prompt_by_its_byte_length_and_no_credential() {
        let mut request = InferenceRequest::new(text(vec![1, 1], b"What is Kapsl?"));
        request.additional_inputs.push(NamedTensor {
            name: "document.0".to_string(),
            tensor: text(vec![1], b"a document"),
        });
        request.additional_inputs.push(NamedTensor {
            name: "document.1".to_string(),
            tensor: text(vec![5], b"other"),
        });
        request.metadata = Some(RequestMetadata {
            auth_token: Some("secret".to_string()),
            ..RequestMetadata::default()
        });
        let Input::Tensors(passed) = tensor_input(&request) else {
            panic!("a tensor request is passed as tensors");
        };
        assert_eq!(passed.input.shape, vec![1, 14]);
        assert_eq!(passed.additional_inputs[0].tensor.shape, vec![1, 10]);
        assert_eq!(passed.additional_inputs[1].tensor.shape, vec![5]);
        assert!(passed.input.validate().is_ok());
        assert_eq!(passed.metadata.unwrap().auth_token, None);
        // The caller's request is unchanged.
        assert_eq!(request.input.shape, vec![1, 1]);
    }
}
