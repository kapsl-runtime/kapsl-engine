//! One replica of a model on a managed pack: its adapter, what the engine
//! knows about it, and its life from the first start to the stop.
//!
//! The adapter of a replica can be replaced. The replica's supervisor stops
//! an adapter that failed and starts a new one, so everything that talks to
//! the adapter takes the current one for the length of one call.

use super::channel::ChannelError;
use super::elastic_memory::{ControlFailure, ElasticCharges, ElasticControl, ElasticMemory};
use super::gauges::{Relay, ReplicaGauges};
use super::launch::Launch;
use super::session::AdapterSession;
use super::supervisor::{Supervision, Watch};
use kapsl_engine_api::{
    BatchingPolicy, EngineError, EngineMetrics, EngineModelInfo, KvBackendCapabilities, KvTopology,
    MemoryReport,
};
use kapsl_engine_core::runtime::kv::ManagedParticipantState;
use kapsl_engine_core::runtime::memory::KvTrimCandidate;
use kapsl_engine_core::runtime::resources::{LifecycleStage, RunningBackend};
use kapsl_managed_abi::{Admission, Capabilities, ElasticAllocation, ErrorCode};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

/// How old a sampled report may be before the adapter is asked again. The
/// runtime reads the reports far more often than they change.
const SAMPLE_MAX_AGE: Duration = Duration::from_secs(1);

/// How long the shared KV pool of a backend gets to become active once the
/// adapter answered the load.
const KV_ACTIVATION_WAIT: Duration = Duration::from_secs(10);
pub(super) const KV_ACTIVATION_POLL: Duration = Duration::from_millis(50);

/// What the engine's KV control plane held for a replica's backend when the
/// replica was last found ready to serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct KvGate {
    /// The revision of the replica's fence then. The control plane advances
    /// the fence before it takes KV memory away from the backend, so a
    /// gate with an older revision is closed.
    epoch: u64,
    /// Whether the backend had registered a KV participant.
    pub(super) registered: bool,
}

/// A value the adapter reported, and when.
pub(super) struct Sampled<T> {
    pub(super) value: T,
    taken: Option<Instant>,
}

impl<T> Sampled<T> {
    pub(super) fn never(value: T) -> Self {
        Self { value, taken: None }
    }

    pub(super) fn now(value: T) -> Self {
        Self {
            value,
            taken: Some(Instant::now()),
        }
    }

    fn is_fresh(&self) -> bool {
        self.taken
            .is_some_and(|taken| taken.elapsed() < SAMPLE_MAX_AGE)
    }
}

/// Whether a replica's adapter serves.
pub(super) enum Phase {
    /// The adapter runs.
    Running,
    /// The adapter failed, for this reason, and is being replaced.
    Restarting(String),
    /// The adapter failed, for this reason, and is not replaced.
    Failed(String),
    /// The engine stopped the replica.
    Stopped,
}

pub(super) struct ReplicaState {
    pub(super) phase: Phase,
    /// The plan the runtime admitted the model with: the memory the model
    /// may use, the first time and after a restart.
    pub(super) planned: Option<MemoryReport>,
    /// The model the runtime loaded and has not unloaded.
    pub(super) loaded: Option<PathBuf>,
    pub(super) actual: Sampled<MemoryReport>,
    metrics: Sampled<EngineMetrics>,
    /// The error is the message of the failed health check.
    pub(super) health: Sampled<Result<(), String>>,
    pub(super) model_info: Option<EngineModelInfo>,
    pub(super) batching: BatchingPolicy,
    /// How the loaded model takes part in the engine's KV memory, for a
    /// pack that declares it does.
    pub(super) kv: Option<(KvBackendCapabilities, Option<KvTopology>)>,
    /// The loaded model's standing with the KV control plane, for a replica
    /// whose backend may register there.
    pub(super) kv_gate: Option<KvGate>,
    /// Adapters that were started and never served, and that could not be
    /// proven gone.
    pub(super) orphans: Vec<Arc<AdapterSession>>,
    /// The last stop proved that nothing of the replica is left.
    proven_gone: bool,
    /// The replica was stopped while its model serves nothing, to serve
    /// again later.
    idled: bool,
}

/// The requests the adapter is working on, and when each was told to stop.
type InFlightRequests = Mutex<HashMap<u64, Option<Instant>>>;

/// Part of what a dispatched command holds: its requests are in flight until
/// the adapter has answered the command or the connection is closed.
pub(super) struct InFlight {
    requests: Arc<InFlightRequests>,
    request_ids: Vec<u64>,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut requests = self.requests.lock();
        for request_id in &self.request_ids {
            requests.remove(request_id);
        }
    }
}

/// What a newly loaded model says about itself. The runtime reads most of
/// it on every request, so it is read from the adapter once.
pub(super) struct ModelReports {
    batching: BatchingPolicy,
    model_info: EngineModelInfo,
    actual: MemoryReport,
    kv: Option<(KvBackendCapabilities, Option<KvTopology>)>,
}

impl ModelReports {
    pub(super) fn read(session: &AdapterSession) -> Result<Self, EngineError> {
        let kv = if session.descriptor().capabilities.kv_participation {
            Some((session.kv_capabilities()?, session.kv_topology()?))
        } else {
            None
        };
        Ok(Self {
            batching: session.batching_policy()?,
            model_info: session.model_info()?,
            actual: session.actual_memory()?,
            kv,
        })
    }

    pub(super) fn store(self, state: &mut ReplicaState) {
        state.batching = self.batching;
        state.model_info = Some(self.model_info);
        state.actual = Sampled::now(self.actual);
        state.kv = self.kv;
    }
}

/// The adapter of a replica, as the replica's elastic memory talks to it.
pub(super) struct AdapterControl<'a> {
    replica: &'a ManagedReplica,
    session: &'a AdapterSession,
}

impl ElasticControl for AdapterControl<'_> {
    fn memory_demand(&self) -> Result<Vec<ElasticAllocation>, String> {
        self.session
            .memory_demand()
            .map_err(|error| error.to_string())
    }

    fn resize_memory(&self, limits: MemoryReport) -> Result<MemoryReport, ControlFailure> {
        let admission = self.replica.grant(self.session, Vec::new(), limits);
        let answer = self.session.resize_memory(admission);
        if let Ok(held) = &answer {
            // What the adapter holds under its new grant is its live memory.
            let mut state = self.replica.state.lock();
            if matches!(state.phase, Phase::Running) && state.loaded.is_some() {
                state.actual = Sampled::now(held.clone());
            }
        }
        answer.map_err(|error| {
            let reason = format!("{}: {error}", self.replica.label());
            match error {
                // The grant was not sent, or the adapter answered that it
                // cannot follow it: it holds what it held.
                ChannelError::Invalid(_) => ControlFailure::Refused(reason),
                ChannelError::Failed(failure) if failure.code == ErrorCode::ResourceExhausted => {
                    ControlFailure::Refused(reason)
                }
                _ => ControlFailure::Lost(reason),
            }
        })
    }
}

/// One replica of a model on a managed pack. The replica's engine, the pack
/// host and the replica's supervisor share it.
pub(crate) struct ManagedReplica {
    launch: Launch,
    /// What the pack can do. The signed manifest says so, and every adapter
    /// of the replica has to say the same.
    capabilities: Capabilities,
    /// The adapter of the moment.
    session: Mutex<Arc<AdapterSession>>,
    pub(super) state: Mutex<ReplicaState>,
    /// One place for a pack that serves one request at a time.
    pub(super) slot: Option<Arc<Semaphore>>,
    in_flight: Arc<InFlightRequests>,
    next_request: AtomicU64,
    next_grant: AtomicU64,
    /// Adapters the replica started before the adapter of the moment.
    generation: AtomicU64,
    /// The KV control plane turned a reservation away for lack of mapped
    /// memory, and the supervisor has not read the replica's pool since.
    kv_demand: AtomicBool,
    /// The elastic allocations of the replica's model, for a pack that has
    /// elastic memory. A resize holds the lock until the adapter answered,
    /// so the replica's reports read `elastic_charges`.
    elastic: Option<Mutex<ElasticMemory>>,
    elastic_charges: ElasticCharges,
    watch: Mutex<Option<Watch>>,
}

impl ManagedReplica {
    /// Start the replica's adapter and its supervisor. The adapter is
    /// initialized: it knows its devices, the model package and its
    /// settings.
    pub(crate) fn start(launch: Launch, supervision: Supervision) -> Result<Arc<Self>, String> {
        let session = Arc::new(launch.start()?);
        let capabilities = session.descriptor().capabilities.clone();
        let slot = (!capabilities.concurrent_inference).then(|| Arc::new(Semaphore::new(1)));
        let elastic = launch.elastic.as_ref().map(|elastic| {
            ElasticMemory::new(
                Arc::clone(&elastic.authority),
                elastic.owner,
                launch.participant_base.clone(),
                elastic.policy,
            )
        });
        let elastic_charges = elastic
            .as_ref()
            .map(ElasticMemory::charges)
            .unwrap_or_default();
        let replica = Arc::new(Self {
            launch,
            capabilities,
            session: Mutex::new(session),
            state: Mutex::new(ReplicaState {
                phase: Phase::Running,
                planned: None,
                loaded: None,
                actual: Sampled::never(MemoryReport::default()),
                metrics: Sampled::never(EngineMetrics::default()),
                health: Sampled::never(Ok(())),
                model_info: None,
                batching: BatchingPolicy::none(),
                kv: None,
                kv_gate: None,
                orphans: Vec::new(),
                proven_gone: false,
                idled: false,
            }),
            slot,
            in_flight: Arc::default(),
            next_request: AtomicU64::new(1),
            next_grant: AtomicU64::new(1),
            generation: AtomicU64::new(0),
            kv_demand: AtomicBool::new(false),
            elastic: elastic.map(Mutex::new),
            elastic_charges,
            watch: Mutex::new(None),
        });
        replica.gauges().set_generation(0);
        match Watch::start(&replica, supervision) {
            Ok(watch) => *replica.watch.lock() = Some(watch),
            Err(error) => {
                replica.stop();
                return Err(format!(
                    "start the supervisor of {}: {error}",
                    replica.label()
                ));
            }
        }
        Ok(replica)
    }

    pub(crate) fn model_id(&self) -> u32 {
        self.launch.model_id
    }

    pub(crate) fn replica_id(&self) -> u32 {
        self.launch.replica_id
    }

    /// The name the KV participants of the replica's backend register
    /// under.
    pub(crate) fn participant_base(&self) -> &str {
        &self.launch.participant_base
    }

    pub(crate) fn is_stopped(&self) -> bool {
        matches!(self.state.lock().phase, Phase::Stopped)
    }

    /// Where the replica is in its life.
    pub(crate) fn stage(&self) -> LifecycleStage {
        let state = self.state.lock();
        match &state.phase {
            Phase::Running if state.loaded.is_some() => LifecycleStage::Ready,
            Phase::Running => LifecycleStage::Starting,
            Phase::Restarting(reason) => LifecycleStage::Restarting(reason.clone()),
            Phase::Failed(reason) => LifecycleStage::Failed(reason.clone()),
            Phase::Stopped if !state.proven_gone => LifecycleStage::Stopping,
            Phase::Stopped if state.idled => LifecycleStage::Idle,
            Phase::Stopped => LifecycleStage::Gone,
        }
    }

    /// The process or the container the adapter of the moment runs in,
    /// while it runs: `None` while it is being replaced, after it failed and
    /// once the replica is stopped.
    pub(crate) fn running(&self) -> Option<RunningBackend> {
        if !matches!(self.state.lock().phase, Phase::Running) {
            return None;
        }
        self.current().running()
    }

    /// Stop the replica as [`Self::stop`] does, and remember whether it was
    /// idled, to serve again later, or torn down.
    pub(crate) fn end(&self, idle: bool) -> bool {
        let gone = self.stop();
        self.state.lock().idled = idle && gone;
        gone
    }

    /// Whether the replica's backend may register with the engine's KV
    /// control plane.
    pub(crate) fn takes_kv(&self) -> bool {
        self.launch.kv.is_some()
    }

    pub(crate) fn label(&self) -> &str {
        self.launch.label()
    }

    /// Have the supervisor read the pool of the replica's backend now: the
    /// KV control plane turned a reservation away for lack of mapped
    /// memory. A replica that does not serve, or whose backend takes no
    /// KV memory from the engine, has no pool to grow.
    pub(crate) fn wake_for_kv_demand(&self) {
        if !self.takes_kv() {
            return;
        }
        {
            let state = self.state.lock();
            if !matches!(state.phase, Phase::Running) || state.loaded.is_none() {
                return;
            }
        }
        self.kv_demand.store(true, Ordering::Release);
        if let Some(watch) = &*self.watch.lock() {
            watch.wake();
        }
    }

    /// Whether the supervisor was woken for KV demand since it last asked.
    pub(super) fn take_kv_demand(&self) -> bool {
        self.kv_demand.swap(false, Ordering::AcqRel)
    }

    #[cfg(test)]
    pub(super) fn kv_demand_pending(&self) -> bool {
        self.kv_demand.load(Ordering::Acquire)
    }

    pub(super) fn launch(&self) -> &Launch {
        &self.launch
    }

    /// The elastic allocations of the replica's model, for a pack that has
    /// elastic memory.
    pub(super) fn elastic(&self) -> Option<&Mutex<ElasticMemory>> {
        self.elastic.as_ref()
    }

    /// What the elastic leases of the replica pay for.
    pub(crate) fn elastic_charges(&self) -> &ElasticCharges {
        &self.elastic_charges
    }

    /// `session`, as the replica's elastic memory talks to it.
    pub(super) fn elastic_control<'a>(&'a self, session: &'a AdapterSession) -> AdapterControl<'a> {
        AdapterControl {
            replica: self,
            session,
        }
    }

    /// Free what is charged for the model's elastic memory. Only once the
    /// adapter that held it is proven gone.
    pub(super) fn reset_elastic_memory(&self) {
        if let Some(elastic) = &self.elastic {
            elastic.lock().reset();
        }
    }

    /// Whether an elastic allocation of the model can still grow in place.
    /// One that is being resized counts.
    pub(crate) fn elastic_memory_has_headroom(&self) -> bool {
        match &self.elastic {
            Some(elastic) => elastic
                .try_lock()
                .map_or(true, |elastic| elastic.has_headroom()),
            None => false,
        }
    }

    /// The elastic allocation of the model that can give the most memory
    /// back right now, as the reclaim planner sees a KV pool. None while a
    /// resize is under way.
    pub(crate) fn elastic_trim_candidate(&self) -> Option<KvTrimCandidate> {
        {
            let state = self.state.lock();
            if !matches!(state.phase, Phase::Running) || state.loaded.is_none() {
                return None;
            }
        }
        let elastic = self.elastic.as_ref()?.try_lock()?;
        elastic.trim_candidate(Instant::now())
    }

    /// Shrink the elastic allocation the reclaim planner knows as
    /// `participant_id` to the smallest step of at least
    /// `target_block_count` blocks, and wait until the adapter answered
    /// that the memory is free. Returns the block count reached.
    pub(crate) fn trim_elastic_memory(
        &self,
        participant_id: &str,
        target_block_count: u64,
    ) -> Result<u64, String> {
        let Some(elastic) = &self.elastic else {
            return Err(format!("{} has no elastic memory", self.label()));
        };
        let (session, planned) = {
            let state = self.state.lock();
            if let Some(reason) = self.unavailable(&state.phase) {
                return Err(reason);
            }
            if state.loaded.is_none() {
                return Err(format!("{} serves no model", self.label()));
            }
            (self.current(), state.planned.clone().unwrap_or_default())
        };
        let mut elastic = elastic.lock();
        let trimmed = elastic.trim(
            &self.elastic_control(&session),
            &planned,
            participant_id,
            target_block_count,
            Instant::now(),
        );
        let lost = elastic.lost().is_some();
        drop(elastic);
        if lost {
            // The adapter gave no usable answer: the supervisor replaces it.
            if let Some(watch) = &*self.watch.lock() {
                watch.wake();
            }
        }
        trimmed
    }

    pub(super) fn gauges(&self) -> &ReplicaGauges {
        &self.launch.gauges
    }

    pub(super) fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// The adapter of the moment, whether it serves or not.
    pub(super) fn current(&self) -> Arc<AdapterSession> {
        Arc::clone(&self.session.lock())
    }

    /// Make `session`, a new adapter, the adapter of the moment.
    pub(super) fn replace_session(&self, session: Arc<AdapterSession>) {
        *self.session.lock() = session;
        let generation = self.generation.fetch_add(1, Ordering::Relaxed) + 1;
        self.gauges().set_generation(generation);
    }

    /// Why the replica does not serve, if it does not.
    pub(super) fn unavailable(&self, phase: &Phase) -> Option<String> {
        let label = self.label();
        match phase {
            Phase::Running => None,
            Phase::Restarting(reason) => Some(format!("{label} is being restarted: {reason}")),
            Phase::Failed(reason) => Some(format!("{label} failed and is not restarted: {reason}")),
            Phase::Stopped => Some(format!("{label} was stopped")),
        }
    }

    /// The adapter, if the replica serves.
    pub(super) fn serving(&self) -> Result<Arc<AdapterSession>, EngineError> {
        let state = self.state.lock();
        match self
            .unavailable(&state.phase)
            .or_else(|| self.kv_withdrawn(&state))
        {
            None => Ok(self.current()),
            Some(reason) => Err(EngineError::backend(reason)),
        }
    }

    /// What the KV control plane holds for the replica's backend now.
    ///
    /// Returns the gate to publish when the backend may be given requests,
    /// and the reason when it may not: its shared pool is not active, or
    /// the participant it had registered (`was_registered`) is gone.
    /// `None` for a replica the KV control plane does not know.
    pub(super) fn kv_gate(&self, was_registered: bool) -> Result<Option<KvGate>, String> {
        let (Some(fence), Some(kv)) = (&self.launch.kv_fence, &self.launch.kv) else {
            return Ok(None);
        };
        let Some(coordinator) = kv.coordinator() else {
            return Ok(None);
        };
        // Read before the participant: what is taken away after this line
        // advances the fence, and the gate published from here is closed.
        let epoch = fence.snapshot();
        let registered = match coordinator
            .managed_participant_state(&self.launch.participant_base)?
        {
            ManagedParticipantState::Absent if was_registered => {
                return Err("the KV participant of its backend is no longer registered".to_string());
            }
            ManagedParticipantState::Absent => false,
            ManagedParticipantState::Inactive => {
                return Err("the shared KV pool of its backend is not active".to_string());
            }
            ManagedParticipantState::Connected | ManagedParticipantState::Active => true,
        };
        Ok(Some(KvGate { epoch, registered }))
    }

    /// The gate of a model the adapter has just loaded, or `None` while the
    /// backend's shared pool still has time to become active.
    pub(super) fn kv_gate_of_load(
        &self,
        loaded_at: Instant,
    ) -> Option<Result<Option<KvGate>, String>> {
        match self.kv_gate(false) {
            Err(_) if loaded_at.elapsed() < KV_ACTIVATION_WAIT => None,
            gate => Some(
                gate.map_err(|reason| format!("{} loaded the model, but {reason}", self.label())),
            ),
        }
    }

    /// Why a loaded model is given no request although its adapter runs:
    /// the KV control plane took KV memory away from the backend, or
    /// fenced it, after the replica was last found ready. The supervisor's
    /// next look opens the gate again or counts a failed health check.
    pub(super) fn kv_withdrawn(&self, state: &ReplicaState) -> Option<String> {
        let fence = self.launch.kv_fence.as_ref()?;
        state.loaded.as_ref()?;
        let published = state.kv_gate.map(|gate| gate.epoch);
        (published != Some(fence.snapshot())).then(|| {
            format!(
                "{} is given no requests: the engine's KV control plane changed what its \
                 backend holds, and the replica was not found ready since",
                self.label()
            )
        })
    }

    /// The engine's error for a command `session` did not answer. A closed
    /// connection is the supervisor's to look at, now.
    pub(super) fn failed(&self, session: &AdapterSession, error: ChannelError) -> EngineError {
        if matches!(error, ChannelError::Closed(_)) {
            if let Some(watch) = &*self.watch.lock() {
                watch.wake();
            }
        }
        session.engine_error(error)
    }

    pub(super) fn next_request_id(&self) -> u64 {
        self.next_request.fetch_add(1, Ordering::Relaxed)
    }

    /// An engine-issued grant for work on `session`.
    pub(super) fn grant(
        &self,
        session: &AdapterSession,
        request_ids: Vec<u64>,
        limits: MemoryReport,
    ) -> Admission {
        Admission {
            grant_id: format!(
                "{}-grant-{}",
                session.channel().owner().instance_id,
                self.next_grant.fetch_add(1, Ordering::Relaxed)
            ),
            request_ids,
            limits,
        }
    }

    /// Count requests as in flight for as long as the returned value lives.
    pub(super) fn in_flight(&self, request_ids: &[u64]) -> InFlight {
        let mut requests = self.in_flight.lock();
        for request_id in request_ids {
            requests.insert(*request_id, None);
        }
        InFlight {
            requests: Arc::clone(&self.in_flight),
            request_ids: request_ids.to_vec(),
        }
    }

    /// Tell the adapter to stop working on requests, without waiting. Each
    /// of them still ends with its own answer, and the supervisor replaces
    /// an adapter that does not end them.
    pub(super) fn cancel(&self, session: &AdapterSession, request_ids: Vec<u64>) {
        if !self.capabilities.cancellation {
            // The pack runs them to the end.
            return;
        }
        let now = Instant::now();
        {
            let mut requests = self.in_flight.lock();
            for request_id in &request_ids {
                if let Some(told) = requests.get_mut(request_id) {
                    told.get_or_insert(now);
                }
            }
        }
        session.cancel(request_ids);
    }

    /// [`Self::cancel`] requests whose callers stopped waiting for them,
    /// and count them.
    pub(super) fn cancel_for_caller(
        &self,
        session: &AdapterSession,
        request_ids: Vec<u64>,
        relay: Relay,
    ) {
        if self.capabilities.cancellation {
            self.gauges().cancelled(relay, request_ids.len());
        }
        self.cancel(session, request_ids);
    }

    /// Whether the adapter was told to stop a request more than `grace` ago
    /// and has not ended it.
    pub(super) fn ignores_cancel(&self, grace: Duration) -> bool {
        self.in_flight
            .lock()
            .values()
            .flatten()
            .any(|told| told.elapsed() > grace)
    }

    /// Stop the replica for good: unload the model, shut the adapter down
    /// and stop everything it started.
    ///
    /// Returns whether every adapter of the replica is proven gone
    /// and what its backend registered with the engine's KV control plane is
    /// retired; only then is the replica's memory known to be free. Stopping
    /// a stopped replica tries again what did not succeed before.
    pub(crate) fn stop(&self) -> bool {
        let (unload, watch) = {
            let mut state = self.state.lock();
            let served = matches!(state.phase, Phase::Running);
            state.phase = Phase::Stopped;
            (
                state.loaded.take().is_some() && served,
                self.watch.lock().take(),
            )
        };
        // No scrape shows a replica that is being taken down.
        self.gauges().clear();
        // From here on the supervisor publishes no adapter.
        self.launch.end_kv_launcher();
        let session = self.current();
        if unload && session.channel().closed_reason().is_none() {
            // The adapter waits for its requests and frees the model before
            // it answers. One that does not answer is stopped all the same.
            if let Err(error) = session.unload() {
                log::warn!("unload before stopping the adapter failed: {error}");
            }
        }
        let mut gone = session.stop();
        if let Some(watch) = watch {
            // The supervisor stops an adapter it was starting.
            watch.end();
        }
        let orphans = std::mem::take(&mut self.state.lock().orphans);
        let orphans: Vec<_> = orphans
            .into_iter()
            .filter(|orphan| !orphan.stop())
            .collect();
        gone &= orphans.is_empty();
        {
            let mut state = self.state.lock();
            state.orphans = orphans;
            if gone {
                state.actual = Sampled::never(MemoryReport::default());
            }
        }
        if gone {
            self.reset_elastic_memory();
        }
        // While a process may still import the KV memory, its participants
        // are not retired.
        let gone = gone
            && match self.launch.retire_kv() {
                Ok(()) => true,
                Err(error) => {
                    log::error!(
                        "the KV participants of {} could not be retired: {error}",
                        self.label()
                    );
                    false
                }
            };
        self.state.lock().proven_gone = gone;
        gone
    }

    pub(super) fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        let report = self.serving()?.planned_memory(model_path)?;
        self.state.lock().planned = Some(report.clone());
        Ok(report)
    }

    /// Load the model inside the plan the runtime admitted it with.
    pub(super) async fn load(&self, model_path: &Path) -> Result<(), EngineError> {
        let session = self.serving()?;
        let planned = self.state.lock().planned.clone();
        let limits = match planned {
            Some(report) => report,
            None => self.planned_memory(model_path)?,
        };
        let loading = Instant::now();
        session
            .load(model_path, self.grant(&session, Vec::new(), limits))
            .await?;
        let loaded_at = Instant::now();
        let kv_gate = loop {
            if let Some(gate) = self.kv_gate_of_load(loaded_at) {
                break gate.map_err(EngineError::backend)?;
            }
            tokio::time::sleep(KV_ACTIVATION_POLL).await;
        };
        log::info!(
            "{} loaded the model in {:.1}s; its KV memory was ready {:.1}s later",
            self.label(),
            loaded_at.duration_since(loading).as_secs_f64(),
            loaded_at.elapsed().as_secs_f64()
        );
        let reports = ModelReports::read(&session)?;
        let mut state = self.state.lock();
        if let Some(reason) = self.unavailable(&state.phase) {
            return Err(EngineError::backend(reason));
        }
        // The model serves, and the supervisor watches it from now on.
        state.loaded = Some(model_path.to_path_buf());
        state.kv_gate = kv_gate;
        reports.store(&mut state);
        Ok(())
    }

    /// The model's live memory. A report that cannot be read leaves the last
    /// one in place: a failure never reports memory as free. While the
    /// adapter is replaced the last report stands too, because the model is
    /// loaded again into the same memory.
    pub(super) fn actual_memory(&self) -> MemoryReport {
        // The elastic leases pay for what a grant allows above the plan.
        self.elastic_charges.without_extra(self.reported_memory())
    }

    /// Everything the adapter says its model holds.
    fn reported_memory(&self) -> MemoryReport {
        let session = {
            let mut state = self.state.lock();
            if state.loaded.is_none()
                || !matches!(state.phase, Phase::Running)
                || state.actual.is_fresh()
            {
                return state.actual.value.clone();
            }
            // Other callers use the last report while this one asks.
            state.actual.taken = Some(Instant::now());
            self.current()
        };
        let report = session.actual_memory();
        let mut state = self.state.lock();
        if let (Ok(report), Phase::Running, true) = (report, &state.phase, state.loaded.is_some()) {
            state.actual.value = report;
        }
        state.actual.value.clone()
    }

    /// What the adapter reports about itself, and what its backend holds of
    /// the engine's KV memory now.
    pub(super) fn metrics(&self) -> EngineMetrics {
        let mut metrics = self.reported_metrics();
        if let Some(kv) = &self.launch.kv {
            kv.add_usage(&self.launch.participant_base, &mut metrics);
        }
        metrics
    }

    fn reported_metrics(&self) -> EngineMetrics {
        let session = {
            let mut state = self.state.lock();
            if !matches!(state.phase, Phase::Running) || state.metrics.is_fresh() {
                return state.metrics.value.clone();
            }
            state.metrics.taken = Some(Instant::now());
            self.current()
        };
        let metrics = session.metrics();
        let mut state = self.state.lock();
        if let Ok(metrics) = metrics {
            state.metrics.value = metrics;
        }
        state.metrics.value.clone()
    }

    pub(super) fn health(&self) -> Result<(), EngineError> {
        let session = {
            let mut state = self.state.lock();
            if let Some(reason) = self.unavailable(&state.phase) {
                return Err(EngineError::backend(reason));
            }
            let session = self.current();
            if let Some(reason) = session.channel().closed_reason() {
                return Err(session.engine_error(ChannelError::Closed(reason)));
            }
            if state.health.is_fresh() {
                return state.health.value.clone().map_err(EngineError::backend);
            }
            state.health.taken = Some(Instant::now());
            session
        };
        let health = session.health();
        let mut state = self.state.lock();
        // A healthy adapter whose backend lost its KV memory does not serve.
        let health = health.and_then(|()| self.kv_withdrawn(&state).map_or(Ok(()), Err));
        state.health.value = health.clone();
        health.map_err(EngineError::backend)
    }
}
