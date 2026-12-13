//! One replica of a model on a managed pack: its adapter, what the engine
//! knows about it, and its life from the first start to the stop.
//!
//! The adapter of a replica can be replaced. The replica's supervisor stops
//! an adapter that failed and starts a new one, so everything that talks to
//! the adapter takes the current one for the length of one call.

use super::channel::ChannelError;
use super::launch::Launch;
use super::session::AdapterSession;
use super::supervisor::{Supervision, Watch};
use kapsl_engine_api::{BatchingPolicy, EngineError, EngineMetrics, EngineModelInfo, MemoryReport};
use kapsl_managed_abi::{Admission, Capabilities};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

/// How old a sampled report may be before the adapter is asked again. The
/// runtime reads the reports far more often than they change.
const SAMPLE_MAX_AGE: Duration = Duration::from_secs(1);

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
    /// Adapters that were started and never served, and whose process
    /// groups could not be proven gone.
    pub(super) orphans: Vec<Arc<AdapterSession>>,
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

/// What a newly loaded model says about itself. The runtime reads these on
/// every request, so they are read from the adapter once.
pub(super) fn read_model(
    session: &AdapterSession,
) -> Result<(BatchingPolicy, EngineModelInfo, MemoryReport), EngineError> {
    Ok((
        session.batching_policy()?,
        session.model_info()?,
        session.actual_memory()?,
    ))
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
                orphans: Vec::new(),
            }),
            slot,
            in_flight: Arc::default(),
            next_request: AtomicU64::new(1),
            next_grant: AtomicU64::new(1),
            watch: Mutex::new(None),
        });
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

    pub(crate) fn label(&self) -> &str {
        self.launch.label()
    }

    pub(super) fn launch(&self) -> &Launch {
        &self.launch
    }

    pub(super) fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// The adapter of the moment, whether it serves or not.
    pub(super) fn current(&self) -> Arc<AdapterSession> {
        Arc::clone(&self.session.lock())
    }

    /// Make `session` the adapter of the moment.
    pub(super) fn replace_session(&self, session: Arc<AdapterSession>) {
        *self.session.lock() = session;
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
        match self.unavailable(&state.phase) {
            None => Ok(self.current()),
            Some(reason) => Err(EngineError::backend(reason)),
        }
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
    /// and stop its process group.
    ///
    /// Returns whether every process group of the replica is proven gone;
    /// only then is the replica's memory known to be free. Stopping a
    /// stopped replica tries again what could not be proven before.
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
        // From here on the supervisor publishes no adapter.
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
        let mut state = self.state.lock();
        state.orphans = orphans;
        if gone {
            state.actual = Sampled::never(MemoryReport::default());
        }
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
        session
            .load(model_path, self.grant(&session, Vec::new(), limits))
            .await?;
        let (batching, model_info, actual) = read_model(&session)?;
        let mut state = self.state.lock();
        if let Some(reason) = self.unavailable(&state.phase) {
            return Err(EngineError::backend(reason));
        }
        // The model serves, and the supervisor watches it from now on.
        state.loaded = Some(model_path.to_path_buf());
        state.batching = batching;
        state.model_info = Some(model_info);
        state.actual = Sampled::now(actual);
        Ok(())
    }

    /// The model's live memory. A report that cannot be read leaves the last
    /// one in place: a failure never reports memory as free. While the
    /// adapter is replaced the last report stands too, because the model is
    /// loaded again into the same memory.
    pub(super) fn actual_memory(&self) -> MemoryReport {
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

    pub(super) fn metrics(&self) -> EngineMetrics {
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
        self.state.lock().health.value = health.clone();
        health.map_err(EngineError::backend)
    }
}
