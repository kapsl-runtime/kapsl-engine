//! Runtime-owned model registry state and lifecycle serialization.

use crate::runtime::memory::{
    MemoryDomain, ReclaimPolicy, StoppedFor, DEFAULT_PREEMPT_GRACE, DEFAULT_RECLAIM_IDLE_FLOOR,
    DEFAULT_REUSE_HALF_LIFE,
};
use crate::runtime::model::activity::{ModelActivity, ModelActivityGuard};
use crate::runtime::model::load_plan::ModelLoadOptions;
use kapsl_core::ModelRegistry;
use kapsl_engine_api::EngineHandle;
use kapsl_pack_manifest::PackManifest;
use kapsl_scheduler::{ReplicaPool, Scheduler};
use parking_lot::{Mutex, RwLock};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

/// Runtime-owned state for one logical model. The lifecycle mutex survives
/// asynchronous loads and explicit-ID reuse, so stop/remove/swap serialize
/// with every operation for that identity.
pub(crate) struct ModelEntry {
    path: Option<PathBuf>,
    pool: Option<Arc<ReplicaPool<Scheduler>>>,
    swap_handles: Vec<EngineHandle>,
    /// The signed manifest of the backend pack that serves the load, for a
    /// model on a pack chosen from the pack manifests. Gone with the load.
    serving_pack: Option<Arc<PackManifest>>,
    /// The load's start gate, when the operator or the package set a
    /// maximum queue wait. Gone with the load.
    start_gate: Option<Arc<crate::runtime::serving::StartGate>>,
    lifecycle: Arc<AsyncMutex<()>>,
    /// Request activity of the installed load; present exactly when `pool` is.
    activity: Option<Arc<ModelActivity>>,
    /// Topology requested through the start API; `None` uses the planner's
    /// defaults. Kept across a stop so an idle reload repeats the same load.
    load_options: Option<ModelLoadOptions>,
    /// Set while the idle unloader has this model stopped. Any load, explicit
    /// stop, or removal clears it.
    idle_unloaded: Option<IdleUnloaded>,
    /// The idle unloader is about to stop this model; the stop turns this
    /// into `idle_unloaded`.
    idle_unload_pending: bool,
    /// Set while the model is stopped to make room: for another model, or
    /// for memory pressure. Any load, explicit stop, or removal clears it.
    preempted: Option<Preempted>,
    /// The model is being stopped, or drained, to make room; the stop turns
    /// this into `preempted`.
    preemption_pending: Option<Preempted>,
    /// Idle timeout given for this model through the start API. It wins over
    /// startup configuration; the inner `None` keeps the model loaded.
    idle_timeout_override: Option<Option<Duration>>,
    /// How long the model's last successful load (or replica load) took.
    /// The reclaim planner prices an unload with it.
    last_load: Option<Duration>,
    /// Where the model's `.aimod` package was unpacked, so that its next
    /// load (an idle reload, a reload after reclaim, a replica) reads those
    /// files instead of unpacking the archive again. Kept across a stop;
    /// gone with the identity.
    unpacked_package: Option<crate::runtime::model::UnpackedPackage>,
    /// Why the last load of this model failed. A later successful load or
    /// the removal of the model clears it.
    load_error: Option<String>,
}

impl ModelEntry {
    fn empty() -> Self {
        Self {
            path: None,
            pool: None,
            swap_handles: Vec::new(),
            serving_pack: None,
            start_gate: None,
            lifecycle: Arc::new(AsyncMutex::new(())),
            activity: None,
            load_options: None,
            idle_unloaded: None,
            idle_unload_pending: false,
            preempted: None,
            preemption_pending: None,
            idle_timeout_override: None,
            last_load: None,
            unpacked_package: None,
            load_error: None,
        }
    }

    /// The preemption that keeps requests from this model: one that is
    /// draining it now, or the one it is stopped for.
    fn preemption(&self) -> Option<&Preempted> {
        match &self.pool {
            Some(_) => self.preemption_pending.as_ref(),
            None => self.preempted.as_ref().filter(|_| self.path.is_some()),
        }
    }

    fn reloads_on_request(&self) -> bool {
        self.pool.is_none()
            && self.path.is_some()
            && self
                .idle_unloaded
                .is_some_and(|idle| idle.reload_on_request)
    }

    fn takes_requests(&self) -> bool {
        self.pool.is_some() || self.reloads_on_request() || self.preemption().is_some()
    }
}

#[derive(Clone, Copy, Debug)]
struct IdleUnloaded {
    /// Policy when the model was stopped: reload it for the next request.
    reload_on_request: bool,
}

/// Why a model that is still wanted is stopped: another model needed its
/// memory, or the device was under pressure. The runtime loads it again by
/// itself, and requests for it are refused meanwhile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Preempted {
    /// What the room was made for.
    pub stopped_for: StoppedFor,
    /// What the model held when it was stopped, per memory domain. It is
    /// loaded again once this much is free.
    pub held: Vec<(MemoryDomain, usize)>,
}

/// Process-wide idle unloading policy, fixed at startup. The default keeps
/// every model loaded until it is stopped explicitly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdleUnloadConfig {
    /// Timeout for models without their own setting; `None` keeps them loaded.
    pub default_timeout: Option<Duration>,
    /// Per-model timeouts by model ID; `None` keeps that model loaded.
    pub model_timeouts: HashMap<u32, Option<Duration>>,
    /// Reload an idle-unloaded model when the next request for it arrives.
    pub reload_on_request: bool,
}

/// Process-wide memory reclaim policy, fixed at startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryReclaimConfig {
    /// A model may be unloaded for another model of the same priority weight
    /// once it has been idle this long. `None` allows only lower weights.
    pub equal_weight_idle_floor: Option<Duration>,
    /// Release memory when the GPU is above the high watermark or a process
    /// outside Kapsl squeezes it, unloading idle models if KV trims are not
    /// enough.
    pub on_pressure: bool,
    /// The load of a model may stop a model of a lower priority weight that
    /// is serving requests: the requests that run get this long to finish,
    /// then they are cancelled. `None`: a model that is serving is never
    /// stopped for another.
    pub preempt_grace: Option<Duration>,
}

impl Default for MemoryReclaimConfig {
    fn default() -> Self {
        Self {
            equal_weight_idle_floor: Some(DEFAULT_RECLAIM_IDLE_FLOOR),
            on_pressure: false,
            preempt_grace: Some(DEFAULT_PREEMPT_GRACE),
        }
    }
}

impl MemoryReclaimConfig {
    pub(crate) fn policy(&self) -> ReclaimPolicy {
        ReclaimPolicy {
            equal_weight_idle_floor: self.equal_weight_idle_floor,
            pressure_may_unload: self.on_pressure,
            reuse_half_life: DEFAULT_REUSE_HALF_LIFE,
            drain_busy: self.preempt_grace.is_some(),
            ..ReclaimPolicy::default()
        }
    }
}

/// Single owner for model identity, runtime replicas, hot-swap handles, paths,
/// and lifecycle serialization.
pub struct ModelManager {
    registry: Arc<ModelRegistry>,
    entries: RwLock<HashMap<u32, ModelEntry>>,
    next_model_id: AtomicU32,
    recycled_model_ids: Mutex<Vec<u32>>,
    next_replica_unique_id: AtomicU32,
    idle_unload: RwLock<IdleUnloadConfig>,
    reclaim: RwLock<MemoryReclaimConfig>,
    loads: Mutex<Loads>,
}

/// The model loads that are running, and the newest that finished.
#[derive(Default)]
struct Loads {
    running: usize,
    newest: Option<(u32, Instant)>,
}

/// A model load that is running. Dropping it ends the load; [`Self::loaded`]
/// ends it as the newest load. A load that may be tried again holds one for
/// all its attempts, and each attempt one of its own.
pub(crate) struct LoadRunning<'a> {
    models: &'a ModelManager,
    model_id: u32,
}

impl LoadRunning<'_> {
    /// The model is loaded: memory pressure that follows soon is put down
    /// to this load.
    pub(crate) fn loaded(self) {
        self.models.loads.lock().newest = Some((self.model_id, Instant::now()));
    }
}

impl Drop for LoadRunning<'_> {
    fn drop(&mut self) {
        let mut loads = self.models.loads.lock();
        loads.running = loads.running.saturating_sub(1);
    }
}

impl ModelManager {
    pub fn new(registry: Arc<ModelRegistry>) -> Arc<Self> {
        Arc::new(Self {
            registry,
            entries: RwLock::new(HashMap::new()),
            next_model_id: AtomicU32::new(0),
            recycled_model_ids: Mutex::new(Vec::new()),
            next_replica_unique_id: AtomicU32::new(1000),
            idle_unload: RwLock::new(IdleUnloadConfig::default()),
            reclaim: RwLock::new(MemoryReclaimConfig::default()),
            loads: Mutex::new(Loads::default()),
        })
    }

    /// Count a load of `model_id` as running until the guard is dropped.
    pub(crate) fn begin_load(&self, model_id: u32) -> LoadRunning<'_> {
        self.loads.lock().running += 1;
        LoadRunning {
            models: self,
            model_id,
        }
    }

    /// Whether a model load is running now.
    pub(crate) fn loads_running(&self) -> bool {
        self.loads.lock().running > 0
    }

    /// The model whose load finished last, if it finished within `window`
    /// of `now`.
    pub(crate) fn newest_load(&self, window: Duration, now: Instant) -> Option<u32> {
        self.loads
            .lock()
            .newest
            .filter(|(_, at)| now.saturating_duration_since(*at) <= window)
            .map(|(model_id, _)| model_id)
    }

    /// Install the startup idle unloading policy. Called once, before any
    /// model is loaded.
    pub fn configure_idle_unload(&self, config: IdleUnloadConfig) {
        *self.idle_unload.write() = config;
    }

    /// Install the startup memory reclaim policy.
    pub fn configure_reclaim(&self, config: MemoryReclaimConfig) {
        *self.reclaim.write() = config;
    }

    pub fn reclaim_config(&self) -> MemoryReclaimConfig {
        self.reclaim.read().clone()
    }

    /// Remember how long a load of this model (primary or replica) took.
    pub fn record_load_duration(&self, model_id: u32, duration: Duration) {
        self.entries
            .write()
            .entry(model_id)
            .or_insert_with(ModelEntry::empty)
            .last_load = Some(duration);
    }

    /// How long this model's last measured load took.
    pub(crate) fn last_load_duration(&self, model_id: u32) -> Option<Duration> {
        self.entries
            .read()
            .get(&model_id)
            .and_then(|entry| entry.last_load)
    }

    /// Remember where the model's `.aimod` package is unpacked, for its next
    /// load; `None` forgets it.
    pub(crate) fn keep_unpacked_package(
        &self,
        model_id: u32,
        package: Option<crate::runtime::model::UnpackedPackage>,
    ) {
        self.entries
            .write()
            .entry(model_id)
            .or_insert_with(ModelEntry::empty)
            .unpacked_package = package;
    }

    /// Where the last load of the model unpacked its `.aimod` package.
    pub(crate) fn unpacked_package(
        &self,
        model_id: u32,
    ) -> Option<crate::runtime::model::UnpackedPackage> {
        self.entries
            .read()
            .get(&model_id)
            .and_then(|entry| entry.unpacked_package.clone())
    }

    /// Median of the last measured load of every model, for pricing a model
    /// that was never measured.
    pub(crate) fn typical_load_duration(&self) -> Option<Duration> {
        let mut durations = self
            .entries
            .read()
            .values()
            .filter_map(|entry| entry.last_load)
            .collect::<Vec<_>>();
        if durations.is_empty() {
            return None;
        }
        durations.sort_unstable();
        Some(durations[durations.len() / 2])
    }

    /// How long this model may stay loaded without requests. The start API's
    /// per-model value wins, then startup per-model configuration, then the
    /// process default. `None` keeps the model loaded.
    pub fn idle_timeout(&self, model_id: u32) -> Option<Duration> {
        if let Some(timeout) = self
            .entries
            .read()
            .get(&model_id)
            .and_then(|entry| entry.idle_timeout_override)
        {
            return timeout;
        }
        let config = self.idle_unload.read();
        match config.model_timeouts.get(&model_id) {
            Some(timeout) => *timeout,
            None => config.default_timeout,
        }
    }

    /// Shortest idle timeout among the loaded models, if any has one.
    pub(crate) fn shortest_idle_timeout(&self) -> Option<Duration> {
        self.pools()
            .into_iter()
            .filter_map(|(model_id, _)| self.idle_timeout(model_id))
            .min()
    }

    /// Set this model's own idle timeout; `None` keeps it loaded.
    pub(crate) fn set_idle_timeout_override(&self, model_id: u32, timeout: Option<Duration>) {
        self.entries
            .write()
            .entry(model_id)
            .or_insert_with(ModelEntry::empty)
            .idle_timeout_override = Some(timeout);
    }

    /// Announce that the idle unloader is about to stop this model. The stop
    /// then marks the model idle-unloaded in the same step that drops its
    /// pool, so no request sees it as plainly "not loaded" in between.
    /// Callers hold the model's lifecycle lock and call
    /// [`Self::cancel_idle_unload`] if the stop fails.
    pub fn begin_idle_unload(&self, model_id: u32) {
        if let Some(entry) = self.entries.write().get_mut(&model_id) {
            entry.idle_unload_pending = true;
        }
    }

    /// Withdraw [`Self::begin_idle_unload`] after a stop that did not happen.
    pub(crate) fn cancel_idle_unload(&self, model_id: u32) {
        if let Some(entry) = self.entries.write().get_mut(&model_id) {
            entry.idle_unload_pending = false;
        }
    }

    /// Announce that this model is being stopped, or drained, to make room:
    /// from here its requests are refused with that reason, and the stop
    /// leaves it preempted. Callers hold the model's lifecycle lock and call
    /// [`Self::cancel_preemption`] if the stop fails.
    pub(crate) fn begin_preemption(&self, model_id: u32, preempted: Preempted) {
        if let Some(entry) = self.entries.write().get_mut(&model_id) {
            entry.preemption_pending = Some(preempted);
        }
    }

    /// Withdraw [`Self::begin_preemption`] after a stop that did not happen.
    pub(crate) fn cancel_preemption(&self, model_id: u32) {
        if let Some(entry) = self.entries.write().get_mut(&model_id) {
            entry.preemption_pending = None;
        }
    }

    /// What this model is stopped for, or is being stopped or drained for
    /// right now. `None` for every other model, loaded or not.
    pub fn stopped_for(&self, model_id: u32) -> Option<StoppedFor> {
        self.entries
            .read()
            .get(&model_id)
            .and_then(ModelEntry::preemption)
            .map(|preempted| preempted.stopped_for)
    }

    /// The model that this model is stopped for, or is being drained for
    /// right now. `None` for a model stopped for memory pressure, and for
    /// every model that is not stopped.
    pub fn preempted_by(&self, model_id: u32) -> Option<u32> {
        match self.stopped_for(model_id)? {
            StoppedFor::Model(by_model) => Some(by_model),
            StoppedFor::Pressure => None,
        }
    }

    /// Whether this model is stopped, or is being stopped, for memory
    /// pressure on its device.
    pub fn stopped_for_pressure(&self, model_id: u32) -> bool {
        self.stopped_for(model_id) == Some(StoppedFor::Pressure)
    }

    /// Forget that the model is stopped to make room, so it stays down until
    /// it is started explicitly. Returns whether it was marked.
    pub(crate) fn clear_preempted(&self, model_id: u32) -> bool {
        self.entries
            .write()
            .get_mut(&model_id)
            .is_some_and(|entry| entry.preempted.take().is_some())
    }

    /// Every model that is stopped to make room, with why.
    pub(crate) fn preempted_models(&self) -> Vec<(u32, Preempted)> {
        let mut models = self
            .entries
            .read()
            .iter()
            .filter(|(_, entry)| entry.pool.is_none())
            .filter_map(|(model_id, entry)| Some((*model_id, entry.preemption()?.clone())))
            .collect::<Vec<_>>();
        models.sort_by_key(|(model_id, _)| *model_id);
        models
    }

    /// Whether the model is stopped because it was idle.
    pub fn is_idle_unloaded(&self, model_id: u32) -> bool {
        self.entries
            .read()
            .get(&model_id)
            .is_some_and(|entry| entry.pool.is_none() && entry.idle_unloaded.is_some())
    }

    /// Forget that the model was stopped for being idle, so it stays down
    /// until it is started explicitly. Returns whether it was marked.
    pub(crate) fn clear_idle_unloaded(&self, model_id: u32) -> bool {
        self.entries
            .write()
            .get_mut(&model_id)
            .is_some_and(|entry| entry.idle_unloaded.take().is_some())
    }

    /// Whether the model is stopped for being idle and a request reloads it.
    pub fn reloads_on_request(&self, model_id: u32) -> bool {
        self.entries
            .read()
            .get(&model_id)
            .is_some_and(ModelEntry::reloads_on_request)
    }

    /// Whether a request for this model can be taken: it is loaded, it was
    /// stopped for being idle and reloads on request, or it is stopped for a
    /// higher weight and loads again by itself (its requests are answered
    /// with that reason until then).
    pub fn can_serve(&self, model_id: u32) -> bool {
        self.entries
            .read()
            .get(&model_id)
            .is_some_and(ModelEntry::takes_requests)
    }

    /// IDs of every model for which [`Self::can_serve`] holds.
    pub(crate) fn servable_model_ids(&self) -> Vec<u32> {
        self.entries
            .read()
            .iter()
            .filter(|(_, entry)| entry.takes_requests())
            .map(|(model_id, _)| *model_id)
            .collect()
    }

    /// Remember the options a start request asked for.
    pub(crate) fn remember_load_options(&self, model_id: u32, options: ModelLoadOptions) {
        self.entries
            .write()
            .entry(model_id)
            .or_insert_with(ModelEntry::empty)
            .load_options = Some(options);
    }

    /// Options of the model's last API-requested load, if it had one.
    pub(crate) fn load_options(&self, model_id: u32) -> Option<ModelLoadOptions> {
        self.entries
            .read()
            .get(&model_id)
            .and_then(|entry| entry.load_options.clone())
    }

    pub fn registry(&self) -> &Arc<ModelRegistry> {
        &self.registry
    }

    pub fn allocate_model_id(&self) -> u32 {
        loop {
            let candidate = self
                .recycled_model_ids
                .lock()
                .pop()
                .unwrap_or_else(|| self.next_model_id.fetch_add(1, Ordering::SeqCst));
            if self.registry.get(candidate).is_none() && !self.contains_pool(candidate) {
                return candidate;
            }
        }
    }

    pub fn release_model_id(&self, model_id: u32) {
        // Keep the entry (and therefore its lifecycle mutex) alive. A recycled
        // ID can be allocated before the releasing request has returned; using
        // a fresh mutex here would let the next load overlap that request.
        self.clear_runtime_entry(model_id, true);
        let mut recycled = self.recycled_model_ids.lock();
        if !recycled.contains(&model_id) {
            recycled.push(model_id);
        }
    }

    pub(crate) fn next_replica_unique_id(&self) -> u32 {
        loop {
            let candidate = self.next_replica_unique_id.fetch_add(1, Ordering::SeqCst);
            if self.registry.get(candidate).is_none() {
                return candidate;
            }
        }
    }

    pub async fn lock_lifecycle(&self, model_id: u32) -> OwnedMutexGuard<()> {
        let lifecycle = {
            let mut entries = self.entries.write();
            entries
                .entry(model_id)
                .or_insert_with(ModelEntry::empty)
                .lifecycle
                .clone()
        };
        lifecycle.lock_owned().await
    }

    /// Take the model's lifecycle lock only if no load, stop, swap, or scale
    /// operation holds it. `None` also covers a model with no entry.
    pub(crate) fn try_lock_lifecycle(&self, model_id: u32) -> Option<OwnedMutexGuard<()>> {
        let lifecycle = self.entries.read().get(&model_id)?.lifecycle.clone();
        lifecycle.try_lock_owned().ok()
    }

    pub fn contains_pool(&self, model_id: u32) -> bool {
        self.entries
            .read()
            .get(&model_id)
            .is_some_and(|entry| entry.pool.is_some())
    }

    pub fn pool(&self, model_id: u32) -> Option<Arc<ReplicaPool<Scheduler>>> {
        self.entries
            .read()
            .get(&model_id)
            .and_then(|entry| entry.pool.clone())
    }

    /// Resolve the live pool for one inference request and count the request
    /// as in flight until the returned guard is dropped. `None` when the model
    /// is not loaded or the idle unloader is stopping it.
    pub(crate) fn pool_for_request(
        &self,
        model_id: u32,
    ) -> Option<(Arc<ReplicaPool<Scheduler>>, ModelActivityGuard)> {
        let entries = self.entries.read();
        let entry = entries.get(&model_id)?;
        let pool = entry.pool.clone()?;
        let guard = entry.activity.as_ref()?.try_begin_request()?;
        Some((pool, guard))
    }

    /// Request activity of the model's installed load, if it is loaded.
    pub(crate) fn activity(&self, model_id: u32) -> Option<Arc<ModelActivity>> {
        self.entries
            .read()
            .get(&model_id)
            .and_then(|entry| entry.activity.clone())
    }

    pub(crate) fn pools(&self) -> Vec<(u32, Arc<ReplicaPool<Scheduler>>)> {
        self.entries
            .read()
            .iter()
            .filter_map(|(model_id, entry)| entry.pool.clone().map(|pool| (*model_id, pool)))
            .collect()
    }

    pub fn model_path(&self, model_id: u32) -> Option<PathBuf> {
        self.entries
            .read()
            .get(&model_id)
            .and_then(|entry| entry.path.clone())
    }

    pub fn install_loaded(
        &self,
        model_id: u32,
        path: PathBuf,
        pool: Arc<ReplicaPool<Scheduler>>,
        swap_handles: Vec<EngineHandle>,
    ) {
        let mut entries = self.entries.write();
        let entry = entries.entry(model_id).or_insert_with(ModelEntry::empty);
        entry.path = Some(path);
        entry.pool = Some(pool);
        entry.swap_handles = swap_handles;
        entry.activity = Some(ModelActivity::new());
        entry.idle_unloaded = None;
        entry.idle_unload_pending = false;
        entry.preempted = None;
        entry.preemption_pending = None;
        entry.load_error = None;
    }

    /// Keep a model whose load failed as a stopped model. With its package
    /// path known it can be started again, and the reason is reported with the
    /// model until a load succeeds.
    pub fn record_load_failure(&self, model_id: u32, path: Option<PathBuf>, error: String) {
        let mut entries = self.entries.write();
        let entry = entries.entry(model_id).or_insert_with(ModelEntry::empty);
        if path.is_some() {
            entry.path = path;
        }
        entry.load_error = Some(error);
    }

    pub fn load_error(&self, model_id: u32) -> Option<String> {
        self.entries
            .read()
            .get(&model_id)
            .and_then(|entry| entry.load_error.clone())
    }

    pub(crate) fn add_swap_handle(&self, model_id: u32, handle: EngineHandle) {
        self.entries
            .write()
            .entry(model_id)
            .or_insert_with(ModelEntry::empty)
            .swap_handles
            .push(handle);
    }

    pub(crate) fn pop_swap_handle(&self, model_id: u32) {
        if let Some(entry) = self.entries.write().get_mut(&model_id) {
            entry.swap_handles.pop();
        }
    }

    pub(crate) fn swap_handles(&self, model_id: u32) -> Option<Vec<EngineHandle>> {
        self.entries
            .read()
            .get(&model_id)
            .filter(|entry| !entry.swap_handles.is_empty())
            .map(|entry| entry.swap_handles.clone())
    }

    /// Whether the engines of `model_id` take OpenAI API requests as they
    /// come and translate them for their backend themselves
    /// (`Engine::supports_openai_wire`): a managed backend pack declares it
    /// in its manifest. `false` for a model that is not loaded.
    pub fn speaks_openai_wire(&self, model_id: u32) -> bool {
        self.entries.read().get(&model_id).is_some_and(|entry| {
            !entry.swap_handles.is_empty()
                && entry
                    .swap_handles
                    .iter()
                    .all(|engine| engine.supports_openai_wire())
        })
    }

    /// Record what serves the load of `model_id` that was just made: the
    /// signed manifest of its backend pack.
    pub(crate) fn set_serving_pack(&self, model_id: u32, pack: Arc<PackManifest>) {
        self.entries
            .write()
            .entry(model_id)
            .or_insert_with(ModelEntry::empty)
            .serving_pack = Some(pack);
    }

    /// Record the start gate of the load of `model_id` that was just made;
    /// `None` when it has none.
    pub(crate) fn set_start_gate(
        &self,
        model_id: u32,
        gate: Option<Arc<crate::runtime::serving::StartGate>>,
    ) {
        self.entries
            .write()
            .entry(model_id)
            .or_insert_with(ModelEntry::empty)
            .start_gate = gate;
    }

    /// The start gate of `model_id`'s load. `None` for a model that has
    /// none, or is not loaded.
    pub(crate) fn start_gate(
        &self,
        model_id: u32,
    ) -> Option<Arc<crate::runtime::serving::StartGate>> {
        self.entries
            .read()
            .get(&model_id)
            .filter(|entry| entry.pool.is_some())
            .and_then(|entry| entry.start_gate.clone())
    }

    /// The signed manifest of the backend pack that serves `model_id`.
    /// `None` for a model that is not loaded.
    pub fn serving_pack(&self, model_id: u32) -> Option<Arc<PackManifest>> {
        self.entries
            .read()
            .get(&model_id)
            .filter(|entry| entry.pool.is_some())
            .and_then(|entry| entry.serving_pack.clone())
    }

    /// Resample every live backend's retained cross-domain footprint. The
    /// runtime memory wrapper reconciles the returned report into its elastic
    /// lease before this call returns.
    pub(crate) fn reconcile_memory_reports(&self) -> usize {
        let handles = self
            .entries
            .read()
            .values()
            .flat_map(|entry| entry.swap_handles.iter().cloned())
            .collect::<Vec<_>>();
        for handle in &handles {
            let _ = handle.actual_memory();
        }
        handles.len()
    }

    /// Stop runtime execution while retaining the package path and lifecycle
    /// entry so the same logical model can be started again.
    pub fn stop_runtime(&self, model_id: u32) {
        self.clear_runtime_entry(model_id, false);
    }

    pub fn remove(&self, model_id: u32) {
        // Preserve the lifecycle mutex for explicit-ID reuse, just as
        // `release_model_id` does for automatically assigned IDs.
        self.clear_runtime_entry(model_id, true);
    }

    fn clear_runtime_entry(&self, model_id: u32, clear_path: bool) {
        let reload_on_request = self.idle_unload.read().reload_on_request;
        let mut entries = self.entries.write();
        let entry = entries.entry(model_id).or_insert_with(ModelEntry::empty);
        // Only a stop the idle unloader announced leaves the model
        // idle-unloaded, and only a stop that reclaim announced leaves it
        // preempted; every other stop or removal clears that state.
        let stopped_for_idle = std::mem::take(&mut entry.idle_unload_pending) && !clear_path;
        entry.preempted = entry.preemption_pending.take().filter(|_| !clear_path);
        if clear_path {
            // The identity is gone: drop everything a later model reusing
            // this ID must not inherit.
            entry.path = None;
            entry.load_options = None;
            entry.idle_timeout_override = None;
            entry.last_load = None;
            entry.unpacked_package = None;
            entry.load_error = None;
        }
        entry.pool = None;
        entry.swap_handles.clear();
        entry.serving_pack = None;
        entry.start_gate = None;
        entry.activity = None;
        entry.idle_unloaded = stopped_for_idle.then_some(IdleUnloaded { reload_on_request });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_core::ModelInfo;
    use std::time::Instant;

    #[tokio::test]
    async fn lifecycle_lock_serializes_same_model_but_not_different_models() {
        let manager = ModelManager::new(Arc::new(ModelRegistry::new()));
        let first = manager.lock_lifecycle(7).await;
        assert!(manager
            .entries
            .read()
            .get(&7)
            .unwrap()
            .lifecycle
            .clone()
            .try_lock_owned()
            .is_err());
        let other = manager.lock_lifecycle(8).await;
        drop(other);
        drop(first);
        let again = manager.lock_lifecycle(7).await;
        drop(again);
    }

    #[test]
    fn an_unpacked_package_is_kept_across_a_stop_and_forgotten_with_the_identity() {
        let manager = ModelManager::new(Arc::new(ModelRegistry::new()));
        let dir = tempfile::tempdir().unwrap();
        let package = crate::runtime::model::UnpackedPackage::at(dir.path());
        manager.keep_unpacked_package(4, Some(package.clone()));
        manager.stop_runtime(4);
        assert_eq!(manager.unpacked_package(4), Some(package));
        manager.remove(4);
        assert_eq!(manager.unpacked_package(4), None);
    }

    #[test]
    fn load_durations_are_kept_per_model_and_forgotten_with_the_identity() {
        let manager = ModelManager::new(Arc::new(ModelRegistry::new()));
        assert_eq!(manager.typical_load_duration(), None);
        manager.record_load_duration(1, Duration::from_secs(2));
        manager.record_load_duration(2, Duration::from_secs(40));
        manager.record_load_duration(3, Duration::from_secs(9));
        assert_eq!(manager.last_load_duration(2), Some(Duration::from_secs(40)));
        assert_eq!(
            manager.typical_load_duration(),
            Some(Duration::from_secs(9))
        );

        // A stop keeps it: the same package loads again.
        manager.stop_runtime(2);
        assert_eq!(manager.last_load_duration(2), Some(Duration::from_secs(40)));
        // A removal drops it: a recycled ID is a different model.
        manager.remove(2);
        assert_eq!(manager.last_load_duration(2), None);
    }

    #[test]
    fn a_failed_load_is_remembered_until_the_model_loads_or_is_removed() {
        let manager = ModelManager::new(Arc::new(ModelRegistry::new()));
        let package = PathBuf::from("/models/coder15.aimod");
        assert_eq!(manager.load_error(2), None);

        manager.record_load_failure(2, Some(package.clone()), "does not fit".to_string());
        assert_eq!(manager.load_error(2).as_deref(), Some("does not fit"));
        // The package path is kept, so the model can be started again.
        assert_eq!(manager.model_path(2), Some(package.clone()));
        assert!(!manager.contains_pool(2));

        // A stop is not a successful load, and a failure that names no path
        // keeps the one already known.
        manager.stop_runtime(2);
        manager.record_load_failure(2, None, "still does not fit".to_string());
        assert_eq!(manager.load_error(2).as_deref(), Some("still does not fit"));
        assert_eq!(manager.model_path(2), Some(package.clone()));

        manager.install_loaded(2, package, Arc::new(ReplicaPool::new()), Vec::new());
        assert_eq!(manager.load_error(2), None);

        manager.record_load_failure(2, None, "reload failed".to_string());
        manager.remove(2);
        assert_eq!(manager.load_error(2), None);
    }

    #[test]
    fn recycled_model_ids_are_reused() {
        let manager = ModelManager::new(Arc::new(ModelRegistry::new()));
        let first = manager.allocate_model_id();
        manager.release_model_id(first);
        assert_eq!(manager.allocate_model_id(), first);
    }

    #[test]
    fn generated_ids_skip_explicit_registry_ids() {
        let registry = Arc::new(ModelRegistry::new());
        registry.upsert(ModelInfo::new(
            0,
            "explicit".to_string(),
            "1".to_string(),
            "onnx".to_string(),
            "cpu".to_string(),
            "basic".to_string(),
            "/tmp/model".to_string(),
        ));
        let manager = ModelManager::new(registry);

        assert_eq!(manager.allocate_model_id(), 1);
    }

    #[test]
    fn each_install_gets_fresh_request_activity() {
        let manager = ModelManager::new(Arc::new(ModelRegistry::new()));
        let install = |manager: &ModelManager| {
            manager.install_loaded(
                3,
                PathBuf::from("/tmp/model.aimod"),
                Arc::new(ReplicaPool::new()),
                Vec::new(),
            )
        };
        assert!(manager.pool_for_request(3).is_none());

        install(&manager);
        let (_pool, stale_guard) = manager.pool_for_request(3).expect("loaded");
        let first = manager.activity(3).expect("activity");
        assert!(manager.try_lock_lifecycle(3).is_some());

        manager.stop_runtime(3);
        assert!(manager.activity(3).is_none());
        assert!(manager.pool_for_request(3).is_none());

        install(&manager);
        let second = manager.activity(3).expect("activity");
        assert!(!Arc::ptr_eq(&first, &second));
        // A guard from the previous load must not keep the new load busy.
        assert_eq!(second.in_flight(), 0);
        drop(stale_guard);
        assert_eq!(second.in_flight(), 0);

        let later = Instant::now() + Duration::from_secs(120);
        assert!(second.try_claim_idle(Duration::from_secs(60), later));
        assert!(manager.pool_for_request(3).is_none());
        second.release_idle_claim();
        assert!(manager.pool_for_request(3).is_some());
    }

    #[test]
    fn idle_state_follows_the_model_lifecycle() {
        let manager = ModelManager::new(Arc::new(ModelRegistry::new()));
        manager.configure_idle_unload(IdleUnloadConfig {
            reload_on_request: true,
            ..IdleUnloadConfig::default()
        });
        let install = |manager: &ModelManager| {
            manager.install_loaded(
                3,
                PathBuf::from("/tmp/model.aimod"),
                Arc::new(ReplicaPool::new()),
                Vec::new(),
            )
        };
        let half_minute = Some(Duration::from_secs(30));
        install(&manager);
        manager.remember_load_options(3, ModelLoadOptions::new("tensor-parallel", 2));
        manager.set_idle_timeout_override(3, half_minute);

        // An explicit stop is not an idle unload: nothing reloads it.
        manager.stop_runtime(3);
        assert!(!manager.is_idle_unloaded(3));
        assert!(!manager.can_serve(3));

        // A stop the idle unloader announced leaves the model reloadable.
        install(&manager);
        manager.begin_idle_unload(3);
        assert!(!manager.is_idle_unloaded(3), "still loaded");
        manager.stop_runtime(3);
        assert!(manager.is_idle_unloaded(3));
        assert!(manager.reloads_on_request(3));
        assert!(manager.can_serve(3));
        // What the reload needs survives the stop.
        assert_eq!(manager.load_options(3).map(|p| p.tp_degree), Some(2));
        assert_eq!(manager.idle_timeout(3), half_minute);

        // Any load clears the mark.
        install(&manager);
        assert!(!manager.is_idle_unloaded(3));
        assert!(!manager.reloads_on_request(3));
        assert!(manager.can_serve(3));

        // Stopping an idle-unloaded model explicitly keeps it down.
        manager.begin_idle_unload(3);
        manager.stop_runtime(3);
        assert!(manager.clear_idle_unloaded(3));
        assert!(!manager.clear_idle_unloaded(3));
        assert!(!manager.can_serve(3));

        // A withdrawn announcement does not mark a later, explicit stop.
        install(&manager);
        manager.begin_idle_unload(3);
        manager.cancel_idle_unload(3);
        manager.stop_runtime(3);
        assert!(!manager.is_idle_unloaded(3));

        // Removal forgets everything a later model with this ID must not inherit.
        install(&manager);
        manager.begin_idle_unload(3);
        manager.remove(3);
        assert!(!manager.is_idle_unloaded(3));
        assert!(!manager.can_serve(3));
        assert!(manager.load_options(3).is_none());
        assert_eq!(manager.idle_timeout(3), None);
    }

    #[test]
    fn a_preemption_is_kept_until_the_model_loads_or_is_stopped_by_hand() {
        let registry = Arc::new(ModelRegistry::new());
        let manager = ModelManager::new(registry);
        let preempted = Preempted {
            stopped_for: StoppedFor::Model(9),
            held: vec![(MemoryDomain::Cuda { device_id: 0 }, 1 << 30)],
        };
        let load = |manager: &ModelManager| {
            manager.install_loaded(
                7,
                PathBuf::from("/tmp/model.aimod"),
                Arc::new(ReplicaPool::new()),
                Vec::new(),
            );
        };
        load(&manager);
        assert_eq!(manager.preempted_by(7), None);

        // While it drains, requests are already answered with the reason.
        manager.begin_preemption(7, preempted.clone());
        assert_eq!(manager.preempted_by(7), Some(9));
        assert!(manager.preempted_models().is_empty());
        manager.cancel_preemption(7);
        assert_eq!(manager.preempted_by(7), None);

        // The stop that ends the drain leaves it preempted: not loaded, and
        // still a model that takes requests.
        manager.begin_preemption(7, preempted.clone());
        manager.stop_runtime(7);
        assert!(!manager.contains_pool(7));
        assert_eq!(manager.preempted_by(7), Some(9));
        assert_eq!(manager.preempted_models(), [(7, preempted.clone())]);
        assert!(manager.can_serve(7));
        assert_eq!(manager.servable_model_ids(), [7]);
        assert!(!manager.reloads_on_request(7));

        // A load clears it.
        load(&manager);
        assert_eq!(manager.preempted_by(7), None);
        assert!(manager.preempted_models().is_empty());

        // So does a stop by hand, which keeps the model down.
        manager.begin_preemption(7, preempted.clone());
        manager.stop_runtime(7);
        assert!(manager.clear_preempted(7));
        assert!(!manager.clear_preempted(7));
        assert_eq!(manager.preempted_by(7), None);
        assert!(!manager.can_serve(7));

        // And a removal that comes while the model drains.
        load(&manager);
        manager.begin_preemption(7, preempted);
        manager.remove(7);
        assert_eq!(manager.preempted_by(7), None);
        assert!(manager.preempted_models().is_empty());
    }

    #[test]
    fn pressure_after_a_load_is_put_down_to_the_newest_load() {
        let manager = ModelManager::new(Arc::new(ModelRegistry::new()));
        let window = Duration::from_secs(120);
        assert!(!manager.loads_running());
        assert_eq!(manager.newest_load(window, Instant::now()), None);

        let first = manager.begin_load(3);
        let second = manager.begin_load(4);
        assert!(manager.loads_running());
        // A load that failed is no cause.
        drop(second);
        assert!(manager.loads_running(), "model 3 still loads");
        assert_eq!(manager.newest_load(window, Instant::now()), None);
        first.loaded();
        assert!(!manager.loads_running());

        let now = Instant::now();
        assert_eq!(manager.newest_load(window, now), Some(3));
        manager.begin_load(4).loaded();
        assert_eq!(manager.newest_load(window, Instant::now()), Some(4));
        // Long after, pressure has some other cause.
        assert_eq!(manager.newest_load(window, now + window * 2), None);
    }

    #[test]
    fn a_model_stopped_for_pressure_is_preempted_by_no_model() {
        let manager = ModelManager::new(Arc::new(ModelRegistry::new()));
        manager.install_loaded(
            7,
            PathBuf::from("/tmp/model.aimod"),
            Arc::new(ReplicaPool::new()),
            Vec::new(),
        );
        manager.begin_preemption(
            7,
            Preempted {
                stopped_for: StoppedFor::Pressure,
                held: Vec::new(),
            },
        );
        manager.stop_runtime(7);
        assert_eq!(manager.stopped_for(7), Some(StoppedFor::Pressure));
        assert!(manager.stopped_for_pressure(7));
        assert_eq!(manager.preempted_by(7), None);
        assert!(manager.can_serve(7), "it answers with the reason");
        assert!(!manager.is_idle_unloaded(7));
    }

    #[test]
    fn busy_models_are_preempted_unless_the_grace_period_is_off() {
        assert!(MemoryReclaimConfig::default().policy().drain_busy);
        let off = MemoryReclaimConfig {
            preempt_grace: None,
            ..MemoryReclaimConfig::default()
        };
        assert!(!off.policy().drain_busy);
    }

    #[tokio::test]
    async fn releasing_an_id_keeps_its_lifecycle_lock() {
        let manager = ModelManager::new(Arc::new(ModelRegistry::new()));
        let model_id = manager.allocate_model_id();
        let guard = manager.lock_lifecycle(model_id).await;

        manager.release_model_id(model_id);
        assert_eq!(manager.allocate_model_id(), model_id);
        assert!(manager
            .entries
            .read()
            .get(&model_id)
            .unwrap()
            .lifecycle
            .clone()
            .try_lock_owned()
            .is_err());

        drop(guard);
    }
}
