//! Model planning, loading, lifecycle, registry, and scaling orchestration.

use crate::runtime::memory::{KvGrowthDemand, MemoryAdmissionFailure, MemorySnapshot};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::load_plan::device_memory_bootstrap_plan;
use crate::runtime::model::load_plan::{ModelLoadOptions, ModelLoadPlan, ModelLoadPlanner};
use crate::runtime::resources::{CpuThreadBudget, LifecycleStage, Placement, RuntimeResources};
use crate::DynError;
use kapsl_communication::ipc::IpcServer;
use kapsl_communication::transport::TransportServer;
use kapsl_core::{ModelInfo, ModelRegistry, ModelStatus};
use kapsl_engine_api::EngineHandle;
use kapsl_hal::device::DeviceInfo;
use kapsl_scheduler::{ReplicaPool, ReplicaScheduler, Scheduler};
use prometheus::Registry;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

mod activity;
mod autoscaler;
mod backend;
mod backend_packs;
mod backend_selection;
mod idle_reload;
mod idle_unload;
mod lifecycle;
pub mod load_plan;
mod manager;
mod model_path;
mod pack_replica;
mod package_manifest;
mod package_preflight;
mod reclaim;
mod replica;
pub mod request_profile;
mod scaling;

pub(crate) use activity::*;
pub use autoscaler::*;
#[cfg(any(test, feature = "test-util"))]
pub use backend::BackendLoadFailure;
pub use backend_packs::*;
pub use backend_selection::*;
pub use idle_reload::*;
pub use idle_unload::*;
pub(crate) use lifecycle::*;
pub use manager::*;
pub use model_path::*;
pub use package_manifest::*;
pub use reclaim::*;
use replica::*;

/// Worker-only values translated from CLI arguments at the application edge.
///
/// Keeping this type in the runtime model layer prevents worker execution from
/// depending on the CLI's broad argument structure.
#[derive(Clone, Debug)]
pub struct WorkerRunConfig {
    model_id: u32,
    model_path: PathBuf,
    socket_path: String,
}

impl WorkerRunConfig {
    pub fn new(model_id: u32, model_path: PathBuf, socket_path: String) -> Self {
        Self {
            model_id,
            model_path,
            socket_path,
        }
    }
}

/// Process-scoped facade for model lifecycle execution.
///
/// The composition root creates this once and injects it into startup, HTTP,
/// and autoscaling paths. Callers provide only request-specific values; stable
/// hardware, planning, resource, registry, and metrics dependencies remain
/// owned here.
pub struct ModelRuntime {
    load_planner: Arc<ModelLoadPlanner>,
    resources: Arc<RuntimeResources>,
    models: Arc<ModelManager>,
    shared_metrics: kapsl_monitor::metrics::KapslMetrics,
}

/// The start gate of a load of `model_id` (issue #575): per replica, as many
/// turns as its backend serves requests together, unless the package says.
fn start_gate_for(
    model_id: u32,
    settings: crate::runtime::serving::StartGateSettings,
    engines: &[EngineHandle],
) -> Arc<crate::runtime::serving::StartGate> {
    let backend = engines
        .first()
        .map_or(1, |engine| engine.batching_policy().max_requests);
    let gate = crate::runtime::serving::StartGate::new(model_id, settings, backend);
    log::info!(
        "✓ Start gate for model {model_id}: {} request(s) run at once per replica; a request \
         that waits {:.1}s for its turn is refused with a retry hint",
        gate.per_replica(),
        gate.max_wait().as_secs_f64(),
    );
    gate
}

/// CUDA devices for the ranks of one replica of a backend pack.
///
/// Replicas take disjoint groups of `rank_count` devices in order and wrap
/// around once the selection is used up.
fn select_replica_device_ids(
    devices: &[kapsl_hal::device::Device],
    rank_count: usize,
    replica_id: u32,
) -> Result<Vec<usize>, String> {
    if rank_count == 0 {
        return Err("a replica needs at least one rank".to_string());
    }
    let cuda = devices
        .iter()
        .filter(|device| device.backend.to_string().eq_ignore_ascii_case("cuda"))
        .map(|device| device.id)
        .collect::<Vec<_>>();
    if cuda.len() < rank_count {
        return Err(format!(
            "a replica with {rank_count} ranks requires {rank_count} CUDA devices, but selection produced {}",
            cuda.len()
        ));
    }
    let disjoint_groups = cuda.len() / rank_count;
    let group = usize::try_from(replica_id).unwrap_or(usize::MAX) % disjoint_groups;
    let start = group
        .checked_mul(rank_count)
        .ok_or_else(|| "replica device-group index overflowed".to_string())?;
    Ok(cuda[start..start + rank_count].to_vec())
}

impl ModelRuntime {
    pub fn new(
        load_planner: Arc<ModelLoadPlanner>,
        resources: Arc<RuntimeResources>,
        models: Arc<ModelManager>,
        shared_metrics: kapsl_monitor::metrics::KapslMetrics,
    ) -> Self {
        Self {
            load_planner,
            resources,
            models,
            shared_metrics,
        }
    }

    pub fn device_info(&self) -> &DeviceInfo {
        self.load_planner.device_info()
    }

    pub(crate) fn memory_snapshot(&self) -> MemorySnapshot {
        self.resources.memory().snapshot()
    }

    pub(crate) fn cpu_threads(&self) -> CpuThreadBudget {
        self.resources.cpu_threads()
    }

    /// Whether the model's replicas can still grow their KV capacity in
    /// place, so load on them need not mean another process.
    ///
    /// Only a model on a backend pack can: the host of its pack knows.
    pub(crate) fn has_in_place_kv_headroom(&self, base_model_id: u32) -> bool {
        self.models.serving_pack(base_model_id).is_some()
            && self
                .resources
                .pack_hosts()
                .iter()
                .any(|host| host.model_has_live_resize_headroom(base_model_id))
    }

    pub fn models(&self) -> &Arc<ModelManager> {
        &self.models
    }

    pub fn shared_metrics(&self) -> &kapsl_monitor::metrics::KapslMetrics {
        &self.shared_metrics
    }

    /// Where the backend of one replica of a model runs, and where the
    /// replica is in its life. `None` for a replica no pack host runs, such
    /// as one that is not loaded.
    pub fn replica_state(
        &self,
        base_model_id: u32,
        replica_id: u32,
    ) -> Option<(Placement, LifecycleStage)> {
        self.resources
            .replica_lifecycles(base_model_id)
            .into_iter()
            .find(|replica| replica.replica_id() == replica_id)
            .map(|replica| (replica.placement(), replica.stage()))
    }

    pub(crate) async fn reclaim_for_load(
        &self,
        failure: &MemoryAdmissionFailure,
        scope: LoadReclaim,
    ) -> AdmissionReclaim {
        reclaim_for_load(failure, scope, &self.models, &self.resources).await
    }

    pub(crate) async fn reclaim_for_kv_growth(
        &self,
        demand: &KvGrowthDemand,
    ) -> Result<Vec<ReclaimOutcome>, NoGrowthRoom> {
        reclaim_for_kv_growth(demand, &self.models, &self.resources).await
    }

    pub(crate) async fn reclaim_for_pressure(&self) -> Vec<ReclaimOutcome> {
        reclaim_for_pressure(&self.models, &self.resources).await
    }

    /// Return the tails elastic KV pools left unused. Unmapping waits for
    /// the device, so it runs off the async workers.
    pub(crate) async fn release_idle_elastic_kv(&self) {
        if self.resources.elastic_kv().is_empty() {
            return;
        }
        let resources = Arc::clone(&self.resources);
        let released = tokio::task::spawn_blocking(move || {
            resources.elastic_kv().release_idle_tails(Instant::now());
        });
        if let Err(error) = released.await {
            log::warn!("[elastic-kv] idle shrink did not finish: {error}");
        }
    }

    pub fn stop_model_and_replicas(&self, base_model_id: u32) -> Result<Vec<ModelInfo>, String> {
        stop_model_and_replicas(base_model_id, &self.models, &self.resources)
    }

    pub(crate) fn unload_idle_models(&self, now: Instant) -> Vec<u32> {
        unload_idle_models(now, &self.models, &self.resources)
    }

    /// Options used by loads that do not request their own.
    pub(crate) fn default_load_options(&self) -> ModelLoadOptions {
        self.load_planner.default_load_options().clone()
    }

    /// The package and options that start a stopped model again as it was,
    /// the ones an idle reload uses. `None` when its package is not known.
    ///
    /// The registry's `model_path` is no substitute: for a loaded package it
    /// names the extracted model file, which carries no manifest.
    pub fn kept_load(&self, model_id: u32) -> Option<(PathBuf, ModelLoadOptions)> {
        let path = self.models.model_path(model_id)?;
        let options = self
            .models
            .load_options(model_id)
            .unwrap_or_else(|| self.default_load_options());
        Some((path, options))
    }

    /// Load a model in a blocking task without installing it. A typed memory
    /// denial asks the reclaim planner for room (KV trims first, then idle
    /// models by priority weight) and retries from a clean load transaction;
    /// ordinary backend failures never enter arbitration. The start API and idle reloads share this, so
    /// both admit a load the same way. The caller holds the model's lifecycle
    /// lock. The outer error is a panicked or cancelled loader task.
    pub async fn load_model_with_reclaim(
        self: &Arc<Self>,
        model_id: u32,
        model_path: &Path,
        options: &ModelLoadOptions,
    ) -> Result<
        Result<(Arc<ReplicaPool<Scheduler>>, Vec<EngineHandle>), DynError>,
        tokio::task::JoinError,
    > {
        self.load_model_reclaiming(model_id, model_path, options, LoadReclaim::KvThenModels)
            .await
    }

    /// Load again a model that starts with the runtime and was refused for
    /// memory while the others loaded. The models that did load give back
    /// the KV memory they hold and do not use, which is what their idle
    /// pools give back by themselves a little later (#485). No model is
    /// stopped for it: the operator asked for all of them.
    ///
    /// Call it once the models that loaded are installed, so that their KV
    /// pools are known. Returns `refusal` itself when it is not a memory
    /// denial, or when the idle KV memory does not cover it.
    pub async fn load_refused_startup_model(
        self: &Arc<Self>,
        model_id: u32,
        model_path: &Path,
        refusal: DynError,
    ) -> Result<(Arc<ReplicaPool<Scheduler>>, Vec<EngineHandle>), DynError> {
        let Some(failure) = refusal.downcast_ref::<MemoryAdmissionFailure>() else {
            return Err(refusal);
        };
        match self.reclaim_for_load(failure, LoadReclaim::KvOnly).await {
            // With nothing short the denial raced the loads that ran beside
            // it, and what they held while they loaded is free now.
            AdmissionReclaim::Released | AdmissionReclaim::NothingShort => {}
            AdmissionReclaim::CannotCover | AdmissionReclaim::NotReclaimable => {
                return Err(refusal)
            }
        }
        log::info!("Loading model {model_id} again: it was refused for memory at startup");
        let options = self.default_load_options();
        self.load_model_reclaiming(model_id, model_path, &options, LoadReclaim::KvOnly)
            .await
            .unwrap_or_else(|error| Err(format!("loader task failed: {error}").into()))
    }

    /// Load again the models that were stopped for a model of a higher
    /// weight and whose memory is free again. Like a model that starts with
    /// the runtime, each takes idle KV memory only and stops no model.
    /// Returns the models that loaded.
    pub(crate) async fn reload_preempted_models(self: &Arc<Self>) -> Vec<u32> {
        let mut reloaded = Vec::new();
        for (model_id, preempted) in self.models.preempted_models() {
            if !has_room_for(&self.resources, &preempted.held) {
                continue;
            }
            // A start, stop, or removal that is running decides for the
            // model; the next pass looks again.
            let Some(_lifecycle) = self.models.try_lock_lifecycle(model_id) else {
                continue;
            };
            if self.models.contains_pool(model_id) || self.models.preempted_by(model_id).is_none() {
                continue;
            }
            let Some((path, options)) = self.kept_load(model_id) else {
                continue;
            };
            let registry = self.models.registry();
            let _ = registry.set_status(model_id, ModelStatus::Starting);
            log::info!(
                "[memory-reclaim] loading model {model_id} again: the memory it gave up for \
                 model {} is free",
                preempted.by_model,
            );
            let started = Instant::now();
            let loaded = self
                .load_model_reclaiming(model_id, &path, &options, LoadReclaim::KvOnly)
                .await
                .unwrap_or_else(|error| Err(format!("loader task failed: {error}").into()));
            match loaded {
                Ok((pool, handles)) => {
                    self.models.install_loaded(model_id, path, pool, handles);
                    let _ = registry.set_status(model_id, ModelStatus::Active);
                    log::info!(
                        "[memory-reclaim] model {model_id} is loaded again after {:.1}s",
                        started.elapsed().as_secs_f64(),
                    );
                    reloaded.push(model_id);
                }
                Err(error) => {
                    // It stays preempted, so a later pass tries again.
                    let _ = registry.set_status(model_id, ModelStatus::Inactive);
                    log::warn!(
                        "[memory-reclaim] model {model_id} stays stopped for model {}: {error}",
                        preempted.by_model,
                    );
                }
            }
        }
        reloaded
    }

    /// [`Self::load_model_with_reclaim`] for a load that may take only what
    /// `scope` allows from the loaded models.
    async fn load_model_reclaiming(
        self: &Arc<Self>,
        model_id: u32,
        model_path: &Path,
        options: &ModelLoadOptions,
        scope: LoadReclaim,
    ) -> Result<
        Result<(Arc<ReplicaPool<Scheduler>>, Vec<EngineHandle>), DynError>,
        tokio::task::JoinError,
    > {
        let mut reclaim_rounds = 0usize;
        let mut retried_without_reclaim = false;
        loop {
            let model_path_for_attempt = model_path.to_path_buf();
            let options_for_attempt = options.clone();
            let model_runtime_for_attempt = Arc::clone(self);
            let attempt = tokio::task::spawn_blocking(move || {
                model_runtime_for_attempt.load_model_blocking(
                    model_id,
                    &model_path_for_attempt,
                    &options_for_attempt,
                )
            })
            .await;

            let Ok(Err(error)) = &attempt else {
                return attempt;
            };
            let Some(failure) = error.downcast_ref::<MemoryAdmissionFailure>() else {
                return attempt;
            };
            if reclaim_rounds >= MAX_ADMISSION_RECLAIM_ROUNDS {
                log::warn!(
                    "Memory reclaim for model {} reached its bounded retry limit",
                    model_id
                );
                return attempt;
            }
            reclaim_rounds += 1;
            match self.reclaim_for_load(failure, scope).await {
                AdmissionReclaim::Released => {}
                // The ledger already shows the room, so the denial raced a
                // release or came from a gate the ledger does not model.
                // One plain retry covers the race.
                AdmissionReclaim::NothingShort if !retried_without_reclaim => {
                    retried_without_reclaim = true;
                }
                AdmissionReclaim::NothingShort
                | AdmissionReclaim::CannotCover
                | AdmissionReclaim::NotReclaimable => return attempt,
            }
        }
    }

    /// Load a model using the ambient Tokio runtime from a blocking lifecycle task.
    pub(crate) fn load_model_blocking(
        &self,
        model_id: u32,
        model_path: &Path,
        options: &ModelLoadOptions,
    ) -> Result<(Arc<ReplicaPool<Scheduler>>, Vec<EngineHandle>), DynError> {
        tokio::runtime::Handle::current().block_on(self.load_model(model_id, model_path, options))
    }

    /// Load the primary replica for a model and create its replica pool.
    pub(crate) async fn load_model(
        &self,
        model_id: u32,
        model_path: &Path,
        options: &ModelLoadOptions,
    ) -> Result<(Arc<ReplicaPool<Scheduler>>, Vec<EngineHandle>), DynError> {
        let started = Instant::now();
        self.preflight_package_admission(model_id, model_path, options)?;
        let plan = self
            .load_planner
            .prepare(model_id, model_id, 0, model_path, Some(options))?;
        let loaded = self.load_prepared_model(plan).await?;
        // Package preparation is part of what a reload costs.
        self.models
            .record_load_duration(model_id, started.elapsed());
        Ok(loaded)
    }

    pub async fn load_prepared_model(
        &self,
        plan: ModelLoadPlan,
    ) -> Result<(Arc<ReplicaPool<Scheduler>>, Vec<EngineHandle>), DynError> {
        let model_id = plan.base_model_id();
        #[cfg(feature = "gpu-device-pool")]
        {
            let bootstrap =
                device_memory_bootstrap_plan(std::iter::once(&plan), self.device_info())?;
            self.resources.ensure_device_pools(&bootstrap)?;
            self.resources
                .attach_device_memory_metrics(self.shared_metrics.clone());
        }
        log::info!(
            "Current directory: {:?}",
            std::env::current_dir().unwrap_or_default()
        );

        let serving_pack = Arc::new(plan.pack_route().pack().clone());
        let start_gate = plan.start_gate();
        let LoadedReplica {
            scheduler,
            swap_handles,
            model_info,
        } = load_replica(
            plan,
            ReplicaLoadRole::Primary,
            self.device_info(),
            self.resources.clone(),
            &self.shared_metrics,
        )
        .await?;
        self.models.registry().upsert(model_info);
        self.models.set_serving_pack(model_id, serving_pack);
        self.models.set_start_gate(
            model_id,
            start_gate.map(|settings| start_gate_for(model_id, settings, &swap_handles)),
        );

        let pool = ReplicaPool::new();
        pool.add_replica(0, scheduler);
        log::info!("✓ Scheduler started for Model ID {}\n", model_id);

        Ok((Arc::new(pool), swap_handles))
    }
}

pub async fn run_worker(
    config: WorkerRunConfig,
    load_planner: Arc<ModelLoadPlanner>,
    backend_packs: Arc<dyn BackendPacks>,
) -> Result<(), DynError> {
    let plan = load_planner.prepare(
        config.model_id,
        config.model_id,
        0,
        &config.model_path,
        None,
    )?;
    #[cfg(feature = "gpu-device-pool")]
    let bootstrap =
        device_memory_bootstrap_plan(std::iter::once(&plan), load_planner.device_info())?;

    let registry = Arc::new(Registry::new());
    let model_registry = Arc::new(ModelRegistry::new());
    let models = ModelManager::new(model_registry);
    let shared_metrics = kapsl_monitor::metrics::KapslMetrics::new(&registry);
    #[cfg(feature = "gpu-device-pool")]
    let resources = RuntimeResources::new_with_device_memory_plan(
        load_planner.device_info(),
        &bootstrap,
        backend_packs,
    )?;
    #[cfg(not(feature = "gpu-device-pool"))]
    let resources = RuntimeResources::new(load_planner.device_info(), backend_packs)?;
    let memory_for_reconciliation = resources.memory().clone();
    let model_runtime = ModelRuntime::new(load_planner, resources, models, shared_metrics);
    let (pool, handles) = model_runtime.load_prepared_model(plan).await?;

    // Isolated workers do not run the parent HTTP/system monitor. Keep their
    // process-local authority current as provider arenas and KV allocations
    // change, using the same cadence as the parent sampler.
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(2));
        loop {
            interval.tick().await;
            for handle in &handles {
                let _ = handle.actual_memory();
            }
            if let Some(bytes) = super::memory::host::process_unreclaimable_bytes() {
                memory_for_reconciliation.observe_process_memory(bytes);
            }
        }
    });

    let mut schedulers = HashMap::new();
    schedulers.insert(
        config.model_id,
        pool as Arc<dyn ReplicaScheduler + Send + Sync>,
    );

    let server = IpcServer::new(&config.socket_path, schedulers, None);
    log::info!(
        "Worker process serving model {} via IPC socket {}",
        config.model_id,
        config.socket_path
    );
    server.run().await?;
    Ok(())
}

#[cfg(test)]
mod replica_device_tests {
    use super::*;
    use kapsl_hal::device::{Device, DeviceBackend};

    fn cuda(id: usize) -> Device {
        Device {
            id,
            name: format!("cuda-{id}"),
            backend: DeviceBackend::Cuda,
            memory_mb: 24_000,
            compute_units: 1,
            pci_bus_id: None,
            partition_id: None,
            driver_version: None,
            cuda_version: None,
            compute_capability: None,
            utilization_gpu_pct: None,
            temperature_c: None,
            supports_fp16: true,
            supports_int8: true,
        }
    }

    #[test]
    fn tensor_parallel_replicas_use_disjoint_device_groups_before_wrapping() {
        let devices = vec![cuda(0), cuda(1), cuda(2), cuda(3)];

        assert_eq!(select_replica_device_ids(&devices, 2, 0).unwrap(), [0, 1]);
        assert_eq!(select_replica_device_ids(&devices, 2, 1).unwrap(), [2, 3]);
        assert_eq!(select_replica_device_ids(&devices, 2, 2).unwrap(), [0, 1]);
        assert!(select_replica_device_ids(&devices, 5, 0)
            .unwrap_err()
            .contains("requires 5 CUDA devices"));
    }
}
