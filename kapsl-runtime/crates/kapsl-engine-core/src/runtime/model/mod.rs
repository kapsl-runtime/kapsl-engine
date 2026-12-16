//! Model planning, loading, lifecycle, registry, and scaling orchestration.

use crate::runtime::config::select_mesh_devices;
use crate::runtime::memory::{
    KvGrowthDemand, MemoryAdmission, MemoryAdmissionFailure, MemoryDomain, MemoryOwner,
    MemorySnapshot,
};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::load_plan::device_memory_bootstrap_plan;
use crate::runtime::model::load_plan::{ModelLoadOptions, ModelLoadPlan, ModelLoadPlanner};
use crate::runtime::resources::{CpuThreadBudget, ManagedPreflight, RuntimeResources};
use crate::DynError;
use kapsl_communication::ipc::IpcServer;
use kapsl_communication::transport::TransportServer;
use kapsl_core::{EngineKind, ModelInfo, ModelRegistry};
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
mod onnx_tuning;
mod pack_replica;
mod package_preflight;
mod reclaim;
mod replica;
pub mod request_profile;
mod scaling;
mod serving_backend;
mod serving_policy;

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
pub use onnx_tuning::OnnxRuntimeTuning;
pub use reclaim::*;
use replica::*;
use serving_backend::*;
pub use serving_policy::*;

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

/// CUDA devices for the ranks of one managed-server replica.
///
/// Replicas take disjoint groups of `rank_count` devices in order and wrap
/// around once the selection is used up.
fn select_managed_server_device_ids(
    devices: &[kapsl_hal::device::Device],
    rank_count: usize,
    replica_id: u32,
) -> Result<Vec<usize>, String> {
    if rank_count == 0 {
        return Err("a managed server replica needs at least one rank".to_string());
    }
    let cuda = devices
        .iter()
        .filter(|device| device.backend.to_string().eq_ignore_ascii_case("cuda"))
        .map(|device| device.id)
        .collect::<Vec<_>>();
    if cuda.len() < rank_count {
        return Err(format!(
            "a managed server replica with {rank_count} ranks requires {rank_count} CUDA devices, but selection produced {}",
            cuda.len()
        ));
    }
    let disjoint_groups = cuda.len() / rank_count;
    let group = usize::try_from(replica_id).unwrap_or(usize::MAX) % disjoint_groups;
    let start = group
        .checked_mul(rank_count)
        .ok_or_else(|| "managed server replica device-group index overflowed".to_string())?;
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
    pub(crate) fn has_in_place_kv_headroom(&self, model: &ModelInfo, base_model_id: u32) -> bool {
        serving_backend_strategy_for_device(&model.device)
            .is_some_and(|backend| backend.has_in_place_kv_headroom(&self.resources, base_model_id))
    }

    pub fn models(&self) -> &Arc<ModelManager> {
        &self.models
    }

    pub fn shared_metrics(&self) -> &kapsl_monitor::metrics::KapslMetrics {
        &self.shared_metrics
    }

    pub(crate) async fn reclaim_for_admission(
        &self,
        failure: &MemoryAdmissionFailure,
    ) -> AdmissionReclaim {
        reclaim_for_admission(failure, &self.models, &self.resources).await
    }

    pub(crate) async fn reclaim_for_kv_growth(
        &self,
        demand: &KvGrowthDemand,
    ) -> Vec<ReclaimOutcome> {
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
            match self.reclaim_for_admission(failure).await {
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
            let bootstrap = device_memory_bootstrap_plan(
                std::iter::once(&plan),
                self.device_info(),
                self.resources.backend_packs(),
            )?;
            self.resources.ensure_device_pools(&bootstrap)?;
            self.resources
                .attach_device_memory_metrics(self.shared_metrics.clone());
        }
        log::info!(
            "Current directory: {:?}",
            std::env::current_dir().unwrap_or_default()
        );

        let serving_pack = plan
            .pack_route()
            .map(|route| Arc::new(route.pack().clone()));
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

        let pool = ReplicaPool::new();
        pool.add_replica(0, scheduler);
        log::info!("✓ Scheduler started for Model ID {}\n", model_id);

        Ok((Arc::new(pool), swap_handles))
    }

    /// Reserve the aggregate managed-vLLM weight/workspace estimate before Kapsl
    /// performs any backend download or starts a backend child. The reservation is
    /// intentionally temporary: ordinary per-model load transactions repeat the
    /// admission after installation and retain the authoritative leases.
    ///
    /// Startup keeps the models that load, so unless `all_must_fit` a set that
    /// does not fit together is not refused here as long as one of the models
    /// fits alone. The per-model admissions then decide which ones load.
    ///
    /// No deployment exists yet, so the launch policy and the estimate come
    /// from `backend`.
    pub async fn preflight_managed_vllm_admission(
        &self,
        plans: &[(PathBuf, ModelLoadPlan)],
        all_must_fit: bool,
        backend: &dyn ManagedPreflight,
    ) -> Result<Option<MemoryAdmission>, DynError> {
        use kapsl_engine_api::MemoryReport;

        let mut report = MemoryReport::default();
        let mut domains = Vec::new();
        let mut per_model = Vec::new();
        for (_, plan) in plans.iter().filter(|(_, plan)| plan.uses_managed_vllm()) {
            backend.validate_launch_policy(&plan.loader.manifest)?;
            if plan.use_pipeline_backend {
                return Err("managed vLLM does not support pipeline topology".into());
            }
            let selection = select_mesh_devices(
                &plan.loader.manifest.hardware_requirements,
                self.device_info(),
            )
            .map_err(|error| {
                format!(
                    "Failed to select a CUDA device for preliminary admission of model {}: {error}",
                    plan.base_model_id
                )
            })?;
            let device_ids = select_managed_server_device_ids(
                &selection.devices,
                plan.worker_tp_degree,
                plan.replica_id,
            )?;
            let model_report = backend.memory_report(
                &plan.loader.manifest,
                &plan.model_file_path,
                &device_ids,
                plan.base_model_id,
                plan.replica_id,
            )?;
            let model_domains: Vec<_> = device_ids
                .iter()
                .map(|&device_id| MemoryDomain::Cuda { device_id })
                .collect();
            for domain in &model_domains {
                if !domains.contains(domain) {
                    domains.push(domain.clone());
                }
            }
            report
                .allocations
                .extend(model_report.allocations.iter().cloned());
            per_model.push((model_domains, model_report));
        }
        if report.allocations.is_empty() {
            return Ok(None);
        }

        let together = match self.admit_managed_vllm_preflight(&domains, &report).await {
            Ok(admission) => return Ok(Some(admission)),
            Err(error) => error,
        };
        if all_must_fit || per_model.len() < 2 {
            return Err(together);
        }
        let mut fitting = 0usize;
        for (model_domains, model_report) in &per_model {
            // Dropped at once: this only asks whether the model fits alone.
            if self
                .admit_managed_vllm_preflight(model_domains, model_report)
                .await
                .is_ok()
            {
                fitting += 1;
            }
        }
        if fitting == 0 {
            return Err(together);
        }
        log::warn!(
            "The {} managed vLLM models do not fit together ({together}). {fitting} of them fit alone, so each is admitted as it loads and one that does not fit is reported as failed",
            per_model.len()
        );
        Ok(None)
    }

    async fn admit_managed_vllm_preflight(
        &self,
        domains: &[MemoryDomain],
        report: &kapsl_engine_api::MemoryReport,
    ) -> Result<MemoryAdmission, DynError> {
        // One synthetic owner lets all startup models targeting the same device be
        // checked atomically under one device load lock. The admission is dropped
        // after backend installation, before real model IDs acquire their leases.
        let owner = MemoryOwner::new(u32::MAX, u32::MAX);
        let plan = self
            .resources
            .memory()
            .model_load_plan_with_report(domains, owner, 0, 0, report)?;
        self.resources.memory().check_cuda_load_sampling(&plan)?;
        let admission = self
            .resources
            .memory()
            // Managed vLLM takes nothing from the device pool.
            .begin_load(&plan, EngineKind::Native, false, None)
            .await
            .map_err(|error| {
                format!(
                    "preliminary managed-vLLM memory admission rejected before backend download: {error}"
                )
            })?;
        Ok(admission)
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
    let bootstrap = device_memory_bootstrap_plan(
        std::iter::once(&plan),
        load_planner.device_info(),
        backend_packs.as_ref(),
    )?;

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
mod managed_vllm_device_tests {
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
    fn managed_vllm_tp_replicas_use_disjoint_device_groups_before_wrapping() {
        let devices = vec![cuda(0), cuda(1), cuda(2), cuda(3)];

        assert_eq!(
            select_managed_server_device_ids(&devices, 2, 0).unwrap(),
            [0, 1]
        );
        assert_eq!(
            select_managed_server_device_ids(&devices, 2, 1).unwrap(),
            [2, 3]
        );
        assert_eq!(
            select_managed_server_device_ids(&devices, 2, 2).unwrap(),
            [0, 1]
        );
        assert!(select_managed_server_device_ids(&devices, 5, 0)
            .unwrap_err()
            .contains("requires 5 CUDA devices"));
    }
}
