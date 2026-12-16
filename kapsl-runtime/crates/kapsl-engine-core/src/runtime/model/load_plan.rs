use crate::runtime::config::validate_hardware_requirements;
use crate::runtime::config::{
    check_requested_device_usable, export_gguf_auto_sizing_hint, log_queue_policy_caveat,
    manifest_llm_pipeline_stages, pin_default_cuda_device, resolve_effective_topology_choice,
    resolve_isolate_process, resolve_isolate_process_strict, resolve_model_priority_weight,
    resolve_queue_overflow_policy, resolve_scheduler_tuning_for_framework, select_mesh_devices,
    EffectiveTopologyChoice,
};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::{DeviceMemoryBootstrapPlan, ElasticKvPolicy};
use crate::runtime::model::backend::IsolatedWorkerMemory;
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::select_replica_device_ids;
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::BackendPacks;
use crate::runtime::model::OnnxRuntimeTuning;
use crate::runtime::model::{
    inspect_serving_manifest, resolve_package_loader, resolve_serving_backend,
    validate_model_contract, validate_runtime_serving_backend, BackendRequest, PackRoute,
    PackRouteRefusal, PackRouting, ResolvedServingBackend, ServingBackendDecision,
    ServingBackendPolicy, ServingBackendSource, SettingOverride,
};
use crate::runtime::serving::{
    spawn_worker_process, start_worker_with_supervisor, wait_for_worker_ready_async, WorkerProcess,
};
use crate::DynError;
use kapsl_core::loader::Manifest;
use kapsl_core::{EngineKind, PackageLoader};
use kapsl_hal::device::DeviceInfo;
use kapsl_pack_manifest::{AcceleratorProfile, ExecutionMode};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Immutable runtime defaults injected into model-load planning.
///
/// CLI parsing is intentionally kept outside the planner. The composition root
/// translates CLI values into this domain configuration once, and every startup,
/// lifecycle, worker, and autoscaling path shares the same defaults.
#[derive(Clone, Debug)]
pub struct ModelLoadDefaults {
    pub batch_size: usize,
    pub scheduler_queue_size: usize,
    pub scheduler_max_micro_batch: usize,
    pub scheduler_queue_delay_ms: u64,
    pub options: ModelLoadOptions,
}

/// What a caller asks for one model load: its topology and, optionally, the
/// engine that serves it.
///
/// Most loads use [`ModelLoadDefaults::options`], while API-triggered loads can
/// inject explicit request-scoped options without rebuilding the planner. A
/// model keeps the options it was loaded with: idle reloads and scale-up
/// replicas plan with them again.
#[derive(Clone, Debug)]
pub struct ModelLoadOptions {
    pub(crate) topology: String,
    pub(crate) tp_degree: usize,
    /// The backend this load asks for, replacing the package's
    /// `metadata.serving.backend`: `auto`, or a backend by pack id or alias.
    /// `None` lets the package decide.
    pub(crate) serving_backend: Option<BackendRequest>,
    /// The operator's settings for the backend pack that serves this load,
    /// on top of the ones the package holds for it.
    pub(crate) pack_settings: Vec<SettingOverride>,
}

impl ModelLoadOptions {
    pub fn new(topology: impl Into<String>, tp_degree: usize) -> Self {
        Self {
            topology: topology.into(),
            tp_degree,
            serving_backend: None,
            pack_settings: Vec::new(),
        }
    }

    /// Ask for `backend` instead of the package's own serving backend.
    pub fn with_serving_backend(mut self, backend: Option<BackendRequest>) -> Self {
        self.serving_backend = backend;
        self
    }

    /// Override settings of the backend pack that serves the load. Only a
    /// load served by a backend pack chosen from the pack manifests takes
    /// them; any other load is refused.
    pub fn with_pack_settings(mut self, settings: Vec<SettingOverride>) -> Self {
        self.pack_settings = settings;
        self
    }

    /// Replace the options a request names and keep the others. Pack settings
    /// are kept one by one, but only for the same backend: what one backend's
    /// pack takes means nothing to another's.
    pub fn overridden_by(
        self,
        topology: Option<String>,
        tp_degree: Option<usize>,
        serving_backend: Option<BackendRequest>,
        pack_settings: Vec<SettingOverride>,
    ) -> Self {
        let same_backend = serving_backend.is_none() || serving_backend == self.serving_backend;
        let mut settings = self.pack_settings;
        settings
            .retain(|kept| same_backend && pack_settings.iter().all(|named| named.key != kept.key));
        settings.extend(pack_settings);
        Self {
            topology: topology.unwrap_or(self.topology),
            tp_degree: tp_degree.unwrap_or(self.tp_degree),
            serving_backend: serving_backend.or(self.serving_backend),
            pack_settings: settings,
        }
    }
}

/// Backend-specific tuning resolved after a package's engine kind is known.
///
/// Keeping this on [`ModelLoadPlan`] prevents ONNX settings from appearing in
/// backend-neutral load APIs. Additional backend families can add variants
/// without changing every caller.
#[derive(Clone, Debug, Default)]
pub enum BackendLoadTuning {
    #[default]
    None,
    Onnx(OnnxRuntimeTuning),
}

impl BackendLoadTuning {
    pub(crate) fn onnx(&self) -> Option<&OnnxRuntimeTuning> {
        match self {
            Self::Onnx(tuning) => Some(tuning),
            Self::None => None,
        }
    }
}

/// Injected source of backend-specific model tuning.
pub trait BackendTuningProvider: Send + Sync {
    fn resolve(&self, model_id: u32, engine_kind: EngineKind) -> BackendLoadTuning;
}

/// Plans model loads from immutable defaults and an injected tuning provider.
#[derive(Clone)]
pub struct ModelLoadPlanner {
    device_info: Arc<DeviceInfo>,
    defaults: ModelLoadDefaults,
    tuning_provider: Arc<dyn BackendTuningProvider>,
    /// The backend packs loads may be routed to. Without them every load
    /// stays on the routes of the serving policy.
    packs: Option<PackRouting>,
}

impl ModelLoadPlanner {
    pub fn new(
        device_info: Arc<DeviceInfo>,
        defaults: ModelLoadDefaults,
        tuning_provider: Arc<dyn BackendTuningProvider>,
    ) -> Self {
        Self {
            device_info,
            defaults,
            tuning_provider,
            packs: None,
        }
    }

    /// Route the loads that no route of the serving policy keeps to the
    /// backend packs of `packs`.
    pub fn with_pack_routing(mut self, packs: PackRouting) -> Self {
        self.packs = Some(packs);
        self
    }

    /// Returns the immutable hardware snapshot shared by every load plan.
    pub(crate) fn device_info(&self) -> &DeviceInfo {
        self.device_info.as_ref()
    }

    /// Options used by loads that do not request their own.
    pub(crate) fn default_load_options(&self) -> &ModelLoadOptions {
        &self.defaults.options
    }

    /// Creates an immutable plan, applying optional request-scoped options.
    pub fn prepare(
        &self,
        base_model_id: u32,
        runtime_model_id: u32,
        replica_id: u32,
        model_path: &Path,
        options: Option<&ModelLoadOptions>,
    ) -> Result<ModelLoadPlan, DynError> {
        build_model_load_plan(
            base_model_id,
            runtime_model_id,
            replica_id,
            model_path,
            self.device_info(),
            &self.defaults,
            options.unwrap_or(&self.defaults.options),
            self.tuning_provider.as_ref(),
            self.packs.as_ref(),
        )
    }
}

/// Immutable inputs derived once before any backend allocation starts.
/// Primary loads and scale-up replicas consume the same package, policy, and
/// topology decisions so those paths cannot silently drift apart.
pub struct ModelLoadPlan {
    pub(super) base_model_id: u32,
    pub(super) runtime_model_id: u32,
    pub(super) replica_id: u32,
    pub(super) absolute_path: PathBuf,
    pub(super) loader: PackageLoader,
    pub(super) model_file_path: PathBuf,
    /// The route of the serving policy that serves the load. Nothing reads
    /// it for a load a backend pack serves.
    pub(super) serving_backend: ServingBackendDecision,
    /// The backend pack that serves the load, for a load no route of the
    /// serving policy keeps.
    pub(super) pack: Option<PackRoute>,
    pub(super) batch_size: usize,
    pub(super) scheduler_queue_size: usize,
    pub(super) scheduler_max_micro_batch: usize,
    pub(super) scheduler_queue_delay_ms: u64,
    pub(super) queue_overflow_policy: kapsl_scheduler::QueueOverflowPolicy,
    pub(super) priority_weight: u32,
    pub(super) mesh_topology: kapsl_hal::device_mesh::MeshTopology,
    pub(super) worker_topology: &'static str,
    pub(super) worker_tp_degree: usize,
    pub(super) use_pipeline_backend: bool,
    pub(super) backend_tuning: BackendLoadTuning,
    #[cfg(feature = "gpu-device-pool")]
    pub(super) onnx_peak_concurrency: usize,
    pub(super) isolate_process: bool,
    pub(super) isolate_strict: bool,
}

impl ModelLoadPlan {
    pub fn base_model_id(&self) -> u32 {
        self.base_model_id
    }

    pub fn manifest(&self) -> &Manifest {
        &self.loader.manifest
    }

    /// The backend pack that serves this load, when one does.
    pub fn pack_route(&self) -> Option<&PackRoute> {
        self.pack.as_ref()
    }

    /// Whether the load is on a managed backend pack that takes its KV
    /// memory from the engine, so the runtime has to run a KV control plane
    /// for it.
    pub fn uses_managed_pack_kv(&self) -> bool {
        self.pack.as_ref().is_some_and(|route| {
            let pack = route.pack();
            pack.execution_mode == ExecutionMode::Managed && pack.capabilities.kv_participation
        })
    }

    /// Whether placement runs this model on the CPU provider. A managed
    /// server never does: it sizes its own threads. Neither does a managed
    /// pack, and a native pack does when it is built for the CPU.
    pub(crate) fn selects_cpu_provider(&self, device_info: &DeviceInfo) -> bool {
        if let Some(route) = &self.pack {
            let pack = route.pack();
            return pack.execution_mode == ExecutionMode::Native
                && pack.accelerator_profile == AcceleratorProfile::Cpu;
        }
        select_mesh_devices(&self.loader.manifest.hardware_requirements, device_info)
            .is_ok_and(|selection| selection.logical_provider == "cpu")
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_model_load_plan(
    base_model_id: u32,
    runtime_model_id: u32,
    replica_id: u32,
    model_path: &Path,
    device_info: &DeviceInfo,
    defaults: &ModelLoadDefaults,
    options: &ModelLoadOptions,
    tuning_provider: &dyn BackendTuningProvider,
    packs: Option<&PackRouting>,
) -> Result<ModelLoadPlan, Box<dyn std::error::Error + Send + Sync>> {
    let absolute_path = model_path.canonicalize().map_err(|error| {
        format!(
            "Invalid model path {:?}: {} (CWD: {:?})",
            model_path,
            error,
            std::env::current_dir().unwrap_or_default()
        )
    })?;
    let policy_manifest = inspect_serving_manifest(&absolute_path).map_err(|error| {
        format!(
            "Failed to inspect serving backend policy for model {} replica {}: {}",
            base_model_id, replica_id, error
        )
    })?;
    let replica = format!("model {base_model_id} replica {replica_id}");
    let preflight_backend = resolve_load_backend(&policy_manifest, options, packs, &replica)?;
    let mut loader = resolve_package_loader(&absolute_path, base_model_id)?;
    // Deny a request for a CUDA device this process cannot use (hidden by
    // `CUDA_VISIBLE_DEVICES`, or not matched to a CUDA ordinal) here, before any
    // backend, pack download or memory lease. The typed error is not a memory
    // denial, so the arbiter never evicts models trying to make it fit.
    check_requested_device_usable(
        &loader.manifest.hardware_requirements,
        device_info,
        kapsl_hal::cuda_ordinal::installed().as_deref(),
    )?;
    // Default placement: one visible GPU by available room, not a replica on
    // each. A pack built for the CPU takes no GPU.
    if !preflight_backend.runs_on_cpu_pack() {
        pin_default_cuda_device(
            &mut loader.manifest.hardware_requirements,
            device_info,
            kapsl_hal::cuda_ordinal::installed().as_deref(),
            base_model_id,
        );
    }
    let model_file_path = loader.get_model_path();
    let LoadBackend {
        serving_backend,
        pack,
    } = resolve_load_backend(
        &loader.manifest,
        options,
        packs,
        &format!("{replica} after package load"),
    )?;
    let same_pack = match (&pack, &preflight_backend.pack) {
        (Some(pack), Some(preflight)) => pack.same_pack_and_settings(preflight),
        (None, None) => true,
        _ => false,
    };
    if serving_backend != preflight_backend.serving_backend || !same_pack {
        return Err(format!(
            "Serving backend policy for model {} replica {} changed while the package was loading; refusing a time-of-check/time-of-use mismatch",
            base_model_id, replica_id
        )
        .into());
    }
    let queue_overflow_policy = resolve_queue_overflow_policy(&loader.manifest);
    log_queue_policy_caveat(queue_overflow_policy);
    let (scheduler_max_micro_batch, scheduler_queue_delay_ms) =
        resolve_scheduler_tuning_for_framework(
            &loader.manifest,
            defaults.scheduler_max_micro_batch,
            defaults.scheduler_queue_delay_ms,
        );
    let priority_weight = resolve_model_priority_weight(&loader.manifest, base_model_id);
    let pipeline_stages = manifest_llm_pipeline_stages(&loader.manifest);
    let requested_topology = options.topology.trim().to_ascii_lowercase();
    let managed_pack_topology = match &pack {
        Some(route) if route.pack().execution_mode == ExecutionMode::Managed => {
            managed_pack_topology(route, &requested_topology, options.tp_degree)?
        }
        _ => None,
    };
    let topology_choice = managed_pack_topology.unwrap_or_else(|| {
        resolve_effective_topology_choice(
            &loader.manifest,
            &options.topology,
            options.tp_degree,
            pipeline_stages.as_deref(),
        )
    });
    let EffectiveTopologyChoice {
        mesh_topology,
        worker_topology,
        worker_tp_degree,
        use_pipeline_backend,
    } = topology_choice;
    validate_hardware_requirements(&loader.manifest.hardware_requirements, device_info).map_err(
        |error| {
            format!(
                "Requirements validation failed for model {} replica {}: {}",
                base_model_id, replica_id, error
            )
        },
    )?;
    export_gguf_auto_sizing_hint(
        &loader.manifest,
        defaults.batch_size,
        Some(model_file_path.as_path()),
    );
    let engine_kind = EngineKind::resolve(&loader.manifest);
    // The tuning is for the backends of the serving policy. A pack takes its
    // settings from the package.
    let backend_tuning = match pack {
        Some(_) => BackendLoadTuning::None,
        None => tuning_provider.resolve(base_model_id, engine_kind),
    };

    Ok(ModelLoadPlan {
        base_model_id,
        runtime_model_id,
        replica_id,
        absolute_path,
        model_file_path,
        serving_backend,
        pack,
        batch_size: defaults.batch_size,
        scheduler_queue_size: defaults.scheduler_queue_size,
        scheduler_max_micro_batch,
        scheduler_queue_delay_ms,
        queue_overflow_policy,
        priority_weight,
        mesh_topology,
        worker_topology,
        worker_tp_degree,
        use_pipeline_backend,
        backend_tuning: backend_tuning.clone(),
        #[cfg(feature = "gpu-device-pool")]
        onnx_peak_concurrency: onnx_peak_sessions(engine_kind, &backend_tuning),
        isolate_process: resolve_isolate_process(&loader.manifest),
        isolate_strict: resolve_isolate_process_strict(&loader.manifest),
        loader,
    })
}

/// What serves one load.
struct LoadBackend {
    serving_backend: ServingBackendDecision,
    pack: Option<PackRoute>,
}

impl LoadBackend {
    fn runs_on_cpu_pack(&self) -> bool {
        self.pack
            .as_ref()
            .is_some_and(|route| route.pack().accelerator_profile == AcceleratorProfile::Cpu)
    }
}

/// Decide what serves the model of `manifest`: a backend pack, for a load
/// that no route of the serving policy keeps, or else one of those routes.
/// `replica` names the load in the refusal.
fn resolve_load_backend(
    manifest: &Manifest,
    options: &ModelLoadOptions,
    packs: Option<&PackRouting>,
    replica: &str,
) -> Result<LoadBackend, String> {
    let contract_rejected = |error: String| format!("Model contract rejected {replica}: {error}");
    let policy_rejected =
        |error: String| format!("Serving backend policy rejected {replica}: {error}");

    let requested = options.serving_backend.as_ref();
    if let Some(routed) =
        packs.and_then(|packs| packs.route_load(manifest, requested, &options.pack_settings))
    {
        return match routed {
            Ok(route) => Ok(LoadBackend {
                serving_backend: ServingBackendDecision {
                    requested: None,
                    source: ServingBackendSource::Package,
                    selected: ResolvedServingBackend::Builtin,
                    reason: "served by a backend pack",
                },
                pack: Some(route),
            }),
            Err(PackRouteRefusal::Contract(error)) => Err(contract_rejected(error)),
            Err(PackRouteRefusal::Selection(error)) => {
                Err(format!("Backend selection rejected {replica}: {error}"))
            }
        };
    }

    // What is left is a load for one of the serving policy's routes.
    let requested = match requested {
        Some(request) => Some(ServingBackendPolicy::of_request(request).ok_or_else(|| {
            policy_rejected(format!(
                "the requested serving backend `{request}` is served by a backend pack, and \
                 this engine has no pack index to choose one from"
            ))
        })?),
        None => None,
    };
    if let Some(setting) = options.pack_settings.first() {
        return Err(format!(
            "Pack settings rejected {replica}: `{}` was given as a pack setting, but this load \
             is not served by a backend pack that takes settings",
            setting.key
        ));
    }
    validate_model_contract(manifest).map_err(contract_rejected)?;
    let serving_backend = resolve_serving_backend(manifest, requested).map_err(policy_rejected)?;
    validate_runtime_serving_backend(manifest, serving_backend).map_err(policy_rejected)?;
    Ok(LoadBackend {
        serving_backend,
        pack: None,
    })
}

/// Sessions an ONNX model has busy at peak: the load tuning's concurrency hint,
/// one for a generative model or no tuning. Sizes the arena peak plan, both for
/// an in-process load and for the parent's lease on an isolated worker (the
/// worker gets the same tuning, so it opens the same number of sessions).
pub(crate) fn onnx_peak_sessions(engine_kind: EngineKind, tuning: &BackendLoadTuning) -> usize {
    match tuning {
        BackendLoadTuning::Onnx(_) if engine_kind.is_onnx_generate() => 1,
        BackendLoadTuning::Onnx(tuning) => {
            tuning.peak_concurrency_hint.unwrap_or(1).max(1) as usize
        }
        BackendLoadTuning::None => 1,
    }
}

/// Startup models that placement runs on the CPU provider. Each starts as one
/// replica, so this is the number of CPU replicas the thread budget is split
/// between.
pub fn count_cpu_startup_replicas<'a>(
    plans: impl IntoIterator<Item = &'a ModelLoadPlan>,
    device_info: &DeviceInfo,
) -> usize {
    plans
        .into_iter()
        .filter(|plan| plan.selects_cpu_provider(device_info))
        .count()
}

#[cfg(feature = "gpu-device-pool")]
pub fn device_memory_bootstrap_plan<'a>(
    plans: impl IntoIterator<Item = &'a ModelLoadPlan>,
    device_info: &DeviceInfo,
    backend_packs: &dyn BackendPacks,
) -> Result<DeviceMemoryBootstrapPlan, String> {
    let mut bootstrap = DeviceMemoryBootstrapPlan::default();
    for plan in plans {
        if let Some(route) = &plan.pack {
            plan_pack_device_demand(&mut bootstrap, plan, route, device_info)?;
            continue;
        }
        let selection =
            select_mesh_devices(&plan.loader.manifest.hardware_requirements, device_info)?;
        let cuda_device_ids: Vec<_> = selection
            .devices
            .iter()
            .filter(|device| device.backend.to_string().eq_ignore_ascii_case("cuda"))
            .map(|device| device.id)
            .collect();
        if cuda_device_ids.is_empty() {
            continue;
        }
        if plan.isolate_process {
            // Do not let a new implicit parent allocation starve the child
            // before it loads. Non-strict fallback remains safe: it loads
            // in-process without a runtime-owned pool if worker startup fails.
            for &device_id in &cuda_device_ids {
                bootstrap.mark_isolated_worker(device_id);
            }
            continue;
        }

        let kind = EngineKind::resolve(&plan.loader.manifest);
        let onnx_pool_opt_in = onnx_cuda_pool_opt_in();
        let signed_accelerator_pack = kind.uses_onnx_session()
            && backend_packs.onnx_uses_accelerator_pack(&plan.loader.manifest, device_info);
        let own_kv_pool = llama_cpp_kv_is_elastic(kind, &plan.loader.manifest);
        let wants_pool = plan_pool_route(
            &mut bootstrap,
            &cuda_device_ids,
            !own_kv_pool && route_uses_shared_pool(kind, onnx_pool_opt_in, signed_accelerator_pack),
        );

        if kind.uses_onnx_session() {
            let model_bytes = std::fs::metadata(&plan.model_file_path)
                .map_err(|error| {
                    format!(
                        "stat ONNX model {}: {error}",
                        plan.model_file_path.display()
                    )
                })?
                .len() as usize;
            let per_device_model_bytes = if plan.use_pipeline_backend {
                model_bytes.saturating_add(cuda_device_ids.len().saturating_sub(1))
                    / cuda_device_ids.len().max(1)
            } else {
                model_bytes
            };
            plan_onnx_device_demand(
                &mut bootstrap,
                &cuda_device_ids,
                wants_pool,
                per_device_model_bytes,
                plan.onnx_peak_concurrency,
                (plan.base_model_id, plan.replica_id),
            );
            continue;
        }

        // Native CUDA allocates weights and execution scratch from the runtime
        // pool. A swap uploads the replacement before dropping the active
        // weights, so automatic sizing must include the two-copy peak rather
        // than falling back to the generic 512 MiB demand floor.
        if kind == EngineKind::Native && wants_pool {
            let weight_bytes = planned_external_weight_bytes(kind, &plan.model_file_path)?;
            let pooled_bytes = planned_native_pool_bytes(weight_bytes);
            for &device_id in &cuda_device_ids {
                bootstrap.add_pooled_allocation(
                    device_id,
                    format!(
                        "bootstrap-native:{}:{}:{}",
                        plan.base_model_id, plan.replica_id, device_id
                    ),
                    pooled_bytes,
                );
            }
            continue;
        }

        let bytes = planned_external_weight_bytes(kind, &plan.model_file_path)?;
        if bytes == 0 {
            continue;
        }
        for &device_id in &cuda_device_ids {
            // Every GGUF model runs on llama.cpp, so it shares weights by path.
            let allocation_id = if kind.is_gguf() {
                // llama.cpp shares immutable weights by canonical model path.
                format!("bootstrap-gguf:{}", plan.model_file_path.display())
            } else {
                // Native backends currently allocate one weight copy per engine.
                format!(
                    "bootstrap-{}:{}:{}:{}",
                    kind.label(),
                    plan.base_model_id,
                    plan.replica_id,
                    device_id
                )
            };
            bootstrap.add_external_allocation(device_id, allocation_id, bytes);
            // GGUF/native execution scratch is not served by the KV pool.
            // Reserve a backend-specific load/context workspace estimate so
            // automatic pool sizing cannot consume that headroom first.
            let scratch_bytes = (bytes / 8).max(256 * 1024 * 1024);
            bootstrap.add_external_allocation(
                device_id,
                format!(
                    "bootstrap-scratch:{}:{}:{}",
                    plan.base_model_id, plan.replica_id, device_id
                ),
                scratch_bytes,
            );
        }
    }
    Ok(bootstrap)
}

/// The topology a managed pack's server takes from the placement request as
/// given: a tensor-parallel request runs its ranks on that many devices, up
/// to the pack's `limits.tensor_parallel`. `None` leaves the choice to the
/// generic resolution.
fn managed_pack_topology(
    route: &PackRoute,
    requested_topology: &str,
    tp_degree: usize,
) -> Result<Option<EffectiveTopologyChoice>, String> {
    if !matches!(requested_topology, "tensor-parallel" | "tensor_parallel") {
        return Ok(None);
    }
    let degree = tp_degree.max(1);
    let most = route
        .pack()
        .limits
        .and_then(|limits| limits.tensor_parallel)
        .map(|most| u64::from(most.get()));
    if let Some(most) = most.filter(|most| degree as u64 > *most) {
        return Err(format!(
            "backend pack {} runs at most {most} tensor-parallel rank(s), and {degree} were \
             requested",
            route.pack_name()
        ));
    }
    Ok(Some(EffectiveTopologyChoice {
        mesh_topology: kapsl_hal::device_mesh::MeshTopology::TensorParallel {
            degree,
            mesh_shape: (1, degree),
        },
        worker_topology: "tensor-parallel",
        worker_tp_degree: degree,
        use_pipeline_backend: false,
    }))
}

/// The device-pool demand of a load on a backend pack. A pack that draws
/// from the pool needs it on the device its replica is placed on: its fixed
/// accelerator bytes, the model's weights and their workspace, as the
/// pack's manifest estimates them. Any other pack takes nothing from it.
#[cfg(feature = "gpu-device-pool")]
fn plan_pack_device_demand(
    bootstrap: &mut DeviceMemoryBootstrapPlan,
    plan: &ModelLoadPlan,
    route: &PackRoute,
    device_info: &DeviceInfo,
) -> Result<(), String> {
    let pack = route.pack();
    if !super::pack_replica::takes_device_pool(pack) {
        return Ok(());
    }
    let selection = select_mesh_devices(&plan.loader.manifest.hardware_requirements, device_info)?;
    let Ok(device_ids) = select_replica_device_ids(&selection.devices, 1, plan.replica_id) else {
        // No CUDA device to place on: the load itself says why.
        return Ok(());
    };
    let model_bytes = std::fs::metadata(&plan.model_file_path)
        .map_err(|error| format!("stat model {}: {error}", plan.model_file_path.display()))?
        .len();
    let bytes = pack_device_demand_bytes(&pack.memory, model_bytes);
    for device_id in device_ids {
        bootstrap.mark_pool_consumer(device_id);
        bootstrap.add_pooled_allocation(
            device_id,
            format!(
                "bootstrap-pack:{}:{}:{}:{device_id}",
                pack.backend, plan.base_model_id, plan.replica_id
            ),
            usize::try_from(bytes).unwrap_or(usize::MAX),
        );
    }
    Ok(())
}

/// The device bytes a pack's manifest estimates for a model of
/// `model_bytes`: its fixed accelerator bytes, the weights, and the
/// workspace for them, at least the pack's minimum.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub(crate) fn pack_device_demand_bytes(
    memory: &kapsl_pack_manifest::MemoryEstimate,
    model_bytes: u64,
) -> u64 {
    let workspace = u64::try_from(
        u128::from(model_bytes) * u128::from(memory.workspace_weight_ppm.unwrap_or(0)) / 1_000_000,
    )
    .unwrap_or(u64::MAX)
    .max(memory.minimum_workspace_bytes.unwrap_or(0));
    memory
        .accelerator_bytes
        .unwrap_or(0)
        .saturating_add(model_bytes)
        .saturating_add(workspace)
}

/// Mark the model's devices as pool consumers when its route allocates from
/// the runtime pool: automatic mode then provisions one there (and only there).
#[cfg(feature = "gpu-device-pool")]
fn plan_pool_route(
    bootstrap: &mut DeviceMemoryBootstrapPlan,
    cuda_device_ids: &[usize],
    uses_pool: bool,
) -> bool {
    if uses_pool {
        for &device_id in cuda_device_ids {
            bootstrap.mark_pool_consumer(device_id);
        }
    }
    uses_pool
}

/// Plan one ONNX model's device memory for automatic pool sizing.
///
/// On ORT's own arena it is external demand sized to its peak under load.
/// When its allocations come from the runtime pool (the pool opt-in, or a
/// signed native accelerator pack's governed allocator), weights plus
/// per-session arenas/workspaces are pooled demand, sized explicitly:
/// serialized model bytes alone are not a peak device-memory plan.
#[cfg(feature = "gpu-device-pool")]
fn plan_onnx_device_demand(
    bootstrap: &mut DeviceMemoryBootstrapPlan,
    cuda_device_ids: &[usize],
    pooled: bool,
    per_device_model_bytes: usize,
    sessions: usize,
    (model_id, replica_id): (u32, u32),
) {
    if !pooled {
        let peak = onnx_arena_peak_bytes(per_device_model_bytes, sessions);
        for &device_id in cuda_device_ids {
            bootstrap.add_external_allocation(
                device_id,
                format!("bootstrap-onnx-arena:{model_id}:{replica_id}:{device_id}"),
                peak,
            );
        }
        return;
    }
    let workspace_per_session = (per_device_model_bytes / 2).max(256 * 1024 * 1024);
    let pooled_bytes = per_device_model_bytes
        .saturating_add(workspace_per_session)
        .saturating_mul(sessions);
    for &device_id in cuda_device_ids {
        bootstrap.add_pooled_allocation(
            device_id,
            format!("bootstrap-onnx:{model_id}:{replica_id}:{device_id}"),
            pooled_bytes,
        );
    }
}

/// Opt-in that puts ONNX CUDA sessions back on the shared Kapsl GPU pool.
///
/// By default ONNX models use ORT's own per-session arenas: run 5 and run 6
/// showed CUDA 700 (illegal memory access) and hangs when concurrent ONNX
/// sessions drew from the pool, and none with the pool off. GGUF and native
/// models keep the pool either way.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub(crate) const ONNX_CUDA_POOL_ENV: &str = "KAPSL_ONNX_CUDA_POOL";

#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub(crate) fn onnx_cuda_pool_opt_in() -> bool {
    std::env::var(ONNX_CUDA_POOL_ENV)
        .map(|value| matches!(value.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
        .unwrap_or(false)
}

/// Whether `kind` draws its device memory from the shared pool. A GGUF
/// generation model on the signed llama.cpp pack keeps its KV there.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub(crate) fn kind_uses_shared_pool(kind: EngineKind, onnx_pool_opt_in: bool) -> bool {
    if kind.uses_onnx_session() {
        return onnx_pool_opt_in;
    }
    // Pooled GGUF tasks run on plain llama.cpp buffers with no shared-pool
    // participation.
    kind.is_gguf_generate()
}

/// Whether a GGUF model on the signed llama.cpp pack keeps its KV, and the
/// table that maps it, in its own elastic pool
/// (`metadata.serving.llama_cpp.live_resize`). Such a model takes nothing from
/// the device pool, so automatic mode must not provision one for it: the pool
/// is one fixed allocation, and its growth room would sit unused. A setting
/// that does not parse counts as off here; the load itself refuses it.
#[cfg(feature = "gpu-device-pool")]
pub(crate) fn llama_cpp_kv_is_elastic(kind: EngineKind, manifest: &Manifest) -> bool {
    kind.is_gguf_generate()
        && matches!(
            ElasticKvPolicy::from_manifest(manifest, ResolvedServingBackend::LlamaCpp.as_str()),
            Ok(Some(_))
        )
}

/// Whether the route a model loads on draws its device memory from the runtime
/// pool, so automatic mode must provision one on its devices.
/// `signed_accelerator_pack` says an ONNX model resolves to a signed native
/// accelerator pack: such a pack must use the governed device allocator
/// (`BackendManager` rejects one that does not), which allocates from the
/// runtime-owned pool and refuses to start without it.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub(crate) fn route_uses_shared_pool(
    kind: EngineKind,
    onnx_pool_opt_in: bool,
    signed_accelerator_pack: bool,
) -> bool {
    kind_uses_shared_pool(kind, onnx_pool_opt_in)
        || (kind.uses_onnx_session() && signed_accelerator_pack)
}

/// Whether an engine's CUDA claim is ORT's own arena, which the memory
/// authority holds at its peak plan and observed high-water mark rather than
/// following the arena down to its idle size (a second model must not be
/// admitted against memory the first reclaims under load).
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub(crate) fn onnx_arena_claims_held(kind: EngineKind) -> bool {
    arena_claims_held(kind, onnx_cuda_pool_opt_in())
}

#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub(crate) fn arena_claims_held(kind: EngineKind, onnx_pool_opt_in: bool) -> bool {
    // Only the opt-in puts an ONNX session on the shared pool.
    kind.uses_onnx_session() && !onnx_pool_opt_in
}

/// Per-session workspace an ONNX CUDA session reaches under concurrent load
/// with ORT's own arena: `max(0.9 x model, 384 MiB)`. The ledger rows measured
/// in runs 5 and 6 (4 sessions all busy) were: YOLOX-nano 130,023,424 B,
/// ResNet-50 1,761,607,680 B, ZFNet-512 2,437,110,191 B, BERT-base
/// 2,810,119,568 B. Beyond the weights that is 29, 337, 255 and 267 MB per
/// session, which is driven by activations and cuDNN workspaces, not file
/// size, so a floor (set by ResNet-50) and a share of the model cover them.
pub(crate) const ONNX_ARENA_WORKSPACE_FLOOR_BYTES: usize = 384 * 1024 * 1024;

pub(crate) fn onnx_arena_workspace_per_session_bytes(model_bytes: usize) -> usize {
    (model_bytes.saturating_mul(9) / 10).max(ONNX_ARENA_WORKSPACE_FLOOR_BYTES)
}

/// Device bytes an ONNX CUDA model on ORT's own arena can reach with every
/// session busy: weights and workspace per session. Admission reserves this,
/// not the load-time figure (ResNet-50 loads at 950 MB and reaches 1758 MB).
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub fn onnx_arena_peak_bytes(model_bytes: usize, sessions: usize) -> usize {
    model_bytes
        .saturating_add(onnx_arena_workspace_per_session_bytes(model_bytes))
        .saturating_mul(sessions.max(1))
}

/// Raise an ONNX backend's CUDA workspace claim to the arena peak.
///
/// The backend plans weights for every session but one workspace of
/// `max(model / 4, 64 MiB)`. Applies only to the backend-managed CUDA claims of
/// a session pool (weights at least one model copy), where sessions are the
/// weights divided by the model size; anything else is left as planned.
pub(crate) fn raise_onnx_arena_claims_to_peak(
    report: &mut kapsl_engine_api::MemoryReport,
    model_bytes: usize,
) {
    use kapsl_engine_api::{MemoryAllocationClass, MemoryAllocationSource, MemoryDomain};
    if model_bytes == 0 {
        return;
    }
    let weights = report.allocations.iter().find(|allocation| {
        matches!(allocation.domain, MemoryDomain::Cuda { .. })
            && allocation.class == MemoryAllocationClass::PersistentWeights
            && allocation.source == MemoryAllocationSource::BackendManaged
    });
    let Some(weights) = weights else { return };
    if weights.bytes < model_bytes {
        return;
    }
    let sessions = weights.bytes / model_bytes;
    let domain = weights.domain.clone();
    let peak_workspace =
        onnx_arena_workspace_per_session_bytes(model_bytes).saturating_mul(sessions.max(1));
    for allocation in report.allocations.iter_mut() {
        if allocation.domain == domain
            && allocation.class == MemoryAllocationClass::TransientWorkspace
            && allocation.source == MemoryAllocationSource::BackendManaged
        {
            allocation.bytes = allocation.bytes.max(peak_workspace);
        }
    }
}

#[cfg(feature = "gpu-device-pool")]
fn planned_native_pool_bytes(weight_bytes: usize) -> usize {
    let scratch_bytes = (weight_bytes / 8).max(256 * 1024 * 1024);
    weight_bytes.saturating_mul(2).saturating_add(scratch_bytes)
}

#[cfg(feature = "gpu-device-pool")]
fn planned_external_weight_bytes(kind: EngineKind, model_path: &Path) -> Result<usize, String> {
    if kind == EngineKind::Native {
        // Mirror NativeBackend::planned_weight_bytes: a manifest may point at
        // one shard, but the backend loads every sibling safetensors shard.
        let model_dir = if model_path.is_dir() {
            model_path
        } else {
            model_path.parent().unwrap_or(model_path)
        };
        let mut bytes = 0usize;
        for entry in std::fs::read_dir(model_dir)
            .map_err(|error| format!("read model directory {}: {error}", model_dir.display()))?
        {
            let entry = entry.map_err(|error| {
                format!("read model entry under {}: {error}", model_dir.display())
            })?;
            if entry.path().extension().and_then(|value| value.to_str()) == Some("safetensors") {
                bytes = bytes.saturating_add(
                    entry
                        .metadata()
                        .map_err(|error| {
                            format!("stat model shard {}: {error}", entry.path().display())
                        })?
                        .len() as usize,
                );
            }
        }
        return Ok(bytes);
    }

    let bytes = std::fs::metadata(model_path)
        .map_err(|error| format!("stat model {}: {error}", model_path.display()))?
        .len() as usize;
    Ok(bytes)
}

/// Spawn the isolated worker, if the plan asks for one. `memory` is the
/// parent's reservation for it (see [`reserve_isolated_worker_memory`]): it is
/// tied to the worker's life, and dropped here when no worker is kept.
/// `offline` is the parent's backend-pack setting, which the worker inherits.
pub(super) async fn start_isolated_worker(
    plan: &ModelLoadPlan,
    memory: Option<IsolatedWorkerMemory>,
    offline: bool,
) -> Result<Option<Arc<WorkerProcess>>, Box<dyn std::error::Error + Send + Sync>> {
    if !plan.isolate_process {
        return Ok(None);
    }

    log::info!(
        "✓ Process isolation enabled for Model ID {} replica #{} (strict={})",
        plan.base_model_id,
        plan.replica_id,
        plan.isolate_strict
    );
    match spawn_worker_process(
        plan.runtime_model_id,
        &plan.absolute_path,
        plan.batch_size,
        plan.scheduler_queue_size,
        plan.scheduler_max_micro_batch,
        plan.scheduler_queue_delay_ms,
        plan.worker_topology,
        plan.worker_tp_degree,
        plan.serving_backend.load_request(),
        plan.backend_tuning.onnx(),
        offline,
    ) {
        Ok(worker) => {
            let worker = Arc::new(worker);
            if let Some(memory) = memory {
                worker.attach_memory_guard(Box::new(memory));
            }
            match wait_for_worker_ready_async(worker.as_ref(), Duration::from_secs(30)).await {
                Ok(()) => Ok(Some(start_worker_with_supervisor(worker))),
                Err(error) => {
                    worker.kill();
                    if plan.isolate_strict {
                        Err(format!(
                            "Model {} replica {} requires process isolation but the worker was not ready: {}",
                            plan.base_model_id, plan.replica_id, error
                        )
                        .into())
                    } else {
                        log::warn!(
                            "Model {} replica {} requested process isolation, but worker was not ready; falling back to in-process load (ISOLATION GUARANTEE DROPPED): {}",
                            plan.base_model_id,
                            plan.replica_id,
                            error
                        );
                        Ok(None)
                    }
                }
            }
        }
        Err(error) if plan.isolate_strict => Err(format!(
            "Model {} replica {} requires process isolation but the worker failed to spawn: {}",
            plan.base_model_id, plan.replica_id, error
        )
        .into()),
        Err(error) => {
            log::warn!(
                "Model {} replica {} requested process isolation, but worker spawn failed; falling back to in-process load (ISOLATION GUARANTEE DROPPED): {}",
                plan.base_model_id,
                plan.replica_id,
                error
            );
            Ok(None)
        }
    }
}

#[cfg(all(test, feature = "gpu-device-pool"))]
mod device_memory_plan_tests {
    use super::*;

    fn scratch_dir(name: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("kapsl-{name}-{}-{nonce}", std::process::id()))
    }

    #[test]
    fn bootstrap_weight_estimate_uses_the_gguf_file_size() {
        let root = scratch_dir("gguf-bootstrap-plan");
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("model.gguf");
        std::fs::write(&model, vec![0u8; 4096]).unwrap();

        let bytes = planned_external_weight_bytes(EngineKind::GgufGenerate, &model).unwrap();
        assert_eq!(bytes, 4096);

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn native_directory_estimate_sums_only_safetensor_shards() {
        let root = scratch_dir("native-bootstrap-plan");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("model-1.safetensors"), vec![0u8; 100]).unwrap();
        std::fs::write(root.join("model-2.safetensors"), vec![0u8; 250]).unwrap();
        std::fs::write(root.join("tokenizer.json"), vec![0u8; 999]).unwrap();

        assert_eq!(
            planned_external_weight_bytes(EngineKind::Native, &root).unwrap(),
            350
        );
        assert_eq!(
            planned_external_weight_bytes(EngineKind::Native, &root.join("model-1.safetensors"))
                .unwrap(),
            350,
            "a manifest pointing at one shard must account every sibling shard"
        );

        std::fs::remove_dir_all(root).unwrap();
    }

    const ONNX_KINDS: [EngineKind; 5] = [
        EngineKind::OnnxForward,
        EngineKind::OnnxDetect,
        EngineKind::OnnxClassify,
        EngineKind::OnnxEmbed,
        EngineKind::OnnxGenerate,
    ];

    #[test]
    fn signed_onnx_accelerator_packs_use_the_pool_by_default() {
        for kind in ONNX_KINDS {
            assert!(
                route_uses_shared_pool(kind, false, true),
                "{kind:?} signed GPU pack"
            );
            assert!(
                !route_uses_shared_pool(kind, false, false),
                "{kind:?} CPU pack keeps its own arena"
            );
            assert!(
                route_uses_shared_pool(kind, true, false),
                "{kind:?} opted in"
            );
        }
        // The signed ONNX route says nothing about GGUF or native models.
        for kind in [EngineKind::GgufGenerate, EngineKind::Native] {
            assert_eq!(
                route_uses_shared_pool(kind, false, true),
                kind_uses_shared_pool(kind, false),
                "{kind:?}"
            );
        }
    }

    /// The v0.3.0 qualification's default ONNX-only starts (signed onnx/cuda12
    /// and onnx/tensorrt10, no explicit pool mode) got no pool, and the pack
    /// refused to start without one.
    #[cfg(feature = "gpu-device-pool")]
    #[test]
    fn a_default_onnx_only_start_on_signed_gpu_packs_plans_a_pool_that_holds_it() {
        const MIB: usize = 1024 * 1024;
        let resnet = 102_576_593;
        let mut bootstrap = DeviceMemoryBootstrapPlan::default();
        let pooled = plan_pool_route(
            &mut bootstrap,
            &[0],
            route_uses_shared_pool(EngineKind::OnnxClassify, false, true),
        );
        plan_onnx_device_demand(&mut bootstrap, &[0], pooled, resnet, 1, (0, 0));
        let (minimum_pooled, external) = bootstrap
            .implicit_pool_demand(0)
            .expect("automatic mode provisions a pool for the governed allocator");
        assert_eq!(minimum_pooled, resnet + 256 * MIB);
        assert_eq!(external, 0, "the pool holds it; no ORT arena outside it");

        // A route on ORT's own arena: external, no pool.
        let mut bootstrap = DeviceMemoryBootstrapPlan::default();
        let pooled = plan_pool_route(
            &mut bootstrap,
            &[0],
            route_uses_shared_pool(EngineKind::OnnxClassify, false, false),
        );
        plan_onnx_device_demand(&mut bootstrap, &[0], pooled, resnet, 1, (0, 0));
        assert_eq!(bootstrap.implicit_pool_demand(0), None);
    }

    /// GGUF on the signed llama.cpp pack already asks for the pool by default:
    /// its weights and scratch stay external, its KV lives in the pool.
    #[cfg(feature = "gpu-device-pool")]
    #[test]
    fn a_default_gguf_start_on_the_signed_pack_plans_a_pool() {
        let mut bootstrap = DeviceMemoryBootstrapPlan::default();
        let uses_pool = kind_uses_shared_pool(EngineKind::GgufGenerate, false);
        plan_pool_route(&mut bootstrap, &[0], uses_pool);
        bootstrap.add_external_allocation(0, "bootstrap-gguf:qwen", 491_400_032);
        bootstrap.add_external_allocation(0, "bootstrap-scratch:1:0:0", 268_435_456);
        assert_eq!(bootstrap.implicit_pool_demand(0), Some((0, 759_835_488)));
    }

    /// With `live_resize` the model's KV and block table live in its own
    /// elastic pool, so a start with only such models provisions no device
    /// pool, whose growth room nothing would use.
    #[test]
    fn a_gguf_model_with_its_own_elastic_kv_pool_plans_no_device_pool() {
        let manifest = |live_resize: &str| Manifest {
            project_name: "qwen".to_string(),
            framework: "gguf".to_string(),
            version: "1.0.0".to_string(),
            created_at: String::new(),
            model_file: "model.gguf".to_string(),
            format: Some("gguf".to_string()),
            model_type: None,
            task: None,
            metadata: Some(
                serde_yaml::from_str(&format!(
                    "serving:\n  llama_cpp:\n    live_resize: {live_resize}\n"
                ))
                .unwrap(),
            ),
            hardware_requirements: kapsl_core::HardwareRequirements::default(),
            cron_jobs: Vec::new(),
        };
        let elastic = manifest("true");
        let generate = EngineKind::GgufGenerate;
        assert!(llama_cpp_kv_is_elastic(generate, &elastic));
        assert!(!llama_cpp_kv_is_elastic(generate, &manifest("false")));
        // Pooled tasks ignore it; they have no KV pool of either kind.
        assert!(!llama_cpp_kv_is_elastic(EngineKind::GgufEmbed, &elastic));
        // A value the load will refuse does not change the plan.
        assert!(!llama_cpp_kv_is_elastic(generate, &manifest("5")));

        for (manifest, pool) in [
            (&elastic, None),
            (&manifest("false"), Some((0, 491_400_032))),
        ] {
            let mut bootstrap = DeviceMemoryBootstrapPlan::default();
            let own_kv_pool = llama_cpp_kv_is_elastic(generate, manifest);
            plan_pool_route(
                &mut bootstrap,
                &[0],
                !own_kv_pool && route_uses_shared_pool(generate, false, false),
            );
            bootstrap.add_external_allocation(0, "bootstrap-gguf:qwen", 491_400_032);
            assert_eq!(bootstrap.implicit_pool_demand(0), pool);
        }
    }

    /// Pooled GGUF tasks stay on plain llama.cpp buffers.
    #[test]
    fn pooled_gguf_tasks_take_nothing_from_the_device_pool() {
        assert!(!kind_uses_shared_pool(EngineKind::GgufEmbed, false));
    }

    #[test]
    fn onnx_is_off_the_shared_pool_by_default_and_other_kinds_are_unaffected() {
        for kind in [
            EngineKind::OnnxForward,
            EngineKind::OnnxDetect,
            EngineKind::OnnxClassify,
            EngineKind::OnnxEmbed,
            EngineKind::OnnxGenerate,
        ] {
            assert!(!kind_uses_shared_pool(kind, false), "{kind:?} default");
            assert!(kind_uses_shared_pool(kind, true), "{kind:?} opted in");
        }
        // The opt-in is about ONNX only: GGUF and native decide as before.
        for kind in [EngineKind::GgufGenerate, EngineKind::Native] {
            assert_eq!(
                kind_uses_shared_pool(kind, false),
                kind_uses_shared_pool(kind, true),
                "{kind:?} must not depend on the ONNX opt-in"
            );
        }
        assert!(kind_uses_shared_pool(EngineKind::GgufGenerate, false));
        assert!(!kind_uses_shared_pool(EngineKind::Native, false));
    }

    #[test]
    fn only_onnx_on_its_own_arena_has_its_claim_held() {
        for kind in [
            EngineKind::OnnxForward,
            EngineKind::OnnxDetect,
            EngineKind::OnnxClassify,
        ] {
            assert!(
                arena_claims_held(kind, false),
                "{kind:?} on ORT's arena is held"
            );
            assert!(
                !arena_claims_held(kind, true),
                "{kind:?} on the pool is not held"
            );
        }
        // GGUF and native claims keep following the backend's report.
        for kind in [EngineKind::GgufGenerate, EngineKind::Native] {
            assert!(!arena_claims_held(kind, false), "{kind:?}");
            assert!(!arena_claims_held(kind, true), "{kind:?}");
        }
    }

    /// Ledger rows (4 sessions all busy, ORT's own arena) from GPU runs 5 and 6.
    const MEASURED_ARENA_PEAKS: [(&str, usize, usize); 4] = [
        ("yolox-nano", 3_702_598, 130_023_424),
        ("resnet50", 102_576_593, 1_761_607_680),
        ("zfnet512", 349_005_501, 2_437_110_191),
        ("bert-base", 435_852_736, 2_810_119_568),
    ];

    #[test]
    fn the_onnx_arena_peak_plan_covers_every_measured_run_5_and_6_peak() {
        for (name, model_bytes, measured) in MEASURED_ARENA_PEAKS {
            let plan = onnx_arena_peak_bytes(model_bytes, 4);
            assert!(
                plan >= measured / 100 * 110,
                "{name}: plan {plan} must cover the measured peak {measured} with 10% margin"
            );
        }
        // ResNet-50 loads at about 950 MB; the load-time figure is not the plan.
        assert!(onnx_arena_peak_bytes(102_576_593, 4) > 950_009_856 * 2);
        // Larger models scale with 0.9 x model per session beyond the floor.
        let big = 3_000_000_000usize;
        assert_eq!(onnx_arena_workspace_per_session_bytes(big), big / 10 * 9);
        assert_eq!(onnx_arena_peak_bytes(big, 0), big + big / 10 * 9);
    }

    #[test]
    fn admission_claim_for_onnx_on_its_own_arena_is_raised_to_the_peak() {
        use kapsl_engine_api::{
            MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain,
            MemoryReport,
        };
        let model = 102_576_593usize;
        let cuda = MemoryDomain::Cuda { device_id: 0 };
        // What the SDK's ONNX backend plans on ORT's own arena: weights for
        // every session, one workspace of max(model / 4, 64 MiB).
        let planned = |source| MemoryReport {
            allocations: vec![
                MemoryAllocation {
                    allocation_id: "m".into(),
                    domain: cuda.clone(),
                    class: MemoryAllocationClass::PersistentWeights,
                    source,
                    bytes: model * 4,
                },
                MemoryAllocation {
                    allocation_id: "m:workspace".into(),
                    domain: cuda.clone(),
                    class: MemoryAllocationClass::TransientWorkspace,
                    source,
                    bytes: (model / 4).max(64 * 1024 * 1024),
                },
            ],
        };

        let mut report = planned(MemoryAllocationSource::BackendManaged);
        raise_onnx_arena_claims_to_peak(&mut report, model);
        let total: usize = report.allocations.iter().map(|a| a.bytes).sum();
        assert_eq!(total, onnx_arena_peak_bytes(model, 4));
        assert!(total >= 1_761_607_680, "covers ResNet-50's measured peak");

        // Pool-managed claims (the opt-in path) are left as the backend planned them.
        let mut pooled = planned(MemoryAllocationSource::RuntimeManaged);
        raise_onnx_arena_claims_to_peak(&mut pooled, model);
        assert_eq!(pooled, planned(MemoryAllocationSource::RuntimeManaged));

        // A split of one model across devices has less than one model copy per device.
        let mut split = planned(MemoryAllocationSource::BackendManaged);
        split.allocations[0].bytes = model / 2;
        let before = split.clone();
        raise_onnx_arena_claims_to_peak(&mut split, model);
        assert_eq!(split, before);
    }

    #[test]
    fn native_pool_estimate_includes_hot_swap_two_copy_peak() {
        const GIB: usize = 1024 * 1024 * 1024;
        let weights = 2 * GIB + 200 * 1024 * 1024;
        let scratch = (weights / 8).max(256 * 1024 * 1024);

        assert_eq!(
            planned_native_pool_bytes(weights),
            weights.saturating_mul(2).saturating_add(scratch)
        );
        assert!(planned_native_pool_bytes(weights) > 4 * GIB);
    }
}

#[cfg(test)]
mod load_options_tests {
    use super::*;

    fn settings(pairs: &[&str]) -> Vec<SettingOverride> {
        pairs.iter().map(|pair| pair.parse().unwrap()).collect()
    }

    fn kept() -> ModelLoadOptions {
        ModelLoadOptions::new("tensor-parallel", 2)
            .with_serving_backend(Some(BackendRequest::Pack("vllm".to_string())))
            .with_pack_settings(settings(&["threads=4", "batch=8"]))
    }

    #[test]
    fn a_request_replaces_only_the_options_it_names() {
        let same = kept().overridden_by(None, None, None, Vec::new());
        assert_eq!(same.topology, "tensor-parallel");
        assert_eq!(same.tp_degree, 2);
        assert_eq!(same.serving_backend, kept().serving_backend);
        assert_eq!(same.pack_settings, kept().pack_settings);

        let named = kept().overridden_by(None, Some(4), None, settings(&["threads=6"]));
        assert_eq!(named.tp_degree, 4);
        assert_eq!(named.pack_settings, settings(&["batch=8", "threads=6"]));
    }

    #[test]
    fn pack_settings_are_kept_only_for_the_same_backend() {
        let vllm = kept().serving_backend;
        let same = kept().overridden_by(None, None, vllm, Vec::new());
        assert_eq!(same.pack_settings, kept().pack_settings);

        let sglang = Some(BackendRequest::Pack("sglang".to_string()));
        let other = kept().overridden_by(None, None, sglang.clone(), settings(&["batch=2"]));
        assert_eq!(other.serving_backend, sglang);
        assert_eq!(other.pack_settings, settings(&["batch=2"]));
    }
}
