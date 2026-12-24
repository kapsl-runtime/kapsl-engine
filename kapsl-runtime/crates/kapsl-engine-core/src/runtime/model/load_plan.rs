#[cfg(feature = "gpu-device-pool")]
use crate::runtime::config::select_mesh_devices;
use crate::runtime::config::validate_hardware_requirements;
use crate::runtime::config::{
    check_requested_device_usable, export_gguf_auto_sizing_hint, log_queue_policy_caveat,
    manifest_llm_pipeline_stages, pin_default_cuda_device, resolve_effective_topology_choice,
    resolve_isolate_process, resolve_isolate_process_strict, resolve_model_priority_weight,
    resolve_queue_overflow_policy, resolve_scheduler_tuning_for_framework, EffectiveTopologyChoice,
};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::{pack_quota_is_set, DeviceMemoryBootstrapPlan, LiveResize};
use crate::runtime::model::backend::IsolatedWorkerMemory;
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::select_replica_device_ids;
use crate::runtime::model::{
    inspect_serving_manifest, package_placement, resolve_package_loader, BackendRequest, PackRoute,
    PackRouteRefusal, PackRouting, SettingOverride,
};
use crate::runtime::resources::Placement;
use crate::runtime::serving::{
    spawn_worker_process, start_worker_with_supervisor, wait_for_worker_ready_async, WorkerProcess,
};
use crate::DynError;
use kapsl_core::loader::Manifest;
use kapsl_core::{EngineKind, PackageLoader};
use kapsl_hal::device::DeviceInfo;
#[cfg(feature = "gpu-device-pool")]
use kapsl_hal::pool_backend::PoolBackend;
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
    /// Where this load asks for its replicas to run, replacing the package's
    /// `metadata.serving.placement`. `None` lets the package decide, and
    /// then the pack.
    pub(crate) placement: Option<Placement>,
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
            placement: None,
            pack_settings: Vec::new(),
        }
    }

    /// Ask for `backend` instead of the package's own serving backend.
    pub fn with_serving_backend(mut self, backend: Option<BackendRequest>) -> Self {
        self.serving_backend = backend;
        self
    }

    /// Ask for the replicas to run in `placement` instead of where the
    /// package says.
    pub fn with_placement(mut self, placement: Option<Placement>) -> Self {
        self.placement = placement;
        self
    }

    /// Override settings of the backend pack that serves the load.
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
        placement: Option<Placement>,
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
            placement: placement.or(self.placement),
            pack_settings: settings,
        }
    }
}

/// Plans model loads from immutable defaults.
#[derive(Clone)]
pub struct ModelLoadPlanner {
    device_info: Arc<DeviceInfo>,
    defaults: ModelLoadDefaults,
    /// The backend packs loads are routed to. Without them no load has a
    /// backend.
    packs: Option<PackRouting>,
}

impl ModelLoadPlanner {
    pub fn new(device_info: Arc<DeviceInfo>, defaults: ModelLoadDefaults) -> Self {
        Self {
            device_info,
            defaults,
            packs: None,
        }
    }

    /// Route loads to the backend packs of `packs`.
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
        self.prepare_reusing(
            base_model_id,
            runtime_model_id,
            replica_id,
            model_path,
            options,
            None,
        )
    }

    /// [`Self::prepare`] for a model whose `.aimod` package an earlier load
    /// unpacked: the plan reads `unpacked`'s files while the archive is
    /// unchanged and they are still there.
    pub(crate) fn prepare_reusing(
        &self,
        base_model_id: u32,
        runtime_model_id: u32,
        replica_id: u32,
        model_path: &Path,
        options: Option<&ModelLoadOptions>,
        unpacked: Option<&crate::runtime::model::UnpackedPackage>,
    ) -> Result<ModelLoadPlan, DynError> {
        build_model_load_plan(
            base_model_id,
            runtime_model_id,
            replica_id,
            model_path,
            self.device_info(),
            &self.defaults,
            options.unwrap_or(&self.defaults.options),
            self.packs.as_ref(),
            unpacked,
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
    /// How the load got its model files.
    pub(super) package_read: crate::runtime::model::PackageRead,
    /// Where the `.aimod` package's files are, for the model's next load.
    pub(super) unpacked: Option<crate::runtime::model::UnpackedPackage>,
    /// The backend pack that serves the load.
    pub(super) pack: PackRoute,
    pub(super) batch_size: usize,
    pub(super) scheduler_queue_size: usize,
    pub(super) scheduler_max_micro_batch: usize,
    pub(super) scheduler_queue_delay_ms: u64,
    pub(super) queue_overflow_policy: kapsl_scheduler::QueueOverflowPolicy,
    pub(super) priority_weight: u32,
    pub(super) worker_topology: &'static str,
    pub(super) worker_tp_degree: usize,
    pub(super) use_pipeline_backend: bool,
    pub(super) isolate_process: bool,
    pub(super) isolate_strict: bool,
    /// Where the load or the package asks for the replica to run. `None`
    /// leaves it to the pack.
    pub(super) placement: Option<Placement>,
}

impl ModelLoadPlan {
    pub fn base_model_id(&self) -> u32 {
        self.base_model_id
    }

    pub fn manifest(&self) -> &Manifest {
        &self.loader.manifest
    }

    /// How the load got its model files.
    pub(crate) fn package_read(&self) -> crate::runtime::model::PackageRead {
        self.package_read
    }

    /// Where the `.aimod` package's files are, for the model's next load.
    pub(crate) fn unpacked_package(&self) -> Option<&crate::runtime::model::UnpackedPackage> {
        self.unpacked.as_ref()
    }

    /// The backend pack that serves this load.
    pub fn pack_route(&self) -> &PackRoute {
        &self.pack
    }

    /// Where the replica's backend runs: where the load or the package asks,
    /// else where its pack is made to run.
    pub fn runs_in(&self) -> Placement {
        self.placement
            .unwrap_or_else(|| Placement::of_pack(self.pack.pack().execution_mode))
    }

    /// Whether the replica is served by an isolated worker: its package asks
    /// for process isolation, its pack brings a library, and neither the
    /// load nor the package names a placement.
    pub(super) fn in_isolated_worker(&self) -> bool {
        self.isolate_process
            && self.placement.is_none()
            && self.pack.pack().execution_mode == ExecutionMode::Native
    }

    /// Whether the replica's backend runs out of the engine process and
    /// takes its KV memory from the engine, so the runtime has to run a KV
    /// control plane for it. That is a managed pack that says so, or a
    /// pack that brings a library and is placed in a process of its own.
    pub fn uses_managed_pack_kv(&self) -> bool {
        self.runs_in() != Placement::Native && self.pack.pack().capabilities.kv_participation
    }

    /// Whether placement runs this model on the CPU provider: a native pack
    /// built for the CPU. A managed pack never does: it sizes its own
    /// threads.
    pub(crate) fn selects_cpu_provider(&self) -> bool {
        let pack = self.pack.pack();
        pack.execution_mode == ExecutionMode::Native
            && pack.accelerator_profile == AcceleratorProfile::Cpu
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
    packs: Option<&PackRouting>,
    unpacked: Option<&crate::runtime::model::UnpackedPackage>,
) -> Result<ModelLoadPlan, Box<dyn std::error::Error + Send + Sync>> {
    let absolute_path = model_path.canonicalize().map_err(|error| {
        format!(
            "Invalid model path {:?}: {} (CWD: {:?})",
            model_path,
            error,
            std::env::current_dir().unwrap_or_default()
        )
    })?;
    // The files an earlier load of the model unpacked, the manifest
    // included, while the archive is unchanged.
    let unpacked = unpacked.filter(|package| package.still_serves(&absolute_path));
    let manifest_source = unpacked.map_or(absolute_path.as_path(), |package| package.root());
    let policy_manifest = inspect_serving_manifest(manifest_source).map_err(|error| {
        format!(
            "Failed to inspect serving backend policy for model {} replica {}: {}",
            base_model_id, replica_id, error
        )
    })?;
    let replica = format!("model {base_model_id} replica {replica_id}");
    let preflight_pack = resolve_load_backend(&policy_manifest, options, packs, &replica)?;
    let crate::runtime::model::ResolvedPackage {
        mut loader,
        model_file: model_file_path,
        read: package_read,
        unpacked,
    } = resolve_package_loader(&absolute_path, base_model_id, unpacked)?;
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
    if preflight_pack.pack().accelerator_profile != AcceleratorProfile::Cpu {
        pin_default_cuda_device(
            &mut loader.manifest.hardware_requirements,
            device_info,
            kapsl_hal::cuda_ordinal::installed().as_deref(),
            base_model_id,
        );
    }
    let pack = resolve_load_backend(
        &loader.manifest,
        options,
        packs,
        &format!("{replica} after package load"),
    )?;
    if !pack.same_pack_and_settings(&preflight_pack) {
        return Err(format!(
            "Serving backend policy for model {} replica {} changed while the package was loading; refusing a time-of-check/time-of-use mismatch",
            base_model_id, replica_id
        )
        .into());
    }
    // Where the replica runs: what the load asks, else what the package
    // asks. A pack that brings a program has no library to load into the
    // engine.
    let placement = match options.placement {
        Some(asked) => Some(asked),
        None => package_placement(&loader.manifest)
            .map_err(|error| format!("Backend selection rejected {replica}: {error}"))?,
    };
    if placement == Some(Placement::Native) && pack.pack().execution_mode == ExecutionMode::Managed
    {
        return Err(format!(
            "Backend selection rejected {replica}: backend pack {} brings a program of its own, \
             which cannot run inside the engine; its placement is `process` or `container`",
            pack.pack_name()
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
    let managed_pack_topology = match pack.pack().execution_mode {
        ExecutionMode::Managed => {
            managed_pack_topology(&pack, &requested_topology, options.tp_degree)?
        }
        ExecutionMode::Native => None,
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
        mesh_topology: _,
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

    Ok(ModelLoadPlan {
        base_model_id,
        runtime_model_id,
        replica_id,
        absolute_path,
        model_file_path,
        package_read,
        unpacked,
        pack,
        batch_size: defaults.batch_size,
        scheduler_queue_size: defaults.scheduler_queue_size,
        scheduler_max_micro_batch,
        scheduler_queue_delay_ms,
        queue_overflow_policy,
        priority_weight,
        worker_topology,
        worker_tp_degree,
        use_pipeline_backend,
        isolate_process: resolve_isolate_process(&loader.manifest),
        isolate_strict: resolve_isolate_process_strict(&loader.manifest),
        placement,
        loader,
    })
}

/// Choose the backend pack that serves the model of `manifest`. `replica`
/// names the load in the refusal.
fn resolve_load_backend(
    manifest: &Manifest,
    options: &ModelLoadOptions,
    packs: Option<&PackRouting>,
    replica: &str,
) -> Result<PackRoute, String> {
    let packs = packs.ok_or_else(|| {
        format!(
            "Backend selection rejected {replica}: this engine has no backend packs to serve \
             model `{}`",
            manifest.project_name
        )
    })?;
    packs
        .route_load(
            manifest,
            options.serving_backend.as_ref(),
            &options.pack_settings,
        )
        .map_err(|refusal| match refusal {
            PackRouteRefusal::Contract(error) => {
                format!("Model contract rejected {replica}: {error}")
            }
            PackRouteRefusal::Selection(error) => {
                format!("Backend selection rejected {replica}: {error}")
            }
        })
}

/// Startup models that placement runs on the CPU provider. Each starts as one
/// replica, so this is the number of CPU replicas the thread budget is split
/// between.
pub fn count_cpu_startup_replicas<'a>(plans: impl IntoIterator<Item = &'a ModelLoadPlan>) -> usize {
    plans
        .into_iter()
        .filter(|plan| plan.selects_cpu_provider())
        .count()
}

#[cfg(feature = "gpu-device-pool")]
pub fn device_memory_bootstrap_plan<'a>(
    plans: impl IntoIterator<Item = &'a ModelLoadPlan>,
    device_info: &DeviceInfo,
) -> Result<DeviceMemoryBootstrapPlan, String> {
    let mut bootstrap = DeviceMemoryBootstrapPlan::default();
    for plan in plans {
        plan_pack_device_demand(&mut bootstrap, plan, device_info)?;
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

/// The device memory of a load on a backend pack, on the device its replica
/// is placed on: its fixed accelerator bytes, the model's weights and their
/// workspace, as the pack's manifest estimates them, and for the ONNX pack at
/// least what Kapsl 0.3.2 planned ([`planned_device_bytes`]). A pack that takes the
/// runtime's device allocator draws them from the device pool. A pack that
/// allocates its device memory itself and takes its KV memory from the
/// engine keeps them beside the pool and its KV in it, unless the model's
/// KV is elastic and lives in a pool of its own: because its package says
/// so, or by default where the device can hold such pools
/// ([`MemoryAuthority::engine_kv_resize`]). Any other pack takes nothing from
/// the pool.
///
/// [`MemoryAuthority::engine_kv_resize`]: crate::runtime::memory::MemoryAuthority::engine_kv_resize
#[cfg(feature = "gpu-device-pool")]
fn plan_pack_device_demand(
    bootstrap: &mut DeviceMemoryBootstrapPlan,
    plan: &ModelLoadPlan,
    device_info: &DeviceInfo,
) -> Result<(), String> {
    let route = &plan.pack;
    let pack = route.pack();
    let governed = super::pack_replica::takes_device_pool(pack);
    // A replica in a process of its own takes nothing from the pool of
    // this process: its KV comes through the KV control plane.
    if plan.runs_in() != Placement::Native
        || (!governed && !super::pack_replica::takes_engine_kv(pack))
    {
        return Ok(());
    }
    let selection = select_mesh_devices(&plan.loader.manifest.hardware_requirements, device_info)?;
    // An isolated worker plans its model as replica 0 of its own process.
    let isolated = plan.in_isolated_worker();
    let replica_id = if isolated { 0 } else { plan.replica_id };
    let Ok(device_ids) = select_replica_device_ids(&selection.devices, 1, replica_id) else {
        // No CUDA device to place on: the load itself says why.
        return Ok(());
    };
    if isolated {
        // The worker allocates in its own process: keep its device free of
        // a pool this process would provision for it.
        for device_id in device_ids {
            bootstrap.mark_isolated_worker(device_id);
        }
        return Ok(());
    }
    let model_bytes = std::fs::metadata(&plan.model_file_path)
        .map_err(|error| format!("stat model {}: {error}", plan.model_file_path.display()))?
        .len();
    let bytes = usize::try_from(planned_device_bytes(route, model_bytes)).unwrap_or(usize::MAX);
    for device_id in device_ids {
        let allocation = format!(
            "bootstrap-pack:{}:{}:{}:{device_id}",
            pack.backend, plan.base_model_id, plan.replica_id
        );
        if governed {
            bootstrap.mark_pool_consumer(device_id);
            bootstrap.add_pooled_allocation(device_id, allocation, bytes);
            continue;
        }
        match route.kv.live_resize {
            LiveResize::On(_) => {}
            LiveResize::Unset
                if !pack_quota_is_set(PoolBackend::named(&pack.backend), device_id) =>
            {
                bootstrap.mark_pool_consumer_without_elastic_kv(device_id);
            }
            LiveResize::Unset | LiveResize::Off => bootstrap.mark_pool_consumer(device_id),
        }
        bootstrap.add_external_allocation(device_id, allocation, bytes);
    }
    Ok(())
}

/// The device bytes startup plans for a model of `model_bytes` on `route`:
/// the pack's estimate ([`pack_device_demand_bytes`]), and for the ONNX
/// pack at least what Kapsl 0.3.2 planned ([`onnx_pool_demand_bytes`]).
#[cfg(feature = "gpu-device-pool")]
fn planned_device_bytes(route: &PackRoute, model_bytes: u64) -> u64 {
    let pack = route.pack();
    let estimate = pack_device_demand_bytes(&pack.memory, model_bytes);
    if PoolBackend::named(&pack.backend) != crate::runtime::memory::ONNX_POOL_BACKEND {
        return estimate;
    }
    let sessions = route
        .settings
        .get(ONNX_TUNING_SETTING)
        .and_then(|tuning| tuning.get("peak_concurrency_hint"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or_else(onnx_default_sessions);
    estimate.max(onnx_pool_demand_bytes(model_bytes, sessions))
}

/// The sessions the ONNX pack keeps for a model whose `onnx_tuning` names
/// no `peak_concurrency_hint`: one per logical core, at most four. That is
/// the pack's own default (kapsl-runtime/kapsl-integrations#111). Kapsl
/// 0.3.3 sent that count itself, with the default `--batch-size`, from the
/// automatic ONNX settings of `kapsl run`.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub(crate) fn onnx_default_sessions() -> u64 {
    const MOST: usize = 4;
    crate::runtime::config::logical_cpu_cores().min(MOST) as u64
}

/// The ONNX pack's setting that holds its ONNX Runtime session settings.
#[cfg(feature = "gpu-device-pool")]
const ONNX_TUNING_SETTING: &str = "onnx_tuning";

/// The least workspace Kapsl 0.3.2 planned for each ONNX session in the
/// device pool.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
const ONNX_POOL_WORKSPACE_FLOOR_BYTES: u64 = 256 * 1024 * 1024;

/// What Kapsl 0.3.2 planned in the device pool for an ONNX model on a GPU:
/// the weights and a workspace of half the weights, at least 256 MiB, for
/// each session the model may run at once (`onnx_tuning`'s
/// `peak_concurrency_hint`, else [`onnx_default_sessions`]).
///
/// The ONNX pack estimates one workspace of a quarter of the weights. For
/// four ONNX models that sized a 3.8 GB pool, in which one model's weights
/// and another model's cuDNN workspace were refused (0.3.3 beta GPU run,
/// stage s09). Kapsl 0.3.2 planned a 9.4 GB pool for the same models and
/// served them.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub(crate) fn onnx_pool_demand_bytes(model_bytes: u64, sessions: u64) -> u64 {
    model_bytes
        .saturating_add((model_bytes / 2).max(ONNX_POOL_WORKSPACE_FLOOR_BYTES))
        .saturating_mul(sessions.max(1))
}

/// The device bytes a pack's manifest estimates for a model of
/// `model_bytes`: its fixed accelerator bytes, the weights, and the
/// workspace for them, at least the pack's minimum.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub(crate) fn pack_device_demand_bytes(
    memory: &kapsl_pack_manifest::MemoryEstimate,
    model_bytes: u64,
) -> u64 {
    memory
        .accelerator_bytes
        .unwrap_or(0)
        .saturating_add(model_bytes)
        .saturating_add(pack_workspace_bytes(memory, model_bytes))
}

/// The workspace a pack's manifest estimates for a model of `model_bytes`:
/// its share of the weights, at least the pack's minimum.
pub(crate) fn pack_workspace_bytes(
    memory: &kapsl_pack_manifest::MemoryEstimate,
    model_bytes: u64,
) -> u64 {
    u64::try_from(
        u128::from(model_bytes) * u128::from(memory.workspace_weight_ppm.unwrap_or(0)) / 1_000_000,
    )
    .unwrap_or(u64::MAX)
    .max(memory.minimum_workspace_bytes.unwrap_or(0))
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

/// Spawn the isolated worker, if the plan asks for one. `memory` is the
/// parent's reservation for it (see [`reserve_isolated_worker_memory`]): it is
/// tied to the worker's life, and dropped here when no worker is kept.
/// `offline` is the parent's backend-pack setting, which the worker inherits.
/// The worker plans the model with `serving_backend`, the backend the load
/// request named, and `pack_settings`, the settings of its backend pack.
pub(super) async fn start_isolated_worker(
    plan: &ModelLoadPlan,
    memory: Option<IsolatedWorkerMemory>,
    offline: bool,
    serving_backend: Option<BackendRequest>,
    pack_settings: Vec<String>,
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
        serving_backend,
        pack_settings,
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
            .with_placement(Some(Placement::Process))
            .with_pack_settings(settings(&["threads=4", "batch=8"]))
    }

    #[test]
    fn a_request_replaces_only_the_options_it_names() {
        let same = kept().overridden_by(None, None, None, None, Vec::new());
        assert_eq!(same.topology, "tensor-parallel");
        assert_eq!(same.tp_degree, 2);
        assert_eq!(same.serving_backend, kept().serving_backend);
        assert_eq!(same.placement, Some(Placement::Process));
        assert_eq!(same.pack_settings, kept().pack_settings);

        let named = kept().overridden_by(
            None,
            Some(4),
            None,
            Some(Placement::Container),
            settings(&["threads=6"]),
        );
        assert_eq!(named.tp_degree, 4);
        assert_eq!(named.placement, Some(Placement::Container));
        assert_eq!(named.pack_settings, settings(&["batch=8", "threads=6"]));
    }

    #[test]
    fn pack_settings_are_kept_only_for_the_same_backend() {
        let vllm = kept().serving_backend;
        let same = kept().overridden_by(None, None, vllm, None, Vec::new());
        assert_eq!(same.pack_settings, kept().pack_settings);

        let sglang = Some(BackendRequest::Pack("sglang".to_string()));
        let other = kept().overridden_by(None, None, sglang.clone(), None, settings(&["batch=2"]));
        assert_eq!(other.serving_backend, sglang);
        assert_eq!(other.pack_settings, settings(&["batch=2"]));
    }
}
