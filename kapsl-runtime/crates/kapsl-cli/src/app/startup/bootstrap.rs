//! Ordered construction and execution of worker and server runtime modes.

use crate::app::config::ResolvedRuntimeConfig;
use crate::app::startup::supervisor::RuntimeSupervisor;
use crate::app::startup::PackagingOperations;
use crate::app::terminal::print_startup_ready;
#[cfg(feature = "grpc-server")]
use crate::transport::grpc::{GrpcAuthorizer, GrpcEngine};
#[cfg(feature = "mcp-server")]
use crate::transport::mcp::start_runtime_mcp_server;
use crate::transport::native::RuntimeTransport;
use crate::DynError;
use futures::{stream, StreamExt};
use kapsl_backend_host::{BackendManager, BackendTarget, NativePackHost, SignedBackendPacks};
use kapsl_core::{AutoScaler, ModelInfo, ModelRegistry, ModelStatus, ScalingPolicy};
#[cfg(feature = "gpu-device-pool")]
use kapsl_engine_core::runtime::config::without_cuda_when_none_usable;
use kapsl_engine_core::runtime::config::{
    export_gguf_threads, resolve_model_load_parallelism, seal_env_auto_sizing,
};
use kapsl_engine_core::runtime::env::MODEL_LOAD_PARALLELISM_ENV;
#[cfg(feature = "gpu-device-pool")]
use kapsl_engine_core::runtime::memory::install_cuda_ordinal_map;
#[cfg(feature = "gpu-device-pool")]
use kapsl_engine_core::runtime::model::load_plan::device_memory_bootstrap_plan;
use kapsl_engine_core::runtime::model::load_plan::{
    count_cpu_startup_replicas, ModelLoadPlan, ModelLoadPlanner,
};
use kapsl_engine_core::runtime::model::{
    run_worker, spawn_auto_scaler_task, spawn_idle_unload_task, spawn_memory_reclaim_task,
    AutoScalerTaskConfig, IdleReloader, IdleUnloadTaskConfig, MemoryReclaimTaskConfig,
    ModelManager, ModelRuntime, WorkerRunConfig,
};
use kapsl_engine_core::runtime::resources::{
    cuda_versions, RuntimeMonitor, RuntimeMonitorConfig, RuntimeResources,
};
use kapsl_engine_core::runtime::serving::InferenceService;
use kapsl_hal::device::DeviceInfo;
use kapsl_http::server::{
    preflight_http_bind, start_http_server, HttpServerConfig, HttpServerDependencies,
};
use kapsl_managed_servers::{
    certified_managed_sglang_source, certified_managed_vllm_source, prepare_managed_sglang,
    validate_managed_sglang_launch_policy, CertifiedManagedSglangSource,
    CertifiedManagedVllmSource, ManagedPackHost, ManagedVllmDeployment, ManagedVllmPreflight,
};
use kapsl_terminal::run_with_loading_async;
use parking_lot::RwLock;
use prometheus::Registry;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Application bootstrap with hardware supplied by the composition root.
/// Tests can inject a deterministic snapshot without mocking global probing.
pub(crate) struct RuntimeBootstrap {
    config: ResolvedRuntimeConfig,
    device_info: Arc<DeviceInfo>,
}

pub(crate) enum RuntimeBootstrapOutcome {
    Worker {
        config: WorkerRunConfig,
        load_planner: Arc<ModelLoadPlanner>,
    },
    Server(Box<PreparedServerRuntime>),
}

pub(crate) struct PreparedServerRuntime {
    config: ResolvedRuntimeConfig,
    registry: Arc<Registry>,
    resources: Arc<RuntimeResources>,
    model_runtime: Arc<ModelRuntime>,
    inference: Arc<InferenceService>,
    auto_scaler: Arc<RwLock<AutoScaler>>,
    monitor: RuntimeMonitor,
    kv_control_task: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
}

impl RuntimeBootstrap {
    pub(crate) fn new(config: ResolvedRuntimeConfig, device_info: Arc<DeviceInfo>) -> Self {
        Self {
            config,
            device_info,
        }
    }

    pub(crate) async fn prepare(mut self) -> Result<RuntimeBootstrapOutcome, DynError> {
        // Map engine CUDA devices to the CUDA runtime's visible ordinals before any
        // model is planned: admission denies a request for a device this process
        // cannot see (for example one hidden by `CUDA_VISIBLE_DEVICES`). When the
        // process can use none of them, everything planned from here on, in a
        // worker too, treats the host as CPU-only.
        #[cfg(feature = "gpu-device-pool")]
        {
            let map = install_cuda_ordinal_map(&self.device_info);
            if let Some(cpu_only) = without_cuda_when_none_usable(&self.device_info, map.as_deref())
            {
                log::warn!(
                    "no CUDA device on this machine is usable by this process (CUDA_VISIBLE_DEVICES={:?}); models run on the CPU",
                    std::env::var("CUDA_VISIBLE_DEVICES").ok()
                );
                self.device_info = Arc::new(cpu_only);
            }
        }
        log_hardware(&self.device_info);
        let load_planner = Arc::new(self.config.model_loading.planner(self.device_info.clone()));
        self.config.expand_model_bundles(&self.device_info)?;

        if let Some(worker_config) = self
            .config
            .worker_config()
            .map_err(|error| format!("Invalid worker configuration: {error}"))?
        {
            return Ok(RuntimeBootstrapOutcome::Worker {
                config: worker_config,
                load_planner,
            });
        }

        preflight_http_bind(self.config.http_bind_addr, self.config.http_port)?;
        #[cfg(feature = "grpc-server")]
        if let Some(grpc) = &self.config.grpc {
            std::net::TcpListener::bind(grpc.bind_addr).map_err(|error| {
                format!("Cannot bind gRPC listener {}: {error}", grpc.bind_addr)
            })?;
        }
        self.config.transport.preflight()?;

        let registry = Arc::new(Registry::new());
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));
        models.configure_idle_unload(self.config.idle_unload.clone());
        models.configure_reclaim(self.config.reclaim.clone());
        let shared_metrics = kapsl_monitor::metrics::KapslMetrics::new(&registry);
        let startup_plans =
            plan_startup_models(&self.config.model_paths, &models, load_planner.as_ref())?;

        #[cfg(feature = "gpu-device-pool")]
        let resources = {
            let backend_packs = SignedBackendPacks::shared();
            let bootstrap = device_memory_bootstrap_plan(
                startup_plans.iter().map(|(_, plan)| plan),
                &self.device_info,
                backend_packs.as_ref(),
            )?;
            RuntimeResources::new_with_device_memory_plan(
                &self.device_info,
                &bootstrap,
                backend_packs,
            )?
        };
        #[cfg(not(feature = "gpu-device-pool"))]
        let resources = RuntimeResources::new(&self.device_info, SignedBackendPacks::shared())?;
        #[cfg(feature = "gpu-device-pool")]
        resources.attach_device_memory_metrics(shared_metrics.clone());

        // Fixed before the first load: llama.cpp reads its thread count from
        // the environment when a context is created.
        let cpu_replicas = count_cpu_startup_replicas(
            startup_plans.iter().map(|(_, plan)| plan),
            &self.device_info,
        );
        // The exported count reaches every llama.cpp context in the process,
        // so a host whose models all run on a GPU keeps llama.cpp's default.
        let exports_share = cpu_replicas > 0
            || self
                .device_info
                .get_best_provider()
                .eq_ignore_ascii_case("cpu");
        let cpu_threads = resources.plan_cpu_threads(cpu_replicas, exports_share);
        log::info!(
            "CPU threads: {} in total, {} per CPU replica, {} per llama.cpp context; {} model(s) start on the CPU",
            cpu_threads.total(),
            cpu_threads.threads_per_replica(),
            cpu_threads.gguf_threads(),
            cpu_replicas,
        );
        if exports_share {
            export_gguf_threads(cpu_threads.threads_per_replica());
        }

        let model_runtime = Arc::new(ModelRuntime::new(
            load_planner,
            resources.clone(),
            models.clone(),
            shared_metrics,
        ));
        let fail_fast = self.config.startup_fail_fast;
        prepare_managed_backends(
            &mut self.config,
            &self.device_info,
            &startup_plans,
            &model_runtime,
            &resources,
        )
        .await?;
        let kv_control_task = self.config.kv_control.start(&resources).await?;

        let auto_scaler = Arc::new(RwLock::new(AutoScaler::new()));
        let monitor = RuntimeMonitor::start(RuntimeMonitorConfig {
            device_info: self.device_info,
            resources: resources.clone(),
            models: models.clone(),
            registry: registry.clone(),
        });
        let inference = InferenceService::new_with_metrics(
            models.clone(),
            resources.pressure().clone(),
            monitor.telemetry(),
            model_runtime.shared_metrics().clone(),
            self.config.allow_client_force_cpu,
            self.config.latency_slots_per_caller,
            self.config
                .idle_unload
                .reload_on_request
                .then(|| IdleReloader::for_runtime(model_runtime.clone())),
        );
        load_startup_models(
            startup_plans,
            &model_runtime,
            &models,
            &auto_scaler,
            fail_fast,
        )
        .await?;

        // Serving threads may read sizing variables after this point, so later
        // model loads reuse the already-resolved values.
        seal_env_auto_sizing();

        Ok(RuntimeBootstrapOutcome::Server(Box::new(
            PreparedServerRuntime {
                config: self.config,
                registry,
                resources,
                model_runtime,
                inference,
                auto_scaler,
                monitor,
                kv_control_task,
            },
        )))
    }
}

impl RuntimeBootstrapOutcome {
    pub(crate) async fn run(self, startup_started_at: Instant) -> Result<(), DynError> {
        match self {
            Self::Worker {
                config,
                load_planner,
            } => run_worker(config, load_planner, SignedBackendPacks::shared()).await,
            Self::Server(runtime) => (*runtime).run(startup_started_at).await,
        }
    }
}

impl PreparedServerRuntime {
    async fn run(self, startup_started_at: Instant) -> Result<(), DynError> {
        let Self {
            config,
            registry,
            resources,
            model_runtime,
            inference,
            auto_scaler,
            monitor,
            kv_control_task,
        } = self;

        #[cfg(feature = "mcp-server")]
        let mcp_settings = config.mcp_port.map(|port| {
            (
                config.http_bind_addr,
                port,
                config.mcp_allowed_hosts.clone(),
                config.auth.clone(),
            )
        });

        let transport = RuntimeTransport::build(
            &config.transport,
            inference.clone(),
            config.auth.clone(),
            registry.clone(),
        )?;
        let serving_endpoint = transport.endpoint().to_owned();
        log::info!("✓ Server ready\n");
        log::info!("🎉 kapsl-runtime is running!");
        log::info!("════════════════════════════════════════\n");

        let runtime_samples = monitor.samples();
        let telemetry = monitor.telemetry();
        let runtime_pressure_state = resources.pressure().state();
        #[cfg(feature = "grpc-server")]
        let grpc_server = match config.grpc {
            Some(grpc) => Some(
                kapsl_grpc::start_server(
                    grpc,
                    Arc::new(GrpcEngine {
                        models: model_runtime.models().clone(),
                        inference: inference.clone(),
                    }),
                    Arc::new(GrpcAuthorizer(config.auth.clone())),
                )
                .await?,
            ),
            None => None,
        };
        let http_server = start_http_server(
            HttpServerConfig {
                bind_addr: config.http_bind_addr,
                port: config.http_port,
                state_layout: config.state_layout,
                auth: config.auth,
                log_sensitive_ids: config.log_sensitive_ids,
            },
            HttpServerDependencies {
                registry,
                model_runtime: model_runtime.clone(),
                inference: inference.clone(),
                telemetry,
                runtime_samples,
                runtime_pressure_state,
                auto_scaler: auto_scaler.clone(),
                resources: resources.clone(),
            },
            Arc::new(PackagingOperations),
        )?;
        #[cfg(feature = "mcp-server")]
        let mcp_server = match mcp_settings {
            Some((bind_addr, port, allowed_hosts, auth)) => {
                let handle = start_runtime_mcp_server(
                    bind_addr,
                    port,
                    allowed_hosts,
                    model_runtime.models().clone(),
                    inference.clone(),
                    auth,
                )
                .await
                .map_err(|error| {
                    format!("Failed to bind MCP server on http://{bind_addr}:{port}/mcp: {error}")
                })?;
                log::info!("MCP available at http://{}/mcp", handle.bound_addr());
                Some(handle)
            }
            None => None,
        };
        let idle_unload_task = spawn_idle_unload_task(IdleUnloadTaskConfig {
            model_runtime: model_runtime.clone(),
        });
        // Managed deployments with elastic KV pools, and the elastic pools of
        // in-process backends, report refused growth. The sender kept here
        // lives as long as the supervisor runs, so the task keeps listening
        // also when no deployment takes a clone.
        let (kv_growth_sender, kv_growth) = tokio::sync::mpsc::channel(16);
        for deployment in resources.managed_servers() {
            deployment.install_kv_growth_demand(kv_growth_sender.clone());
        }
        for host in resources.pack_hosts() {
            host.install_kv_growth_demand(kv_growth_sender.clone());
        }
        resources
            .elastic_kv()
            .install_growth_demand(kv_growth_sender.clone());
        let memory_reclaim_task = spawn_memory_reclaim_task(MemoryReclaimTaskConfig {
            model_runtime: model_runtime.clone(),
            kv_growth,
        });
        let autoscaler_task = spawn_auto_scaler_task(AutoScalerTaskConfig {
            auto_scaler,
            model_runtime,
        });
        let http_bound_addr = http_server.bound_addr();
        print_startup_ready(
            startup_started_at.elapsed().as_millis(),
            &serving_endpoint,
            &http_bound_addr.ip().to_string(),
            http_bound_addr.port(),
        );

        RuntimeSupervisor {
            transport,
            kv_control_task,
            http_server,
            #[cfg(feature = "grpc-server")]
            grpc_server,
            monitor,
            autoscaler_task,
            idle_unload_task,
            memory_reclaim_task,
            resources,
            #[cfg(feature = "mcp-server")]
            mcp_server,
        }
        .run()
        .await
    }
}

fn log_hardware(device_info: &DeviceInfo) {
    log::info!("=== Hardware Detection ===");
    log::info!("CPU: {} cores", device_info.cpu_cores);
    log::info!("Memory: {} MB", device_info.total_memory / 1024);
    log::info!("OS: {} ({})", device_info.os_type, device_info.os_release);
    log::info!(
        "CUDA: {}",
        if device_info.has_cuda {
            format!(
                "✓ Available ({})",
                device_info
                    .devices
                    .iter()
                    .find(|device| {
                        matches!(device.backend, kapsl_hal::device::DeviceBackend::Cuda)
                    })
                    .and_then(|device| device.cuda_version.as_deref())
                    .unwrap_or("unknown")
            )
        } else {
            "✗ Not available".to_string()
        }
    );
    if device_info.has_cuda {
        log::info!("CUDA versions: {}", cuda_versions().describe());
    }
    log::info!(
        "Metal: {}",
        if device_info.has_metal {
            "✓ Available"
        } else {
            "✗ Not available"
        }
    );
    log::info!("Best provider: {}\n", device_info.get_best_provider());
}

fn plan_startup_models(
    model_paths: &[PathBuf],
    models: &Arc<ModelManager>,
    load_planner: &ModelLoadPlanner,
) -> Result<Vec<(PathBuf, ModelLoadPlan)>, DynError> {
    log::info!("=== Package Planning ===");
    let mut plans = Vec::with_capacity(model_paths.len());
    for model_path in model_paths {
        let model_id = models.allocate_model_id();
        let plan = load_planner.prepare(model_id, model_id, 0, model_path, None)?;
        plans.push((model_path.clone(), plan));
    }
    Ok(plans)
}

async fn prepare_managed_backends(
    config: &mut ResolvedRuntimeConfig,
    device_info: &DeviceInfo,
    startup_plans: &[(PathBuf, ModelLoadPlan)],
    model_runtime: &ModelRuntime,
    resources: &Arc<RuntimeResources>,
) -> Result<(), DynError> {
    let uses_managed_vllm = startup_plans
        .iter()
        .any(|(_, plan)| plan.uses_managed_vllm());
    let preliminary_admission = model_runtime
        .preflight_managed_vllm_admission(
            startup_plans,
            config.startup_fail_fast,
            &ManagedVllmPreflight,
        )
        .await?;

    let lazy_enabled = lazy_backends_enabled();
    if let Some(source) = uses_managed_vllm.then(certified_managed_vllm_source) {
        let validate_lazy_cache = source == CertifiedManagedVllmSource::LazyCache;
        let install_missing = source == CertifiedManagedVllmSource::Missing && lazy_enabled;
        if validate_lazy_cache || install_missing {
            let manager = BackendManager::from_env(config.offline || !lazy_enabled)?;
            manager.ensure_vllm(&BackendTarget::current(device_info))?;
        }
    }

    let managed_vllm = if uses_managed_vllm {
        let prepared = ManagedVllmDeployment::prepare(
            config.state_dir.as_deref(),
            config.kv_control.socket_path.as_deref(),
            config.kv_control.lease_ttl_ms,
        )?;
        config
            .kv_control
            .apply_managed_defaults(&prepared.control_socket, &prepared.shared_pool_profiles);
        Some(prepared.deployment)
    } else {
        None
    };
    drop(preliminary_admission);
    // Every managed backend registers with the same KV coordinator, so a
    // later backend adopts the control socket an earlier one settled.
    let managed_sglang = if startup_plans
        .iter()
        .any(|(_, plan)| plan.uses_managed_sglang())
    {
        for (_, plan) in startup_plans
            .iter()
            .filter(|(_, plan)| plan.uses_managed_sglang())
        {
            validate_managed_sglang_launch_policy(plan.manifest())?;
        }
        // As for vLLM: the manager re-validates a cached pack on every start
        // and installs a missing one when lazy backends are enabled.
        let source = certified_managed_sglang_source();
        let validate_lazy_cache = source == CertifiedManagedSglangSource::LazyCache;
        let install_missing = source == CertifiedManagedSglangSource::Missing && lazy_enabled;
        if validate_lazy_cache || install_missing {
            let manager = BackendManager::from_env(config.offline || !lazy_enabled)?;
            manager.ensure_sglang(&BackendTarget::current(device_info))?;
        }
        let prepared = prepare_managed_sglang(
            config.state_dir.as_deref(),
            config.kv_control.socket_path.as_deref(),
            config.kv_control.lease_ttl_ms,
        )?;
        config
            .kv_control
            .apply_managed_defaults(&prepared.control_socket, &prepared.shared_pool_profiles);
        Some(prepared.deployment)
    } else {
        None
    };
    config.kv_control.validate(&config.transport)?;
    // vLLM first: the deployments are used in this order.
    if let Some(deployment) = managed_vllm {
        resources.install_managed_server(deployment)?;
    }
    if let Some(deployment) = managed_sglang {
        resources.install_managed_server(deployment)?;
    }
    install_pack_hosts(config, startup_plans, resources)
}

/// Install the hosts of backend packs: one for the packs that load into this
/// process, one for the packs that run as adapter processes.
///
/// The host of managed packs is connected to the KV control plane when one
/// runs: the operator's, a managed server's, or the host's own when a model
/// that starts with the runtime is on a pack that takes its KV memory from
/// the engine. Without one the host refuses such a pack.
fn install_pack_hosts(
    config: &mut ResolvedRuntimeConfig,
    startup_plans: &[(PathBuf, ModelLoadPlan)],
    resources: &RuntimeResources,
) -> Result<(), DynError> {
    resources.install_pack_host(NativePackHost::shared())?;
    let a_startup_pack_takes_kv = cfg!(unix)
        && startup_plans
            .iter()
            .any(|(_, plan)| plan.uses_managed_pack_kv());
    let managed = if config.kv_control.socket_path.is_some() || a_startup_pack_takes_kv {
        let prepared = ManagedPackHost::prepare(
            config.state_dir.as_deref(),
            config.kv_control.socket_path.as_deref(),
            config.kv_control.lease_ttl_ms,
        )?;
        config
            .kv_control
            .apply_managed_defaults(&prepared.control_socket, &[]);
        prepared.host
    } else {
        ManagedPackHost::new(config.state_dir.as_deref())?
    };
    resources.install_pack_host(managed)?;
    Ok(())
}

/// `KAPSL_LAZY_BACKENDS` (default on) lets the runtime install a missing
/// signed backend pack on first use.
fn lazy_backends_enabled() -> bool {
    std::env::var("KAPSL_LAZY_BACKENDS")
        .ok()
        .is_none_or(|value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
}

/// A startup model that did not load.
struct StartupLoadFailure {
    model_id: u32,
    model_path: PathBuf,
    /// How the model is listed while it is not loaded.
    stopped: ModelInfo,
    error: DynError,
}

/// The registry entry of a startup model that is not loaded: what its package
/// says about it, no device, and inactive.
fn stopped_startup_model(plan: &ModelLoadPlan, model_path: &Path) -> ModelInfo {
    let manifest = plan.manifest();
    let mut info = ModelInfo::new(
        plan.base_model_id(),
        manifest.project_name.clone(),
        manifest.version.clone(),
        manifest.framework.clone(),
        "none".to_string(),
        "basic".to_string(),
        model_path.to_string_lossy().to_string(),
    )
    .with_model_axes(
        manifest.format.clone(),
        manifest.model_type.clone(),
        manifest.task.clone(),
        manifest.preprocess_kind(),
    );
    info.status = ModelStatus::Inactive;
    info
}

/// Decide what startup does about the models that did not load.
///
/// One model that does not fit used to stop the runtime, and with it the
/// models that had loaded and were healthy (#324). Now the runtime serves what
/// loaded. A failed model stays listed as inactive with the reason, and keeps
/// its ID and package path so `POST /api/models/start` can load it later. The
/// runtime still stops when nothing loaded, or when the operator asked for
/// that with `--fail-fast`.
fn settle_startup_failures(
    failures: Vec<StartupLoadFailure>,
    loaded: usize,
    fail_fast: bool,
    models: &ModelManager,
) -> Result<(), DynError> {
    if failures.is_empty() {
        return Ok(());
    }
    if fail_fast || loaded == 0 {
        for failure in &failures {
            models.release_model_id(failure.model_id);
        }
        let first = failures.into_iter().next().expect("checked non-empty");
        return Err(first.error);
    }
    for failure in failures {
        log::error!(
            "Model {} `{}` did not load: {}",
            failure.model_id,
            failure.stopped.name,
            failure.error
        );
        log::error!(
            "Serving the {} model(s) that loaded. `{}` is listed as inactive and can be started with POST /api/models/start once it fits. Pass --fail-fast to stop the runtime instead when a startup model fails",
            loaded,
            failure.stopped.name
        );
        models.registry().upsert(failure.stopped);
        models.record_load_failure(
            failure.model_id,
            Some(failure.model_path),
            failure.error.to_string(),
        );
    }
    Ok(())
}

async fn load_startup_models(
    startup_plans: Vec<(PathBuf, ModelLoadPlan)>,
    model_runtime: &Arc<ModelRuntime>,
    models: &Arc<ModelManager>,
    auto_scaler: &Arc<RwLock<AutoScaler>>,
    fail_fast: bool,
) -> Result<(), DynError> {
    log::info!("=== Model Loading ===");
    let load_parallelism = resolve_model_load_parallelism(startup_plans.len());
    if startup_plans.len() > 1 {
        log::info!(
            "Loading {} model backends with parallelism {} ({}=N to override)",
            startup_plans.len(),
            load_parallelism,
            MODEL_LOAD_PARALLELISM_ENV
        );
    }

    let results = run_with_loading_async("Loading model backends", {
        let model_runtime = model_runtime.clone();
        async move {
            let results = stream::iter(startup_plans.into_iter().map(|(model_path, plan)| {
                let model_runtime = model_runtime.clone();
                let model_id = plan.base_model_id();
                let stopped = stopped_startup_model(&plan, &model_path);
                async move {
                    let started = std::time::Instant::now();
                    let result = model_runtime.load_prepared_model(plan).await;
                    if result.is_ok() {
                        model_runtime
                            .models()
                            .record_load_duration(model_id, started.elapsed());
                    }
                    (model_id, model_path, stopped, result)
                }
            }))
            .buffer_unordered(load_parallelism)
            .collect::<Vec<_>>()
            .await;
            Ok::<_, DynError>(results)
        }
    })
    .await?;

    let mut loaded = 0usize;
    let mut failures = Vec::new();
    for (model_id, model_path, stopped, result) in results {
        match result {
            Ok((pool, handles)) => {
                models.install_loaded(model_id, model_path, pool, handles);
                auto_scaler
                    .write()
                    .register_policy(model_id, ScalingPolicy::default());
                loaded += 1;
            }
            Err(error) => failures.push(StartupLoadFailure {
                model_id,
                model_path,
                stopped,
                error,
            }),
        }
    }
    settle_startup_failures(failures, loaded, fail_fast, models)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failure(model_id: u32, name: &str, error: &str) -> StartupLoadFailure {
        let model_path = PathBuf::from(format!("/models/{name}.aimod"));
        let mut stopped = ModelInfo::new(
            model_id,
            name.to_string(),
            "1.0.0".to_string(),
            "pytorch".to_string(),
            "none".to_string(),
            "basic".to_string(),
            model_path.to_string_lossy().to_string(),
        );
        stopped.status = ModelStatus::Inactive;
        StartupLoadFailure {
            model_id,
            model_path,
            stopped,
            error: error.to_string().into(),
        }
    }

    /// Three startup models, as in #324: IDs 0 to 2 are taken.
    fn three_planned_models() -> Arc<ModelManager> {
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));
        for expected in 0..3 {
            assert_eq!(models.allocate_model_id(), expected);
        }
        models
    }

    #[test]
    fn a_model_that_fails_at_startup_does_not_stop_the_models_that_loaded() {
        let models = three_planned_models();
        let outcome = settle_startup_failures(
            vec![failure(
                2,
                "coder15",
                "CUDA device 0 exceeded its safe memory budget",
            )],
            2,
            false,
            &models,
        );
        assert!(outcome.is_ok(), "the two loaded models keep running");

        // The failed model is listed, stopped, with the reason.
        let listed = models.registry().get(2).expect("failed model is listed");
        assert_eq!(listed.name, "coder15");
        assert_eq!(listed.status, ModelStatus::Inactive);
        assert_eq!(
            models.load_error(2).as_deref(),
            Some("CUDA device 0 exceeded its safe memory budget")
        );
        // It keeps its package path and its ID, so it can be started again
        // and no other model takes its place.
        assert_eq!(
            models.model_path(2),
            Some(PathBuf::from("/models/coder15.aimod"))
        );
        assert!(!models.contains_pool(2));
        assert_eq!(models.allocate_model_id(), 3);
    }

    #[test]
    fn startup_still_stops_when_no_model_loaded() {
        let models = three_planned_models();
        let error = settle_startup_failures(
            vec![
                failure(1, "qwen05", "first failure"),
                failure(0, "qwen15", "second failure"),
            ],
            0,
            false,
            &models,
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "first failure");
        assert!(models.registry().get(0).is_none());
        assert!(models.registry().get(1).is_none());
        assert_eq!(models.load_error(1), None);
    }

    #[test]
    fn fail_fast_stops_startup_on_the_first_failed_model() {
        let models = three_planned_models();
        let error = settle_startup_failures(
            vec![failure(2, "coder15", "does not fit")],
            2,
            true,
            &models,
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "does not fit");
        assert!(models.registry().get(2).is_none());
        // The ID goes back, as it did before.
        assert_eq!(models.allocate_model_id(), 2);
    }

    #[test]
    fn a_startup_without_failures_changes_nothing() {
        let models = three_planned_models();
        assert!(settle_startup_failures(Vec::new(), 3, false, &models).is_ok());
        assert!(settle_startup_failures(Vec::new(), 3, true, &models).is_ok());
        assert!(models.registry().list().is_empty());
    }
}
