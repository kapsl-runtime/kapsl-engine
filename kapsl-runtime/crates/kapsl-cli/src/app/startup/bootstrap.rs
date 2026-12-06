//! Ordered construction and execution of worker and server runtime modes.

use crate::app::config::constants::MODEL_LOAD_PARALLELISM_ENV;
use crate::app::config::ResolvedRuntimeConfig;
use crate::app::startup::supervisor::RuntimeSupervisor;
use crate::app::terminal::{print_startup_ready, run_with_loading_async};
use crate::backend::{BackendManager, BackendTarget};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::config::without_cuda_when_none_usable;
use crate::runtime::config::{
    export_gguf_threads, resolve_model_load_parallelism, seal_env_auto_sizing,
};
use crate::runtime::managed::{
    certified_managed_sglang_source, certified_managed_vllm_source, prepare_managed_sglang,
    validate_managed_sglang_launch_policy, CertifiedManagedSglangSource,
    CertifiedManagedVllmSource, ManagedVllmDeployment,
};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::install_cuda_ordinal_map;
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::load_plan::device_memory_bootstrap_plan;
use crate::runtime::model::load_plan::{
    count_cpu_startup_replicas, ModelLoadPlan, ModelLoadPlanner,
};
use crate::runtime::model::{
    run_worker, spawn_auto_scaler_task, spawn_idle_unload_task, spawn_memory_reclaim_task,
    AutoScalerTaskConfig, IdleReloader, IdleUnloadTaskConfig, MemoryReclaimTaskConfig,
    ModelManager, ModelRuntime, WorkerRunConfig,
};
use crate::runtime::resources::{
    cuda_versions, RuntimeMonitor, RuntimeMonitorConfig, RuntimeResources,
};
use crate::runtime::serving::{InferenceService, RuntimeTransport};
#[cfg(feature = "grpc-server")]
use crate::transport::grpc::{GrpcAuthorizer, GrpcEngine};
use crate::transport::http::server::{
    preflight_http_bind, start_http_server, HttpServerConfig, HttpServerDependencies,
};
#[cfg(feature = "mcp-server")]
use crate::transport::mcp::start_runtime_mcp_server;
use crate::DynError;
use futures::{stream, StreamExt};
use kapsl_core::{AutoScaler, ModelRegistry, ScalingPolicy};
use kapsl_hal::device::DeviceInfo;
use parking_lot::RwLock;
use prometheus::Registry;
use std::path::PathBuf;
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
            let bootstrap = device_memory_bootstrap_plan(
                startup_plans.iter().map(|(_, plan)| plan),
                &self.device_info,
            )?;
            RuntimeResources::new_with_device_memory_plan(&self.device_info, &bootstrap)?
        };
        #[cfg(not(feature = "gpu-device-pool"))]
        let resources = RuntimeResources::new(&self.device_info)?;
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
            self.config
                .idle_unload
                .reload_on_request
                .then(|| IdleReloader::for_runtime(model_runtime.clone())),
        );
        load_startup_models(startup_plans, &model_runtime, &models, &auto_scaler).await?;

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
            } => run_worker(config, load_planner).await,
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
                config.auth_state.clone(),
            )
        });

        let transport =
            RuntimeTransport::build(&config.transport, inference.clone(), registry.clone())?;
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
                    Arc::new(GrpcAuthorizer(config.auth_state.clone())),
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
                auth_state: config.auth_state,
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
        )?;
        #[cfg(feature = "mcp-server")]
        let mcp_server = match mcp_settings {
            Some((bind_addr, port, allowed_hosts, auth_state)) => {
                let handle = start_runtime_mcp_server(
                    bind_addr,
                    port,
                    allowed_hosts,
                    model_runtime.models().clone(),
                    inference.clone(),
                    auth_state,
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
        // Only managed vLLM reports refused KV growth; without it the sender
        // drops here and the task serves pressure alone, if enabled.
        let (kv_growth_sender, kv_growth) = tokio::sync::mpsc::channel(16);
        if let Some(deployment) = resources.managed_vllm() {
            deployment.install_kv_growth_demand(kv_growth_sender);
        }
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
        .preflight_managed_vllm_admission(startup_plans)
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
        config.kv_control.apply_managed_defaults(&prepared);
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
        config.kv_control.socket_path = Some(prepared.control_socket);
        Some(prepared.deployment)
    } else {
        None
    };
    config.kv_control.validate(&config.transport)?;
    if let Some(deployment) = managed_vllm {
        resources.install_managed_vllm(deployment)?;
    }
    if let Some(deployment) = managed_sglang {
        resources.install_managed_server(deployment)?;
    }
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

async fn load_startup_models(
    startup_plans: Vec<(PathBuf, ModelLoadPlan)>,
    model_runtime: &Arc<ModelRuntime>,
    models: &Arc<ModelManager>,
    auto_scaler: &Arc<RwLock<AutoScaler>>,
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
                async move {
                    let started = std::time::Instant::now();
                    let result = model_runtime.load_prepared_model(plan).await;
                    if result.is_ok() {
                        model_runtime
                            .models()
                            .record_load_duration(model_id, started.elapsed());
                    }
                    (model_id, model_path, result)
                }
            }))
            .buffer_unordered(load_parallelism)
            .collect::<Vec<_>>()
            .await;
            Ok::<_, DynError>(results)
        }
    })
    .await?;

    let mut first_error = None;
    for (model_id, model_path, result) in results {
        match result {
            Ok((pool, handles)) => {
                models.install_loaded(model_id, model_path, pool, handles);
                auto_scaler
                    .write()
                    .register_policy(model_id, ScalingPolicy::default());
            }
            Err(error) => {
                models.release_model_id(model_id);
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}
