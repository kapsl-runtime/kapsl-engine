//! Ordered construction and execution of the server runtime.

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
use kapsl_backend_host::NativePackHost;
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
    spawn_auto_scaler_task, spawn_idle_unload_task, spawn_memory_reclaim_task, unread_model_info,
    AutoScalerTaskConfig, IdleReloader, IdleUnloadTaskConfig, MemoryReclaimTaskConfig,
    ModelManager, ModelRuntime,
};
use kapsl_engine_core::runtime::resources::{
    cuda_versions, Placement, RuntimeMonitor, RuntimeMonitorConfig, RuntimeResources,
};
use kapsl_engine_core::runtime::serving::InferenceService;
use kapsl_hal::device::DeviceInfo;
use kapsl_http::server::{
    preflight_http_bind, start_http_server, HttpServerConfig, HttpServerDependencies,
};
use kapsl_managed_host::ManagedPackHost;
use kapsl_retrieval::extensions::ExtensionService;
use kapsl_retrieval::rag::RagService;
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

    pub(crate) async fn prepare(mut self) -> Result<PreparedServerRuntime, DynError> {
        // Map engine CUDA devices to the CUDA runtime's visible ordinals before any
        // model is planned: admission denies a request for a device this process
        // cannot see (for example one hidden by `CUDA_VISIBLE_DEVICES`). When the
        // process can use none of them, everything planned from here on treats
        // the host as CPU-only.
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
        let fail_fast = self.config.startup_fail_fast;
        let (startup_plans, unplanned) = plan_startup_models(
            &self.config.model_paths,
            &models,
            fail_fast,
            |model_id, path| plan_startup_model(model_id, path, &load_planner, &self.device_info),
        )?;
        // Before the memory authority reads how much GPU memory is free.
        let runs_containers = startup_plans
            .iter()
            .any(|(_, plan)| plan.runs_in() == Placement::Container);
        remove_leftover_containers(self.config.state_dir.clone(), runs_containers).await;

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
        let cpu_replicas = count_cpu_startup_replicas(startup_plans.iter().map(|(_, plan)| plan));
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
        self.config.kv_control.validate(&self.config.transport)?;
        install_pack_hosts(
            &mut self.config,
            &startup_plans,
            &resources,
            &self.device_info,
        )?;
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
            Arc::clone(resources.elastic_kv()),
        );
        load_startup_models(
            startup_plans,
            unplanned,
            &model_runtime,
            &models,
            &auto_scaler,
            fail_fast,
        )
        .await?;

        // Serving threads may read sizing variables after this point, so later
        // model loads reuse the already-resolved values.
        seal_env_auto_sizing();

        Ok(PreparedServerRuntime {
            config: self.config,
            registry,
            resources,
            model_runtime,
            inference,
            auto_scaler,
            monitor,
            kv_control_task,
        })
    }
}

impl PreparedServerRuntime {
    pub(crate) async fn run(self, startup_started_at: Instant) -> Result<(), DynError> {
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
        let rag = RagService::open(&config.state_layout.rag_root)?;
        let extensions = ExtensionService::open(
            &config.state_layout.extensions_root,
            &config.state_layout.extensions_config_root,
            rag.clone(),
        )?;
        let http_server = start_http_server(
            HttpServerConfig {
                bind_addr: config.http_bind_addr,
                port: config.http_port,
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
                rag,
                extensions,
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
        // Pack hosts with elastic KV pools, and the elastic pools of
        // in-process backends, report refused growth. The sender kept here
        // lives as long as the supervisor runs, so the task keeps listening
        // also when no host takes a clone.
        let (kv_growth_sender, kv_growth) = tokio::sync::mpsc::channel(16);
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

/// The startup models that can be loaded, with their plans, and those that
/// failed before that.
type StartupPlans<Plan> = (Vec<(PathBuf, Plan)>, Vec<StartupLoadFailure>);

/// Plan the load of every startup model with `plan`.
///
/// A package that cannot be planned, for example because it has no
/// `metadata.json`, fails alone, as a model that cannot be loaded does. The
/// error is for a runtime that stops because of it, before anything is
/// loaded: see [`settle_startup_failures`].
fn plan_startup_models<Plan>(
    model_paths: &[PathBuf],
    models: &ModelManager,
    fail_fast: bool,
    plan: impl Fn(u32, &Path) -> Result<Plan, DynError>,
) -> Result<StartupPlans<Plan>, DynError> {
    log::info!("=== Package Planning ===");
    let mut plans = Vec::with_capacity(model_paths.len());
    let mut failures = Vec::new();
    for model_path in model_paths {
        let model_id = models.allocate_model_id();
        match plan(model_id, model_path) {
            Ok(plan) => plans.push((model_path.clone(), plan)),
            Err(error) => {
                failures.push(StartupLoadFailure {
                    model_id,
                    model_path: model_path.clone(),
                    stopped: unread_startup_model(model_id, model_path),
                    error,
                });
                if fail_fast {
                    break;
                }
            }
        }
    }
    if fail_fast || plans.is_empty() {
        settle_startup_failures(std::mem::take(&mut failures), 0, fail_fast, models)?;
    }
    Ok((plans, failures))
}

fn plan_startup_model(
    model_id: u32,
    model_path: &Path,
    load_planner: &ModelLoadPlanner,
    #[cfg_attr(not(feature = "gpu-device-pool"), allow(unused_variables))] device_info: &DeviceInfo,
) -> Result<ModelLoadPlan, DynError> {
    let plan = load_planner.prepare(model_id, model_id, 0, model_path, None)?;
    // The device pools are sized for all startup models at once. A model
    // whose own demand cannot be told must not fail that for the others.
    #[cfg(feature = "gpu-device-pool")]
    device_memory_bootstrap_plan(std::iter::once(&plan), device_info)?;
    Ok(plan)
}

/// Remove the backend containers that an engine before this one left behind.
/// Whatever goes wrong with that, this engine starts.
async fn remove_leftover_containers(state_dir: Option<PathBuf>, runs_containers: bool) {
    let removal = tokio::task::spawn_blocking(move || {
        ManagedPackHost::remove_leftover_containers(state_dir.as_deref(), runs_containers)
    });
    if let Err(error) = removal.await {
        log::warn!("the search for leftover backend containers did not finish: {error}");
    }
}

/// Install the hosts of backend packs: one for the packs that load into this
/// process, one for the packs that run as adapter processes.
///
/// The host of managed packs is connected to the KV control plane when one
/// runs: the operator's, or the host's own when a model
/// that starts with the runtime is on a pack that takes its KV memory from
/// the engine. Without one the host refuses such a pack.
fn install_pack_hosts(
    config: &mut ResolvedRuntimeConfig,
    startup_plans: &[(PathBuf, ModelLoadPlan)],
    resources: &RuntimeResources,
    device_info: &DeviceInfo,
) -> Result<(), DynError> {
    resources.install_pack_host(NativePackHost::shared())?;
    let a_startup_pack_takes_kv = cfg!(unix)
        && startup_plans
            .iter()
            .any(|(_, plan)| plan.uses_managed_pack_kv());
    let managed = if config.kv_control.socket_path.is_some() || a_startup_pack_takes_kv {
        let prepared = ManagedPackHost::prepare(
            config.state_dir.as_deref(),
            &device_info.devices,
            config.kv_control.socket_path.as_deref(),
            config.kv_control.lease_ttl_ms,
        )?;
        config
            .kv_control
            .adopt_control_socket(&prepared.control_socket);
        prepared.host
    } else {
        ManagedPackHost::new(config.state_dir.as_deref(), &device_info.devices)?
    };
    resources.install_pack_host(managed)?;
    Ok(())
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

/// The registry entry of a startup model that has no plan: its file name, no
/// device, and inactive.
fn unread_startup_model(model_id: u32, model_path: &Path) -> ModelInfo {
    let mut info = unread_model_info(model_id, model_path, "none");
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
            "Serving the {} model(s) that loaded. `{}` is listed as inactive and can be started with POST /api/models/start once the cause is fixed. Pass --fail-fast to stop the runtime instead when a startup model fails",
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

/// Load the planned startup models, and settle what becomes of those that did
/// not load, the `unplanned` ones included.
async fn load_startup_models(
    startup_plans: Vec<(PathBuf, ModelLoadPlan)>,
    unplanned: Vec<StartupLoadFailure>,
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

    let install = |model_id: u32, model_path: PathBuf, pool, handles| {
        models.install_loaded(model_id, model_path, pool, handles);
        auto_scaler
            .write()
            .register_policy(model_id, ScalingPolicy::default());
    };
    let mut loaded = 0usize;
    let mut refused = Vec::new();
    for (model_id, model_path, stopped, result) in results {
        match result {
            Ok((pool, handles)) => {
                install(model_id, model_path, pool, handles);
                loaded += 1;
            }
            Err(error) => refused.push(StartupLoadFailure {
                model_id,
                model_path,
                stopped,
                error,
            }),
        }
    }

    // The loads ran side by side. A model can be refused for memory the
    // others hold and do not use: a KV pool starts large and shrinks once it
    // is idle, so the same model fits a minute later (#485). Now that the
    // loaded models are installed they can be asked for that memory, and
    // each refused model is loaded once more, one after the other.
    let mut failures = unplanned;
    for failure in refused {
        let StartupLoadFailure {
            model_id,
            model_path,
            stopped,
            error,
        } = failure;
        let _lifecycle = models.lock_lifecycle(model_id).await;
        match model_runtime
            .load_refused_startup_model(model_id, &model_path, error)
            .await
        {
            Ok((pool, handles)) => {
                install(model_id, model_path, pool, handles);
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
    use kapsl_engine_core::runtime::model::inspect_serving_manifest;

    /// Write `<name>.aimod` in `dir`, with or without its `metadata.json`.
    fn package(dir: &Path, name: &str, with_metadata: bool) -> PathBuf {
        let path = dir.join(format!("{name}.aimod"));
        let file = std::fs::File::create(&path).unwrap();
        let mut archive = tar::Builder::new(flate2::write::GzEncoder::new(
            file,
            flate2::Compression::fast(),
        ));
        let mut add = |entry: &str, bytes: &[u8]| {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            archive.append_data(&mut header, entry, bytes).unwrap();
        };
        if with_metadata {
            let manifest = serde_json::json!({
                "project_name": name,
                "framework": "onnx",
                "version": "1.0.0",
                "created_at": "",
                "model_file": "model.onnx",
            });
            add("metadata.json", manifest.to_string().as_bytes());
        }
        add("model.onnx", b"model");
        archive.into_inner().unwrap().finish().unwrap();
        path
    }

    /// Plans a model as far as reading its package goes, which needs no
    /// backend pack.
    fn read_package(_: u32, path: &Path) -> Result<String, DynError> {
        Ok(inspect_serving_manifest(path)?.project_name)
    }

    #[test]
    fn a_package_without_metadata_does_not_stop_the_other_models() {
        let dir = tempfile::tempdir().unwrap();
        let paths = [
            package(dir.path(), "broken", false),
            package(dir.path(), "healthy", true),
            dir.path().join("missing.aimod"),
        ];
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));

        let (plans, unplanned) = plan_startup_models(&paths, &models, false, read_package)
            .expect("the healthy model is still loaded");

        assert_eq!(plans, [(paths[1].clone(), "healthy".to_string())]);
        let failed: Vec<u32> = unplanned.iter().map(|failure| failure.model_id).collect();
        assert_eq!(failed, [0, 2]);

        // Once the healthy model has loaded, the others are listed as stopped
        // with the reason, under the IDs their place on the command line gave
        // them.
        settle_startup_failures(unplanned, plans.len(), false, &models).unwrap();
        let listed = models
            .registry()
            .get(0)
            .expect("the broken model is listed");
        assert_eq!(listed.name, "broken");
        assert_eq!(listed.status, ModelStatus::Inactive);
        assert_eq!(listed.device, "none");
        let reason = models.load_error(0).expect("the reason is kept");
        assert!(
            reason.contains("does not contain metadata.json"),
            "{reason}"
        );
        assert_eq!(models.model_path(0), Some(paths[0].clone()));
        assert!(models.load_error(2).is_some());
        assert_eq!(models.allocate_model_id(), 3);
    }

    #[test]
    fn startup_stops_before_it_loads_when_no_package_can_be_read() {
        let dir = tempfile::tempdir().unwrap();
        let paths = [package(dir.path(), "broken", false)];
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));

        let error = plan_startup_models(&paths, &models, false, read_package)
            .err()
            .expect("nothing is left to serve");

        assert!(
            error.to_string().contains("does not contain metadata.json"),
            "{error}"
        );
        assert!(models.registry().list().is_empty());
    }

    #[test]
    fn fail_fast_stops_at_the_first_package_that_cannot_be_read() {
        let dir = tempfile::tempdir().unwrap();
        let paths = [
            package(dir.path(), "healthy", true),
            package(dir.path(), "broken", false),
            package(dir.path(), "never-read", true),
        ];
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));
        let read = std::cell::Cell::new(0);

        let error = plan_startup_models(&paths, &models, true, |model_id, path| {
            read.set(read.get() + 1);
            read_package(model_id, path)
        })
        .err()
        .expect("--fail-fast stops the runtime");

        assert!(
            error.to_string().contains("does not contain metadata.json"),
            "{error}"
        );
        assert_eq!(read.get(), 2);
    }

    #[test]
    fn a_runtime_without_startup_models_has_nothing_to_settle() {
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));
        for fail_fast in [false, true] {
            let (plans, unplanned) =
                plan_startup_models(&[], &models, fail_fast, read_package).unwrap();
            assert!(plans.is_empty() && unplanned.is_empty());
        }
    }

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
