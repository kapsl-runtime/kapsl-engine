use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ReplicaLoadRole {
    Primary,
    Autoscaled,
}

impl ReplicaLoadRole {
    fn is_primary(self) -> bool {
        self == Self::Primary
    }

    fn selection_context(self, plan: &ModelLoadPlan) -> String {
        match self {
            Self::Primary => format!("model {}", plan.base_model_id),
            Self::Autoscaled => format!("model {} replica {}", plan.base_model_id, plan.replica_id),
        }
    }

    fn load_context(self, plan: &ModelLoadPlan, device_id: Option<usize>) -> String {
        match (self, plan.use_pipeline_backend, device_id) {
            (Self::Primary, true, _) => {
                format!("Failed to load pipeline model {}", plan.base_model_id)
            }
            (Self::Primary, false, Some(device_id)) => format!(
                "Failed to load model {} on device {}",
                plan.base_model_id, device_id
            ),
            (Self::Autoscaled, true, _) => {
                format!("Failed to load pipeline replica {}", plan.replica_id)
            }
            (Self::Autoscaled, false, _) => {
                format!("Failed to load replica {}", plan.replica_id)
            }
            (Self::Primary, false, None) => {
                format!("Failed to load model {}", plan.base_model_id)
            }
        }
    }
}

pub(super) struct LoadedReplica {
    pub(super) scheduler: Arc<Scheduler>,
    pub(super) swap_handles: Vec<EngineHandle>,
    pub(super) model_info: ModelInfo,
}

struct ManagedVllmSchedulerMetrics {
    metrics: kapsl_monitor::metrics::KapslMetrics,
    model: String,
    replica: String,
}

impl kapsl_scheduler::SchedulerObserver for ManagedVllmSchedulerMetrics {
    fn observe_queue_wait(
        &self,
        _priority: kapsl_scheduler::Priority,
        operation: &'static str,
        elapsed: Duration,
    ) {
        self.metrics
            .managed_vllm
            .bridge_stage_seconds
            .with_label_values(&[
                self.model.as_str(),
                self.replica.as_str(),
                operation,
                "scheduler_queue",
            ])
            .observe(elapsed.as_secs_f64());
    }
}

/// Turn one immutable load plan into a fully loaded scheduler replica.
///
/// Primary and autoscaled loads share backend construction, memory admission,
/// loading, reconciliation, monitoring, and scheduler policy. `role` captures
/// only their intentional layout difference: a primary non-pipeline scheduler
/// spans its selected mesh, while one autoscaled replica remains one engine.
pub(super) async fn load_replica(
    plan: ModelLoadPlan,
    role: ReplicaLoadRole,
    device_info: &DeviceInfo,
    resources: Arc<RuntimeResources>,
    shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
) -> Result<LoadedReplica, DynError> {
    log_package_plan(&plan);

    if plan.serving_backend.selected == ResolvedServingBackend::Vllm {
        return load_managed_vllm_replica(plan, role, device_info, resources, shared_metrics).await;
    }
    if plan.serving_backend.selected == ResolvedServingBackend::Sglang {
        return load_managed_sglang_replica(plan, role, device_info, resources, shared_metrics)
            .await;
    }

    // Resolve and verify native packs before any backend library or model
    // session is constructed. Preliminary admission runs before a download.
    let memory_snapshot = resources.memory().snapshot();
    ensure_llama_cpp_backend_pack(
        &plan.loader.manifest,
        &plan.model_file_path,
        device_info,
        Some(&memory_snapshot),
    )?;
    let onnx_route = ensure_onnx_backend_pack(
        &plan.loader.manifest,
        &plan.model_file_path,
        device_info,
        Some(&memory_snapshot),
    )?;

    let needs_mesh = role.is_primary() || plan.use_pipeline_backend;
    let (mut device_mesh, mut logical_provider) = if needs_mesh {
        use kapsl_hal::device_mesh::DeviceMesh;

        let selected =
            select_mesh_devices(&plan.loader.manifest.hardware_requirements, device_info).map_err(
                |error| {
                    format!(
                        "Failed to select devices for {}: {}",
                        role.selection_context(&plan),
                        error
                    )
                },
            )?;
        let logical_provider = selected.logical_provider;
        let mesh = DeviceMesh::with_topology(selected.devices, plan.mesh_topology.clone())
            .map_err(|error| format!("Failed to create device mesh: {error}"))?;

        log::info!(
            "✓ Device Mesh initialized: {} devices, topology: {:?}",
            mesh.world_size,
            mesh.topology
        );
        if plan.use_pipeline_backend {
            if let Some(stages) = plan.pipeline_stages.as_ref() {
                if stages.len() > mesh.world_size {
                    return Err(format!(
                        "Pipeline stages ({}) exceed available devices ({})",
                        stages.len(),
                        mesh.world_size
                    )
                    .into());
                }
            }
        }

        (Some(mesh), Some(logical_provider))
    } else {
        (None, None)
    };

    // An isolated worker is another process with its own ledger. Reserve its
    // memory in this process before spawning it, and keep the reservation for
    // as long as the worker lives (MEM-08).
    let worker_memory = if plan.isolate_process {
        let domains = isolated_worker_domains(&plan, device_mesh.as_ref(), device_info);
        if domains.is_empty() {
            None
        } else {
            // A GGUF's lease is what its backend plans for an in-process load.
            #[cfg(feature = "gpu-device-pool")]
            let planned = planned_gguf_report_for_worker(
                &plan.loader.manifest,
                onnx_route.as_ref(),
                &domains,
                device_info,
                plan.backend_tuning.onnx(),
                &resources,
                plan.base_model_id,
                plan.replica_id,
                &plan.model_file_path,
            );
            #[cfg(not(feature = "gpu-device-pool"))]
            let planned: Result<kapsl_engine_api::MemoryReport, String> =
                Err("built without gpu-device-pool: the file-size estimate".to_string());
            Some(
                reserve_isolated_worker_memory(
                    &plan.model_file_path,
                    &domains,
                    &resources,
                    plan.base_model_id,
                    plan.replica_id,
                    EngineKind::resolve(&plan.loader.manifest),
                    onnx_peak_sessions(
                        EngineKind::resolve(&plan.loader.manifest),
                        &plan.backend_tuning,
                    ),
                    plan.use_pipeline_backend,
                    plan.priority_weight,
                    planned.as_ref().map_err(String::as_str),
                )
                .await?,
            )
        }
    } else {
        None
    };
    let worker = start_isolated_worker(&plan, worker_memory).await?;
    let mut engines = if let Some(worker) = worker {
        let engine_count = if role.is_primary() && !plan.use_pipeline_backend {
            device_mesh
                .as_ref()
                .map(|mesh| mesh.world_size)
                .unwrap_or(1)
        } else {
            1
        };
        (0..engine_count)
            .map(|_| {
                monitor_runtime_backend(
                    Box::new(RemoteEngine::new(plan.runtime_model_id, worker.clone())),
                    plan.base_model_id,
                    &plan.loader.manifest.version,
                    shared_metrics,
                )
            })
            .collect()
    } else if plan.use_pipeline_backend {
        let mesh = device_mesh
            .as_ref()
            .expect("pipeline loads always initialize a device mesh");
        let device_ids: Vec<usize> = (0..mesh.world_size)
            .filter_map(|rank| mesh.get_device(rank))
            .map(|device| device.id)
            .collect();
        let memory_domains: Vec<_> = (0..mesh.world_size)
            .filter_map(|rank| mesh.get_device(rank))
            .map(|device| MemoryDomain::for_provider(&device.backend.to_string(), device.id))
            .collect();
        let backend = create_pipeline_backend(
            &plan,
            onnx_route.as_ref(),
            logical_provider
                .as_deref()
                .expect("pipeline loads always select a provider"),
            &device_ids,
            &resources,
        )?;
        let backend = load_runtime_backend(
            backend,
            &plan.model_file_path,
            &memory_domains,
            &resources,
            plan.base_model_id,
            plan.replica_id,
            EngineKind::resolve(&plan.loader.manifest),
            plan.priority_weight,
            &role.load_context(&plan, None),
        )
        .await?;
        vec![monitor_runtime_backend(
            backend,
            plan.base_model_id,
            &plan.loader.manifest.version,
            shared_metrics,
        )]
    } else if role.is_primary() {
        let mesh = device_mesh
            .as_ref()
            .expect("primary loads always initialize a device mesh");
        let provider = logical_provider
            .as_deref()
            .expect("primary loads always select a provider");
        let mut engines = Vec::with_capacity(mesh.world_size);
        for rank in 0..mesh.world_size {
            let Some(device) = mesh.get_device(rank) else {
                continue;
            };
            let backend = create_runtime_backend_for_device(
                &plan.loader.manifest,
                onnx_route.as_ref(),
                provider,
                device.id,
                device_info,
                plan.backend_tuning.onnx(),
                &resources,
                plan.base_model_id,
                plan.replica_id,
            )?;
            let backend = load_runtime_backend(
                backend,
                &plan.model_file_path,
                &[MemoryDomain::for_provider(
                    &device.backend.to_string(),
                    device.id,
                )],
                &resources,
                plan.base_model_id,
                plan.replica_id,
                EngineKind::resolve(&plan.loader.manifest),
                plan.priority_weight,
                &role.load_context(&plan, Some(device.id)),
            )
            .await?;
            engines.push(monitor_runtime_backend(
                backend,
                plan.base_model_id,
                &plan.loader.manifest.version,
                shared_metrics,
            ));
        }
        engines
    } else {
        let selection =
            select_mesh_devices(&plan.loader.manifest.hardware_requirements, device_info);
        let selection = selection.map_err(|error| {
            format!(
                "Failed to select a device for {}: {}",
                role.selection_context(&plan),
                error
            )
        })?;
        logical_provider = Some(selection.logical_provider.clone());
        // `select_mesh_devices` only returns devices this process can use, so
        // there is no requested-id fallback: a raw manifest id could name a
        // device the selection just excluded.
        let device_id = selection
            .devices
            .first()
            .map(|device| device.id)
            .ok_or_else(|| format!("No usable device for {}", role.selection_context(&plan)))?;
        // Use the exact provider selected from the manifest/fallback policy.
        // The generic factory's final CPU fallback would otherwise let an
        // autoscaled CUDA/TensorRT replica silently change execution mode.
        let backend = create_runtime_backend_for_device(
            &plan.loader.manifest,
            onnx_route.as_ref(),
            &selection.logical_provider,
            device_id,
            device_info,
            plan.backend_tuning.onnx(),
            &resources,
            plan.base_model_id,
            plan.replica_id,
        )?;
        let backend = load_runtime_backend(
            backend,
            &plan.model_file_path,
            &[MemoryDomain::for_provider(
                &selection.logical_provider,
                device_id,
            )],
            &resources,
            plan.base_model_id,
            plan.replica_id,
            EngineKind::resolve(&plan.loader.manifest),
            plan.priority_weight,
            &role.load_context(&plan, Some(device_id)),
        )
        .await?;
        vec![monitor_runtime_backend(
            backend,
            plan.base_model_id,
            &plan.loader.manifest.version,
            shared_metrics,
        )]
    };

    log::info!("✓ Loaded {} engine instances", engines.len());
    let swap_handles = engines.clone();
    let scheduler_mesh = if role.is_primary() {
        Some(Arc::new(
            device_mesh
                .take()
                .expect("primary loads always initialize a device mesh"),
        ))
    } else {
        None
    };
    let scheduler = Arc::new(
        Scheduler::new_with_cpu_pool(
            std::mem::take(&mut engines),
            resources.cpu_pool().clone(),
            1,
            plan.scheduler_queue_size,
            plan.scheduler_max_micro_batch,
            plan.scheduler_queue_delay_ms,
            scheduler_mesh,
        )
        .with_queue_overflow_policy(plan.queue_overflow_policy),
    );

    let selected_provider =
        logical_provider.expect("successful model loads always select an execution provider");
    Ok(LoadedReplica {
        scheduler,
        swap_handles,
        model_info: model_info_for_plan(&plan, role, &selected_provider),
    })
}

async fn load_managed_vllm_replica(
    plan: ModelLoadPlan,
    role: ReplicaLoadRole,
    device_info: &DeviceInfo,
    resources: Arc<RuntimeResources>,
    shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
) -> Result<LoadedReplica, DynError> {
    if plan.isolate_process {
        log::info!(
            "Ignoring generic process-isolation metadata for model {}: managed vLLM already runs in a supervised child process",
            plan.base_model_id
        );
    }
    if plan.use_pipeline_backend {
        return Err("managed vLLM does not support pipeline topology".into());
    }
    let deployment = resources.managed_vllm().ok_or_else(|| {
        "managed vLLM was selected after startup without a configured backend deployment; restart Kapsl with this model in `kapsl run --model ...`"
            .to_string()
    })?;
    let selection = select_mesh_devices(&plan.loader.manifest.hardware_requirements, device_info)
        .map_err(|error| {
        format!(
            "Failed to select a CUDA device for {}: {}",
            role.selection_context(&plan),
            error
        )
    })?;
    let device_ids =
        select_managed_vllm_device_ids(&selection.devices, plan.worker_tp_degree, plan.replica_id)?;
    let memory_domains = device_ids
        .iter()
        .map(|device_id| MemoryDomain::Cuda {
            device_id: *device_id,
        })
        .collect::<Vec<_>>();
    let backend = ManagedVllmEngine::create(
        deployment,
        &plan.loader.manifest,
        &plan.model_file_path,
        plan.base_model_id,
        plan.replica_id,
        device_ids.clone(),
        plan.worker_tp_degree,
        plan.batch_size.max(1),
        shared_metrics.clone(),
    )?;
    let backend = load_runtime_backend(
        backend.into(),
        &plan.model_file_path,
        &memory_domains,
        &resources,
        plan.base_model_id,
        plan.replica_id,
        EngineKind::Native,
        plan.priority_weight,
        &role.load_context(&plan, device_ids.first().copied()),
    )
    .await?;
    let engine = monitor_runtime_backend(
        backend,
        plan.base_model_id,
        &plan.loader.manifest.version,
        shared_metrics,
    );
    let swap_handles = vec![engine.clone()];
    let scheduler_metrics = Arc::new(ManagedVllmSchedulerMetrics {
        metrics: shared_metrics.clone(),
        model: plan.loader.manifest.project_name.clone(),
        replica: plan.replica_id.to_string(),
    });
    let scheduler = Arc::new(
        Scheduler::new_with_cpu_pool(
            vec![engine],
            resources.cpu_pool().clone(),
            1,
            plan.scheduler_queue_size,
            plan.scheduler_max_micro_batch,
            plan.scheduler_queue_delay_ms,
            None,
        )
        .with_queue_overflow_policy(plan.queue_overflow_policy)
        .with_observer(scheduler_metrics),
    );
    log::info!("✓ Loaded managed vLLM engine instance");
    Ok(LoadedReplica {
        scheduler,
        swap_handles,
        model_info: model_info_for_plan(&plan, role, "vllm"),
    })
}

/// Load one SGLang replica: a supervised server on a single CUDA device whose
/// static footprint is admitted here and whose requests lease KV capacity
/// through the KV control socket.
async fn load_managed_sglang_replica(
    plan: ModelLoadPlan,
    role: ReplicaLoadRole,
    device_info: &DeviceInfo,
    resources: Arc<RuntimeResources>,
    shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
) -> Result<LoadedReplica, DynError> {
    if plan.isolate_process {
        log::info!(
            "Ignoring generic process-isolation metadata for model {}: managed SGLang already runs in a supervised child process",
            plan.base_model_id
        );
    }
    if plan.use_pipeline_backend || plan.worker_tp_degree != 1 {
        return Err(
            "managed SGLang runs one scheduler rank on one CUDA device; pipeline and tensor-parallel topologies are not supported"
                .into(),
        );
    }
    let deployment = resources
        .managed_server(ResolvedServingBackend::Sglang)
        .ok_or_else(|| {
            "managed SGLang was selected after startup without a configured backend deployment; restart Kapsl with this model in `kapsl run --model ...`"
                .to_string()
        })?;
    let selection = select_mesh_devices(&plan.loader.manifest.hardware_requirements, device_info)
        .map_err(|error| {
        format!(
            "Failed to select a CUDA device for {}: {}",
            role.selection_context(&plan),
            error
        )
    })?;
    let device_id = select_managed_vllm_device_ids(&selection.devices, 1, plan.replica_id)?[0];
    let memory_domains = [MemoryDomain::Cuda { device_id }];
    let backend = create_managed_sglang_engine(
        deployment,
        &plan.loader.manifest,
        &plan.model_file_path,
        plan.base_model_id,
        plan.replica_id,
        device_id,
        plan.batch_size.max(1),
    )?;
    let backend = load_runtime_backend(
        backend.into(),
        &plan.model_file_path,
        &memory_domains,
        &resources,
        plan.base_model_id,
        plan.replica_id,
        EngineKind::Native,
        plan.priority_weight,
        &role.load_context(&plan, Some(device_id)),
    )
    .await?;
    let engine = monitor_runtime_backend(
        backend,
        plan.base_model_id,
        &plan.loader.manifest.version,
        shared_metrics,
    );
    let swap_handles = vec![engine.clone()];
    let scheduler = Arc::new(
        Scheduler::new_with_cpu_pool(
            vec![engine],
            resources.cpu_pool().clone(),
            1,
            plan.scheduler_queue_size,
            plan.scheduler_max_micro_batch,
            plan.scheduler_queue_delay_ms,
            None,
        )
        .with_queue_overflow_policy(plan.queue_overflow_policy),
    );
    log::info!("✓ Loaded managed SGLang engine instance");
    Ok(LoadedReplica {
        scheduler,
        swap_handles,
        model_info: model_info_for_plan(&plan, role, "sglang"),
    })
}

fn create_pipeline_backend(
    plan: &ModelLoadPlan,
    onnx_route: Option<&OnnxBackendRoute>,
    logical_provider: &str,
    device_ids: &[usize],
    resources: &RuntimeResources,
) -> Result<PreparedBackend, String> {
    validate_pipeline_backend_route(EngineKind::resolve(&plan.loader.manifest), onnx_route)?;
    #[cfg(feature = "gpu-device-pool")]
    let pool_clients = if matches!(onnx_route, Some(OnnxBackendRoute::EmbeddedRollback { .. })) {
        acquire_embedded_ort_pool_clients(resources, logical_provider, device_ids)?
    } else {
        Vec::new()
    };
    let backend_device_ids: Vec<i32> = device_ids.iter().map(|&id| id as i32).collect();
    let mut backend = if EngineKind::resolve(&plan.loader.manifest).uses_onnx_session()
        || provider_policy() == "manifest"
    {
        LLMBackend::with_devices(logical_provider.to_owned(), backend_device_ids.clone())
    } else {
        LLMBackend::with_device_ids(backend_device_ids.clone())
    }
    .with_memory_owner(plan.base_model_id, plan.replica_id);
    #[cfg(feature = "gpu-device-pool")]
    {
        // An ONNX pipeline uses the pool's environment allocator only with the
        // opt-in; the other kinds follow the pool on their devices.
        let pool_allowed = !EngineKind::resolve(&plan.loader.manifest).uses_onnx_session()
            || onnx_cuda_pool_opt_in();
        backend = backend.with_env_allocators(
            pool_allowed
                && device_ids
                    .iter()
                    .any(|&device_id| resources.uses_env_allocators(device_id)),
        );
    }

    let primary_device = device_ids.first().copied().unwrap_or(0);
    let (kv_pool, kv_blocks_cap, global_sched, sched_engine_id, live_cap) =
        resources.kv().attach_engine(
            primary_device,
            plan.base_model_id,
            plan.replica_id,
            plan.priority_weight,
        );
    backend = backend
        .with_shared_pool(kv_pool)
        .with_kv_blocks_cap(kv_blocks_cap)
        .with_global_scheduler(global_sched, sched_engine_id)
        .with_live_kv_cap(live_cap)
        .with_on_engine_death({
            let kv = resources.kv().clone();
            Arc::new(move |engine_id| kv.detach_engine(engine_id))
        });
    let backend = PreparedBackend::from(Box::new(backend));
    #[cfg(feature = "gpu-device-pool")]
    let backend = backend.with_pool_clients(pool_clients);
    Ok(backend)
}

fn validate_pipeline_backend_route(
    engine_kind: EngineKind,
    onnx_route: Option<&OnnxBackendRoute>,
) -> Result<(), String> {
    match (engine_kind.uses_onnx_session(), onnx_route) {
        (true, Some(OnnxBackendRoute::EmbeddedRollback { .. })) | (false, None) => Ok(()),
        (true, Some(OnnxBackendRoute::SignedPack { .. })) => Err(
            "signed native ONNX packs do not support the embedded pipeline executor; refusing embedded ORT fallback"
                .to_string(),
        ),
        (true, None) => Err("ONNX pipeline requires an immutable backend route decision".to_string()),
        (false, Some(_)) => Err("non-ONNX pipeline received an ONNX backend route".to_string()),
    }
}

fn model_info_for_plan(
    plan: &ModelLoadPlan,
    role: ReplicaLoadRole,
    selected_provider: &str,
) -> ModelInfo {
    let manifest = &plan.loader.manifest;
    let optimization_level = manifest
        .hardware_requirements
        .graph_optimization_level
        .clone()
        .unwrap_or_else(|| "basic".to_string());
    // The registry's path is the persisted runtime asset, whose directory also
    // contains package-side tokenizer/config files. ModelManager separately
    // retains `absolute_path` for lifecycle reloads and autoscaling.
    let path = plan.model_file_path.to_string_lossy().to_string();
    let device = selected_provider.to_string();

    let model_info = match role {
        ReplicaLoadRole::Primary => ModelInfo::new(
            plan.base_model_id,
            manifest.project_name.clone(),
            manifest.version.clone(),
            manifest.framework.clone(),
            device,
            optimization_level,
            path,
        ),
        ReplicaLoadRole::Autoscaled => ModelInfo::new_replica(
            plan.runtime_model_id,
            plan.replica_id,
            plan.base_model_id,
            manifest.project_name.clone(),
            manifest.version.clone(),
            manifest.framework.clone(),
            device,
            optimization_level,
            path,
        ),
    };

    model_info.with_model_axes(
        manifest.format.clone(),
        manifest.model_type.clone(),
        manifest.task.clone(),
        manifest.preprocess_kind(),
    )
}

/// Memory domains an isolated worker will occupy: the selected mesh devices of
/// a primary load, or the first selected device of a single replica.
fn isolated_worker_domains(
    plan: &ModelLoadPlan,
    mesh: Option<&kapsl_hal::device_mesh::DeviceMesh>,
    device_info: &DeviceInfo,
) -> Vec<MemoryDomain> {
    let devices: Vec<kapsl_hal::device::Device> = match mesh {
        Some(mesh) => (0..mesh.world_size)
            .filter_map(|rank| mesh.get_device(rank).map(|device| (*device).clone()))
            .collect(),
        None => select_mesh_devices(&plan.loader.manifest.hardware_requirements, device_info)
            .map(|selection| selection.devices.into_iter().take(1).collect())
            .unwrap_or_default(),
    };
    let mut domains: Vec<MemoryDomain> = Vec::new();
    for device in &devices {
        let domain = MemoryDomain::for_provider(&device.backend.to_string(), device.id);
        if !domains.contains(&domain) {
            domains.push(domain);
        }
    }
    domains
}

fn log_package_plan(plan: &ModelLoadPlan) {
    log::info!(
        "Loading Model ID {} replica #{}: {:?}",
        plan.base_model_id,
        plan.replica_id,
        plan.absolute_path
    );
    log::info!("✓ Package loaded");
    log::info!("  Project: {}", plan.loader.manifest.project_name);
    log::info!("  Framework: {}", plan.loader.manifest.framework);
    log::info!("  Version: {}", plan.loader.manifest.version);
    log::info!(
        "  Serving backend: {} ({})",
        plan.serving_backend.selected.as_str(),
        plan.serving_backend.reason
    );
    log::info!(
        "  Queue overflow policy: {}",
        plan.queue_overflow_policy.as_str()
    );
    log::info!("  Priority weight: {}", plan.priority_weight);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_plan() -> ModelLoadPlan {
        let model_path = std::env::temp_dir().join("selected-provider-model.onnx");
        ModelLoadPlan {
            base_model_id: 7,
            runtime_model_id: 7,
            replica_id: 0,
            absolute_path: model_path.clone(),
            loader: PackageLoader::from_raw_file(&model_path).expect("test package loader"),
            model_file_path: model_path,
            serving_backend: ServingBackendDecision {
                requested: None,
                selected: ResolvedServingBackend::Builtin,
                reason: "test",
            },
            batch_size: 1,
            scheduler_queue_size: 1,
            scheduler_max_micro_batch: 1,
            scheduler_queue_delay_ms: 0,
            queue_overflow_policy: kapsl_scheduler::QueueOverflowPolicy::Block,
            priority_weight: 1,
            pipeline_stages: None,
            mesh_topology: kapsl_hal::device_mesh::MeshTopology::DataParallel,
            worker_topology: "data-parallel",
            worker_tp_degree: 1,
            use_pipeline_backend: false,
            backend_tuning: BackendLoadTuning::None,
            #[cfg(feature = "gpu-device-pool")]
            onnx_peak_concurrency: 1,
            isolate_process: false,
            isolate_strict: false,
        }
    }

    #[test]
    fn model_info_reports_selected_provider() {
        let info = model_info_for_plan(&test_plan(), ReplicaLoadRole::Primary, "cpu");

        assert_eq!(info.device, "cpu");
    }

    #[test]
    fn signed_pipeline_selection_cannot_construct_an_embedded_backend() {
        let plan = test_plan();
        let device_info = DeviceInfo {
            cpu_cores: 1,
            total_memory: 1024 * 1024 * 1024,
            os_type: "test".into(),
            os_release: "test".into(),
            has_cuda: false,
            has_metal: false,
            has_rocm: false,
            has_directml: false,
            devices: Vec::new(),
        };
        let resources = RuntimeResources::new(&device_info).unwrap();
        for profile in ["cpu", "cuda12", "tensorrt10"] {
            let route = OnnxBackendRoute::SignedPack {
                identity: crate::backend::NativeBackendPackIdentity {
                    backend: "onnx".into(),
                    profile: profile.into(),
                    pack_version: "test".into(),
                },
                reason: "explicit signed selection".into(),
            };
            let error = create_pipeline_backend(&plan, Some(&route), "cuda", &[0], &resources)
                .err()
                .expect("signed route cannot enter embedded pipeline construction");
            assert!(error.contains("refusing embedded ORT fallback"));
        }
        assert!(
            create_pipeline_backend(&plan, None, "cpu", &[0], &resources)
                .err()
                .unwrap()
                .contains("immutable backend route")
        );
        let rollback = OnnxBackendRoute::EmbeddedRollback {
            reason: "explicit rollback".into(),
        };
        assert!(create_pipeline_backend(&plan, Some(&rollback), "cpu", &[0], &resources).is_ok());
        assert!(validate_pipeline_backend_route(EngineKind::Native, Some(&rollback)).is_err());
        assert!(validate_pipeline_backend_route(EngineKind::Native, None).is_ok());
    }

    #[test]
    fn model_info_reports_runtime_assets_and_manifest_axes() {
        let mut plan = test_plan();
        plan.absolute_path = PathBuf::from("/source/model.aimod");
        plan.model_file_path = PathBuf::from("/cache/model.onnx");
        plan.loader.manifest.format = Some("onnx".to_string());
        plan.loader.manifest.model_type = Some("embedding".to_string());
        plan.loader.manifest.task = Some("embed".to_string());

        let info = model_info_for_plan(&plan, ReplicaLoadRole::Primary, "cpu");

        assert_eq!(info.model_path, "/cache/model.onnx");
        assert_eq!(info.format.as_deref(), Some("onnx"));
        assert_eq!(info.model_type.as_deref(), Some("embedding"));
        assert_eq!(info.task.as_deref(), Some("embed"));
    }
}
