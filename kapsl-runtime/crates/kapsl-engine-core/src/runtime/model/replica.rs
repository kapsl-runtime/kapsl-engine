use crate::paths::display_path;
use crate::runtime::config::select_mesh_devices;
use crate::runtime::memory::MemoryDomain;
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::backend::planned_gguf_report_for_worker;
use crate::runtime::model::backend::{
    create_runtime_backend_for_device, load_runtime_backend, monitor_runtime_backend,
    reserve_isolated_worker_memory,
};
use crate::runtime::model::load_plan::{onnx_peak_sessions, start_isolated_worker, ModelLoadPlan};
use crate::runtime::model::pack_replica::load_pack_replica;
use crate::runtime::model::serving_backend::serving_backend_strategy;
use crate::runtime::resources::RuntimeResources;
use crate::runtime::serving::RemoteEngine;
use crate::DynError;
use kapsl_core::{EngineKind, ModelInfo};
use kapsl_engine_api::EngineHandle;
use kapsl_hal::device::DeviceInfo;
use kapsl_scheduler::Scheduler;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ReplicaLoadRole {
    Primary,
    Autoscaled,
}

impl ReplicaLoadRole {
    fn is_primary(self) -> bool {
        self == Self::Primary
    }

    pub(super) fn selection_context(self, plan: &ModelLoadPlan) -> String {
        match self {
            Self::Primary => format!("model {}", plan.base_model_id),
            Self::Autoscaled => format!("model {} replica {}", plan.base_model_id, plan.replica_id),
        }
    }

    pub(super) fn load_context(self, plan: &ModelLoadPlan, device_id: Option<usize>) -> String {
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

/// Turn one immutable load plan into a fully loaded scheduler replica: on the
/// plan's backend pack, or else the way its serving backend loads one.
pub(super) async fn load_replica(
    plan: ModelLoadPlan,
    role: ReplicaLoadRole,
    device_info: &DeviceInfo,
    resources: Arc<RuntimeResources>,
    shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
) -> Result<LoadedReplica, DynError> {
    log_package_plan(&plan);
    if plan.pack.is_some() {
        return load_pack_replica(plan, role, device_info, resources, shared_metrics).await;
    }
    serving_backend_strategy(plan.serving_backend.selected)
        .load_replica(plan, role, device_info, resources, shared_metrics)
        .await
}

/// Load a replica whose engine runs inside Kapsl or in an isolated worker.
///
/// Primary and autoscaled loads share backend construction, memory admission,
/// loading, reconciliation, monitoring, and scheduler policy. `role` captures
/// only their intentional layout difference: a primary non-pipeline scheduler
/// spans its selected mesh, while one autoscaled replica remains one engine.
pub(super) async fn load_in_process_replica(
    plan: ModelLoadPlan,
    role: ReplicaLoadRole,
    device_info: &DeviceInfo,
    resources: Arc<RuntimeResources>,
    shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
) -> Result<LoadedReplica, DynError> {
    if plan.use_pipeline_backend {
        return Err(pipeline_executor_unavailable(&plan).into());
    }
    // Resolve and verify native packs before any backend library or model
    // session is constructed. Preliminary admission runs before a download.
    let memory_snapshot = resources.memory().snapshot();
    resources.backend_packs().ensure_llama_cpp_pack(
        &plan.loader.manifest,
        &plan.model_file_path,
        device_info,
        Some(&memory_snapshot),
    )?;
    let onnx_route = resources.backend_packs().ensure_onnx_pack(
        &plan.loader.manifest,
        &plan.model_file_path,
        device_info,
        Some(&memory_snapshot),
    )?;

    let (mut device_mesh, mut logical_provider) = if role.is_primary() {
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
    let worker =
        start_isolated_worker(&plan, worker_memory, resources.backend_packs().offline()).await?;
    let mut engines = if let Some(worker) = worker {
        let engine_count = if role.is_primary() {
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
    } else if role.is_primary() {
        let mesh = device_mesh
            .as_ref()
            .expect("primary loads always initialize a device mesh");
        let mut engines = Vec::with_capacity(mesh.world_size);
        for rank in 0..mesh.world_size {
            let Some(device) = mesh.get_device(rank) else {
                continue;
            };
            let backend = create_runtime_backend_for_device(
                &plan.loader.manifest,
                onnx_route.as_ref(),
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
        let backend = create_runtime_backend_for_device(
            &plan.loader.manifest,
            onnx_route.as_ref(),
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

/// The multi-device pipeline executor ran on the ONNX Runtime compiled into
/// earlier Kapsl versions. Signed backend packs do not implement it.
fn pipeline_executor_unavailable(plan: &ModelLoadPlan) -> String {
    format!(
        "model `{}` asks for the multi-device pipeline executor, which ran on the ONNX \
         Runtime compiled into earlier Kapsl versions; signed backend packs do not provide it",
        plan.loader.manifest.project_name
    )
}

pub(super) fn model_info_for_plan(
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
    let path = display_path(&plan.model_file_path);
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
    match &plan.pack {
        Some(route) => log::info!(
            "  Backend pack: {} version {} ({})",
            route.pack_name(),
            route.pack().pack_version,
            route.decision.reason
        ),
        None => log::info!(
            "  Serving backend: {} ({})",
            plan.serving_backend.selected.as_str(),
            plan.serving_backend.reason
        ),
    }
    log::info!(
        "  Queue overflow policy: {}",
        plan.queue_overflow_policy.as_str()
    );
    log::info!("  Priority weight: {}", plan.priority_weight);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::model::load_plan::BackendLoadTuning;
    use crate::runtime::model::{
        NoBackendPacks, ResolvedServingBackend, ServingBackendDecision, ServingBackendSource,
    };
    use kapsl_core::PackageLoader;
    use std::path::PathBuf;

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
                source: ServingBackendSource::Package,
                selected: ResolvedServingBackend::Builtin,
                reason: "test",
            },
            pack: None,
            batch_size: 1,
            scheduler_queue_size: 1,
            scheduler_max_micro_batch: 1,
            scheduler_queue_delay_ms: 0,
            queue_overflow_policy: kapsl_scheduler::QueueOverflowPolicy::Block,
            priority_weight: 1,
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

    #[tokio::test]
    async fn a_pipeline_load_is_refused_before_any_pack_is_fetched() {
        let mut plan = test_plan();
        plan.use_pipeline_backend = true;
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
        let resources = RuntimeResources::new(&device_info, NoBackendPacks::shared()).unwrap();
        let metrics =
            kapsl_monitor::metrics::KapslMetrics::new(&Arc::new(prometheus::Registry::new()));
        let error = load_in_process_replica(
            plan,
            ReplicaLoadRole::Primary,
            &device_info,
            resources,
            &metrics,
        )
        .await
        .err()
        .expect("signed packs have no pipeline executor");

        assert!(error.to_string().contains("multi-device pipeline executor"));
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

    #[test]
    fn model_info_shows_a_canonical_windows_path_in_its_plain_form() {
        let mut plan = test_plan();
        plan.model_file_path = PathBuf::from(r"\\?\F:\models\.kapsl-model-cache\1f3c\model.gguf");

        let info = model_info_for_plan(&plan, ReplicaLoadRole::Primary, "cpu");

        assert_eq!(
            info.model_path,
            r"F:\models\.kapsl-model-cache\1f3c\model.gguf"
        );
    }
}
