use crate::paths::display_path;
use crate::runtime::model::load_plan::ModelLoadPlan;
use crate::runtime::model::pack_replica::load_pack_replica;
use crate::runtime::resources::RuntimeResources;
use crate::DynError;
use kapsl_core::ModelInfo;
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

/// Turn one immutable load plan into a fully loaded scheduler replica on the
/// plan's backend pack.
pub(super) async fn load_replica(
    plan: ModelLoadPlan,
    role: ReplicaLoadRole,
    device_info: &DeviceInfo,
    resources: Arc<RuntimeResources>,
    shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
) -> Result<LoadedReplica, DynError> {
    log_package_plan(&plan);
    load_pack_replica(plan, role, device_info, resources, shared_metrics).await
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
        "  Backend pack: {} version {} ({})",
        plan.pack.pack_name(),
        plan.pack.pack().pack_version,
        plan.pack.decision.reason
    );
    log::info!(
        "  Queue overflow policy: {}",
        plan.queue_overflow_policy.as_str()
    );
    log::info!("  Priority weight: {}", plan.priority_weight);
}
