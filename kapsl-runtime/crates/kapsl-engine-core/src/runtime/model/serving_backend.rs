//! One strategy per serving backend of the serving policy.
//!
//! A load plan the serving policy keeps names the backend that serves its
//! model ([`ResolvedServingBackend`]); its [`ServingBackendStrategy`] turns
//! the plan into a replica. Every other load is served by a backend pack.

use crate::runtime::model::load_plan::ModelLoadPlan;
use crate::runtime::model::replica::{load_in_process_replica, LoadedReplica, ReplicaLoadRole};
use crate::runtime::model::ResolvedServingBackend;
use crate::runtime::resources::RuntimeResources;
use crate::DynError;
use kapsl_hal::device::DeviceInfo;
use std::sync::Arc;

/// What the model runtime asks of a serving backend.
#[async_trait::async_trait]
pub(super) trait ServingBackendStrategy: Send + Sync {
    /// Turn one load plan into a running replica.
    async fn load_replica(
        &self,
        plan: ModelLoadPlan,
        role: ReplicaLoadRole,
        device_info: &DeviceInfo,
        resources: Arc<RuntimeResources>,
        shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
    ) -> Result<LoadedReplica, DynError>;
}

/// The strategy of a resolved backend.
pub(super) fn serving_backend_strategy(
    backend: ResolvedServingBackend,
) -> &'static dyn ServingBackendStrategy {
    match backend {
        ResolvedServingBackend::Builtin => &BuiltinBackend,
        ResolvedServingBackend::LlamaCpp => &LlamaCppBackend,
    }
}

/// Formats outside the serving-backend policy (ONNX, the native engine) and
/// packages created before `metadata.serving.backend` existed. The engine runs
/// inside Kapsl or in an isolated worker, built by the backend factory for the
/// model's format.
struct BuiltinBackend;

#[async_trait::async_trait]
impl ServingBackendStrategy for BuiltinBackend {
    async fn load_replica(
        &self,
        plan: ModelLoadPlan,
        role: ReplicaLoadRole,
        device_info: &DeviceInfo,
        resources: Arc<RuntimeResources>,
        shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
    ) -> Result<LoadedReplica, DynError> {
        load_in_process_replica(plan, role, device_info, resources, shared_metrics).await
    }
}

/// llama.cpp for GGUF models. It loads like any other engine inside Kapsl:
/// the backend factory picks the llama.cpp pack or a compiled-in GGUF engine.
struct LlamaCppBackend;

#[async_trait::async_trait]
impl ServingBackendStrategy for LlamaCppBackend {
    async fn load_replica(
        &self,
        plan: ModelLoadPlan,
        role: ReplicaLoadRole,
        device_info: &DeviceInfo,
        resources: Arc<RuntimeResources>,
        shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
    ) -> Result<LoadedReplica, DynError> {
        load_in_process_replica(plan, role, device_info, resources, shared_metrics).await
    }
}
