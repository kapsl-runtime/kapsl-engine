//! The port through which the runtime uses managed server deployments.
//!
//! A managed deployment runs the replicas of one serving backend (vLLM,
//! SGLang) as supervised child servers. The model runtime, the KV control
//! plane and the process entry point reach every deployment through
//! [`ManagedDeployment`]; none of them names a backend's own types. Before a
//! deployment exists, the startup admission asks through [`ManagedPreflight`].

use crate::runtime::kv::ExternalKvCoordinator;
use crate::runtime::memory::{KvGrowthDemand, KvTrimCandidate, MemoryOwner};
use crate::runtime::model::ResolvedServingBackend;
use kapsl_core::loader::Manifest;
use kapsl_engine_api::{Engine, MemoryReport};
use kapsl_monitor::metrics::KapslMetrics;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// One replica a deployment is asked to build an engine for.
pub struct ManagedReplicaRequest<'a> {
    pub manifest: &'a Manifest,
    pub model_path: &'a Path,
    pub model_id: u32,
    pub replica_id: u32,
    /// CUDA devices of the replica's ranks, in rank order.
    pub device_ids: &'a [usize],
    pub tensor_parallel_size: usize,
    pub target_concurrency: usize,
    pub metrics: &'a KapslMetrics,
}

/// The managed servers of one serving backend in this engine.
#[async_trait::async_trait]
pub trait ManagedDeployment: Send + Sync {
    /// The serving backend whose replicas this deployment runs. At most one
    /// deployment is installed per backend.
    fn backend(&self) -> ResolvedServingBackend;

    /// Name used in log lines and errors, for example `vLLM`.
    fn name(&self) -> &'static str;

    /// Give the deployment the coordinator its replicas register with.
    fn install_coordinator(&self, coordinator: Arc<ExternalKvCoordinator>) -> Result<(), String>;

    /// Where the deployment reports a refused KV growth, so the reclaim task
    /// can free memory for it.
    fn install_kv_growth_demand(&self, sender: tokio::sync::mpsc::Sender<KvGrowthDemand>);

    /// Build the engine of one replica. Nothing is launched until the engine
    /// is loaded.
    fn create_engine(
        self: Arc<Self>,
        replica: ManagedReplicaRequest<'_>,
    ) -> Result<Box<dyn Engine>, String>;

    /// Whether the model's replicas can still grow their KV capacity in place.
    fn model_has_live_resize_headroom(&self, _model_id: u32) -> bool {
        false
    }

    /// The ledger owner each replica's KV pool is charged to, as
    /// `(model ID, replica ID, owner)`.
    fn external_kv_owners(&self) -> Vec<(u32, u32, MemoryOwner)>;

    /// What each replica of the model could give back from its KV pool, as
    /// `(replica ID, candidate)`.
    fn kv_trim_candidates(&self, model_id: u32) -> Vec<(u32, KvTrimCandidate)>;

    /// Whether a live replica of this deployment registered the participant.
    fn has_kv_participant(&self, participant_id: &str) -> bool;

    /// Shrink the participant's KV pool to `target_block_count` and return
    /// the block count reached.
    async fn trim_kv(
        &self,
        participant_id: &str,
        target_block_count: u64,
        timeout: Duration,
    ) -> Result<u64, String>;

    /// Publish the deployment's KV gauges, if it has any.
    fn refresh_kv_gauges(&self) {}

    /// Stop the model's replicas and prove that their processes have exited.
    /// Returns how many were stopped.
    fn shutdown_model(&self, model_id: u32) -> Result<usize, String>;

    /// Stop every replica before the core runtime exits.
    fn shutdown_all(&self) -> Result<usize, String>;
}

/// What the runtime asks a managed backend at startup, before its deployment
/// exists: nothing is downloaded or started yet.
pub trait ManagedPreflight: Send + Sync {
    /// Refuse a package whose launch policy the backend does not support.
    fn validate_launch_policy(&self, manifest: &Manifest) -> Result<(), String>;

    /// The weights and workspace one replica would hold on `device_ids`, the
    /// CUDA devices of its ranks.
    fn memory_report(
        &self,
        manifest: &Manifest,
        model_path: &Path,
        device_ids: &[usize],
        model_id: u32,
        replica_id: u32,
    ) -> Result<MemoryReport, String>;
}
