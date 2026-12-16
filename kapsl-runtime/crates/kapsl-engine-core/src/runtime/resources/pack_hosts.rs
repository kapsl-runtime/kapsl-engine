//! The port through which the runtime runs models on backend packs.
//!
//! A pack host runs the packs of one execution mode. One host loads native
//! packs into the engine process; another starts managed packs as supervised
//! adapter processes. The model runtime, the KV control plane and the process
//! entry point reach a host through [`PackHost`] and never name a backend.
//!
//! Which pack serves a model is decided before a host is asked: a
//! [`BackendSelector`](crate::runtime::model::BackendSelector) chooses among
//! the manifests of a [`PackCatalog`](crate::runtime::model::PackCatalog),
//! and the catalog makes the chosen pack ready.

use crate::runtime::kv::ExternalKvCoordinator;
use crate::runtime::memory::{KvGrowthDemand, KvTrimCandidate, MemoryOwner};
use crate::runtime::model::{InstalledPack, PackSettings};
use crate::runtime::resources::RuntimeResources;
use kapsl_core::loader::Manifest;
use kapsl_engine_api::Engine;
use kapsl_monitor::metrics::KapslMetrics;
use kapsl_pack_manifest::ExecutionMode;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// One replica a pack host is asked to build an engine for.
pub struct PackReplicaRequest<'a> {
    /// The installed pack that serves the model.
    pub pack: &'a InstalledPack,
    /// The pack's settings for this model. The host hands them to the pack
    /// and does not interpret them.
    pub settings: &'a PackSettings,
    pub manifest: &'a Manifest,
    pub model_path: &'a Path,
    pub model_id: u32,
    pub replica_id: u32,
    /// Devices of the replica's ranks, in rank order.
    pub device_ids: &'a [usize],
    pub tensor_parallel_size: usize,
    pub target_concurrency: usize,
    pub metrics: &'a KapslMetrics,
}

/// The host of every pack of one execution mode in this engine.
///
/// Only [`Self::execution_mode`] and [`Self::create_engine`] are required.
/// The other methods are for a host whose replicas live outside the engine
/// process: they hold KV memory the engine has to account for and reclaim,
/// and they are processes the engine has to stop. A host whose replicas are
/// engines inside the process keeps the defaults, because the model runtime
/// already owns those engines.
#[async_trait::async_trait]
pub trait PackHost: Send + Sync {
    /// The execution mode of the packs this host runs. At most one host is
    /// installed per mode.
    fn execution_mode(&self) -> ExecutionMode;

    /// Build the engine of one replica on its pack. The model is not loaded
    /// until the engine is.
    fn create_engine(
        self: Arc<Self>,
        resources: &RuntimeResources,
        replica: PackReplicaRequest<'_>,
    ) -> Result<Box<dyn Engine>, String>;

    /// Give the host the coordinator its replicas register their KV pools
    /// with.
    fn install_kv(&self, _coordinator: Arc<ExternalKvCoordinator>) -> Result<(), String> {
        Ok(())
    }

    /// Where the host reports a refused KV growth, so the reclaim task can
    /// free memory for it.
    fn install_kv_growth_demand(&self, _sender: tokio::sync::mpsc::Sender<KvGrowthDemand>) {}

    /// Whether the model's replicas can still grow their KV capacity in place.
    fn model_has_live_resize_headroom(&self, _model_id: u32) -> bool {
        false
    }

    /// The ledger owner each replica's KV pool is charged to, as
    /// `(model ID, replica ID, owner)`.
    fn external_kv_owners(&self) -> Vec<(u32, u32, MemoryOwner)> {
        Vec::new()
    }

    /// What each replica of the model could give back from its KV pool, as
    /// `(replica ID, candidate)`.
    fn kv_trim_candidates(&self, _model_id: u32) -> Vec<(u32, KvTrimCandidate)> {
        Vec::new()
    }

    /// Whether a live replica of this host registered the participant.
    fn has_kv_participant(&self, _participant_id: &str) -> bool {
        false
    }

    /// Shrink the participant's KV pool to `target_block_count` and return
    /// the block count reached.
    async fn trim_kv(
        &self,
        participant_id: &str,
        _target_block_count: u64,
        _timeout: Duration,
    ) -> Result<u64, String> {
        Err(format!(
            "the host of {} packs has no KV participant `{participant_id}`",
            self.execution_mode().as_str()
        ))
    }

    /// Publish the host's KV gauges, if it has any.
    fn refresh_kv_gauges(&self) {}

    /// Stop the model's replicas and prove that they are gone. Returns how
    /// many the host stopped.
    fn shutdown_model(&self, _model_id: u32) -> Result<usize, String> {
        Ok(0)
    }

    /// Stop every replica before the core runtime exits. Returns how many
    /// the host stopped.
    fn shutdown_all(&self) -> Result<usize, String> {
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::model::NoBackendPacks;
    use kapsl_hal::device::DeviceInfo;

    /// A host that only names its mode: every other answer is the default.
    struct ModeOnly(ExecutionMode);

    #[async_trait::async_trait]
    impl PackHost for ModeOnly {
        fn execution_mode(&self) -> ExecutionMode {
            self.0
        }

        fn create_engine(
            self: Arc<Self>,
            _resources: &RuntimeResources,
            _replica: PackReplicaRequest<'_>,
        ) -> Result<Box<dyn Engine>, String> {
            Err("this host builds no engine".to_string())
        }
    }

    fn resources() -> Arc<RuntimeResources> {
        let host = DeviceInfo {
            cpu_cores: 1,
            total_memory: 10 * 1024 * 1024,
            os_type: "test".to_string(),
            os_release: "test".to_string(),
            has_cuda: false,
            has_metal: false,
            has_rocm: false,
            has_directml: false,
            devices: Vec::new(),
        };
        RuntimeResources::new(&host, NoBackendPacks::shared()).unwrap()
    }

    #[test]
    fn one_host_is_installed_per_execution_mode() {
        let resources = resources();
        assert!(resources.pack_host(ExecutionMode::Native).is_none());

        let install = |mode| resources.install_pack_host(Arc::new(ModeOnly(mode)));
        install(ExecutionMode::Native).unwrap();
        install(ExecutionMode::Managed).unwrap();
        assert_eq!(
            install(ExecutionMode::Native).unwrap_err(),
            "a host of native backend packs is already installed"
        );

        let modes: Vec<ExecutionMode> = resources
            .pack_hosts()
            .iter()
            .map(|host| host.execution_mode())
            .collect();
        assert_eq!(modes, [ExecutionMode::Native, ExecutionMode::Managed]);
        let managed = resources.pack_host(ExecutionMode::Managed).unwrap();
        assert_eq!(managed.execution_mode(), ExecutionMode::Managed);
    }

    #[tokio::test]
    async fn a_host_of_in_process_replicas_keeps_the_defaults() {
        let host = ModeOnly(ExecutionMode::Native);
        assert!(!host.model_has_live_resize_headroom(1));
        assert!(host.external_kv_owners().is_empty());
        assert!(host.kv_trim_candidates(1).is_empty());
        assert!(!host.has_kv_participant("replica-1"));
        assert_eq!(
            host.trim_kv("replica-1", 8, Duration::from_secs(1))
                .await
                .unwrap_err(),
            "the host of native packs has no KV participant `replica-1`"
        );
        assert_eq!(host.shutdown_model(1), Ok(0));
        assert_eq!(host.shutdown_all(), Ok(0));
    }
}
