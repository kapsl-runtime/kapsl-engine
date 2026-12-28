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
use crate::runtime::memory::{
    KvGrowthDemand, KvServing, KvTrimCandidate, MemoryDomain, MemoryOwner,
};
use crate::runtime::model::{InstalledPack, PackSettings};
#[cfg(test)]
use crate::runtime::resources::{LifecycleStage, TearDown};
use crate::runtime::resources::{Placement, ReplicaLifecycle, RuntimeResources};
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
    /// What the engine does with its KV memory for this model. A host of
    /// packs that take their KV memory from the engine acts on it.
    pub kv: KvServing,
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
/// Only [`Self::execution_mode`] and [`Self::spin_up`] are required. A host
/// answers [`Self::replica_lifecycles`] for the replicas it spun up, so that
/// the runtime can idle them and tear them down. The other methods are for a
/// host whose replicas live outside the engine process: they hold KV memory
/// the engine has to account for and reclaim. A host whose replicas are
/// engines inside the process keeps those defaults.
#[async_trait::async_trait]
pub trait PackHost: Send + Sync {
    /// The execution mode of the packs this host runs. At most one host is
    /// installed per mode.
    fn execution_mode(&self) -> ExecutionMode;

    /// Whether this host runs replicas in `placement`. A host runs them
    /// where the packs of its mode are made to run, unless it says
    /// otherwise.
    fn runs_in(&self, placement: Placement) -> bool {
        placement == Placement::of_pack(self.execution_mode())
    }

    /// Spin up one replica on its pack: start what its backend runs in and
    /// build its engine. The model is not loaded until the engine is.
    fn spin_up(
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

    /// The full ID of each container the host created that may still exist,
    /// whatever its replica is doing. A container's processes are not below
    /// the engine in the process tree, so this is how the runtime tells that
    /// the GPU memory they hold is Kapsl's.
    fn container_ids(&self) -> Vec<String> {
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

    /// The memory the engine's KV control plane last refused the backend of
    /// a replica for lack of, per memory domain: the least its KV pool
    /// needs. `None` when its last request was granted, or when it asked
    /// for none. A refusal is handed out once.
    ///
    /// Such a backend asks for its KV memory while it loads, and the load
    /// then fails with the backend's own error. With this the runtime
    /// knows how much memory the load was short of.
    fn take_refused_kv_grant(
        &self,
        _model_id: u32,
        _replica_id: u32,
    ) -> Option<Vec<(MemoryDomain, usize)>> {
        None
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

    /// The lifecycle of each replica of the model that this host spun up
    /// and that is not gone. The runtime idles and tears down the model's
    /// replicas through them.
    fn replica_lifecycles(&self, _model_id: u32) -> Vec<Arc<dyn ReplicaLifecycle>> {
        Vec::new()
    }

    /// Stop every replica before the core runtime exits. Returns how many
    /// the host stopped.
    fn shutdown_all(&self) -> Result<usize, String> {
        Ok(0)
    }
}

/// `(model ID, replica ID, bytes per memory domain)`: a KV grant the control
/// plane refused the backend of a replica.
#[cfg(test)]
pub(crate) type RefusedKvGrant = (u32, u32, Vec<(MemoryDomain, usize)>);

/// A host of managed packs for tests: it answers from the values it was
/// given and records what the runtime asked of it.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct ScriptedPackHost {
    pub(crate) kv_owners: Vec<(u32, u32, MemoryOwner)>,
    pub(crate) container_ids: Vec<String>,
    /// `(model ID, replica ID, candidate)`.
    pub(crate) trim_candidates: Vec<(u32, u32, KvTrimCandidate)>,
    /// The KV grants the control plane refused, each handed out once.
    pub(crate) refused_kv_grants: std::sync::Mutex<Vec<RefusedKvGrant>>,
    /// When set, idling or tearing down a replica fails with this message.
    pub(crate) tear_down_error: Arc<std::sync::Mutex<Option<String>>>,
    pub(crate) calls: Arc<std::sync::Mutex<Vec<String>>>,
}

/// The one replica a scripted host answers for each model.
#[cfg(test)]
struct ScriptedLifecycle {
    model_id: u32,
    tear_down_error: Arc<std::sync::Mutex<Option<String>>>,
    calls: Arc<std::sync::Mutex<Vec<String>>>,
}

#[cfg(test)]
impl ScriptedLifecycle {
    fn end(&self, call: &str) -> TearDown {
        if let Some(error) = self.tear_down_error.lock().unwrap().clone() {
            return TearDown::Unproven(error);
        }
        self.calls
            .lock()
            .unwrap()
            .push(format!("{call} model {}", self.model_id));
        TearDown::Proven
    }
}

#[cfg(test)]
impl ReplicaLifecycle for ScriptedLifecycle {
    fn replica_id(&self) -> u32 {
        0
    }

    fn placement(&self) -> Placement {
        Placement::Process
    }

    fn stage(&self) -> LifecycleStage {
        LifecycleStage::Ready
    }

    fn idle(&self) -> TearDown {
        self.end("idle")
    }

    fn tear_down(&self) -> TearDown {
        self.end("tear down")
    }
}

#[cfg(test)]
impl ScriptedPackHost {
    fn record(&self, call: String) {
        self.calls.lock().unwrap().push(call);
    }

    pub(crate) fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }
}

#[cfg(test)]
#[async_trait::async_trait]
impl PackHost for ScriptedPackHost {
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::Managed
    }

    fn spin_up(
        self: Arc<Self>,
        _resources: &RuntimeResources,
        _replica: PackReplicaRequest<'_>,
    ) -> Result<Box<dyn Engine>, String> {
        Err("the scripted host builds no engine".to_string())
    }

    fn external_kv_owners(&self) -> Vec<(u32, u32, MemoryOwner)> {
        self.kv_owners.clone()
    }

    fn container_ids(&self) -> Vec<String> {
        self.container_ids.clone()
    }

    fn kv_trim_candidates(&self, model_id: u32) -> Vec<(u32, KvTrimCandidate)> {
        self.trim_candidates
            .iter()
            .filter(|(model, _, _)| *model == model_id)
            .map(|(_, replica_id, candidate)| (*replica_id, candidate.clone()))
            .collect()
    }

    fn has_kv_participant(&self, participant_id: &str) -> bool {
        self.trim_candidates
            .iter()
            .any(|(_, _, candidate)| candidate.participant_id == participant_id)
    }

    fn take_refused_kv_grant(
        &self,
        model_id: u32,
        replica_id: u32,
    ) -> Option<Vec<(MemoryDomain, usize)>> {
        let mut refused = self.refused_kv_grants.lock().unwrap();
        let index = refused
            .iter()
            .position(|(model, replica, _)| (*model, *replica) == (model_id, replica_id))?;
        Some(refused.remove(index).2)
    }

    async fn trim_kv(
        &self,
        participant_id: &str,
        target_block_count: u64,
        _timeout: Duration,
    ) -> Result<u64, String> {
        self.record(format!("trim {participant_id} to {target_block_count}"));
        Ok(target_block_count)
    }

    fn replica_lifecycles(&self, model_id: u32) -> Vec<Arc<dyn ReplicaLifecycle>> {
        vec![Arc::new(ScriptedLifecycle {
            model_id,
            tear_down_error: Arc::clone(&self.tear_down_error),
            calls: Arc::clone(&self.calls),
        })]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_hal::device::DeviceInfo;

    /// A host that only names its mode: every other answer is the default.
    struct ModeOnly(ExecutionMode);

    #[async_trait::async_trait]
    impl PackHost for ModeOnly {
        fn execution_mode(&self) -> ExecutionMode {
            self.0
        }

        fn spin_up(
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
        RuntimeResources::new(&host).unwrap()
    }

    #[test]
    fn one_host_is_installed_per_execution_mode() {
        let resources = resources();
        assert!(resources.pack_host_in(Placement::Native).is_none());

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
        // A host runs replicas where the packs of its mode are made to run.
        let host_in = |placement| {
            resources
                .pack_host_in(placement)
                .map(|host| host.execution_mode())
        };
        assert_eq!(host_in(Placement::Native), Some(ExecutionMode::Native));
        assert_eq!(host_in(Placement::Process), Some(ExecutionMode::Managed));
        assert_eq!(host_in(Placement::Container), None);
    }

    #[test]
    fn the_runtime_counts_the_kv_owners_of_its_pack_hosts() {
        let resources = resources();
        assert!(resources.external_kv_owners().is_empty());
        let owner = MemoryOwner::external_kv(3).unwrap();
        let host = ScriptedPackHost {
            kv_owners: vec![(7, 0, owner)],
            ..ScriptedPackHost::default()
        };
        resources.install_pack_host(Arc::new(host)).unwrap();
        assert_eq!(resources.external_kv_owners(), [(7, 0, owner)]);
    }

    #[test]
    fn the_runtime_knows_the_containers_of_its_pack_hosts() {
        let resources = resources();
        let native = ModeOnly(ExecutionMode::Native);
        resources.install_pack_host(Arc::new(native)).unwrap();
        assert!(resources.container_ids().is_empty());
        let host = ScriptedPackHost {
            container_ids: vec!["c1".to_string(), "c2".to_string()],
            ..ScriptedPackHost::default()
        };
        resources.install_pack_host(Arc::new(host)).unwrap();
        assert_eq!(resources.container_ids(), ["c1", "c2"]);
    }

    #[test]
    fn the_runtime_asks_its_pack_hosts_what_kv_grant_a_replica_was_refused() {
        let resources = resources();
        assert_eq!(resources.take_refused_kv_grant(7, 0), None);
        let refused = vec![(MemoryDomain::Cuda { device_id: 0 }, 2 << 30)];
        let host = ScriptedPackHost {
            refused_kv_grants: std::sync::Mutex::new(vec![(7, 0, refused.clone())]),
            ..ScriptedPackHost::default()
        };
        resources.install_pack_host(Arc::new(host)).unwrap();

        assert_eq!(resources.take_refused_kv_grant(7, 1), None);
        assert_eq!(resources.take_refused_kv_grant(7, 0), Some(refused));
        // A refusal is handed out once.
        assert_eq!(resources.take_refused_kv_grant(7, 0), None);
    }

    #[tokio::test]
    async fn a_host_of_in_process_replicas_keeps_the_defaults() {
        let host = ModeOnly(ExecutionMode::Native);
        assert!(!host.model_has_live_resize_headroom(1));
        assert!(host.external_kv_owners().is_empty());
        assert!(host.kv_trim_candidates(1).is_empty());
        assert!(!host.has_kv_participant("replica-1"));
        assert_eq!(host.take_refused_kv_grant(1, 0), None);
        assert_eq!(
            host.trim_kv("replica-1", 8, Duration::from_secs(1))
                .await
                .unwrap_err(),
            "the host of native packs has no KV participant `replica-1`"
        );
        assert!(host.replica_lifecycles(1).is_empty());
        assert_eq!(host.shutdown_all(), Ok(0));
    }
}
