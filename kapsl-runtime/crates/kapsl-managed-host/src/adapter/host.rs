//! The host of managed backend packs: it starts the adapter of each replica
//! and gives the runtime an engine that talks to it.

use super::elastic_memory::ElasticPolicy;
use super::engine::ManagedPackEngine;
use super::gauges::ReplicaGauges;
use super::kv::{participant_base, KvLink};
use super::kv_resize::ResizePolicy;
use super::launch::{ElasticLaunch, GrowthReports, Launch};
use super::launcher::AdapterLauncher;
use super::process::{AdapterProcessSpec, ProcessLauncher, STOP_GRACE};
use super::replica::ManagedReplica;
use super::supervisor::Supervision;
use crate::kv_pool::{kv_trim_candidate, trim_kv_pool};
use crate::KV_DEMAND_SUPERVISION_GAP;
use kapsl_engine_api::Engine;
use kapsl_engine_core::runtime::kv::{ExternalKvCoordinator, ProvisionalKvLauncher};
use kapsl_engine_core::runtime::memory::{
    KvGrowthDemand, KvTrimCandidate, MemoryDomain, MemoryOwner,
};
use kapsl_engine_core::runtime::resources::{PackHost, PackReplicaRequest, RuntimeResources};
use kapsl_kv_abi::KvMemoryDomain;
use kapsl_managed_abi::{DeviceAssignment, Initialize};
use kapsl_pack_manifest::{AcceleratorProfile, AdapterAbi, ExecutionMode, PackManifest};
use parking_lot::Mutex;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Weak};
use std::time::Duration;

/// Runs every managed pack of this engine: one adapter process per replica.
///
/// The host knows no backend. What it starts, with which devices and
/// settings, comes from the pack's signed manifest and from the runtime. An
/// adapter that fails while its model serves is stopped and started again.
pub struct ManagedPackHost {
    /// Each replica gets a directory of its own below this one.
    runtime_root: PathBuf,
    launcher: Arc<dyn AdapterLauncher>,
    replicas: Arc<Mutex<HashMap<u32, Vec<Weak<ManagedReplica>>>>>,
    /// Counts adapter starts, so that no two processes share an instance id.
    starts: Arc<AtomicU64>,
    supervision: Supervision,
    /// The engine's KV control plane, for a host that is connected to one.
    kv: Option<Arc<KvLink>>,
    /// Wakes the supervisors of the host's replicas when the KV control
    /// plane turns a reservation away for lack of mapped memory.
    kv_demand_watch: Mutex<Option<tokio::task::JoinHandle<()>>>,
    /// Where the host's replicas report memory that could not grow.
    growth: Arc<GrowthReports>,
    /// How the elastic memory of a pack is resized, for a pack that has
    /// elastic memory.
    elastic_memory: fn(&PackManifest) -> Option<ElasticPolicy>,
}

/// Whether the pack's signed manifest declares elastic memory. The manifest
/// format this engine reads has no such capability, so no pack does yet.
fn declares_elastic_memory(_manifest: &PackManifest) -> Option<ElasticPolicy> {
    None
}

impl Drop for ManagedPackHost {
    fn drop(&mut self) {
        if let Some(watch) = self.kv_demand_watch.get_mut().take() {
            watch.abort();
        }
    }
}

/// A host, and the KV control socket it tells its adapters about. The
/// runtime has to serve the KV control plane there.
pub struct PreparedManagedPackHost {
    pub host: Arc<ManagedPackHost>,
    pub control_socket: PathBuf,
}

impl ManagedPackHost {
    /// A host whose adapters run below `state_dir`, the engine's state
    /// directory, or below the system's temporary directory without one.
    /// The host creates its directory when it starts its first adapter.
    ///
    /// This host is not connected to a KV control plane, so it refuses a
    /// pack whose backend takes its KV memory from the engine.
    pub fn new(state_dir: Option<&Path>) -> Result<Arc<Self>, String> {
        Self::build(
            state_dir,
            None,
            Supervision::default(),
            declares_elastic_memory,
        )
        .map(|prepared| prepared.host)
    }

    /// A host whose backends can take their KV memory from the engine.
    ///
    /// `requested_control_socket` is the operator's socket, or none: then
    /// the host chooses one in its own directory, which it creates now.
    /// Leases of KV memory last `lease_ttl_ms` unless they are renewed.
    pub fn prepare(
        state_dir: Option<&Path>,
        requested_control_socket: Option<&Path>,
        lease_ttl_ms: u64,
    ) -> Result<PreparedManagedPackHost, String> {
        Self::build(
            state_dir,
            Some((requested_control_socket, lease_ttl_ms)),
            Supervision::default(),
            declares_elastic_memory,
        )
    }

    /// `kv` is the requested control socket and the lease time of a host
    /// that is connected to the KV control plane. `elastic_memory` says
    /// which packs have elastic memory, and when it is resized.
    pub(crate) fn build(
        state_dir: Option<&Path>,
        kv: Option<(Option<&Path>, u64)>,
        supervision: Supervision,
        elastic_memory: fn(&PackManifest) -> Option<ElasticPolicy>,
    ) -> Result<PreparedManagedPackHost, String> {
        let process = std::process::id();
        let runtime_root = match state_dir {
            Some(state_dir) => state_dir.join("managed-packs").join(process.to_string()),
            None => std::env::temp_dir().join(format!("kapsl-managed-packs-{process}")),
        };
        let control_socket = match kv {
            Some((Some(requested), _)) => requested.to_path_buf(),
            _ => runtime_root.join("kv-control.sock"),
        };
        // The runtime binds the socket before any adapter starts.
        if matches!(kv, Some((None, _))) {
            private_directory(&runtime_root)?;
        }
        let kv = match kv {
            Some((_, lease_ttl_ms)) => Some(Arc::new(KvLink::new(&control_socket, lease_ttl_ms)?)),
            None => None,
        };
        let host = Arc::new(Self {
            runtime_root,
            launcher: Arc::new(ProcessLauncher),
            replicas: Arc::default(),
            starts: Arc::default(),
            supervision,
            kv,
            kv_demand_watch: Mutex::new(None),
            growth: Arc::default(),
            elastic_memory,
        });
        Ok(PreparedManagedPackHost {
            host,
            control_socket,
        })
    }

    /// The replicas the host runs, of every model.
    fn live_replicas(&self) -> Vec<Arc<ManagedReplica>> {
        self.replicas
            .lock()
            .values()
            .flatten()
            .filter_map(Weak::upgrade)
            .filter(|replica| !replica.is_stopped())
            .collect()
    }

    /// The engine's KV coordinator, once the runtime has installed it in a
    /// host that is connected to the KV control plane.
    fn coordinator(&self) -> Option<Arc<ExternalKvCoordinator>> {
        self.kv.as_ref().and_then(|kv| kv.coordinator())
    }

    /// The replicas whose backends may register with the KV control plane.
    fn kv_replicas(&self) -> Vec<Arc<ManagedReplica>> {
        let mut replicas = self.live_replicas();
        replicas.retain(|replica| replica.takes_kv());
        replicas
    }

    /// Grow a pool when its backend needs it, and not only at the next look
    /// of its replica's supervisor: wake the supervisors whenever the
    /// control plane turns a reservation away for lack of mapped memory.
    /// The control plane does not say whose reservation it was, so every
    /// serving replica reads its own pool.
    ///
    /// Outside a tokio runtime nothing waits, and pools grow at the looks.
    fn watch_kv_demand(&self, coordinator: Arc<ExternalKvCoordinator>) {
        let mut watch = self.kv_demand_watch.lock();
        if watch.is_some() {
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let replicas = Arc::clone(&self.replicas);
        *watch = Some(runtime.spawn(async move {
            loop {
                coordinator.wait_for_unmet_kv_demand().await;
                let serving: Vec<_> = replicas
                    .lock()
                    .values()
                    .flatten()
                    .filter_map(Weak::upgrade)
                    .collect();
                for replica in serving {
                    replica.wake_for_kv_demand();
                }
                // A backend repeats a waiting reservation many times a
                // second. The growth it started needs a moment.
                tokio::time::sleep(KV_DEMAND_SUPERVISION_GAP).await;
            }
        }));
    }

    fn register(&self, replica: &Arc<ManagedReplica>) {
        let mut replicas = self.replicas.lock();
        let of_model = replicas.entry(replica.model_id()).or_default();
        of_model.retain(|candidate| candidate.strong_count() > 0);
        of_model.push(Arc::downgrade(replica));
    }
}

/// A directory only the engine's user can enter: it holds the adapter's log
/// and whatever the adapter writes where it starts.
fn private_directory(path: &Path) -> Result<(), String> {
    std::fs::create_dir_all(path)
        .map_err(|error| format!("create the adapter directory {}: {error}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
            .map_err(|error| format!("secure the adapter directory {}: {error}", path.display()))?;
    }
    Ok(())
}

/// The devices of a replica as the protocol names them. A replica without a
/// device of its own runs on the CPU.
fn device_assignments(
    accelerator: AcceleratorProfile,
    device_ids: &[usize],
) -> Result<Vec<DeviceAssignment>, String> {
    let kind = match accelerator {
        AcceleratorProfile::Cpu => "cpu",
        AcceleratorProfile::Cuda | AcceleratorProfile::Tensorrt => "cuda",
    };
    let device_ids = if device_ids.is_empty() {
        &[0][..]
    } else {
        device_ids
    };
    device_ids
        .iter()
        .map(|device_id| {
            Ok(DeviceAssignment {
                kind: kind.to_string(),
                device_id: u32::try_from(*device_id)
                    .map_err(|_| format!("device id {device_id} is out of range"))?,
            })
        })
        .collect()
}

/// The memory a replica's backend may ask the KV control plane for: that of
/// the replica's devices.
fn kv_memory_domains(devices: &[DeviceAssignment]) -> BTreeSet<KvMemoryDomain> {
    devices
        .iter()
        .map(|device| match device.kind.as_str() {
            "cuda" => KvMemoryDomain::Cuda {
                device_id: device.device_id,
            },
            _ => KvMemoryDomain::Host,
        })
        .collect()
}

#[async_trait::async_trait]
impl PackHost for ManagedPackHost {
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::Managed
    }

    /// Start the pack's adapter for the replica, check it against the signed
    /// manifest and initialize it. The model is planned, admitted and loaded
    /// through the engine this returns.
    fn create_engine(
        self: Arc<Self>,
        resources: &RuntimeResources,
        replica: PackReplicaRequest<'_>,
    ) -> Result<Box<dyn Engine>, String> {
        let manifest = &replica.pack.manifest;
        let pack = format!("{}/{}", manifest.backend, manifest.profile);
        if manifest.execution_mode != ExecutionMode::Managed
            || manifest.adapter_abi != AdapterAbi::KapslManagedV1
        {
            return Err(format!(
                "backend pack {pack} is {}, not a managed pack",
                manifest.execution_mode.as_str()
            ));
        }
        if let Some(limit) = manifest.limits.and_then(|limits| limits.tensor_parallel) {
            if replica.tensor_parallel_size > limit.get() as usize {
                return Err(format!(
                    "backend pack {pack} runs a replica on at most {limit} device(s), and {} \
                     were asked for",
                    replica.tensor_parallel_size
                ));
            }
        }
        let devices = device_assignments(manifest.accelerator_profile, replica.device_ids)
            .map_err(|reason| format!("backend pack {pack}: {reason}"))?;
        let model_manifest = serde_json::to_value(replica.manifest).map_err(|error| {
            format!("backend pack {pack}: the model package's manifest is not JSON: {error}")
        })?;

        let (model_id, replica_id) = (replica.model_id, replica.replica_id);
        let participant_base = participant_base(replica.manifest, model_id, replica_id);
        // Only a pack that declares it takes part in the engine's KV memory
        // is told of the KV control plane. The protocol refuses it to others.
        let kv = if manifest.capabilities.kv_participation {
            Some(self.kv.clone().ok_or_else(|| {
                format!(
                    "backend pack {pack} takes its KV memory from the engine, and this engine \
                     runs no KV control plane for backend packs; start Kapsl with the model \
                     (`kapsl run --model ...`) or with `--kv-control-socket`"
                )
            })?)
        } else {
            None
        };
        private_directory(&self.runtime_root)?;
        let directory = self
            .runtime_root
            .join(format!("model-{model_id}-replica-{replica_id}"));
        private_directory(&directory)?;
        let spec = AdapterProcessSpec {
            entrypoint: replica.pack.root.join(&manifest.entrypoint),
            log_path: directory.join("adapter.log"),
            working_dir: directory,
            environment: Vec::new(),
            label: format!("{pack} model {model_id} replica {replica_id}"),
            stop_grace: STOP_GRACE,
        };
        // The backend may ask the KV control plane for memory ahead of its
        // registration: under the names of its pack and on its own devices.
        let kv_launcher = match &kv {
            Some(kv) => kv
                .announce(ProvisionalKvLauncher {
                    participant_base: participant_base.clone(),
                    backends: manifest.names().map(str::to_string).collect(),
                    memory_domains: kv_memory_domains(&devices),
                })
                .map_err(|reason| format!("backend pack {pack}: {reason}"))?,
            None => None,
        };
        let kv_fence = match &kv {
            Some(kv) => kv
                .fence(&participant_base)
                .map_err(|reason| format!("backend pack {pack}: {reason}"))?,
            None => None,
        };
        // What a grant allows above the model's plan is charged to the
        // replica, next to the lease of its plan.
        let elastic = (self.elastic_memory)(manifest).map(|policy| ElasticLaunch {
            authority: Arc::clone(resources.memory()),
            owner: MemoryOwner::new(model_id, replica_id),
            policy,
        });
        let gauges = ReplicaGauges::new(
            replica.metrics.clone(),
            &manifest.backend,
            &replica.manifest.project_name,
            replica_id,
        );
        let launch = Launch {
            launcher: Arc::clone(&self.launcher),
            spec,
            manifest: manifest.clone(),
            initialize: Initialize {
                backend: manifest.backend.clone(),
                profile: manifest.profile.clone(),
                pack_version: manifest.pack_version.clone(),
                devices,
                manifest: model_manifest,
                options: replica.settings.as_object().clone().into_iter().collect(),
                kv_connection: kv.as_ref().map(|kv| {
                    kv.connection(
                        &participant_base,
                        replica.target_concurrency,
                        &replica.kv.live_resize,
                    )
                }),
                elastic_memory: elastic.is_some(),
            },
            model_id,
            replica_id,
            starts: Arc::clone(&self.starts),
            participant_base,
            kv,
            kv_launcher: Mutex::new(kv_launcher),
            kv_fence,
            resize_policy: replica
                .kv
                .live_resize
                .on()
                .map(ResizePolicy::from)
                .unwrap_or_default(),
            growth: Arc::clone(&self.growth),
            elastic,
            gauges,
        };
        let replica = ManagedReplica::start(launch, self.supervision)?;
        self.register(&replica);
        Ok(Box::new(ManagedPackEngine::new(replica)))
    }

    /// The coordinator the backends of this host register their KV pools
    /// with. A host that is not connected to the KV control plane has no use
    /// for it.
    fn install_kv(&self, coordinator: Arc<ExternalKvCoordinator>) -> Result<(), String> {
        let Some(kv) = &self.kv else {
            return Ok(());
        };
        kv.install(Arc::clone(&coordinator))?;
        self.watch_kv_demand(coordinator);
        Ok(())
    }

    fn install_kv_growth_demand(&self, sender: tokio::sync::mpsc::Sender<KvGrowthDemand>) {
        self.growth.install(sender);
    }

    /// Whether memory of the model can still grow in place: a KV pool the
    /// engine can resize that is below its maximum or growing, or an elastic
    /// allocation below its largest step. Then more load is no reason yet
    /// for another replica.
    fn model_has_live_resize_headroom(&self, model_id: u32) -> bool {
        let elastic = self
            .live_replicas()
            .into_iter()
            .filter(|replica| replica.model_id() == model_id)
            .any(|replica| replica.elastic_memory_has_headroom());
        if elastic {
            return true;
        }
        let Some(coordinator) = self.coordinator() else {
            return false;
        };
        self.kv_replicas()
            .into_iter()
            .filter(|replica| replica.model_id() == model_id)
            .any(|replica| {
                coordinator
                    .managed_resize_snapshot(replica.participant_base())
                    .ok()
                    .flatten()
                    .is_some_and(|pool| {
                        pool.failure.is_none()
                            && (pool.pending_generation.is_some()
                                || pool.current_block_count < pool.maximum_block_count)
                    })
            })
    }

    fn external_kv_owners(&self) -> Vec<(u32, u32, MemoryOwner)> {
        let Some(coordinator) = self.coordinator() else {
            return Vec::new();
        };
        self.kv_replicas()
            .into_iter()
            .filter_map(|replica| {
                let owner = coordinator
                    .managed_participant_owner(replica.participant_base())
                    .ok()??;
                Some((replica.model_id(), replica.replica_id(), owner))
            })
            .collect()
    }

    /// The KV pools of the model's replicas that can give memory back right
    /// now, each with the floor it may be trimmed to. A pool qualifies
    /// when the coordinator can resize it and its backend holds no
    /// sequence: only then is its tail known to be free.
    ///
    /// A replica with elastic memory offers, the same way, what its waiting
    /// work does not need.
    fn kv_trim_candidates(&self, model_id: u32) -> Vec<(u32, KvTrimCandidate)> {
        let mut candidates: Vec<_> = match self.coordinator() {
            Some(coordinator) => self
                .kv_replicas()
                .into_iter()
                .filter(|replica| replica.model_id() == model_id)
                .filter_map(|replica| {
                    let base = replica.participant_base();
                    let resize = coordinator.managed_resize_snapshot(base).ok()??;
                    let devices = coordinator.managed_kv_snapshot(base).ok()?;
                    let candidate = kv_trim_candidate(base, &resize, &devices)?;
                    Some((replica.replica_id(), candidate))
                })
                .collect(),
            None => Vec::new(),
        };
        candidates.extend(
            self.live_replicas()
                .into_iter()
                .filter(|replica| replica.model_id() == model_id)
                .filter_map(|replica| {
                    Some((replica.replica_id(), replica.elastic_trim_candidate()?))
                }),
        );
        candidates
    }

    fn has_kv_participant(&self, participant_id: &str) -> bool {
        self.live_replicas().iter().any(|replica| {
            (replica.takes_kv() && replica.participant_base() == participant_id)
                || replica.elastic_charges().owns(participant_id)
        })
    }

    /// What the KV control plane last refused the backend of the replica.
    /// The runtime asks after a load of the replica failed and before it
    /// stops the replica, which ends the backend's announcement.
    fn take_refused_kv_grant(
        &self,
        model_id: u32,
        replica_id: u32,
    ) -> Option<Vec<(MemoryDomain, usize)>> {
        self.kv_replicas()
            .into_iter()
            .find(|replica| (replica.model_id(), replica.replica_id()) == (model_id, replica_id))?
            .launch()
            .take_refused_kv_grant()
    }

    /// Shrink the pool of one replica's backend to `target_block_count`
    /// and wait until the memory is unmapped and its charge released.
    /// Returns the block count reached. A trim never drains a busy tail:
    /// it fails when a sequence started in the meantime.
    async fn trim_kv(
        &self,
        participant_id: &str,
        target_block_count: u64,
        timeout: Duration,
    ) -> Result<u64, String> {
        // An elastic allocation is trimmed by the adapter that holds it,
        // within the deadline of a resize.
        let elastic = self
            .live_replicas()
            .into_iter()
            .find(|replica| replica.elastic_charges().owns(participant_id));
        if let Some(replica) = elastic {
            let participant_id = participant_id.to_string();
            return tokio::task::spawn_blocking(move || {
                replica.trim_elastic_memory(&participant_id, target_block_count)
            })
            .await
            .map_err(|error| format!("the trim of elastic memory did not finish: {error}"))?;
        }
        let coordinator = self.coordinator().ok_or_else(|| {
            "the host of managed packs has no KV coordinator installed".to_string()
        })?;
        trim_kv_pool(coordinator, participant_id, target_block_count, timeout).await
    }

    /// Publish the KV pools of the replicas' backends and the grants they
    /// registered with. A scrape calls this, so what it reports is what the
    /// control plane reports.
    fn refresh_kv_gauges(&self) {
        let Some(coordinator) = self.coordinator() else {
            return;
        };
        for replica in self.kv_replicas() {
            let base = replica.participant_base();
            let pool = coordinator.managed_kv_snapshot(base).unwrap_or_default();
            let grant = coordinator.managed_kv_grant_snapshot(base).ok().flatten();
            replica.gauges().publish_kv(&pool, grant.as_ref());
        }
    }

    /// Stop the adapters of a model's replicas at the lifecycle boundary,
    /// without waiting for the scheduler to drop their engines.
    fn shutdown_model(&self, model_id: u32) -> Result<usize, String> {
        let replicas = self
            .replicas
            .lock()
            .remove(&model_id)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|replica| replica.upgrade())
            .collect::<Vec<_>>();
        let still_running = replicas
            .iter()
            .filter(|replica| !replica.stop())
            .map(|replica| replica.label().to_string())
            .collect::<Vec<_>>();
        if still_running.is_empty() {
            return Ok(replicas.len());
        }
        // They stay known, so a later stop can try again.
        self.replicas
            .lock()
            .entry(model_id)
            .or_default()
            .extend(replicas.iter().map(Arc::downgrade));
        Err(format!(
            "{} could not be stopped completely: a process of its adapter may be alive, or its \
             KV participants are not retired",
            still_running.join(", ")
        ))
    }

    fn shutdown_all(&self) -> Result<usize, String> {
        let model_ids = self.replicas.lock().keys().copied().collect::<Vec<_>>();
        let mut stopped = 0_usize;
        let mut failures = Vec::new();
        for model_id in model_ids {
            match self.shutdown_model(model_id) {
                Ok(count) => stopped = stopped.saturating_add(count),
                Err(error) => failures.push(error),
            }
        }
        if failures.is_empty() {
            Ok(stopped)
        } else {
            Err(failures.join("; "))
        }
    }
}

#[cfg(test)]
mod tests;
