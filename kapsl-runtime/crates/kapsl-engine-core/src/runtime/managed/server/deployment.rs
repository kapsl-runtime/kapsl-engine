//! The deployment: the managed servers of one backend in this engine,
//! their KV coordinator, and trimming or shutting them down.

use crate::runtime::kv::ExternalKvCoordinator;
use crate::runtime::managed::server::ManagedServerRuntime;
use crate::runtime::managed::{absolute_path, kv_block_bytes, kv_trim_candidate, trim_kv_pool};
use crate::runtime::memory::{KvGrowthDemand, KvTrimCandidate, MemoryOwner};
use crate::runtime::model::ResolvedServingBackend;
use crate::runtime::resources::{ManagedDeployment, ManagedReplicaRequest};
use kapsl_engine_api::Engine;
use parking_lot::{Mutex, RwLock};
use std::collections::HashMap;
#[cfg(unix)]
use std::fs::Permissions;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};
use std::time::Duration;

/// Builds the engine of one replica for the backend a deployment serves.
pub(in crate::runtime::managed) type ManagedEngineFactory =
    fn(Arc<ManagedServerDeployment>, &ManagedReplicaRequest<'_>) -> Result<Box<dyn Engine>, String>;

/// Runtime-wide state shared by every replica of one managed server backend.
pub struct ManagedServerDeployment {
    backend: ResolvedServingBackend,
    name: &'static str,
    create_engine: ManagedEngineFactory,
    pub(in crate::runtime::managed) python: PathBuf,
    pub(in crate::runtime::managed) control_endpoint: String,
    pub(in crate::runtime::managed) runtime_root: PathBuf,
    pub(in crate::runtime::managed) lease_ttl_ms: u64,
    runtimes: Mutex<HashMap<u32, Vec<Weak<ManagedServerRuntime>>>>,
    coordinator: RwLock<Option<Arc<ExternalKvCoordinator>>>,
    /// Where a refused KV growth is reported, so the reclaim task can free
    /// memory for it. Unset in tests and before startup wires it.
    kv_growth_demand: Mutex<Option<tokio::sync::mpsc::Sender<KvGrowthDemand>>>,
}

/// Deployment plus the KV control socket it expects the runtime to serve.
pub struct PreparedManagedServerDeployment {
    pub deployment: Arc<ManagedServerDeployment>,
    pub control_socket: PathBuf,
    /// Shared-pool profiles the backend's certified adapter attaches with.
    pub shared_pool_profiles: Vec<String>,
}

impl ManagedServerDeployment {
    /// Create the private runtime directory and settle the control socket.
    ///
    /// `requested_control_socket` is the operator's socket, or the one another
    /// managed backend already chose: every backend shares one coordinator.
    pub(in crate::runtime::managed) fn prepare(
        backend: ResolvedServingBackend,
        name: &'static str,
        create_engine: ManagedEngineFactory,
        python: PathBuf,
        state_dir: Option<&Path>,
        requested_control_socket: Option<&Path>,
        lease_ttl_ms: u64,
        shared_pool_profiles: Vec<String>,
    ) -> Result<PreparedManagedServerDeployment, String> {
        let directory = format!("managed-{}", backend.as_str());
        let runtime_root = match state_dir {
            Some(state_dir) => state_dir
                .join(&directory)
                .join(std::process::id().to_string()),
            None => std::env::temp_dir().join(format!(
                "kapsl-{}-{}",
                backend.as_str(),
                std::process::id()
            )),
        };
        std::fs::create_dir_all(&runtime_root).map_err(|error| {
            format!(
                "create managed {name} runtime directory {}: {error}",
                runtime_root.display()
            )
        })?;
        #[cfg(unix)]
        std::fs::set_permissions(&runtime_root, Permissions::from_mode(0o700)).map_err(
            |error| {
                format!(
                    "secure managed {name} runtime directory {}: {error}",
                    runtime_root.display()
                )
            },
        )?;
        let control_socket = match requested_control_socket {
            Some(path) => absolute_path(path)?,
            None => runtime_root.join("kv-control.sock"),
        };
        let deployment = Arc::new(Self {
            backend,
            name,
            create_engine,
            python,
            control_endpoint: format!("unix://{}", control_socket.display()),
            runtime_root,
            lease_ttl_ms,
            runtimes: Mutex::new(HashMap::new()),
            coordinator: RwLock::new(None),
            kv_growth_demand: Mutex::new(None),
        });
        Ok(PreparedManagedServerDeployment {
            deployment,
            control_socket,
            shared_pool_profiles,
        })
    }

    pub(in crate::runtime::managed) fn coordinator(
        &self,
    ) -> Result<Arc<ExternalKvCoordinator>, String> {
        self.coordinator
            .read()
            .clone()
            .ok_or_else(|| format!("managed {} control coordinator is not installed", self.name))
    }

    pub(super) fn retire_participants_after_backend_exit(
        &self,
        participant_base: &str,
    ) -> Result<usize, String> {
        self.coordinator()?
            .retire_participants_after_backend_exit(participant_base)
    }

    pub(super) fn register_runtime(&self, model_id: u32, runtime: &Arc<ManagedServerRuntime>) {
        let mut runtimes = self.runtimes.lock();
        let model_runtimes = runtimes.entry(model_id).or_default();
        model_runtimes.retain(|candidate| candidate.strong_count() > 0);
        model_runtimes.push(Arc::downgrade(runtime));
    }

    /// Live replicas, of one model or of all of them.
    fn live_runtimes(&self, model_id: Option<u32>) -> Vec<Arc<ManagedServerRuntime>> {
        let runtimes = self.runtimes.lock();
        runtimes
            .iter()
            .filter(|(candidate, _)| model_id.is_none_or(|model_id| **candidate == model_id))
            .flat_map(|(_, runtimes)| runtimes.iter().filter_map(Weak::upgrade))
            .collect()
    }

    /// A replica's pool could not grow by `blocks` because the GPU had no
    /// room. Tell the reclaim task how many bytes that is. Never blocks: a
    /// full channel drops the report, and the supervisor repeats it on its
    /// next pass while the demand lasts.
    pub(super) fn report_kv_growth_refused(&self, participant_base: &str, blocks: u64) {
        let Some(sender) = self.kv_growth_demand.lock().clone() else {
            return;
        };
        let Some(runtime) = self
            .live_runtimes(None)
            .into_iter()
            .find(|runtime| runtime.process.spec.participant_base == participant_base)
        else {
            return;
        };
        let Ok(devices) = self
            .coordinator()
            .and_then(|coordinator| coordinator.managed_vllm_kv_snapshot(participant_base))
        else {
            return;
        };
        let bytes = kv_block_bytes(&devices, blocks);
        if bytes.is_empty() {
            return;
        }
        let _ = sender.try_send(KvGrowthDemand {
            model_id: runtime.model_id,
            bytes,
        });
    }
}

#[async_trait::async_trait]
impl ManagedDeployment for ManagedServerDeployment {
    fn backend(&self) -> ResolvedServingBackend {
        self.backend
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn install_coordinator(&self, coordinator: Arc<ExternalKvCoordinator>) -> Result<(), String> {
        let mut installed = self.coordinator.write();
        if let Some(current) = installed.as_ref() {
            if Arc::ptr_eq(current, &coordinator) {
                return Ok(());
            }
            return Err(format!(
                "managed {} control coordinator is already installed",
                self.name
            ));
        }
        *installed = Some(coordinator);
        Ok(())
    }

    /// Send refused KV growth to the reclaim task from now on.
    fn install_kv_growth_demand(&self, sender: tokio::sync::mpsc::Sender<KvGrowthDemand>) {
        *self.kv_growth_demand.lock() = Some(sender);
    }

    fn create_engine(
        self: Arc<Self>,
        replica: ManagedReplicaRequest<'_>,
    ) -> Result<Box<dyn Engine>, String> {
        let create_engine = self.create_engine;
        create_engine(self, &replica)
    }

    /// The ledger owner each live replica's KV is charged to, as
    /// `(model ID, replica ID, owner)`.
    fn external_kv_owners(&self) -> Vec<(u32, u32, MemoryOwner)> {
        let Ok(coordinator) = self.coordinator() else {
            return Vec::new();
        };
        self.live_runtimes(None)
            .into_iter()
            .filter_map(|runtime| {
                let spec = &runtime.process.spec;
                let owner = coordinator
                    .managed_participant_owner(&spec.participant_base)
                    .ok()??;
                Some((runtime.model_id, spec.replica_id, owner))
            })
            .collect()
    }

    /// KV pools of this model's replicas that can be trimmed right now, by
    /// replica ID, each with the floor it may be trimmed to. Only a pool the
    /// driver resizes qualifies, and only while its participant holds no
    /// lease: then the tail is known to be free.
    fn kv_trim_candidates(&self, model_id: u32) -> Vec<(u32, KvTrimCandidate)> {
        let Ok(coordinator) = self.coordinator() else {
            return Vec::new();
        };
        self.live_runtimes(Some(model_id))
            .into_iter()
            .filter(|runtime| {
                runtime.process.driver.supervises_kv() && !*runtime.participant_retired.lock()
            })
            .filter_map(|runtime| {
                let spec = &runtime.process.spec;
                let resize = coordinator
                    .managed_vllm_resize_snapshot(&spec.participant_base)
                    .ok()??;
                let devices = coordinator
                    .managed_vllm_kv_snapshot(&spec.participant_base)
                    .ok()?;
                let candidate = kv_trim_candidate(&spec.participant_base, &resize, &devices)?;
                Some((spec.replica_id, candidate))
            })
            .collect()
    }

    /// Whether a live replica of this deployment registered `participant_id`.
    fn has_kv_participant(&self, participant_id: &str) -> bool {
        self.live_runtimes(None)
            .iter()
            .any(|runtime| runtime.process.spec.participant_base == participant_id)
    }

    /// Shrink one replica's KV pool to `target_block_count` and wait until
    /// the pages are unmapped and their charge is released. Returns the
    /// block count reached. Fails when a lease was taken in the meantime.
    async fn trim_kv(
        &self,
        participant_id: &str,
        target_block_count: u64,
        timeout: Duration,
    ) -> Result<u64, String> {
        trim_kv_pool(
            self.coordinator()?,
            participant_id,
            target_block_count,
            timeout,
        )
        .await
    }

    /// Stop every replica of a logical model at the lifecycle boundary and
    /// retire its participants, without waiting for scheduler handles to drop.
    fn shutdown_model(&self, model_id: u32) -> Result<usize, String> {
        let runtimes = self
            .runtimes
            .lock()
            .remove(&model_id)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|runtime| runtime.upgrade())
            .collect::<Vec<_>>();

        let mut failures = Vec::new();
        for runtime in &runtimes {
            if !runtime.shutdown(self) {
                failures.push(runtime.process.spec.participant_base.clone());
            }
        }
        if failures.is_empty() {
            return Ok(runtimes.len());
        }

        self.runtimes
            .lock()
            .entry(model_id)
            .or_default()
            .extend(runtimes.iter().map(Arc::downgrade));
        Err(format!(
            "managed {} teardown could not prove backend exit for participant(s): {}",
            self.name,
            failures.join(", ")
        ))
    }

    /// Fence every managed process group before the core runtime exits.
    fn shutdown_all(&self) -> Result<usize, String> {
        let model_ids = self.runtimes.lock().keys().copied().collect::<Vec<_>>();
        let mut stopped = 0usize;
        let mut failures = Vec::new();
        for model_id in model_ids {
            match self.shutdown_model(model_id) {
                Ok(count) => stopped = stopped.saturating_add(count),
                Err(error) => failures.push(format!("model {model_id}: {error}")),
            }
        }
        if failures.is_empty() {
            Ok(stopped)
        } else {
            Err(failures.join("; "))
        }
    }
}
