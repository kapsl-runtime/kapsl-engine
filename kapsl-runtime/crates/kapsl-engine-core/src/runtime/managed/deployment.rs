//! The deployment: the managed vLLM replicas of one engine, their KV
//! coordinator, and trimming or shutting them down.

use crate::runtime::kv::{
    ExternalKvCoordinator, ManagedVllmKvDeviceSnapshot, ManagedVllmKvResizeSnapshot,
};
use crate::runtime::managed::ManagedVllmEngine;
use crate::runtime::managed::{
    absolute_path, certified_vllm_elastic_profile, certified_vllm_profile,
    discover_certified_vllm_python, managed_vllm_runtime_root, refresh_kv_gauges_of,
    ManagedVllmConnectorCapabilities, ManagedVllmProcess, ManagedVllmRuntime,
    MANAGED_VLLM_ADAPTER_VERSION, MANAGED_VLLM_BACKEND_VERSION, MANAGED_VLLM_ELASTIC_PROFILE_ID,
    MANAGED_VLLM_PROFILE_ID,
};
use crate::runtime::memory::{KvGrowthDemand, KvTrimCandidate, MemoryOwner};
use crate::runtime::model::ResolvedServingBackend;
use crate::runtime::resources::{ManagedDeployment, ManagedReplicaRequest};
use kapsl_engine_api::Engine;
use std::collections::HashMap;
#[cfg(unix)]
use std::fs::Permissions;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ManagedVllmReplicaState {
    Planned = 0,
    Starting = 1,
    Routable = 2,
    Suspect = 3,
    Stopped = 4,
}

impl ManagedVllmReplicaState {
    pub(super) fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Planned,
            1 => Self::Starting,
            2 => Self::Routable,
            3 => Self::Suspect,
            4 => Self::Stopped,
            _ => Self::Suspect,
        }
    }
}

/// Lock-free activation revision shared weakly with the KV coordinator.
///
/// A validated detach or participant retirement advances this value before
/// changing coordinator activation/backing state. Managed health probes bind
/// their Routable publication to the observed revision, and request dispatch
/// verifies that the published revision is still current. Keeping this object
/// atomic-only avoids a coordinator-state -> process-lifecycle lock edge.
pub(crate) struct ManagedVllmKvReadinessFence {
    epoch: AtomicU64,
}

impl ManagedVllmKvReadinessFence {
    pub(crate) fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
        }
    }

    pub(crate) fn snapshot(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    pub(crate) fn advance(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }
}

pub struct ManagedVllmDeployment {
    pub(super) python: PathBuf,
    pub(super) connector_capabilities: ManagedVllmConnectorCapabilities,
    pub(super) control_endpoint: String,
    pub(super) runtime_root: PathBuf,
    pub(super) lease_ttl_ms: u64,
    pub(super) runtimes: parking_lot::Mutex<HashMap<u32, Vec<std::sync::Weak<ManagedVllmRuntime>>>>,
    #[cfg(unix)]
    pub(super) coordinator: parking_lot::RwLock<Option<Arc<ExternalKvCoordinator>>>,
    /// Where a refused KV growth is reported, so the reclaim task can free
    /// memory for it. Unset in tests and before startup wires it.
    pub(super) kv_growth_demand:
        parking_lot::Mutex<Option<tokio::sync::mpsc::Sender<KvGrowthDemand>>>,
}

/// Deployment plus the KV-control settings derived during preparation.
pub struct PreparedManagedVllmDeployment {
    pub deployment: Arc<ManagedVllmDeployment>,
    pub control_socket: PathBuf,
    pub shared_pool_profiles: Vec<String>,
}

impl ManagedVllmDeployment {
    pub fn prepare(
        state_dir: Option<&Path>,
        requested_control_socket: Option<&Path>,
        lease_ttl_ms: u64,
    ) -> Result<PreparedManagedVllmDeployment, String> {
        if !cfg!(all(feature = "gpu-device-pool", target_os = "linux")) {
            return Err(
                "managed vLLM requires a Linux Kapsl build with `gpu-device-pool` enabled"
                    .to_string(),
            );
        }

        let runtime_root = managed_vllm_runtime_root(state_dir);
        std::fs::create_dir_all(&runtime_root).map_err(|error| {
            format!(
                "create managed vLLM runtime directory {}: {error}",
                runtime_root.display()
            )
        })?;
        #[cfg(unix)]
        std::fs::set_permissions(&runtime_root, Permissions::from_mode(0o700)).map_err(
            |error| {
                format!(
                    "secure managed vLLM runtime directory {}: {error}",
                    runtime_root.display()
                )
            },
        )?;

        let socket_path = match requested_control_socket {
            Some(path) => absolute_path(path)?,
            None => runtime_root.join("kv-control.sock"),
        };
        let shared_pool_profiles = vec![certified_vllm_profile(), certified_vllm_elastic_profile()];

        let (python, connector_capabilities) = discover_certified_vllm_python()?;
        log::info!(
            "Managed vLLM bundle: {} (vLLM {}, connector {}, profiles [{}, {}], live-resize scheduling: {})",
            python.display(),
            MANAGED_VLLM_BACKEND_VERSION,
            MANAGED_VLLM_ADAPTER_VERSION,
            MANAGED_VLLM_PROFILE_ID,
            MANAGED_VLLM_ELASTIC_PROFILE_ID,
            if connector_capabilities.live_resize_async_scheduling {
                "vLLM default (async)"
            } else {
                "--no-async-scheduling"
            },
        );

        let deployment = Arc::new(Self {
            python,
            connector_capabilities,
            control_endpoint: format!("unix://{}", socket_path.display()),
            runtime_root,
            lease_ttl_ms,
            runtimes: parking_lot::Mutex::new(HashMap::new()),
            kv_growth_demand: parking_lot::Mutex::new(None),
            #[cfg(unix)]
            coordinator: parking_lot::RwLock::new(None),
        });
        Ok(PreparedManagedVllmDeployment {
            deployment,
            control_socket: socket_path,
            shared_pool_profiles,
        })
    }

    pub(super) fn coordinator(&self) -> Result<Arc<ExternalKvCoordinator>, String> {
        #[cfg(unix)]
        {
            self.coordinator
                .read()
                .clone()
                .ok_or_else(|| "managed vLLM control coordinator is not installed".to_string())
        }
        #[cfg(not(unix))]
        {
            Err("managed vLLM control coordinator requires Unix".to_string())
        }
    }

    pub(super) fn retire_participants_after_backend_exit(
        &self,
        participant_base: &str,
    ) -> Result<usize, String> {
        #[cfg(unix)]
        {
            let coordinator =
                self.coordinator.read().clone().ok_or_else(|| {
                    "managed vLLM control coordinator is not installed".to_string()
                })?;
            coordinator.retire_participants_after_backend_exit(participant_base)
        }
        #[cfg(not(unix))]
        {
            let _ = participant_base;
            Err("managed vLLM participant retirement requires Unix".to_string())
        }
    }

    pub(super) fn participant_is_active(&self, participant_base: &str) -> Result<bool, String> {
        #[cfg(unix)]
        {
            let coordinator =
                self.coordinator.read().clone().ok_or_else(|| {
                    "managed vLLM control coordinator is not installed".to_string()
                })?;
            coordinator.managed_participant_is_active(participant_base)
        }
        #[cfg(not(unix))]
        {
            let _ = participant_base;
            Err("managed vLLM participant readiness requires Unix".to_string())
        }
    }

    pub(super) fn register_participant_readiness_fence(
        &self,
        participant_base: &str,
        process: &Arc<ManagedVllmProcess>,
    ) -> Result<(), String> {
        #[cfg(unix)]
        {
            let coordinator =
                self.coordinator.read().clone().ok_or_else(|| {
                    "managed vLLM control coordinator is not installed".to_string()
                })?;
            coordinator.register_managed_readiness_fence(
                participant_base,
                Arc::downgrade(&process.kv_readiness_fence),
            )
        }
        #[cfg(not(unix))]
        {
            let _ = (participant_base, process);
            Err("managed vLLM participant readiness requires Unix".to_string())
        }
    }

    pub(super) fn register_runtime(&self, model_id: u32, runtime: &Arc<ManagedVllmRuntime>) {
        let mut runtimes = self.runtimes.lock();
        let model_runtimes = runtimes.entry(model_id).or_default();
        model_runtimes.retain(|candidate| candidate.strong_count() > 0);
        model_runtimes.push(Arc::downgrade(runtime));
    }

    fn live_runtimes(&self, model_id: Option<u32>) -> Vec<Arc<ManagedVllmRuntime>> {
        let runtimes = self.runtimes.lock();
        runtimes
            .iter()
            .filter(|(candidate, _)| model_id.is_none_or(|model_id| **candidate == model_id))
            .flat_map(|(_, runtimes)| runtimes.iter().filter_map(std::sync::Weak::upgrade))
            .collect()
    }

    /// A replica's pool could not grow by `blocks` because the GPU had no
    /// room. Tell the reclaim task how many bytes that is. Never blocks: a
    /// full channel drops the report, and the supervisor repeats it on its
    /// next attempt while the demand lasts.
    pub(super) fn report_kv_growth_refused(
        &self,
        participant_id: &str,
        devices: &[ManagedVllmKvDeviceSnapshot],
        blocks: u64,
    ) {
        let Some(sender) = self.kv_growth_demand.lock().clone() else {
            return;
        };
        let Some(runtime) = self
            .live_runtimes(None)
            .into_iter()
            .find(|runtime| runtime.participant_id == participant_id)
        else {
            return;
        };
        let bytes = kv_block_bytes(devices, blocks);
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
impl ManagedDeployment for ManagedVllmDeployment {
    fn backend(&self) -> ResolvedServingBackend {
        ResolvedServingBackend::Vllm
    }

    fn name(&self) -> &'static str {
        "vLLM"
    }

    #[cfg(unix)]
    fn install_coordinator(&self, coordinator: Arc<ExternalKvCoordinator>) -> Result<(), String> {
        let mut installed = self.coordinator.write();
        if let Some(current) = installed.as_ref() {
            if Arc::ptr_eq(current, &coordinator) {
                return Ok(());
            }
            return Err("managed vLLM control coordinator is already installed".to_string());
        }
        *installed = Some(coordinator);
        Ok(())
    }

    #[cfg(not(unix))]
    fn install_coordinator(&self, _coordinator: Arc<ExternalKvCoordinator>) -> Result<(), String> {
        Err("managed vLLM control coordinator requires Unix".to_string())
    }

    /// Send refused KV growth to the reclaim task from now on.
    fn install_kv_growth_demand(&self, sender: tokio::sync::mpsc::Sender<KvGrowthDemand>) {
        *self.kv_growth_demand.lock() = Some(sender);
    }

    fn create_engine(
        self: Arc<Self>,
        replica: ManagedReplicaRequest<'_>,
    ) -> Result<Box<dyn Engine>, String> {
        ManagedVllmEngine::create(
            self,
            replica.manifest,
            replica.model_path,
            replica.model_id,
            replica.replica_id,
            replica.device_ids.to_vec(),
            replica.tensor_parallel_size,
            replica.target_concurrency,
            replica.metrics.clone(),
        )
    }

    fn model_has_live_resize_headroom(&self, model_id: u32) -> bool {
        let runtimes = self
            .runtimes
            .lock()
            .get(&model_id)
            .cloned()
            .unwrap_or_default();
        if runtimes.is_empty() {
            return false;
        }
        let coordinator = match self.coordinator() {
            Ok(coordinator) => coordinator,
            Err(_) => return true,
        };
        runtimes
            .into_iter()
            .filter_map(|runtime| runtime.upgrade())
            .any(|runtime| {
                if runtime.process.spec.settings.live_resize.is_none() {
                    return false;
                }
                coordinator
                    .managed_vllm_resize_snapshot(&runtime.participant_id)
                    .map_or(true, |snapshot| {
                        snapshot.is_none_or(|snapshot| {
                            snapshot.failure.is_none()
                                && (snapshot.pending_generation.is_some()
                                    || snapshot.current_block_count < snapshot.maximum_block_count)
                        })
                    })
            })
    }

    /// Bring the KV gauges of every live replica up to what the coordinator
    /// holds now.
    ///
    /// A replica's gauges are otherwise refreshed only when something asks it
    /// for its metrics, which for a managed replica is the autoscaler's pass
    /// every ten seconds. A pool that grows and shrinks again between two
    /// passes never shows as grown, and one that has grown can still read as
    /// shrunk for most of that interval. Scraping refreshes them, so what a
    /// scrape reports is what the coordinator reports.
    fn refresh_kv_gauges(&self) {
        let Ok(coordinator) = self.coordinator() else {
            return;
        };
        let runtimes: Vec<Arc<ManagedVllmRuntime>> = self
            .runtimes
            .lock()
            .values()
            .flatten()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        let rows = runtimes.iter().filter_map(|runtime| {
            let telemetry = runtime.process.telemetry.as_deref()?;
            Some((
                runtime.participant_id.as_str(),
                *runtime.participant_retired.lock(),
                telemetry,
            ))
        });
        refresh_kv_gauges_of(rows, |participant_id| {
            coordinator
                .managed_vllm_kv_snapshot(participant_id)
                .unwrap_or_default()
        });
    }

    /// The ledger owner that each live replica's KV pool is charged to, as
    /// `(model ID, replica ID, owner)`. KV of a managed server is charged to
    /// its participant, not to the model, so reclaim needs this to see what
    /// unloading a model frees.
    fn external_kv_owners(&self) -> Vec<(u32, u32, MemoryOwner)> {
        let Ok(coordinator) = self.coordinator() else {
            return Vec::new();
        };
        self.live_runtimes(None)
            .into_iter()
            .filter_map(|runtime| {
                let owner = coordinator
                    .managed_participant_owner(&runtime.participant_id)
                    .ok()??;
                Some((runtime.model_id, runtime.replica_id, owner))
            })
            .collect()
    }

    /// KV pools of this model's replicas that can be trimmed right now, by
    /// replica ID, each with the floor it may be trimmed to. A pool
    /// qualifies while its participant holds no sequence: only then is the
    /// tail known to be free.
    fn kv_trim_candidates(&self, model_id: u32) -> Vec<(u32, KvTrimCandidate)> {
        let Ok(coordinator) = self.coordinator() else {
            return Vec::new();
        };
        self.live_runtimes(Some(model_id))
            .into_iter()
            .filter(|runtime| {
                runtime.process.spec.settings.live_resize.is_some()
                    && !*runtime.participant_retired.lock()
            })
            .filter_map(|runtime| {
                let resize = coordinator
                    .managed_vllm_resize_snapshot(&runtime.participant_id)
                    .ok()??;
                let devices = coordinator
                    .managed_vllm_kv_snapshot(&runtime.participant_id)
                    .ok()?;
                let candidate = kv_trim_candidate(&runtime.participant_id, &resize, &devices)?;
                Some((runtime.replica_id, candidate))
            })
            .collect()
    }

    /// Whether a live replica of this deployment registered `participant_id`.
    fn has_kv_participant(&self, participant_id: &str) -> bool {
        self.live_runtimes(None)
            .iter()
            .any(|runtime| runtime.participant_id == participant_id)
    }

    /// Shrink one replica's KV pool to `target_block_count` and wait until the
    /// pages are unmapped and their charge is released. Returns the block
    /// count reached, which is below the target when the target lies inside
    /// a mapped segment: a segment is released whole. Fails when a sequence
    /// started in the meantime: a trim is never asked to drain a busy tail,
    /// even from a connector that could.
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

    /// Stop all managed replicas for a logical model at the lifecycle
    /// boundary, without waiting for scheduler worker handles to be dropped.
    /// The process-group fence inside `shutdown` makes it safe to retire the
    /// participant and release its CUDA IPC backing immediately afterwards.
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
                failures.push(runtime.participant_id.clone());
            }
        }
        if failures.is_empty() {
            return Ok(runtimes.len());
        }

        let mut registered = self.runtimes.lock();
        registered
            .entry(model_id)
            .or_default()
            .extend(runtimes.iter().map(Arc::downgrade));
        Err(format!(
            "managed vLLM teardown could not prove backend exit for participant(s): {}",
            failures.join(", ")
        ))
    }

    /// Fence every managed process group before the core runtime exits.
    /// Ordinary model removal uses `shutdown_model`; this aggregate boundary
    /// is for process-wide signals where no managed child may outlive Kapsl.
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

/// Shrink a managed KV pool to `target_block_count` without draining, and
/// wait until its pages are unmapped and their charge is released. Returns
/// the block count reached. Shared by every managed backend, since they all
/// resize through one coordinator.
pub(super) async fn trim_kv_pool(
    coordinator: Arc<ExternalKvCoordinator>,
    participant_id: &str,
    target_block_count: u64,
    timeout: Duration,
) -> Result<u64, String> {
    let request_coordinator = coordinator.clone();
    let participant = participant_id.to_string();
    let generation = tokio::task::spawn_blocking(move || {
        request_coordinator.request_managed_vllm_resize(&participant, target_block_count, false)
    })
    .await
    .map_err(|error| format!("KV trim task failed: {error}"))??;
    let deadline = Instant::now() + timeout;
    loop {
        let snapshot = coordinator
            .managed_vllm_resize_snapshot(participant_id)?
            .ok_or_else(|| format!("KV participant '{participant_id}' is gone"))?;
        if let Some(failure) = snapshot.failure {
            return Err(format!("KV trim generation {generation} failed: {failure}"));
        }
        if snapshot.pending_generation != Some(generation) {
            return Ok(snapshot.current_block_count);
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "KV trim generation {generation} did not finish within {}s",
                timeout.as_secs()
            ));
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Bytes that `blocks` KV blocks take on each device of a pool.
pub(super) fn kv_block_bytes(
    devices: &[ManagedVllmKvDeviceSnapshot],
    blocks: u64,
) -> Vec<(crate::runtime::memory::MemoryDomain, usize)> {
    devices
        .iter()
        .filter(|device| device.allocated_blocks > 0)
        .map(|device| {
            let bytes = u128::from(device.backing_bytes) * u128::from(blocks)
                / u128::from(device.allocated_blocks);
            (
                crate::runtime::memory::MemoryDomain::Cuda {
                    device_id: device.device_id as usize,
                },
                usize::try_from(bytes).unwrap_or(usize::MAX),
            )
        })
        .filter(|(_, bytes)| *bytes > 0)
        .collect()
}

/// Whether a pool can be trimmed now, and how far: to the floor rounded up
/// to the resize alignment, as the coordinator requires. The planner trims
/// it no further than the need calls for.
pub(super) fn kv_trim_candidate(
    participant_id: &str,
    resize: &ManagedVllmKvResizeSnapshot,
    devices: &[ManagedVllmKvDeviceSnapshot],
) -> Option<KvTrimCandidate> {
    if resize.pending_generation.is_some() || resize.failure.is_some() || devices.is_empty() {
        return None;
    }
    if devices.iter().any(|device| {
        device.active_sequences != 0 || !device.participant_active || device.allocated_blocks == 0
    }) {
        return None;
    }
    let alignment = resize.resize_alignment_blocks.max(1);
    let target = resize
        .minimum_block_count
        .div_ceil(alignment)
        .checked_mul(alignment)?;
    if target >= resize.current_block_count {
        return None;
    }
    let bytes = kv_block_bytes(devices, resize.current_block_count - target);
    (!bytes.is_empty()).then(|| KvTrimCandidate {
        participant_id: participant_id.to_string(),
        current_block_count: resize.current_block_count,
        target_block_count: target,
        alignment_blocks: alignment,
        grew_ago: resize.since_last_growth,
        bytes,
    })
}
