//! The host of managed backend packs: it starts the adapter of each replica
//! and gives the runtime an engine that talks to it.

use super::engine::ManagedPackEngine;
use super::launch::Launch;
use super::process::{AdapterProcessSpec, STOP_GRACE};
use super::replica::ManagedReplica;
use super::supervisor::Supervision;
use kapsl_engine_api::Engine;
use kapsl_engine_core::runtime::resources::{PackHost, PackReplicaRequest, RuntimeResources};
use kapsl_managed_abi::{DeviceAssignment, Initialize};
use kapsl_pack_manifest::{AcceleratorProfile, AdapterAbi, ExecutionMode};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Weak};

/// Runs every managed pack of this engine: one adapter process per replica.
///
/// The host knows no backend. What it starts, with which devices and
/// settings, comes from the pack's signed manifest and from the runtime. An
/// adapter that fails while its model serves is stopped and started again.
pub struct ManagedPackHost {
    /// Each replica gets a directory of its own below this one.
    runtime_root: PathBuf,
    replicas: Mutex<HashMap<u32, Vec<Weak<ManagedReplica>>>>,
    /// Counts adapter starts, so that no two processes share an instance id.
    starts: Arc<AtomicU64>,
    supervision: Supervision,
}

impl ManagedPackHost {
    /// A host whose adapters run below `state_dir`, the engine's state
    /// directory, or below the system's temporary directory without one.
    pub fn new(state_dir: Option<&Path>) -> Result<Arc<Self>, String> {
        Self::with_supervision(state_dir, Supervision::default())
    }

    pub(crate) fn with_supervision(
        state_dir: Option<&Path>,
        supervision: Supervision,
    ) -> Result<Arc<Self>, String> {
        let process = std::process::id();
        let runtime_root = match state_dir {
            Some(state_dir) => state_dir.join("managed-packs").join(process.to_string()),
            None => std::env::temp_dir().join(format!("kapsl-managed-packs-{process}")),
        };
        private_directory(&runtime_root)?;
        Ok(Arc::new(Self {
            runtime_root,
            replicas: Mutex::new(HashMap::new()),
            starts: Arc::default(),
            supervision,
        }))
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
        _resources: &RuntimeResources,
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
        let launch = Launch {
            spec,
            manifest: manifest.clone(),
            initialize: Initialize {
                backend: manifest.backend.clone(),
                profile: manifest.profile.clone(),
                pack_version: manifest.pack_version.clone(),
                devices,
                manifest: model_manifest,
                options: replica
                    .settings
                    .as_object()
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
                kv_connection: None,
            },
            model_id,
            replica_id,
            starts: Arc::clone(&self.starts),
        };
        let replica = ManagedReplica::start(launch, self.supervision)?;
        self.register(&replica);
        Ok(Box::new(ManagedPackEngine::new(replica)))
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
            "the adapter process group of {} could not be proven gone",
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
