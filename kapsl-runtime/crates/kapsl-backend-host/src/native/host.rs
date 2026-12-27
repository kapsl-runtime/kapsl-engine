//! The host of native packs: it loads each pack's library once and builds
//! engines on it.

#[cfg(unix)]
use crate::native::imported_kv::{CurrentImportedPool, ImportedKvEngine};
use crate::native::kv_native::NativeKvHost;
use crate::native::lifecycle::NativeReplica;
use crate::native::{
    load_native_backend_pack, native_pack_engine, ActiveNativePack, NativePackInstance,
    NativePackedEngine,
};
use crate::{BackendPackCapabilities, BackendPackManifest};
use kapsl_engine_api::Engine;
#[cfg(unix)]
use kapsl_engine_core::runtime::kv::EngineKvConnection;
use kapsl_engine_core::runtime::model::{
    elastic_device_memory, ElasticDeviceMemory, InstalledPack,
};
use kapsl_engine_core::runtime::resources::{
    PackHost, PackReplicaRequest, ReplicaLifecycle, RuntimeResources,
};
use kapsl_pack_manifest::{ExecutionMode, KvMode, PackManifest, BACKEND_DEVICE_ALLOCATION};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

/// What the native host reads from a pack's signed manifest.
///
/// A backend-specific route selects a pack with the manager's manifest type,
/// and the pack catalog gives a backend contract v1 manifest. The host loads
/// both the same way.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct NativePackManifest {
    pub(crate) backend: String,
    pub(crate) profile: String,
    pub(crate) pack_version: String,
    pub(crate) accelerator_profile: String,
    /// The pack's library, relative to its installation root.
    pub(crate) entrypoint: String,
    pub(crate) capabilities: BackendPackCapabilities,
    pub(crate) formats: Vec<String>,
    pub(crate) tasks: Vec<String>,
    /// The pack allocates its device memory itself and reports it
    /// (`memory_behavior.device_allocation: "backend"`), instead of taking
    /// it from the governed device allocator.
    pub(crate) owns_device_memory: bool,
}

impl NativePackManifest {
    fn identity(&self) -> (&str, &str, &str) {
        (&self.backend, &self.profile, &self.pack_version)
    }
}

impl From<&BackendPackManifest> for NativePackManifest {
    fn from(pack: &BackendPackManifest) -> Self {
        Self {
            backend: pack.backend.clone(),
            profile: pack.profile.clone(),
            pack_version: pack.pack_version.clone(),
            accelerator_profile: pack.accelerator_profile.clone(),
            entrypoint: pack.entrypoint.clone(),
            capabilities: pack.capabilities.clone(),
            formats: pack.formats.clone(),
            tasks: pack.tasks.clone(),
            owns_device_memory: pack.memory_behavior.device_allocation.as_deref()
                == Some(BACKEND_DEVICE_ALLOCATION),
        }
    }
}

impl From<&PackManifest> for NativePackManifest {
    fn from(pack: &PackManifest) -> Self {
        let capabilities = &pack.capabilities;
        Self {
            backend: pack.backend.clone(),
            profile: pack.profile.clone(),
            pack_version: pack.pack_version.clone(),
            accelerator_profile: pack.accelerator_profile.as_str().to_string(),
            entrypoint: pack.entrypoint.clone(),
            // `openai_wire` is not copied: only a managed pack may claim it.
            capabilities: BackendPackCapabilities {
                batching: capabilities.batching,
                streaming: capabilities.streaming,
                cancellation: capabilities.cancellation,
                memory_reporting: capabilities.memory_reporting,
                governed_device_allocator: capabilities.governed_device_allocator,
                scoped_device_allocator: capabilities.scoped_device_allocator,
                kv_participation: capabilities.kv_participation,
                concurrent_inference: capabilities.concurrent_inference,
            },
            formats: pack.formats.clone(),
            tasks: pack.tasks.clone(),
            owns_device_memory: pack.memory_behavior.device_allocation.as_deref()
                == Some(BACKEND_DEVICE_ALLOCATION),
        }
    }
}

/// The host of the native packs of an engine process.
///
/// A pack's library is loaded the first time a replica needs it and checked
/// against the pack's signed manifest. It then stays loaded: the engines
/// built on it call into it for as long as they live.
#[derive(Default)]
pub struct NativePackHost {
    active: Mutex<Vec<Arc<ActiveNativePack>>>,
    /// The replicas the host spun up whose engines the runtime still holds.
    replicas: Mutex<Vec<Arc<NativeReplica>>>,
}

impl NativePackHost {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The host of this process, which the engine installs as its
    /// [`PackHost`] so that each library is loaded once.
    pub fn shared() -> Arc<Self> {
        static SHARED: OnceLock<Arc<NativePackHost>> = OnceLock::new();
        Arc::clone(SHARED.get_or_init(Self::new))
    }

    /// The loaded pack of `manifest`, loading it from `root` the first time.
    pub(super) fn activate(
        &self,
        manifest: &NativePackManifest,
        root: &Path,
    ) -> Result<Arc<ActiveNativePack>, String> {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(pack) = active
            .iter()
            .find(|pack| pack.manifest.identity() == manifest.identity())
        {
            // The library was checked against the manifest it was loaded
            // with. Another manifest for the same pack has no such proof.
            if pack.manifest != *manifest {
                return Err(format!(
                    "native backend pack {}/{} version {} is already loaded with a different signed manifest",
                    manifest.backend, manifest.profile, manifest.pack_version
                ));
            }
            return Ok(Arc::clone(pack));
        }
        let pack = load_native_backend_pack(manifest, root)?;
        active.push(Arc::clone(&pack));
        Ok(pack)
    }

    /// The loaded pack of an installed backend contract v1 pack.
    fn activate_installed(&self, pack: &InstalledPack) -> Result<Arc<ActiveNativePack>, String> {
        let manifest = &pack.manifest;
        if manifest.execution_mode != ExecutionMode::Native {
            return Err(format!(
                "backend pack {}/{} is {}, not an in-process native pack",
                manifest.backend,
                manifest.profile,
                manifest.execution_mode.as_str()
            ));
        }
        self.activate(&NativePackManifest::from(manifest), &pack.root)
    }

    /// Keep the lifecycle of a replica the host spun up, for as long as the
    /// runtime holds the replica's engine.
    fn register(&self, model_id: u32, replica_id: u32, instance: &Arc<NativePackInstance>) {
        let mut replicas = self
            .replicas
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        replicas.retain(|replica| replica.is_alive());
        replicas.push(Arc::new(NativeReplica::new(model_id, replica_id, instance)));
    }

    /// The engine of `replica` on `device_id`, whose engine-owned KV
    /// pools, if the pack takes any, come from `kv`.
    fn build(
        &self,
        resources: &RuntimeResources,
        replica: &PackReplicaRequest<'_>,
        device_id: usize,
        kv: Option<NativeKvHost>,
    ) -> Result<NativePackedEngine, String> {
        let pack = self.activate_installed(replica.pack)?;
        let settings = replica.settings.as_object().clone();
        let engine = native_pack_engine(
            pack,
            replica.manifest,
            resources,
            device_id,
            replica.model_id,
            replica.replica_id,
            &settings,
            kv,
            elastic_memory(resources, replica, device_id),
        )?;
        self.register(replica.model_id, replica.replica_id, &engine.instance);
        Ok(engine)
    }

    /// Spin up a replica in a process the engine started for this pack,
    /// whose KV memory the engine owns: the replica's pools take their
    /// memory from the engine through its KV control plane at
    /// `connection`, as the pools of vLLM and SGLang do.
    #[cfg(unix)]
    pub fn spin_up_on_engine_kv(
        self: Arc<Self>,
        resources: &RuntimeResources,
        replica: PackReplicaRequest<'_>,
        connection: EngineKvConnection,
    ) -> Result<Box<dyn Engine>, String> {
        let device_id = single_device(&replica)?;
        let manifest = &replica.pack.manifest;
        if manifest.kv_mode != Some(KvMode::SharedPool) {
            return Err(format!(
                "backend pack {}/{} keeps its own KV memory, so the engine has none to hand over",
                manifest.backend, manifest.profile
            ));
        }
        let current = Arc::new(CurrentImportedPool::default());
        let kv = imported_kv(
            resources,
            &replica,
            device_id,
            connection,
            Arc::clone(&current),
        )?;
        let engine = self.build(resources, &replica, device_id, Some(kv))?;
        Ok(Box::new(ImportedKvEngine::new(Box::new(engine), current)))
    }
}

/// The replicas of a native pack are engines inside the process. The model
/// runtime owns them, so the host keeps the port's defaults for KV memory
/// and for the shutdown of the process.
impl PackHost for NativePackHost {
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::Native
    }

    fn spin_up(
        self: Arc<Self>,
        resources: &RuntimeResources,
        replica: PackReplicaRequest<'_>,
    ) -> Result<Box<dyn Engine>, String> {
        let device_id = single_device(&replica)?;
        let kv = engine_kv(resources, &replica, device_id)?;
        Ok(Box::new(self.build(resources, &replica, device_id, kv)?))
    }

    fn replica_lifecycles(&self, model_id: u32) -> Vec<Arc<dyn ReplicaLifecycle>> {
        self.replicas
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .filter(|replica| replica.model_id == model_id && replica.is_alive())
            .map(|replica| Arc::clone(replica) as Arc<dyn ReplicaLifecycle>)
            .collect()
    }
}

/// The one device a native replica runs on.
fn single_device(replica: &PackReplicaRequest<'_>) -> Result<usize, String> {
    match replica.device_ids {
        &[device_id] => Ok(device_id),
        devices => Err(format!(
            "native backend pack {}/{} runs a replica on one device, and {} were given",
            replica.pack.manifest.backend,
            replica.pack.manifest.profile,
            devices.len()
        )),
    }
}

/// How the device memory of the replica's backend on `device_id` is resized,
/// if it is.
fn elastic_memory(
    resources: &RuntimeResources,
    replica: &PackReplicaRequest<'_>,
    device_id: usize,
) -> Option<ElasticDeviceMemory> {
    let manifest = &replica.pack.manifest;
    let live_resize =
        resources
            .memory()
            .engine_kv_resize(replica.kv.live_resize, &manifest.backend, device_id);
    elastic_device_memory(manifest, replica.manifest, replica.settings, live_resize).map(|memory| {
        ElasticDeviceMemory {
            declared_by_package: replica.kv.live_resize.on().is_some(),
            ..memory
        }
    })
}

/// The engine-owned KV pools of a replica whose pack takes its KV memory
/// from the engine (`kv_mode: shared_pool`): from the device's arena,
/// leased under the pack's id, or, with elastic KV, from the model's own
/// elastic pool. The pools are made when the pack asks, during its load.
fn engine_kv(
    resources: &RuntimeResources,
    replica: &PackReplicaRequest<'_>,
    device_id: usize,
) -> Result<Option<NativeKvHost>, String> {
    let manifest = &replica.pack.manifest;
    if manifest.kv_mode != Some(KvMode::SharedPool) {
        if replica.kv.live_resize.on().is_some()
            && elastic_memory(resources, replica, device_id).is_none()
        {
            log::warn!(
                "elastic KV (live_resize) is set for model {}, but backend pack {}/{} keeps its own KV memory; ignored",
                replica.model_id,
                manifest.backend,
                manifest.profile
            );
        }
        return Ok(None);
    }
    #[cfg(feature = "gpu-device-pool")]
    {
        use crate::kv_pool::KvPoolHost;
        use kapsl_engine_core::runtime::memory::ElasticKvPolicy;
        use kapsl_hal::pool_backend::PoolBackend;

        let regions = resources.memory().gpu_device_pool(device_id)?;
        let live_resize = resources.memory().engine_kv_resize(
            replica.kv.live_resize,
            &manifest.backend,
            device_id,
        );
        let pools = match live_resize {
            Some(live_resize) => KvPoolHost::elastic(
                &regions,
                Arc::clone(resources.elastic_kv()),
                ElasticKvPolicy {
                    shrink_idle: live_resize.shrink_idle,
                },
                device_id,
                replica.model_id,
                replica.replica_id,
            ),
            None => KvPoolHost::arena(
                &regions,
                PoolBackend::named(&manifest.backend),
                device_id,
                replica.model_id,
                replica.replica_id,
            )?,
        };
        NativeKvHost::new(Box::new(pools)).map(Some)
    }
    #[cfg(not(feature = "gpu-device-pool"))]
    {
        let _ = (resources, device_id);
        Err(format!(
            "backend pack {}/{} takes its KV memory from the engine, but this runtime was built without GPU pool authority",
            manifest.backend, manifest.profile
        ))
    }
}

/// The KV pools of a replica in a process of its own: their memory comes
/// from the engine that started the process, which `connection` names.
/// The pools register as the pack's backend, with the package's name and
/// version as the model's fingerprint.
#[cfg(unix)]
fn imported_kv(
    resources: &RuntimeResources,
    replica: &PackReplicaRequest<'_>,
    device_id: usize,
    connection: EngineKvConnection,
    current: Arc<CurrentImportedPool>,
) -> Result<NativeKvHost, String> {
    let manifest = &replica.pack.manifest;
    #[cfg(feature = "gpu-device-pool")]
    {
        use crate::kv_pool::{ImportedKvSpec, KvPoolHost};
        use kapsl_kv_abi::KvAdapterProfile;

        // The device's stream only: this process sets no arena aside.
        let device = Arc::clone(resources.memory().gpu_device_pool(device_id)?.device());
        let spec = ImportedKvSpec {
            connection,
            backend: manifest.backend.clone(),
            profile: KvAdapterProfile {
                adapter_id: "kapsl-kv-native".to_string(),
                adapter_version: "1".to_string(),
                backend_version: manifest.pack_version.clone(),
                profile_id: manifest.profile.clone(),
            },
            model_fingerprint: format!(
                "kapsl-package:{}@{}",
                replica.manifest.project_name, replica.manifest.version
            ),
            current,
        };
        let pools = KvPoolHost::imported(
            device,
            spec,
            device_id,
            replica.model_id,
            replica.replica_id,
        );
        NativeKvHost::new(Box::new(pools))
    }
    #[cfg(not(feature = "gpu-device-pool"))]
    {
        let _ = (resources, device_id, connection, current);
        Err(format!(
            "backend pack {}/{} takes its KV memory from the engine, but this runtime was built without GPU pool authority",
            manifest.backend, manifest.profile
        ))
    }
}

#[cfg(test)]
mod tests;
