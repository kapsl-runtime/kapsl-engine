//! The host of native packs: it loads each pack's library once and builds
//! engines on it.

use crate::native::kv_native::NativeKvHost;
use crate::native::{
    load_native_backend_pack, native_pack_engine, ActiveNativePack, NativeOptions,
};
use crate::{BackendPackCapabilities, BackendPackManifest};
use kapsl_engine_api::Engine;
use kapsl_engine_core::runtime::model::{InstalledPack, NativeBackendPackIdentity};
use kapsl_engine_core::runtime::resources::{PackHost, PackReplicaRequest, RuntimeResources};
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
}

impl NativePackHost {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The host of this process. The llama.cpp and ONNX routes load their
    /// packs on it, so a process that installs it as its [`PackHost`] loads
    /// each library once whichever way a model reaches it.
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

    /// The loaded pack `identity` names, if it was activated.
    pub(super) fn active_pack(
        &self,
        identity: &NativeBackendPackIdentity,
    ) -> Option<Arc<ActiveNativePack>> {
        let identity = (
            identity.backend.as_str(),
            identity.profile.as_str(),
            identity.pack_version.as_str(),
        );
        self.active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .find(|pack| pack.manifest.identity() == identity)
            .cloned()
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
}

/// The replicas of a native pack are engines inside the process. The model
/// runtime owns them, so the host keeps the port's defaults for KV memory
/// and shutdown.
impl PackHost for NativePackHost {
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::Native
    }

    fn create_engine(
        self: Arc<Self>,
        resources: &RuntimeResources,
        replica: PackReplicaRequest<'_>,
    ) -> Result<Box<dyn Engine>, String> {
        let &[device_id] = replica.device_ids else {
            return Err(format!(
                "native backend pack {}/{} runs a replica on one device, and {} were given",
                replica.pack.manifest.backend,
                replica.pack.manifest.profile,
                replica.device_ids.len()
            ));
        };
        let pack = self.activate_installed(replica.pack)?;
        let settings = replica.settings.for_the_pack();
        let kv = engine_kv(resources, &replica, device_id)?;
        native_pack_engine(
            pack,
            replica.manifest,
            resources,
            device_id,
            replica.model_id,
            replica.replica_id,
            NativeOptions::Settings(&settings),
            kv,
        )
    }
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
        if replica.kv.live_resize.is_some() {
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
        let pools = match replica.kv.live_resize {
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

#[cfg(test)]
mod tests;
