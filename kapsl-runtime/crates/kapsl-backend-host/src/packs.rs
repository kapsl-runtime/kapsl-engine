//! The model lifecycle's port to signed backend packs, implemented by this
//! host.

use crate::{
    backend_packs_are_offline, create_llama_cpp_pack_engine, ensure_llama_cpp_backend_pack,
};
use kapsl_core::loader::Manifest;
use kapsl_engine_api::Engine;
use kapsl_engine_core::runtime::memory::MemorySnapshot;
use kapsl_engine_core::runtime::model::BackendPacks;
use kapsl_engine_core::runtime::resources::RuntimeResources;
use kapsl_hal::device::DeviceInfo;
use std::path::Path;
use std::sync::Arc;

/// The signed backend packs of this process.
///
/// Pack state is process-wide (the offline switch, the activated packs), so
/// every value of this type is the same host.
pub struct SignedBackendPacks;

impl SignedBackendPacks {
    pub fn shared() -> Arc<dyn BackendPacks> {
        Arc::new(Self)
    }
}

impl BackendPacks for SignedBackendPacks {
    fn offline(&self) -> bool {
        backend_packs_are_offline()
    }

    fn ensure_llama_cpp_pack(
        &self,
        manifest: &Manifest,
        model_path: &Path,
        device_info: &DeviceInfo,
        memory_snapshot: Option<&MemorySnapshot>,
    ) -> Result<bool, String> {
        ensure_llama_cpp_backend_pack(manifest, model_path, device_info, memory_snapshot)
    }

    fn create_llama_cpp_engine(
        &self,
        manifest: &Manifest,
        device_info: &DeviceInfo,
        resources: &RuntimeResources,
        device_id: usize,
        model_id: u32,
        replica_id: u32,
    ) -> Result<Option<Box<dyn Engine>>, String> {
        create_llama_cpp_pack_engine(
            manifest,
            device_info,
            resources,
            device_id,
            model_id,
            replica_id,
        )
    }
}
