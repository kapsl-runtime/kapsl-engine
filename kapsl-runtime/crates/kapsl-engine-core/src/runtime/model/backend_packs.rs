//! The port between the model lifecycle and the host of signed backend packs.
//!
//! A backend pack is a signed, separately installed backend build. The model
//! lifecycle asks for the llama.cpp pack of a GGUF model, and for engines
//! built on it, through [`BackendPacks`]; every other pack is chosen by
//! [`PackRouting`](super::PackRouting). The pack host implements the trait; the
//! process entry point hands the implementation to
//! [`RuntimeResources`](crate::runtime::resources::RuntimeResources).

use crate::runtime::memory::MemorySnapshot;
use crate::runtime::resources::RuntimeResources;
use kapsl_core::loader::Manifest;
use kapsl_engine_api::Engine;
use kapsl_hal::device::DeviceInfo;
use std::path::Path;

/// Immutable identity selected from the signed index before adapter loading.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeBackendPackIdentity {
    pub backend: String,
    pub profile: String,
    pub pack_version: String,
}

/// What the model lifecycle needs from the host of signed backend packs.
///
/// The `ensure_*` methods run once per model load, before any backend library
/// or model session is constructed; the `create_*` methods then build engines
/// on what they activated.
pub trait BackendPacks: Send + Sync {
    /// Whether packs may only come from what is already installed. An isolated
    /// worker inherits the answer from the process that starts it.
    fn offline(&self) -> bool;

    /// Resolve, verify and activate the llama.cpp pack that serves a GGUF
    /// model. `Ok(false)` when the model is not served from a pack.
    fn ensure_llama_cpp_pack(
        &self,
        manifest: &Manifest,
        model_path: &Path,
        device_info: &DeviceInfo,
        memory_snapshot: Option<&MemorySnapshot>,
    ) -> Result<bool, String>;

    /// The engine of the activated llama.cpp pack, or `Ok(None)` when the
    /// model is not served from one.
    fn create_llama_cpp_engine(
        &self,
        manifest: &Manifest,
        device_info: &DeviceInfo,
        resources: &RuntimeResources,
        device_id: usize,
        model_id: u32,
        replica_id: u32,
    ) -> Result<Option<Box<dyn Engine>>, String>;
}

/// A process without signed backend packs, for tests: a GGUF model, which
/// only a pack can serve, is refused.
#[cfg(any(test, feature = "test-util"))]
pub struct NoBackendPacks;

#[cfg(any(test, feature = "test-util"))]
impl NoBackendPacks {
    pub fn shared() -> std::sync::Arc<dyn BackendPacks> {
        std::sync::Arc::new(Self)
    }
}

#[cfg(any(test, feature = "test-util"))]
impl BackendPacks for NoBackendPacks {
    fn offline(&self) -> bool {
        false
    }

    fn ensure_llama_cpp_pack(
        &self,
        _manifest: &Manifest,
        _model_path: &Path,
        _device_info: &DeviceInfo,
        _memory_snapshot: Option<&MemorySnapshot>,
    ) -> Result<bool, String> {
        Ok(false)
    }

    fn create_llama_cpp_engine(
        &self,
        _manifest: &Manifest,
        _device_info: &DeviceInfo,
        _resources: &RuntimeResources,
        _device_id: usize,
        _model_id: u32,
        _replica_id: u32,
    ) -> Result<Option<Box<dyn Engine>>, String> {
        Ok(None)
    }
}
