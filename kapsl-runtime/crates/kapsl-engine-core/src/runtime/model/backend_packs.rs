//! The port between the model lifecycle and the host of signed backend packs.
//!
//! A backend pack is a signed, separately installed backend build (llama.cpp,
//! ONNX Runtime). The model lifecycle asks for packs, and for engines built on
//! them, through [`BackendPacks`]. The pack host implements the trait; the
//! process entry point hands the implementation to
//! [`RuntimeResources`](crate::runtime::resources::RuntimeResources).

use crate::runtime::memory::MemorySnapshot;
use crate::runtime::model::OnnxRuntimeTuning;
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

/// The route is resolved once per model load and carried to backend creation;
/// backend construction may not infer a different route from process state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OnnxBackendRoute {
    SignedPack {
        identity: NativeBackendPackIdentity,
        reason: String,
    },
    EmbeddedRollback {
        reason: String,
    },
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

    /// Whether this process serves GGUF models from the signed llama.cpp pack.
    fn llama_cpp_packs_enabled(&self) -> bool;

    /// Host-only and deterministic: whether [`Self::ensure_onnx_pack`] will
    /// route this ONNX model to a signed CUDA or TensorRT pack on this host.
    fn onnx_uses_accelerator_pack(&self, manifest: &Manifest, device_info: &DeviceInfo) -> bool;

    /// Resolve, verify and activate the llama.cpp pack that serves a GGUF
    /// model. `Ok(false)` when the model is not served from a pack.
    fn ensure_llama_cpp_pack(
        &self,
        manifest: &Manifest,
        model_path: &Path,
        device_info: &DeviceInfo,
        memory_snapshot: Option<&MemorySnapshot>,
    ) -> Result<bool, String>;

    /// Decide the route of an ONNX model and, for a signed route, resolve,
    /// verify and activate its pack. `Ok(None)` for a model that is not ONNX.
    fn ensure_onnx_pack(
        &self,
        manifest: &Manifest,
        model_path: &Path,
        device_info: &DeviceInfo,
        memory_snapshot: Option<&MemorySnapshot>,
    ) -> Result<Option<OnnxBackendRoute>, String>;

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

    /// The engine of the activated signed ONNX pack `identity` names.
    #[allow(clippy::too_many_arguments)]
    fn create_onnx_engine(
        &self,
        identity: &NativeBackendPackIdentity,
        manifest: &Manifest,
        resources: &RuntimeResources,
        device_id: usize,
        model_id: u32,
        replica_id: u32,
        tuning: Option<&OnnxRuntimeTuning>,
    ) -> Result<Box<dyn Engine>, String>;
}

/// A process without signed backend packs, for tests: every model is served
/// by a compiled-in backend (an ONNX model by the embedded ONNX Runtime), and
/// an engine that needs a pack is refused.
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

    fn llama_cpp_packs_enabled(&self) -> bool {
        false
    }

    fn onnx_uses_accelerator_pack(&self, _manifest: &Manifest, _device_info: &DeviceInfo) -> bool {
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

    fn ensure_onnx_pack(
        &self,
        manifest: &Manifest,
        _model_path: &Path,
        _device_info: &DeviceInfo,
        _memory_snapshot: Option<&MemorySnapshot>,
    ) -> Result<Option<OnnxBackendRoute>, String> {
        Ok(kapsl_core::EngineKind::resolve(manifest)
            .uses_onnx_session()
            .then(|| OnnxBackendRoute::EmbeddedRollback {
                reason: "this process has no backend packs".to_string(),
            }))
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

    fn create_onnx_engine(
        &self,
        identity: &NativeBackendPackIdentity,
        _manifest: &Manifest,
        _resources: &RuntimeResources,
        _device_id: usize,
        _model_id: u32,
        _replica_id: u32,
        _tuning: Option<&OnnxRuntimeTuning>,
    ) -> Result<Box<dyn Engine>, String> {
        Err(format!(
            "backend pack {}/{} is not available: this process has no pack host",
            identity.backend, identity.profile
        ))
    }
}
