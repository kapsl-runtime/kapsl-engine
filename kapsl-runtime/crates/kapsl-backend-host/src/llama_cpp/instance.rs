//! One loaded llama.cpp pack instance: the pack-side handle, the host
//! callbacks it keeps, and the calls into it.

use crate::llama_cpp::shared_pool::host_log_bridge;
#[cfg(feature = "gpu-device-pool")]
use crate::llama_cpp::shared_pool::LlamaCppSharedPoolHost;
use crate::llama_cpp::{
    free_ffi_buffer, read_ffi_error, request_cancelled, status_engine_error, take_ffi_buffer,
    ActiveLlamaPack, CancellationContext, LlamaCppPackKvMode,
};
use crate::LlamaCppBackendPackProfile;
use kapsl_backend_abi::*;
use kapsl_engine_api::{BinaryTensorPacket, EngineError, InferenceRequest, MemoryReport};
use kapsl_engine_core::runtime::memory::ElasticKvPolicy;
use kapsl_engine_core::runtime::resources::RuntimeResources;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub(super) struct PackInstance {
    pub(super) pack: Arc<ActiveLlamaPack>,
    pub(super) handle: *mut c_void,
    next_request_id: AtomicU64,
    // A pack may retain the host callback table until shutdown.
    _host: Box<KapslLlamaHostCallbacksV1>,
    // The callback table's user_data points here. It must outlive pack
    // shutdown, which is enforced by PackInstance::drop.
    #[cfg(feature = "gpu-device-pool")]
    _shared_pool_host: Option<Box<LlamaCppSharedPoolHost>>,
}

// The handle owns a pack-side `PackState`; its inference state is synchronized
// by that implementation, and Kapsl's Engine lifecycle guarantees shutdown
// only after outstanding calls have completed.
unsafe impl Send for PackInstance {}
unsafe impl Sync for PackInstance {}

impl PackInstance {
    /// `live_resize` puts the model's KV in its own elastic pool. It applies
    /// only where the pack takes its KV from the runtime.
    pub(super) fn initialize(
        pack: Arc<ActiveLlamaPack>,
        profile: LlamaCppBackendPackProfile,
        resources: &RuntimeResources,
        device_id: usize,
        model_id: u32,
        replica_id: u32,
        live_resize: Option<ElasticKvPolicy>,
    ) -> Result<Arc<Self>, String> {
        #[cfg(not(feature = "gpu-device-pool"))]
        let _ = resources;
        let requires_shared_pool = profile == LlamaCppBackendPackProfile::Cuda12
            && pack.kv_mode == LlamaCppPackKvMode::SharedPool;
        if live_resize.is_some() && !requires_shared_pool {
            log::warn!(
                "metadata.serving.llama_cpp.live_resize is set for model {model_id}, but the llama.cpp/{} pack does not take its KV from the runtime's pool; ignored",
                profile.profile()
            );
        }
        #[cfg(feature = "gpu-device-pool")]
        let mut shared_pool_host = if requires_shared_pool {
            // This runs before load admission admits the model (admission
            // uses the plan this instance reports), so only bind the device's
            // arena here. The arena is leased when the pack creates its KV
            // pool during load_model, once the workload is admitted. A model
            // with its own elastic pool creates that pool then, and needs no
            // arena.
            let regions = resources.memory().gpu_device_pool(device_id)?;
            Some(Box::new(match live_resize {
                Some(policy) => LlamaCppSharedPoolHost::elastic(
                    &regions,
                    Arc::clone(resources.elastic_kv()),
                    policy,
                    device_id,
                    model_id,
                    replica_id,
                ),
                None => LlamaCppSharedPoolHost::new(&regions, device_id, model_id, replica_id)?,
            }))
        } else {
            None
        };
        #[cfg(not(feature = "gpu-device-pool"))]
        if requires_shared_pool {
            return Err(
                "llama.cpp pack requires shared GPU allocation callbacks, but this core was built without GPU pool authority"
                    .to_string(),
            );
        }
        #[cfg(feature = "gpu-device-pool")]
        let host = Box::new(match shared_pool_host.as_mut() {
            Some(shared) => shared.callbacks(),
            None => KapslLlamaHostCallbacksV1 {
                struct_size: std::mem::size_of::<KapslLlamaHostCallbacksV1>() as u32,
                user_data: std::ptr::null_mut(),
                log: Some(host_log_bridge),
                create_shared_pool: None,
                destroy_shared_pool: None,
                shared_pool_bytes: None,
            },
        });
        #[cfg(not(feature = "gpu-device-pool"))]
        let host = Box::new(KapslLlamaHostCallbacksV1 {
            struct_size: std::mem::size_of::<KapslLlamaHostCallbacksV1>() as u32,
            user_data: std::ptr::null_mut(),
            log: Some(host_log_bridge),
            create_shared_pool: None,
            destroy_shared_pool: None,
            shared_pool_bytes: None,
        });
        let config = KapslLlamaConfigV1 {
            struct_size: std::mem::size_of::<KapslLlamaConfigV1>() as u32,
            profile: match profile {
                LlamaCppBackendPackProfile::Cpu => KAPSL_LLAMA_PROFILE_CPU,
                LlamaCppBackendPackProfile::Cuda12 => KAPSL_LLAMA_PROFILE_CUDA12,
            },
            device_id: u32::try_from(device_id)
                .map_err(|_| format!("llama.cpp device id {device_id} exceeds ABI v1"))?,
            model_id,
            replica_id,
            require_shared_pool: u32::from(requires_shared_pool),
            host: host.as_ref(),
        };
        let mut handle = std::ptr::null_mut();
        let mut error = KapslOwnedBuffer::empty();
        let status = unsafe {
            pack.api.initialize.expect("validated initialize function")(
                &config,
                &mut handle,
                &mut error,
            )
        };
        if status != KAPSL_STATUS_OK || handle.is_null() {
            return Err(read_ffi_error(&pack, status, error));
        }
        if !error.ptr.is_null() {
            free_ffi_buffer(&pack, error);
        }
        Ok(Arc::new(Self {
            pack,
            handle,
            next_request_id: AtomicU64::new(1),
            _host: host,
            #[cfg(feature = "gpu-device-pool")]
            _shared_pool_host: shared_pool_host,
        }))
    }

    pub(super) fn request_wire<'a>(
        &'a self,
        request_id: u64,
        json: &'a [u8],
        cancellation: &'a mut CancellationContext,
    ) -> KapslLlamaRequestV1 {
        KapslLlamaRequestV1 {
            struct_size: std::mem::size_of::<KapslLlamaRequestV1>() as u32,
            wire_format: KAPSL_LLAMA_CPP_WIRE_FORMAT_JSON_V1,
            request_id,
            request_json: KapslSlice::from_bytes(json),
            cancellation_context: (cancellation as *mut CancellationContext).cast(),
            is_cancelled: Some(request_cancelled),
        }
    }

    pub(super) fn next_request_id(&self) -> u64 {
        self.next_request_id.fetch_add(1, Ordering::Relaxed)
    }

    pub(super) fn call_path_report<T: serde::de::DeserializeOwned>(
        &self,
        path: &Path,
        function: KapslPathReportFn,
    ) -> Result<T, EngineError> {
        let path = path.to_str().ok_or_else(|| {
            EngineError::invalid_input(format!("model path is not UTF-8: {}", path.display()))
        })?;
        let mut output = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        let status = unsafe {
            function(
                self.handle,
                KapslSlice::from_bytes(path.as_bytes()),
                &mut output,
                &mut error,
            )
        };
        self.decode_output(status, output, error)
    }

    pub(super) fn call_json_report<T: serde::de::DeserializeOwned>(
        &self,
        function: KapslJsonReportFn,
    ) -> Result<T, EngineError> {
        let mut output = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        let status = unsafe { function(self.handle, &mut output, &mut error) };
        self.decode_output(status, output, error)
    }

    fn decode_output<T: serde::de::DeserializeOwned>(
        &self,
        status: i32,
        output: KapslOwnedBuffer,
        error: KapslOwnedBuffer,
    ) -> Result<T, EngineError> {
        if status != KAPSL_STATUS_OK {
            if !output.ptr.is_null() {
                free_ffi_buffer(&self.pack, output);
            }
            return Err(status_engine_error(
                status,
                read_ffi_error(&self.pack, status, error),
            ));
        }
        if !error.ptr.is_null() {
            free_ffi_buffer(&self.pack, error);
        }
        let bytes = take_ffi_buffer(&self.pack, output)?;
        serde_json::from_slice(&bytes).map_err(|error| {
            EngineError::backend(format!("decode llama.cpp pack JSON response: {error}"))
        })
    }

    pub(super) fn infer(
        &self,
        request: &InferenceRequest,
    ) -> Result<BinaryTensorPacket, EngineError> {
        let json = serde_json::to_vec(request).map_err(|error| {
            EngineError::invalid_input(format!("encode llama.cpp pack request: {error}"))
        })?;
        let request_id = self.next_request_id();
        let mut cancellation = CancellationContext::from_request(request);
        let wire = self.request_wire(request_id, &json, &mut cancellation);
        let mut output = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        let status = unsafe {
            self.pack.api.infer.expect("validated infer function")(
                self.handle,
                &wire,
                &mut output,
                &mut error,
            )
        };
        self.decode_output(status, output, error)
    }

    pub(super) fn planned_request_memory(
        &self,
        request: &InferenceRequest,
    ) -> Result<MemoryReport, EngineError> {
        let json = serde_json::to_vec(request).map_err(|error| {
            EngineError::invalid_input(format!("encode llama.cpp pack request: {error}"))
        })?;
        let request_id = self.next_request_id();
        let mut cancellation = CancellationContext::from_request(request);
        let wire = self.request_wire(request_id, &json, &mut cancellation);
        let mut output = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        let status = unsafe {
            self.pack
                .api
                .planned_request_memory
                .expect("validated request memory function")(
                self.handle,
                &wire,
                &mut output,
                &mut error,
            )
        };
        self.decode_output(status, output, error)
    }
}

impl Drop for PackInstance {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                self.pack.api.shutdown.expect("validated shutdown function")(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}
