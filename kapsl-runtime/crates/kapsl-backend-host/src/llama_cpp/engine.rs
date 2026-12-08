//! The `Engine` over a pack instance and its batching policy.

use crate::llama_cpp::{
    free_ffi_buffer, read_ffi_error, status_engine_error, stream_chunk, CancellationContext,
    PackInstance, StreamContext,
};
use futures::channel::mpsc;
use kapsl_backend_abi::*;
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineMetrics, EngineModelInfo, EngineStream,
    InferenceRequest, MemoryReport,
};
use std::path::Path;
use std::sync::Arc;

pub(super) struct PackedLlamaEngine {
    pub(super) instance: Arc<PackInstance>,
}

#[async_trait::async_trait]
impl Engine for PackedLlamaEngine {
    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        self.instance.call_path_report(
            model_path,
            self.instance
                .pack
                .api
                .planned_memory
                .expect("validated planned memory function"),
        )
    }

    async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        let path = model_path.to_str().ok_or_else(|| {
            EngineError::invalid_input(format!("model path is not UTF-8: {}", model_path.display()))
        })?;
        let mut error = KapslOwnedBuffer::empty();
        let status = unsafe {
            self.instance
                .pack
                .api
                .load_model
                .expect("validated load function")(
                self.instance.handle,
                KapslSlice::from_bytes(path.as_bytes()),
                &mut error,
            )
        };
        if status == KAPSL_STATUS_OK {
            if !error.ptr.is_null() {
                free_ffi_buffer(&self.instance.pack, error);
            }
            Ok(())
        } else {
            Err(status_engine_error(
                status,
                read_ffi_error(&self.instance.pack, status, error),
            ))
        }
    }

    fn actual_memory(&self) -> MemoryReport {
        self.instance
            .call_json_report(
                self.instance
                    .pack
                    .api
                    .actual_memory
                    .expect("validated actual memory function"),
            )
            .unwrap_or_else(|error| {
                log::error!("llama.cpp pack actual-memory report failed: {error}");
                MemoryReport::default()
            })
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        self.instance
            .planned_request_memory(request)
            .unwrap_or_else(|error| {
                log::error!("llama.cpp pack request-memory report failed: {error}");
                MemoryReport::default()
            })
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.instance.infer(request)
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let json = match serde_json::to_vec(request) {
            Ok(json) => json,
            Err(error) => {
                return Box::pin(futures::stream::once(async move {
                    Err(EngineError::invalid_input(format!(
                        "encode llama.cpp pack request: {error}"
                    )))
                }))
            }
        };
        let request_id = self.instance.next_request_id();
        let cancellation = CancellationContext::from_request(request);
        let instance = Arc::clone(&self.instance);
        let (sender, receiver) = mpsc::unbounded();
        let spawn = std::thread::Builder::new()
            .name(format!("kapsl-llama-stream-{request_id}"))
            .spawn(move || {
                let mut context = StreamContext {
                    sender,
                    cancellation,
                };
                let wire = instance.request_wire(request_id, &json, &mut context.cancellation);
                let mut error = KapslOwnedBuffer::empty();
                let status = unsafe {
                    instance
                        .pack
                        .api
                        .infer_stream
                        .expect("validated streaming function")(
                        instance.handle,
                        &wire,
                        (&mut context as *mut StreamContext).cast(),
                        Some(stream_chunk),
                        &mut error,
                    )
                };
                if status != KAPSL_STATUS_OK
                    && status != KAPSL_STATUS_CANCELLED
                    && !context.sender.is_closed()
                {
                    let message = read_ffi_error(&instance.pack, status, error);
                    let _ = context
                        .sender
                        .unbounded_send(Err(status_engine_error(status, message)));
                } else if !error.ptr.is_null() {
                    free_ffi_buffer(&instance.pack, error);
                }
            });
        if let Err(error) = spawn {
            return Box::pin(futures::stream::once(async move {
                Err(EngineError::backend(format!(
                    "start llama.cpp streaming bridge: {error}"
                )))
            }));
        }
        Box::pin(receiver)
    }

    fn unload(&mut self) {
        unsafe {
            self.instance
                .pack
                .api
                .unload
                .expect("validated unload function")(self.instance.handle);
        }
    }

    fn metrics(&self) -> EngineMetrics {
        self.instance
            .call_json_report(
                self.instance
                    .pack
                    .api
                    .metrics
                    .expect("validated metrics function"),
            )
            .unwrap_or_else(|error| {
                log::error!("llama.cpp pack metrics failed: {error}");
                EngineMetrics::new()
            })
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        self.instance
            .pack
            .api
            .model_info
            .and_then(|function| self.instance.call_json_report(function).ok())
    }

    fn health_check(&self) -> Result<(), EngineError> {
        let mut error = KapslOwnedBuffer::empty();
        let status = unsafe {
            self.instance
                .pack
                .api
                .health_check
                .expect("validated health function")(self.instance.handle, &mut error)
        };
        if status == KAPSL_STATUS_OK {
            if !error.ptr.is_null() {
                free_ffi_buffer(&self.instance.pack, error);
            }
            Ok(())
        } else {
            Err(status_engine_error(
                status,
                read_ffi_error(&self.instance.pack, status, error),
            ))
        }
    }

    fn max_batch(&self) -> usize {
        self.pack_batching_policy()
            .map(|policy| policy.max_batch.max(1))
            .unwrap_or(1)
    }

    fn self_batches(&self) -> bool {
        self.pack_batching_policy()
            .map(|policy| policy.self_batches)
            .unwrap_or(false)
    }
}

impl PackedLlamaEngine {
    fn pack_batching_policy(&self) -> Result<PackBatchingPolicy, EngineError> {
        self.instance.call_json_report(
            self.instance
                .pack
                .api
                .batching_policy
                .expect("validated batching policy function"),
        )
    }
}

#[derive(serde::Deserialize)]
struct PackBatchingPolicy {
    max_batch: usize,
    self_batches: bool,
}
