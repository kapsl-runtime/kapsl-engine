//! The `Engine` implementation over a loaded pack, and its batching
//! policy.

use crate::backend::native::{
    read_ffi_error, status_engine_error, take_owned_buffer, NativePackInstance,
};
use kapsl_backend_abi::*;
use kapsl_engine_api::{
    BatchingMode, BatchingPolicy, BinaryTensorPacket, Engine, EngineError, EngineMetrics,
    EngineModelInfo, EngineStream, InferenceRequest, KvBackendCapabilities, KvTopology,
    MemoryReport,
};
use serde::Deserialize;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub(super) struct NativePackedEngine {
    pub(super) instance: Arc<NativePackInstance>,
}

#[async_trait::async_trait]
impl Engine for NativePackedEngine {
    fn kv_capabilities(&self) -> KvBackendCapabilities {
        if self.instance.pack.api.capabilities & KAPSL_BACKEND_CAP_KV_PARTICIPANT == 0 {
            return KvBackendCapabilities::unmanaged();
        }
        self.instance
            .pack
            .api
            .kv_capabilities
            .and_then(|function| self.instance.call_json_report(function).ok())
            .unwrap_or_else(KvBackendCapabilities::unmanaged)
    }

    fn kv_topology(&self) -> Option<KvTopology> {
        if self.instance.pack.api.capabilities & KAPSL_BACKEND_CAP_KV_PARTICIPANT == 0 {
            return None;
        }
        self.instance
            .pack
            .api
            .kv_topology
            .and_then(|function| self.instance.call_json_report(function).ok())
    }

    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        self.instance.call_path_report(
            model_path,
            self.instance
                .pack
                .api
                .planned_memory
                .expect("validated planned-memory function"),
        )
    }

    async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        let path = model_path.to_str().ok_or_else(|| {
            EngineError::invalid_input(format!("model path is not UTF-8: {}", model_path.display()))
        })?;
        let _guard = self.instance.exclusive_guard();
        let _cancel_pause = self.instance.cancel_target.pause();
        if self.instance.loaded.load(Ordering::Acquire)
            || self.instance.cleanup_required.load(Ordering::Acquire)
        {
            return Err(EngineError::backend(
                "native backend must unload successfully before loading again",
            ));
        }
        let allocation_call = self
            .instance
            .host
            .begin_model_call()
            .map_err(EngineError::backend)?;
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: path bytes remain valid through this synchronous call.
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
        drop(allocation_call);
        if status == KAPSL_STATUS_OK {
            self.instance.loaded.store(true, Ordering::Release);
            if !error.ptr.is_null() {
                let _ = take_owned_buffer(&self.instance.pack.api, error, "unexpected load error");
            }
            Ok(())
        } else {
            let load_error = status_engine_error(
                status,
                read_ffi_error(&self.instance.pack.api, status, error),
            );
            self.instance
                .cleanup_required
                .store(true, Ordering::Release);
            if let Err(cleanup_error) = self.instance.unload_locked() {
                return Err(EngineError::backend(format!(
                    "{load_error}; native load cleanup failed: {cleanup_error}"
                )));
            }
            Err(load_error)
        }
    }

    fn actual_memory(&self) -> MemoryReport {
        let report = self
            .instance
            .call_json_report(
                self.instance
                    .pack
                    .api
                    .actual_memory
                    .expect("validated actual-memory function"),
            )
            .unwrap_or_else(|error| {
                log::error!("native backend actual-memory report failed: {error}");
                MemoryReport::default()
            });
        self.instance.host.actual_memory(report)
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        self.instance
            .call_request_report(request)
            .unwrap_or_else(|error| {
                log::error!("native backend request-memory report failed: {error}");
                MemoryReport::default()
            })
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.instance.infer(request)
    }

    fn infer_batch(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        self.instance.infer_batch(requests)
    }

    fn max_batch(&self) -> usize {
        self.pack_batching_policy().max_requests.max(1)
    }

    fn self_batches(&self) -> bool {
        matches!(
            self.pack_batching_policy().mode,
            BatchingMode::Continuous | BatchingMode::Delegated
        )
    }

    fn batching_policy(&self) -> BatchingPolicy {
        self.pack_batching_policy()
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        if self.instance.pack.api.capabilities & KAPSL_BACKEND_CAP_STREAMING != 0 {
            self.instance.infer_stream(request.clone())
        } else {
            let result = self.infer(request);
            Box::pin(futures::stream::once(async move { result }))
        }
    }

    fn unload(&mut self) {
        if let Err(error) = self.instance.unload() {
            log::error!("native backend unload failed: {error}");
        }
    }

    fn metrics(&self) -> EngineMetrics {
        let mut metrics = self
            .instance
            .call_json_report(
                self.instance
                    .pack
                    .api
                    .metrics
                    .expect("validated metrics function"),
            )
            .unwrap_or_else(|error| {
                log::error!("native backend metrics failed: {error}");
                EngineMetrics::new()
            });
        // Some adapters report host allocations only through actual_memory.
        // Its canonical report includes those domains and replaces governed
        // device reports with the engine ledger, avoiding double accounting.
        let live_bytes = self
            .actual_memory()
            .allocations
            .iter()
            .fold(0usize, |bytes, allocation| {
                bytes.saturating_add(allocation.bytes)
            });
        metrics.memory_usage = metrics.memory_usage.max(live_bytes);
        metrics
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        self.instance
            .pack
            .api
            .model_info
            .and_then(|function| self.instance.call_json_report(function).ok())
    }

    fn health_check(&self) -> Result<(), EngineError> {
        let _guard = self.instance.exclusive_guard();
        self.instance.require_loaded()?;
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: the validated health function borrows the live handle only.
        let status = unsafe {
            self.instance
                .pack
                .api
                .health_check
                .expect("validated health function")(self.instance.handle, &mut error)
        };
        if status == KAPSL_STATUS_OK {
            if !error.ptr.is_null() {
                let _ =
                    take_owned_buffer(&self.instance.pack.api, error, "unexpected health error");
            }
            Ok(())
        } else {
            Err(status_engine_error(
                status,
                read_ffi_error(&self.instance.pack.api, status, error),
            ))
        }
    }
}

impl NativePackedEngine {
    fn pack_batching_policy(&self) -> BatchingPolicy {
        let report = self.instance.call_json_report::<NativeBatchingPolicy>(
            self.instance
                .pack
                .api
                .batching_policy
                .expect("validated batching-policy function"),
        );
        let mut policy = report
            .map(NativeBatchingPolicy::into_policy)
            .unwrap_or_else(|error| {
                log::error!("native backend batching-policy report failed: {error}");
                BatchingPolicy::none()
            });
        if self.instance.pack.api.capabilities & KAPSL_BACKEND_CAP_BATCHING == 0 {
            policy = BatchingPolicy::none();
        }
        policy
    }
}

#[derive(Deserialize)]
struct NativeBatchingPolicy {
    #[serde(default)]
    mode: Option<String>,
    #[serde(default, alias = "max_batch")]
    max_requests: Option<usize>,
    #[serde(default)]
    self_batches: bool,
    #[serde(default)]
    queue_delay_ms: Option<u64>,
    #[serde(default)]
    max_batched_tokens: Option<usize>,
    #[serde(default)]
    supports_priority: bool,
}

impl NativeBatchingPolicy {
    fn into_policy(self) -> BatchingPolicy {
        let max_requests = self.max_requests.unwrap_or(1).max(1);
        let mode = match self.mode.as_deref() {
            Some("request_coalescing") => BatchingMode::RequestCoalescing,
            Some("continuous") => BatchingMode::Continuous,
            Some("delegated") => BatchingMode::Delegated,
            Some("none") => BatchingMode::None,
            _ if self.self_batches => BatchingMode::Continuous,
            _ if max_requests > 1 => BatchingMode::RequestCoalescing,
            _ => BatchingMode::None,
        };
        BatchingPolicy {
            mode,
            max_requests,
            queue_delay_ms: self.queue_delay_ms,
            max_batched_tokens: self.max_batched_tokens,
            supports_priority: self.supports_priority,
        }
    }
}
