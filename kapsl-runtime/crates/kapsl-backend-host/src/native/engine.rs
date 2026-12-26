//! The `Engine` implementation over a loaded pack, and its batching
//! policy.

use crate::native::{read_ffi_error, status_engine_error, take_owned_buffer, NativePackInstance};
use kapsl_backend_abi::*;
use kapsl_engine_api::{
    BatchingMode, BatchingPolicy, BinaryTensorPacket, Engine, EngineError, EngineMetrics,
    EngineModelInfo, EngineStream, InferenceRequest, KvBackendCapabilities, KvTopology,
    MemoryReport,
};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

pub(super) struct NativePackedEngine {
    pub(super) instance: Arc<NativePackInstance>,
    reports: Reports,
}

/// What the pack last reported while its model is loaded.
///
/// The runtime asks for reports from its async workers: the scheduler reads
/// the metrics, the memory and the batching policy before it hands each
/// request over, and the HTTP routes read the model's description. A pack
/// without concurrent inference cannot answer while a request runs, and no
/// pack answers while a lifecycle call runs, so a report that waited for the
/// pack held up the worker it ran on (engine #571). The batching policy and
/// the description are read once after the load. The metrics and the memory
/// are asked again whenever the pack is free, and the last answer stands
/// while it is busy.
#[derive(Default)]
struct Reports {
    batching: Mutex<Option<BatchingPolicy>>,
    model_info: Mutex<Option<Option<EngineModelInfo>>>,
    metrics: Mutex<Option<EngineMetrics>>,
    actual_memory: Mutex<Option<MemoryReport>>,
}

impl Reports {
    fn clear(&self) {
        *lock(&self.batching) = None;
        *lock(&self.model_info) = None;
        *lock(&self.metrics) = None;
        *lock(&self.actual_memory) = None;
    }
}

fn lock<T>(value: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    value.lock().unwrap_or_else(PoisonError::into_inner)
}

impl NativePackedEngine {
    pub(super) fn new(instance: Arc<NativePackInstance>) -> Self {
        Self {
            instance,
            reports: Reports::default(),
        }
    }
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
        self.load_model(model_path)?;
        self.read_reports();
        Ok(())
    }

    fn actual_memory(&self) -> MemoryReport {
        let function = self
            .instance
            .pack
            .api
            .actual_memory
            .expect("validated actual-memory function");
        let report = self
            .sampled(&self.reports.actual_memory, function)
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
        self.reports.clear();
    }

    fn metrics(&self) -> EngineMetrics {
        let function = self
            .instance
            .pack
            .api
            .metrics
            .expect("validated metrics function");
        let mut metrics = self
            .sampled(&self.reports.metrics, function)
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
        // Elastic device memory is not in that report: it has its own charge.
        let live_bytes = live_bytes.saturating_add(self.instance.host.elastic_bytes());
        metrics.memory_usage = metrics.memory_usage.max(live_bytes);
        metrics
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        let kept = lock(&self.reports.model_info).clone();
        if let Some(info) = kept {
            return info;
        }
        let info = self.read_model_info().ok()?;
        if self.instance.loaded.load(Ordering::Acquire) {
            *lock(&self.reports.model_info) = Some(info.clone());
        }
        info
    }

    /// Whether the pack is healthy, without waiting for running requests: a
    /// supervisor replaces a backend whose health checks come back late, and
    /// a wait for the exclusive guard holds back the requests behind it.
    ///
    /// A pack that runs requests side by side answers beside them. Any other
    /// pack cannot be asked while a call holds it, and a loaded one counts
    /// as healthy then. The request's deadline ends a call that is stuck.
    fn health_check(&self) -> Result<(), EngineError> {
        let Some(_guard) = self.instance.try_report_guard() else {
            return self.instance.require_loaded();
        };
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
    fn load_model(&mut self, model_path: &Path) -> Result<(), EngineError> {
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
        if status == KAPSL_STATUS_OK {
            drop(allocation_call);
            self.instance.loaded.store(true, Ordering::Release);
            if !error.ptr.is_null() {
                let _ = take_owned_buffer(&self.instance.pack.api, error, "unexpected load error");
            }
            Ok(())
        } else {
            let load_error = allocation_call.error(
                status,
                read_ffi_error(&self.instance.pack.api, status, error),
            );
            // The cleanup below refuses while the call is registered.
            drop(allocation_call);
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

    /// Read what the pack reports once its model is loaded, so the runtime
    /// has an answer to every report before the first request runs.
    fn read_reports(&self) {
        self.reports.clear();
        let _ = self.pack_batching_policy();
        let _ = self.model_info();
        // The metrics sample the memory report too.
        let _ = self.metrics();
    }

    /// A report the runtime reads while the model serves: asked of the pack
    /// whenever no call holds it, and otherwise the last answer, so the
    /// caller does not wait behind a request. Only a first report waits.
    fn sampled<T: Clone + DeserializeOwned>(
        &self,
        last: &Mutex<Option<T>>,
        function: KapslBackendJsonReportFn,
    ) -> Result<T, EngineError> {
        let report = match self.instance.try_call_json_report::<T>(function) {
            Some(report) => report,
            None => {
                let previous = lock(last).clone();
                match previous {
                    Some(previous) => return Ok(previous),
                    None => self.instance.call_json_report(function),
                }
            }
        };
        if let Ok(report) = &report {
            *lock(last) = Some(report.clone());
        }
        report
    }

    /// The description of the loaded model, `None` for a pack that gives none.
    fn read_model_info(&self) -> Result<Option<EngineModelInfo>, EngineError> {
        self.instance
            .pack
            .api
            .model_info
            .map(|function| self.instance.call_json_report(function))
            .transpose()
    }

    fn pack_batching_policy(&self) -> BatchingPolicy {
        let kept = *lock(&self.reports.batching);
        if let Some(policy) = kept {
            return policy;
        }
        match self.read_batching_policy() {
            Ok(policy) => {
                if self.instance.loaded.load(Ordering::Acquire) {
                    *lock(&self.reports.batching) = Some(policy);
                }
                policy
            }
            Err(error) => {
                log::error!("native backend batching-policy report failed: {error}");
                BatchingPolicy::none()
            }
        }
    }

    fn read_batching_policy(&self) -> Result<BatchingPolicy, EngineError> {
        let report = self.instance.call_json_report::<NativeBatchingPolicy>(
            self.instance
                .pack
                .api
                .batching_policy
                .expect("validated batching-policy function"),
        )?;
        if self.instance.pack.api.capabilities & KAPSL_BACKEND_CAP_BATCHING == 0 {
            return Ok(BatchingPolicy::none());
        }
        Ok(report.into_policy())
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
