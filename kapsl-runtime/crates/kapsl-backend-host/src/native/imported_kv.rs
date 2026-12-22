//! The engine of a replica whose pack runs in a process the engine started
//! for it, and whose KV memory comes from that engine.
//!
//! Inside the engine process, a request's KV room is held in the model's
//! elastic pool before the request runs, and the rest of the request's
//! memory is charged to the memory authority. Here the engine that started
//! this process admits the request's memory from what this process plans,
//! and its KV control plane charges the pool. So the plans and reports this
//! engine gives leave out what lies in the pool, and the room for the
//! request's KV is held in the pool around the request instead. A lease the
//! engine turns away is what makes it grow the pool.

use futures::StreamExt;
use kapsl_engine_api::{
    BatchingPolicy, BinaryTensorPacket, CancellationToken, Engine, EngineError, EngineMetrics,
    EngineModelInfo, EngineStream, ExternalDeviceMemoryReport, InferenceRequest,
    KvBackendCapabilities, KvTopology, MemoryAllocation, MemoryAllocationClass,
    MemoryAllocationSource, MemoryReport,
};
use kapsl_engine_core::runtime::kv::{ImportedKvPool, ImportedKvRoom, KvRoomRefusal};
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

/// How long a request waits for KV room before it is refused, as a request
/// inside the engine process waits for room in an elastic pool.
const KV_ROOM_WAIT: Duration = Duration::from_secs(30);

/// The pool the pack of a replica holds now, if any. The pack makes its
/// pool during its load and gives it up when it unloads.
#[derive(Default)]
pub(crate) struct CurrentImportedPool(Mutex<Weak<ImportedKvPool>>);

impl CurrentImportedPool {
    /// Only the CUDA pools make an imported pool.
    #[cfg(feature = "gpu-device-pool")]
    pub(crate) fn set(&self, pool: &Arc<ImportedKvPool>) {
        *self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Arc::downgrade(pool);
    }

    fn get(&self) -> Option<Arc<ImportedKvPool>> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .upgrade()
    }
}

/// Memory the KV control plane charges: the KV blocks of the pool, and the
/// block table, which lies in the pool's first blocks.
fn in_pool(allocation: &MemoryAllocation) -> bool {
    allocation.source == MemoryAllocationSource::RuntimeManaged
        && matches!(
            allocation.class,
            MemoryAllocationClass::KvCache | MemoryAllocationClass::BlockTable
        )
}

/// `report` without what lies in the pool, and the KV bytes it puts there.
fn outside_pool(mut report: MemoryReport) -> (MemoryReport, usize) {
    let mut pooled_kv = 0usize;
    report.allocations.retain(|allocation| {
        if !in_pool(allocation) {
            return true;
        }
        if allocation.class == MemoryAllocationClass::KvCache {
            pooled_kv = pooled_kv.saturating_add(allocation.bytes);
        }
        false
    });
    (report, pooled_kv)
}

/// A replica's engine whose KV pool the engine that started this process
/// owns.
pub(crate) struct ImportedKvEngine {
    inner: Box<dyn Engine>,
    pool: Arc<CurrentImportedPool>,
}

impl ImportedKvEngine {
    pub(crate) fn new(inner: Box<dyn Engine>, pool: Arc<CurrentImportedPool>) -> Self {
        Self { inner, pool }
    }

    /// Hold the KV room `request` plans in the pool, for as long as the
    /// guard lives. A pool without room waits while the engine grows it: for
    /// as long as a request in the engine process would, or the request's
    /// own timeout when that is shorter, and not after it was cancelled.
    fn hold_room(&self, request: &InferenceRequest) -> Result<Option<ImportedKvRoom>, EngineError> {
        let Some(pool) = self.pool.get() else {
            return Ok(None);
        };
        let (_, bytes) = outside_pool(self.inner.planned_request_memory(request));
        if bytes == 0 {
            return Ok(None);
        }
        let wait = request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.timeout_ms)
            .map_or(KV_ROOM_WAIT, |timeout| {
                KV_ROOM_WAIT.min(Duration::from_millis(timeout))
            });
        let cancelled = || {
            request
                .cancellation
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
        };
        match pool.hold_room(bytes, wait, &cancelled) {
            Ok(room) => Ok(Some(room)),
            Err(KvRoomRefusal::NoRoom(reason)) => Err(EngineError::resource_exhausted(reason)),
            Err(KvRoomRefusal::Failed(reason)) => Err(EngineError::backend(reason)),
        }
    }
}

#[async_trait::async_trait]
impl Engine for ImportedKvEngine {
    fn kv_capabilities(&self) -> KvBackendCapabilities {
        self.inner.kv_capabilities()
    }

    fn kv_topology(&self) -> Option<KvTopology> {
        self.inner.kv_topology()
    }

    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        self.inner
            .planned_memory(model_path)
            .map(|report| outside_pool(report).0)
    }

    fn planned_external_device_memory(
        &self,
        model_path: &Path,
    ) -> Result<ExternalDeviceMemoryReport, EngineError> {
        self.inner.planned_external_device_memory(model_path)
    }

    async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        self.inner.load(model_path).await
    }

    fn actual_external_device_memory(&self) -> ExternalDeviceMemoryReport {
        self.inner.actual_external_device_memory()
    }

    fn actual_memory(&self) -> MemoryReport {
        outside_pool(self.inner.actual_memory()).0
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        outside_pool(self.inner.planned_request_memory(request)).0
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        let _room = self.hold_room(request)?;
        self.inner.infer(request)
    }

    fn infer_batch(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        let _rooms = requests
            .iter()
            .map(|request| self.hold_room(request))
            .collect::<Result<Vec<_>, _>>()?;
        self.inner.infer_batch(requests)
    }

    fn max_batch(&self) -> usize {
        self.inner.max_batch()
    }

    fn self_batches(&self) -> bool {
        self.inner.self_batches()
    }

    fn batching_policy(&self) -> BatchingPolicy {
        self.inner.batching_policy()
    }

    /// The room is held from before the stream starts until it is dropped.
    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        match self.hold_room(request) {
            Ok(room) => {
                let stream = self.inner.infer_stream(request);
                Box::pin(stream.map(move |item| {
                    let _held = &room;
                    item
                }))
            }
            Err(error) => Box::pin(futures::stream::once(async move { Err(error) })),
        }
    }

    async fn warmup(&self) -> Result<(), EngineError> {
        self.inner.warmup().await
    }

    fn unload(&mut self) {
        self.inner.unload()
    }

    fn metrics(&self) -> EngineMetrics {
        self.inner.metrics()
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        self.inner.model_info()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        self.inner.health_check()
    }
}

#[cfg(test)]
mod tests;
