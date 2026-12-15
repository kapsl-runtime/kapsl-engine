//! An engine wrapped with its memory lease: the lease follows the
//! backend's reports and is released when the engine unloads.

#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::MemorySwapLease;
use crate::runtime::memory::{
    ElasticKvRoom, MemoryAllocationClass, MemoryLease, MemoryOwner, MemoryPlan, ModelPriorityLease,
};
use crate::runtime::model::backend::PreparedBackend;
use crate::runtime::resources::RuntimeResources;
use kapsl_core::EngineKind;
use kapsl_engine_api::{
    BatchingPolicy, BinaryTensorPacket, EngineError, EngineMetrics, EngineModelInfo, EngineStream,
    ExternalDeviceMemoryReport, InferenceRequest, MemoryReport, OpenAiWireRequest,
    OpenAiWireResponse, OpenAiWireStreamResponse, RequestMemoryAdmission,
};
use std::path::Path;
use std::sync::Arc;

/// What a request holds while it runs: its memory lease and, for KV that
/// lives in an elastic pool, the room that pool keeps for it.
struct RequestMemory {
    _lease: MemoryLease,
    _kv_room: Vec<ElasticKvRoom>,
}

pub(super) struct MemoryTrackedEngine {
    inner: PreparedBackend,
    lease: std::sync::Mutex<Option<MemoryLease>>,
    resources: Arc<RuntimeResources>,
    owner: MemoryOwner,
    engine_kind: EngineKind,
    request_profile: Arc<crate::runtime::model::request_profile::RequestProfile>,
    priority_lease: std::sync::Mutex<Option<ModelPriorityLease>>,
    reconciliation_error: std::sync::Mutex<Option<String>>,
    #[cfg(feature = "gpu-device-pool")]
    staged_memory_lease: std::sync::Mutex<Option<MemorySwapLease>>,
}

impl MemoryTrackedEngine {
    pub(super) fn new(
        inner: impl Into<PreparedBackend>,
        lease: MemoryLease,
        resources: Arc<RuntimeResources>,
        owner: MemoryOwner,
        engine_kind: EngineKind,
        priority_lease: ModelPriorityLease,
    ) -> Self {
        Self {
            inner: inner.into(),
            lease: std::sync::Mutex::new(Some(lease)),
            resources,
            owner,
            engine_kind,
            request_profile: Arc::new(crate::runtime::model::request_profile::RequestProfile::new(
                "engine.dispatch",
                owner.model_id,
                owner.replica_id,
            )),
            priority_lease: std::sync::Mutex::new(Some(priority_lease)),
            reconciliation_error: std::sync::Mutex::new(None),
            #[cfg(feature = "gpu-device-pool")]
            staged_memory_lease: std::sync::Mutex::new(None),
        }
    }

    fn unload_and_release(&mut self) {
        self.inner.unload();
        self.request_profile.flush(|line| log::info!("{line}"));
        #[cfg(feature = "gpu-device-pool")]
        self.staged_memory_lease.get_mut().unwrap().take();
        self.lease.get_mut().unwrap().take();
        self.priority_lease.get_mut().unwrap().take();
    }

    fn request_plan(&self, requests: &[InferenceRequest]) -> MemoryPlan {
        let mut plan = MemoryPlan::new();
        for request in requests {
            let mut request_plan = MemoryPlan::request_from_backend_report(
                self.owner,
                &self.inner.planned_request_memory(request),
            );
            if !request_plan.contains_class(MemoryAllocationClass::KvCache) {
                let (templates, persistent_kv_bytes) = self
                    .lease
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(|lease| {
                        (
                            lease.backend_claim_templates_for_class(MemoryAllocationClass::KvCache),
                            lease.reserved_bytes_for_class(MemoryAllocationClass::KvCache),
                        )
                    })
                    .unwrap_or_default();
                if persistent_kv_bytes == 0 && !templates.is_empty() {
                    request_plan.extend(self.resources.kv().request_memory_plan(
                        self.owner,
                        request,
                        &templates,
                        self.engine_kind == EngineKind::OnnxGenerate,
                    ));
                }
            }
            plan.extend(request_plan);
        }
        plan
    }

    fn acquire_request_plan(
        resources: &RuntimeResources,
        plan: &MemoryPlan,
    ) -> Result<RequestMemory, EngineError> {
        // KV in an elastic pool is admitted by that pool, which maps the
        // request's room now; the authority admits the rest of the plan.
        let (rest, kv_room) = match resources
            .elastic_kv()
            .hold_request_room(plan)
            .map_err(EngineError::resource_exhausted)?
        {
            Some((rest, kv_room)) => (Some(rest), kv_room),
            None => (None, Vec::new()),
        };
        let mut lease = resources
            .memory()
            .admit(&MemoryPlan::new())
            .map_err(EngineError::resource_exhausted)?;
        lease
            .grow(rest.as_ref().unwrap_or(plan))
            .map_err(EngineError::resource_exhausted)?;
        Ok(RequestMemory {
            _lease: lease,
            _kv_room: kv_room,
        })
    }

    fn request_lease(&self, requests: &[InferenceRequest]) -> Result<RequestMemory, EngineError> {
        Self::acquire_request_plan(&self.resources, &self.request_plan(requests))
    }

    fn request_admission(&self, request: &InferenceRequest) -> RequestMemoryAdmission {
        let resources = Arc::clone(&self.resources);
        let plan = self.request_plan(std::slice::from_ref(request));
        let profile = Arc::clone(&self.request_profile);
        RequestMemoryAdmission::new(move || {
            let mut timing = profile.start("memory_admission", 0);
            let result = Self::acquire_request_plan(&resources, &plan);
            timing.mark("acquire_request_plan");
            result
        })
    }

    fn openai_wire_request_plan(&self, request: &OpenAiWireRequest) -> MemoryPlan {
        MemoryPlan::request_from_backend_report(
            self.owner,
            &self.inner.planned_openai_wire_request_memory(request),
        )
    }

    fn openai_wire_request_admission(&self, request: &OpenAiWireRequest) -> RequestMemoryAdmission {
        let resources = Arc::clone(&self.resources);
        let plan = self.openai_wire_request_plan(request);
        RequestMemoryAdmission::new(move || Self::acquire_request_plan(&resources, &plan))
    }

    fn reconcile_actual_report(&self, report: &MemoryReport) {
        let result = self
            .lease
            .lock()
            .unwrap()
            .as_mut()
            .map(|lease| lease.reconcile(report));
        let Some(result) = result else {
            return;
        };
        let mut previous = self.reconciliation_error.lock().unwrap();
        match result {
            Ok(()) => {
                if previous.take().is_some() {
                    log::info!(
                        "[memory-authority] continuous reconciliation recovered for {}",
                        self.owner
                    );
                }
            }
            Err(error) => {
                if previous.as_deref() != Some(error.as_str()) {
                    log::warn!(
                        "[memory-authority] continuous reconciliation rejected for {}: {}",
                        self.owner,
                        error
                    );
                    *previous = Some(error);
                }
            }
        }
    }

    fn sample_actual_memory(&self) -> MemoryReport {
        let report = self.inner.actual_memory();
        self.reconcile_actual_report(&report);
        report
    }
}

impl Drop for MemoryTrackedEngine {
    fn drop(&mut self) {
        self.unload_and_release();
    }
}

#[async_trait::async_trait]
impl kapsl_engine_api::Engine for MemoryTrackedEngine {
    fn planned_memory(&self, path: &Path) -> Result<MemoryReport, EngineError> {
        self.inner.planned_memory(path)
    }
    fn planned_external_device_memory(
        &self,
        path: &Path,
    ) -> Result<ExternalDeviceMemoryReport, EngineError> {
        self.inner.planned_external_device_memory(path)
    }
    async fn load(&mut self, path: &Path) -> Result<(), EngineError> {
        self.inner.load(path).await
    }
    fn actual_external_device_memory(&self) -> ExternalDeviceMemoryReport {
        // Older monitoring middleware asks only for the legacy external CUDA
        // report. Sample the full cross-domain report here as well so a live
        // runtime built against that SDK still drives continuous authority
        // reconciliation.
        let external = self.inner.actual_external_device_memory();
        self.reconcile_actual_report(&self.inner.actual_memory());
        external
    }
    fn actual_memory(&self) -> MemoryReport {
        self.sample_actual_memory()
    }
    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        self.inner.planned_request_memory(request)
    }
    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        let mut timing = self.request_profile.start("infer", 0);
        let admission = self.request_admission(request);
        timing.mark("request_planning");
        let result = self.inner.infer_with_memory_admission(request, admission);
        timing.mark("admission_and_backend");
        result
    }
    fn supports_openai_wire(&self) -> bool {
        self.inner.supports_openai_wire()
    }
    fn planned_openai_wire_request_memory(&self, request: &OpenAiWireRequest) -> MemoryReport {
        self.inner.planned_openai_wire_request_memory(request)
    }
    async fn infer_openai_wire(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.inner
            .infer_openai_wire_with_memory_admission(
                request,
                self.openai_wire_request_admission(request),
            )
            .await
    }
    async fn infer_openai_wire_stream(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        self.inner
            .infer_openai_wire_stream_with_memory_admission(
                request,
                self.openai_wire_request_admission(request),
            )
            .await
    }
    fn infer_batch(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        let _request_lease = self.request_lease(requests)?;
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
    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        self.inner
            .infer_stream_with_memory_admission(request, self.request_admission(request))
    }
    async fn warmup(&self) -> Result<(), EngineError> {
        self.inner.warmup().await
    }
    fn unload(&mut self) {
        self.unload_and_release();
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
    fn supports_swap(&self) -> bool {
        self.inner.supports_swap()
    }
    fn is_staged(&self) -> bool {
        self.inner.is_staged()
    }
    async fn stage(&self, path: &Path) -> Result<(), EngineError> {
        #[cfg(feature = "gpu-device-pool")]
        {
            if self.staged_memory_lease.lock().unwrap().is_some() {
                return Err(EngineError::backend(
                    "target model is already staged with a memory lease",
                ));
            }
            let report = self.inner.planned_memory(path)?;
            let plan = MemoryPlan::from_backend_report(self.owner, &report);
            let swap_lease = self
                .resources
                .memory()
                .begin_swap(&plan)
                .await
                .map_err(EngineError::resource_exhausted)?;
            self.inner.stage(path).await?;
            *self.staged_memory_lease.lock().unwrap() = Some(swap_lease);
            Ok(())
        }
        #[cfg(not(feature = "gpu-device-pool"))]
        {
            self.inner.stage(path).await
        }
    }
    async fn swap(&self) -> Result<(), EngineError> {
        #[cfg(feature = "gpu-device-pool")]
        {
            let swap_lease = self
                .staged_memory_lease
                .lock()
                .unwrap()
                .take()
                .ok_or_else(|| EngineError::backend("no staged memory plan; call stage() first"))?;
            let swap_result = self.inner.swap().await;
            swap_result?;

            let report = self.inner.actual_memory();
            if let Some(lease) = self.lease.lock().unwrap().as_mut() {
                swap_lease
                    .finish(lease, &report)
                    .map_err(EngineError::backend)?;
            } else {
                drop(swap_lease);
            }

            // The transfer report can still describe the activation peak if
            // the backend released the old pooled buffers while completing
            // its swap reply. Resample after the temporary lease is gone and
            // contract the persistent rows before returning to the caller.
            let settled_report = self.inner.actual_memory();
            if let Some(lease) = self.lease.lock().unwrap().as_mut() {
                lease
                    .reconcile(&settled_report)
                    .map_err(EngineError::backend)?;
            }
            self.resources.memory().refresh_cuda_pool_metrics();
            Ok(())
        }
        #[cfg(not(feature = "gpu-device-pool"))]
        {
            self.inner.swap().await
        }
    }
}
