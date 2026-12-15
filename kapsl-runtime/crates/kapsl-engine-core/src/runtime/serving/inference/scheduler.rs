//! The service as a `ReplicaScheduler` for one model and one caller,
//! which is how a transport adapter dispatches through it.

use crate::runtime::serving::admission::AdmittedPriority;
use crate::runtime::serving::inference::{InferenceService, InferenceStream};
use crate::runtime::serving::priority::{native_priority, RequestLoad};
use kapsl_auth::ApiCaller;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, EngineMetrics, EngineModelInfo, InferenceRequest,
    OpenAiWireRequest, OpenAiWireResponse, OpenAiWireStreamResponse,
};
use kapsl_scheduler::{Priority, ReplicaScheduler};
use std::sync::Arc;

pub(super) struct InferenceServiceScheduler {
    pub(super) service: Arc<InferenceService>,
    pub(super) model_id: u32,
    /// The caller every request through this scheduler is served as. A
    /// client's session id is scoped to its principal before the request is
    /// dispatched, as the HTTP, gRPC and MCP adapters do with theirs, and the
    /// queue the transport chose is checked against what the caller may ask
    /// for (see [`native_priority`]).
    pub(super) caller: ApiCaller,
}

impl InferenceServiceScheduler {
    /// The queue for a request the transport put in `requested`.
    fn admit(
        &self,
        requested: Priority,
        explicit: Option<u8>,
        timeout_ms: Option<u64>,
        load: RequestLoad,
    ) -> AdmittedPriority {
        let priority = native_priority(
            requested,
            explicit,
            timeout_ms,
            load,
            self.caller.may_raise_priority(),
        );
        self.service.latency_budget.admit(&self.caller, priority)
    }

    fn admit_request(
        &self,
        request: &InferenceRequest,
        requested: Priority,
        streaming: bool,
    ) -> AdmittedPriority {
        let metadata = request.metadata.as_ref();
        self.admit(
            requested,
            metadata.and_then(|metadata| metadata.priority),
            metadata.and_then(|metadata| metadata.timeout_ms),
            RequestLoad::of_request(request, streaming),
        )
    }

    /// An OpenAI wire request's body is not decoded here, so only its
    /// metadata and whether it streams count.
    fn admit_wire(
        &self,
        request: &OpenAiWireRequest,
        requested: Priority,
        streaming: bool,
    ) -> AdmittedPriority {
        let metadata = request.metadata.as_ref();
        self.admit(
            requested,
            metadata.and_then(|metadata| metadata.priority),
            metadata.and_then(|metadata| metadata.timeout_ms),
            RequestLoad::generation(streaming, None),
        )
    }
}

#[async_trait::async_trait]
impl ReplicaScheduler for InferenceServiceScheduler {
    fn get_queue_depth(&self) -> (usize, usize) {
        self.service
            .models
            .pool(self.model_id)
            .map(|pool| pool.get_queue_depth())
            .unwrap_or_default()
    }

    fn is_healthy(&self) -> bool {
        match self.service.models.pool(self.model_id) {
            Some(pool) => pool.is_healthy(),
            // Stopped for being idle with reload on request: it can take a
            // request, which loads it again.
            None => self.service.models.reloads_on_request(self.model_id),
        }
    }

    fn get_metrics(&self) -> EngineMetrics {
        self.service
            .models
            .pool(self.model_id)
            .map(|pool| pool.get_metrics())
            .unwrap_or_default()
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        self.service
            .models
            .pool(self.model_id)
            .and_then(|pool| pool.model_info())
    }

    async fn infer(
        &self,
        request: &InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        let mut request = request.clone();
        request.session_id = self.caller.scope_session_id(request.session_id.as_deref());
        let admitted = self.admit_request(&request, priority, false);
        self.service
            .infer(self.model_id, request, admitted, force_cpu)
            .await
    }

    async fn infer_openai_wire(
        &self,
        mut request: OpenAiWireRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<OpenAiWireResponse, EngineError> {
        request.session_id = self.caller.scope_session_id(request.session_id.as_deref());
        let admitted = self.admit_wire(&request, priority, false);
        self.service
            .infer_openai_wire(self.model_id, request, admitted, force_cpu)
            .await
    }

    async fn infer_openai_wire_stream(
        &self,
        mut request: OpenAiWireRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        request.session_id = self.caller.scope_session_id(request.session_id.as_deref());
        let admitted = self.admit_wire(&request, priority, true);
        self.service
            .infer_openai_wire_stream(self.model_id, request, admitted, force_cpu)
            .await
    }

    async fn infer_stream(
        &self,
        mut request: InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<InferenceStream, EngineError> {
        request.session_id = self.caller.scope_session_id(request.session_id.as_deref());
        let admitted = self.admit_request(&request, priority, true);
        self.service
            .infer_stream(self.model_id, request, admitted, force_cpu)
            .await
    }
}
