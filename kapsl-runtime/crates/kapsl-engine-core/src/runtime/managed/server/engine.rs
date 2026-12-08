//! The `Engine` a scheduler runs requests on: one managed server and
//! its registration with the deployment.

use crate::runtime::managed::bridge::map_ureq_body_error;
use crate::runtime::managed::server::{
    managed_server_completion_text, managed_server_output_packet, managed_server_request_payload,
    relay_managed_server_wire_stream, start_managed_server_supervisor,
    translate_managed_server_stream, ManagedKvStatus, ManagedServerDeployment,
    ManagedServerProcess,
};
use crate::runtime::managed::{
    estimate_vllm_tokens, managed_vllm_request_timeouts, managed_vllm_wire_request_timeouts,
    managed_vllm_wire_response_head, metric_usize, MAX_OPENAI_WIRE_RESPONSE_BYTES,
};
use futures::{stream, StreamExt};
use kapsl_engine_api::{
    BatchingPolicy, BinaryTensorPacket, CancellationToken, Engine, EngineError, EngineMetrics,
    EngineStream, InferenceRequest, MemoryReport, OpenAiWireFormat, OpenAiWireRequest,
    OpenAiWireResponse, OpenAiWireStreamResponse,
};
use parking_lot::Mutex;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

pub(in crate::runtime::managed) struct ManagedServerRuntime {
    pub(super) process: Arc<ManagedServerProcess>,
    pub(super) model_id: u32,
    pub(super) participant_retired: Mutex<bool>,
}

impl ManagedServerRuntime {
    pub(super) fn shutdown(&self, deployment: &ManagedServerDeployment) -> bool {
        if !self.process.terminate() {
            return false;
        }

        let mut retired = self.participant_retired.lock();
        if *retired {
            return true;
        }
        let participant_base = &self.process.spec.participant_base;
        match deployment.retire_participants_after_backend_exit(participant_base) {
            Ok(retired_count) => {
                *retired = true;
                if retired_count > 0 {
                    log::info!(
                        "Retired {retired_count} managed {} KV participant(s) under {participant_base} after backend exit",
                        self.process.name(),
                    );
                }
                true
            }
            Err(error) => {
                log::error!(
                    "failed to retire managed {} KV participant {participant_base}: {error}",
                    self.process.name(),
                );
                false
            }
        }
    }
}

/// Engine facade over one supervised OpenAI-compatible server.
pub(in crate::runtime::managed) struct ManagedServerEngine {
    deployment: Arc<ManagedServerDeployment>,
    process: Arc<ManagedServerProcess>,
    runtime: Arc<ManagedServerRuntime>,
    memory_report: MemoryReport,
    loaded: AtomicBool,
    requests: Arc<AtomicU64>,
    errors: Arc<AtomicU64>,
    generated_tokens: Arc<AtomicU64>,
}

impl ManagedServerEngine {
    /// Bind a prepared process to its deployment. `memory_report` is the
    /// static footprint admitted for the server at model load.
    pub(in crate::runtime::managed) fn create(
        deployment: Arc<ManagedServerDeployment>,
        process: ManagedServerProcess,
        model_id: u32,
        memory_report: MemoryReport,
    ) -> Result<Box<dyn Engine>, String> {
        let process = Arc::new(process);
        deployment.coordinator()?.register_managed_readiness_fence(
            &process.spec.participant_base,
            Arc::downgrade(&process.kv_readiness_fence),
        )?;
        let runtime = Arc::new(ManagedServerRuntime {
            process: process.clone(),
            model_id,
            participant_retired: Mutex::new(false),
        });
        deployment.register_runtime(model_id, &runtime);
        Ok(Box::new(Self {
            deployment,
            process,
            runtime,
            memory_report,
            loaded: AtomicBool::new(false),
            requests: Arc::new(AtomicU64::new(0)),
            errors: Arc::new(AtomicU64::new(0)),
            generated_tokens: Arc::new(AtomicU64::new(0)),
        }))
    }

    fn shutdown_managed_backend(&self) {
        self.loaded.store(false, Ordering::Release);
        self.runtime.shutdown(&self.deployment);
    }

    fn infer_inner(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        let name = self.process.name();
        self.process.ensure_routable()?;
        if request
            .cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(EngineError::cancelled(format!(
                "managed {name} request was cancelled before dispatch"
            )));
        }
        let (path, payload) =
            managed_server_request_payload(&self.process.spec.served_model_name, request, false)?;
        let chat = path.contains("chat");
        let mut response = self
            .process
            .bridge
            .post_json_sync(
                &path,
                payload.as_bytes(),
                managed_vllm_request_timeouts(request),
            )
            .map_err(|error| self.process.request_error(error, "request dispatch"))?;
        let status = response.status();
        let body = response.body_mut().read_to_string().map_err(|error| {
            self.process
                .request_error(map_ureq_body_error(error), "response read")
        })?;
        if !status.is_success() {
            return Err(EngineError::backend(format!(
                "managed {name} returned upstream HTTP {status}: {body}"
            )));
        }
        let value: serde_json::Value = serde_json::from_str(&body).map_err(|error| {
            EngineError::backend(format!("decode managed {name} response: {error}"))
        })?;
        let text = managed_server_completion_text(name, &value, chat)?;
        self.generated_tokens
            .fetch_add(estimate_vllm_tokens(&text), Ordering::Relaxed);
        managed_server_output_packet(name, text)
    }

    fn kv_status(&self) -> Option<ManagedKvStatus> {
        self.process.kv_status(&self.deployment).ok().flatten()
    }
}

#[async_trait::async_trait]
impl Engine for ManagedServerEngine {
    fn planned_memory(&self, _path: &Path) -> Result<MemoryReport, EngineError> {
        Ok(self.memory_report.clone())
    }

    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        let name = self.process.name();
        // Nothing may be registered under this base before its first process
        // starts, so every registration seen afterwards is the child's own.
        self.deployment
            .retire_participants_after_backend_exit(&self.process.spec.participant_base)
            .map_err(|error| {
                EngineError::backend(format!(
                    "clear stale managed {name} KV participants before launch: {error}"
                ))
            })?;
        if let Err(error) = self.process.spawn_child() {
            self.shutdown_managed_backend();
            return Err(error);
        }
        if let Err(error) = self.process.wait_ready(&self.deployment).await {
            self.shutdown_managed_backend();
            return Err(error);
        }
        self.loaded.store(true, Ordering::Release);
        start_managed_server_supervisor(self.process.clone(), self.deployment.clone());
        log::info!(
            "✓ Managed {name} ready for model {} at {}",
            self.process.spec.served_model_name,
            self.process.spec.endpoint
        );
        Ok(())
    }

    fn actual_memory(&self) -> MemoryReport {
        if self.loaded.load(Ordering::Acquire) {
            self.memory_report.clone()
        } else {
            MemoryReport::default()
        }
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let result = self.infer_inner(request);
        if result.is_err() {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    fn supports_openai_wire(&self) -> bool {
        true
    }

    async fn infer_openai_wire(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let result = async {
            if request.format != OpenAiWireFormat::Json {
                return Err(EngineError::invalid_input(format!(
                    "managed {} unary wire inference requires JSON format",
                    self.process.name()
                )));
            }
            request.validate(usize::MAX)?;
            self.process.ensure_routable()?;
            let response = self
                .process
                .bridge
                .post_json_buffered(
                    request.endpoint.path(),
                    request.body.clone(),
                    managed_vllm_wire_request_timeouts(request),
                    request.cancellation.clone(),
                    MAX_OPENAI_WIRE_RESPONSE_BYTES,
                )
                .await
                .map_err(|error| self.process.request_error(error, "wire request dispatch"))?;
            if !response.status.is_success() {
                self.errors.fetch_add(1, Ordering::Relaxed);
            }
            Ok(OpenAiWireResponse {
                head: managed_vllm_wire_response_head(response.status, &response.headers)?,
                body: response.body,
            })
        }
        .await;
        if result.is_err() {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    async fn infer_openai_wire_stream(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let result = async {
            if request.format != OpenAiWireFormat::ServerSentEvents {
                return Err(EngineError::invalid_input(format!(
                    "managed {} streaming wire inference requires SSE format",
                    self.process.name()
                )));
            }
            request.validate(usize::MAX)?;
            self.process.ensure_routable()?;
            let response = self
                .process
                .bridge
                .post_json_raw(
                    request.endpoint.path(),
                    request.body.clone(),
                    managed_vllm_wire_request_timeouts(request),
                    request.cancellation.clone(),
                )
                .await
                .map_err(|error| self.process.request_error(error, "wire stream dispatch"))?;
            if !response.status.is_success() {
                self.errors.fetch_add(1, Ordering::Relaxed);
            }
            Ok(OpenAiWireStreamResponse {
                head: managed_vllm_wire_response_head(response.status, &response.headers)?,
                body: relay_managed_server_wire_stream(
                    response.body,
                    self.process.clone(),
                    self.errors.clone(),
                ),
            })
        }
        .await;
        if result.is_err() {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    fn self_batches(&self) -> bool {
        true
    }

    fn batching_policy(&self) -> BatchingPolicy {
        let mut policy = BatchingPolicy::delegated();
        policy.max_requests = self.process.spec.target_concurrency.max(1);
        policy
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let (path, payload) = match managed_server_request_payload(
            &self.process.spec.served_model_name,
            request,
            true,
        ) {
            Ok(request) => request,
            Err(error) => {
                self.errors.fetch_add(1, Ordering::Relaxed);
                return Box::pin(stream::once(async move { Err(error) }));
            }
        };
        let chat = path.contains("chat");
        let process = self.process.clone();
        let cancellation = request.cancellation.clone();
        let timeouts = managed_vllm_request_timeouts(request);
        let errors = self.errors.clone();
        let generated_tokens = self.generated_tokens.clone();
        let start = async move {
            if let Err(error) = process.ensure_routable() {
                errors.fetch_add(1, Ordering::Relaxed);
                return Box::pin(stream::once(async move { Err(error) })) as EngineStream;
            }
            let response = match process
                .bridge
                .post_json_sse(&path, payload.into_bytes(), timeouts, cancellation)
                .await
            {
                Ok(response) => response,
                Err(error) => {
                    errors.fetch_add(1, Ordering::Relaxed);
                    let error = process.request_error(error, "stream dispatch");
                    return Box::pin(stream::once(async move { Err(error) })) as EngineStream;
                }
            };
            translate_managed_server_stream(
                response.events,
                process,
                errors,
                generated_tokens,
                chat,
            )
        };
        Box::pin(stream::once(start).flatten())
    }

    fn unload(&mut self) {
        self.shutdown_managed_backend();
    }

    fn metrics(&self) -> EngineMetrics {
        let requests = self.requests.load(Ordering::Relaxed);
        let errors = self.errors.load(Ordering::Relaxed);
        let kv = self.kv_status();
        let memory_usage = self
            .actual_memory()
            .allocations
            .iter()
            .map(|allocation| allocation.bytes)
            .fold(0_usize, usize::saturating_add);
        EngineMetrics {
            memory_usage,
            batch_size: self.process.spec.target_concurrency.max(1),
            error_rate: if requests == 0 {
                0.0
            } else {
                errors as f64 / requests as f64
            },
            kv_cache_bytes_used: kv.map_or(0, |status| metric_usize(status.leased_bytes)),
            kv_cache_bytes_capacity: kv.map_or(0, |status| metric_usize(status.capacity_bytes)),
            kv_cache_sequences: kv.map_or(0, |status| metric_usize(status.active_leases)),
            generated_tokens_total: self.generated_tokens.load(Ordering::Relaxed),
            ..Default::default()
        }
    }

    fn health_check(&self) -> Result<(), EngineError> {
        self.process.ensure_routable()
    }
}

impl Drop for ManagedServerEngine {
    fn drop(&mut self) {
        self.shutdown_managed_backend();
    }
}
