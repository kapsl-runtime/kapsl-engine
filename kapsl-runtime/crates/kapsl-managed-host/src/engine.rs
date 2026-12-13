//! The `Engine` over a managed vLLM replica: creating it and the engine
//! API it serves.

use crate::{
    bridge_error_is_transport_failure, bridge_error_to_engine, build_kv_transfer_config,
    child_cuda_visibility, logged_cuda_graph_bytes, managed_vllm_cuda_graph_bytes,
    managed_vllm_memory_report, managed_vllm_request_timeouts, managed_vllm_wire_request_timeouts,
    managed_vllm_wire_response_head, metric_usize, model_fingerprint,
    relay_managed_vllm_wire_stream, reserve_loopback_port, sanitize_identifier,
    start_managed_vllm_supervisor, translate_managed_vllm_stream, ManagedReply,
    ManagedVllmDeployment, ManagedVllmKvCachePolicy, ManagedVllmLaunchSpec,
    ManagedVllmMemoryArgument, ManagedVllmPlannerInvocation, ManagedVllmProcess,
    ManagedVllmProcessSpec, ManagedVllmSettings, ManagedVllmTelemetry,
    MAX_OPENAI_WIRE_RESPONSE_BYTES,
};
use futures::{stream, StreamExt};
use kapsl_core::loader::Manifest;
use kapsl_engine_api::{
    BatchingPolicy, BinaryTensorPacket, Engine, EngineError, EngineMetrics, EngineStream,
    InferenceRequest, MemoryReport, OpenAiWireFormat, OpenAiWireRequest, OpenAiWireResponse,
    OpenAiWireStreamResponse,
};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

pub(super) struct ManagedVllmRuntime {
    pub(super) process: Arc<ManagedVllmProcess>,
    pub(super) model_id: u32,
    pub(super) replica_id: u32,
    pub(super) participant_id: String,
    pub(super) participant_retired: parking_lot::Mutex<bool>,
}

impl ManagedVllmRuntime {
    pub(super) fn shutdown(&self, deployment: &ManagedVllmDeployment) -> bool {
        if !self.process.terminate() {
            return false;
        }

        let mut retired = self.participant_retired.lock();
        if *retired {
            return true;
        }
        match deployment.retire_participants_after_backend_exit(&self.participant_id) {
            Ok(retired_count) => {
                *retired = true;
                if let Some(telemetry) = &self.process.telemetry {
                    telemetry.mark_released();
                }
                if retired_count > 0 {
                    log::info!(
                        "Retired {} managed vLLM KV participant(s) under {} after backend exit",
                        retired_count,
                        self.participant_id,
                    );
                }
                true
            }
            Err(error) => {
                log::error!(
                    "failed to retire managed vLLM KV participant {}: {}",
                    self.participant_id,
                    error,
                );
                false
            }
        }
    }
}

pub(crate) struct ManagedVllmEngine {
    deployment: Arc<ManagedVllmDeployment>,
    pub(super) process: Arc<ManagedVllmProcess>,
    runtime: Arc<ManagedVllmRuntime>,
    pub(super) served_model_name: String,
    memory_report: MemoryReport,
    /// Per-device CUDA graph bytes in `memory_report`; `None` when eager.
    cuda_graph_charge: Option<usize>,
    loaded: AtomicBool,
    requests: Arc<AtomicU64>,
    errors: Arc<AtomicU64>,
    pub(super) generated_tokens: Arc<AtomicU64>,
}

#[async_trait::async_trait]
impl Engine for ManagedVllmEngine {
    fn planned_memory(&self, _path: &Path) -> Result<MemoryReport, EngineError> {
        Ok(self.memory_report.clone())
    }

    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        self.process
            .prepare_exact_launch(&self.deployment, &self.runtime.participant_id)
            .await?;
        // The log is appended across restarts; only this launch's lines count.
        let log_start = std::fs::metadata(&self.process.spec.log_path)
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        if let Err(error) = self.process.spawn_child() {
            self.shutdown_managed_backend();
            return Err(error);
        }
        if let Err(error) = self
            .process
            .wait_ready(&self.deployment, &self.runtime.participant_id)
            .await
        {
            self.shutdown_managed_backend();
            return Err(error);
        }
        self.loaded.store(true, Ordering::Release);
        if let Some(charged) = self.cuda_graph_charge {
            self.report_cuda_graph_charge(charged, log_start);
        }
        start_managed_vllm_supervisor(
            self.process.clone(),
            self.deployment.clone(),
            self.runtime.participant_id.clone(),
        );
        log::info!(
            "✓ Managed vLLM ready for model {} at {}",
            self.served_model_name,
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
                return Err(EngineError::invalid_input(
                    "managed vLLM unary wire inference requires JSON format",
                ));
            }
            request.validate(usize::MAX)?;
            self.process.ensure_routable()?;
            let response = self
                .process
                .bridge
                .post_json_buffered(
                    request.endpoint.path(),
                    request.body.clone(),
                    managed_vllm_wire_request_timeouts(request, ManagedReply::Unary),
                    request.cancellation.clone(),
                    MAX_OPENAI_WIRE_RESPONSE_BYTES,
                )
                .await
                .map_err(|error| {
                    if bridge_error_is_transport_failure(&error) {
                        self.process.mark_suspect();
                    }
                    bridge_error_to_engine(error, "dispatch managed vLLM wire request")
                })?;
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
                return Err(EngineError::invalid_input(
                    "managed vLLM streaming wire inference requires SSE format",
                ));
            }
            request.validate(usize::MAX)?;
            self.process.ensure_routable()?;
            let response = self
                .process
                .bridge
                .post_json_raw(
                    request.endpoint.path(),
                    request.body.clone(),
                    managed_vllm_wire_request_timeouts(request, ManagedReply::Stream),
                    request.cancellation.clone(),
                )
                .await
                .map_err(|error| {
                    if bridge_error_is_transport_failure(&error) {
                        self.process.mark_suspect();
                    }
                    bridge_error_to_engine(error, "dispatch managed vLLM wire stream")
                })?;
            if !response.status.is_success() {
                self.errors.fetch_add(1, Ordering::Relaxed);
            }
            Ok(OpenAiWireStreamResponse {
                head: managed_vllm_wire_response_head(response.status, &response.headers)?,
                body: relay_managed_vllm_wire_stream(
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
        policy.max_requests = self
            .process
            .spec
            .settings
            .live_resize
            .as_ref()
            .map(|settings| settings.maximum_concurrency)
            .or_else(|| {
                self.process
                    .telemetry
                    .as_ref()
                    .map(|telemetry| telemetry.target_concurrency())
            })
            .unwrap_or(1);
        policy.with_priority_support()
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let (path, payload) = match self.request_payload(request, true) {
            Ok(request) => request,
            Err(error) => {
                self.errors.fetch_add(1, Ordering::Relaxed);
                return Box::pin(stream::once(async move { Err(error) }));
            }
        };
        let chat = path.contains("chat");
        let process = self.process.clone();
        let cancellation = request.cancellation.clone();
        let timeouts = managed_vllm_request_timeouts(request, ManagedReply::Stream);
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
                    if bridge_error_is_transport_failure(&error) {
                        process.mark_suspect();
                    }
                    errors.fetch_add(1, Ordering::Relaxed);
                    let error = bridge_error_to_engine(error, "dispatch managed vLLM stream");
                    return Box::pin(stream::once(async move { Err(error) })) as EngineStream;
                }
            };
            log::trace!(
                "managed vLLM stream opened with status={} content_type={:?}",
                response.status,
                response.headers.get("content-type"),
            );
            translate_managed_vllm_stream(response.events, process, errors, generated_tokens, chat)
        };
        Box::pin(stream::once(start).flatten())
    }

    fn unload(&mut self) {
        self.shutdown_managed_backend();
    }

    fn metrics(&self) -> EngineMetrics {
        let requests = self.requests.load(Ordering::Relaxed);
        let errors = self.errors.load(Ordering::Relaxed);
        let kv_snapshots = self
            .deployment
            .coordinator()
            .and_then(|coordinator| {
                coordinator.managed_vllm_kv_snapshot(&self.runtime.participant_id)
            })
            .unwrap_or_default();
        if let Some(telemetry) = &self.process.telemetry {
            telemetry.refresh_live(&kv_snapshots);
        }
        let kv_cache_bytes_capacity = kv_snapshots
            .iter()
            .fold(0_u64, |total, row| total.saturating_add(row.backing_bytes));
        let kv_cache_bytes_used = kv_snapshots.iter().fold(0_u64, |total, row| {
            total.saturating_add(row.logical_leased_bytes)
        });
        // Tensor-parallel ranks share one logical native block table, so block
        // occupancy is the most constrained rank rather than a sum across
        // physical devices. Physical byte metrics above remain device-summed.
        let kv_cache_blocks_total = kv_snapshots
            .iter()
            .map(|row| row.total_blocks)
            .min()
            .unwrap_or(0);
        let kv_cache_blocks_free = kv_snapshots
            .iter()
            .map(|row| row.idle_blocks)
            .min()
            .unwrap_or(0);
        let kv_cache_sequences = kv_snapshots
            .iter()
            .map(|row| row.active_sequences)
            .max()
            .unwrap_or(0);
        let planned_memory = self
            .actual_memory()
            .allocations
            .iter()
            .map(|allocation| allocation.bytes)
            .fold(0_usize, usize::saturating_add);
        EngineMetrics {
            memory_usage: planned_memory.saturating_add(metric_usize(kv_cache_bytes_capacity)),
            batch_size: self
                .process
                .spec
                .settings
                .live_resize
                .as_ref()
                .map(|settings| settings.maximum_concurrency)
                .or_else(|| {
                    self.process
                        .telemetry
                        .as_ref()
                        .map(|telemetry| telemetry.target_concurrency())
                })
                .unwrap_or(1),
            error_rate: if requests == 0 {
                0.0
            } else {
                errors as f64 / requests as f64
            },
            kv_cache_bytes_used: metric_usize(kv_cache_bytes_used),
            kv_cache_bytes_capacity: metric_usize(kv_cache_bytes_capacity),
            kv_cache_blocks_total: metric_usize(kv_cache_blocks_total),
            kv_cache_blocks_free: metric_usize(kv_cache_blocks_free),
            kv_cache_sequences: metric_usize(kv_cache_sequences),
            generated_tokens_total: self.generated_tokens.load(Ordering::Relaxed),
            ..Default::default()
        }
    }

    fn health_check(&self) -> Result<(), EngineError> {
        self.process.ensure_routable()
    }
}

impl Drop for ManagedVllmEngine {
    fn drop(&mut self) {
        self.shutdown_managed_backend();
    }
}

impl ManagedVllmEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        deployment: Arc<ManagedVllmDeployment>,
        manifest: &Manifest,
        model_path: &Path,
        model_id: u32,
        replica_id: u32,
        device_ids: Vec<usize>,
        tensor_parallel_size: usize,
        resolved_target_concurrency: usize,
        metrics: kapsl_monitor::metrics::KapslMetrics,
    ) -> Result<Box<dyn Engine>, String> {
        if device_ids.is_empty() {
            return Err("managed vLLM requires at least one CUDA device".to_string());
        }
        if tensor_parallel_size == 0 || tensor_parallel_size != device_ids.len() {
            return Err(format!(
                "managed vLLM tensor-parallel size {} does not match selected CUDA device count {}",
                tensor_parallel_size,
                device_ids.len()
            ));
        }
        let model_root = if model_path.is_dir() {
            model_path.to_path_buf()
        } else {
            model_path.parent().unwrap_or(model_path).to_path_buf()
        };
        if !model_root.join("config.json").is_file() {
            return Err(format!(
                "managed vLLM requires a Hugging Face model directory containing config.json; package cache {} does not contain it",
                model_root.display()
            ));
        }

        let settings = ManagedVllmSettings::from_manifest(manifest)?;
        settings.validate_launch_policy()?;
        if matches!(
            settings.kv_cache_policy,
            ManagedVllmKvCachePolicy::LegacyFraction { .. }
        ) {
            log::warn!(
                "managed vLLM legacy_fraction memory sizing is deprecated; use kv_cache.mode: auto. Legacy fractions remain available only for compatibility and rollback"
            );
        }
        let port = reserve_loopback_port()?;
        let endpoint = format!("http://127.0.0.1:{port}");
        let fingerprint = model_fingerprint(manifest, &model_root)?;
        let participant_id = format!(
            "kapsl-{}-{}-{}",
            sanitize_identifier(&manifest.project_name),
            model_id,
            replica_id
        );
        let model_root_log = deployment
            .runtime_root
            .join(format!("model-{model_id}-replica-{replica_id}"));
        std::fs::create_dir_all(&model_root_log).map_err(|error| {
            format!(
                "create managed vLLM model directory {}: {error}",
                model_root_log.display()
            )
        })?;
        let log_path = model_root_log.join("vllm.log");
        let cuda_visible_devices = child_cuda_visibility(&device_ids)?;
        let (launch, planner_invocation) = match &settings.kv_cache_policy {
            ManagedVllmKvCachePolicy::LegacyFraction {
                gpu_memory_utilization,
            } => (
                ManagedVllmLaunchSpec {
                    kv_transfer_config: build_kv_transfer_config(
                        &deployment.control_endpoint,
                        &participant_id,
                        &fingerprint,
                        &device_ids,
                        deployment.lease_ttl_ms,
                        None,
                        false,
                        false,
                    )?,
                    memory_argument: ManagedVllmMemoryArgument::LegacyFraction(
                        *gpu_memory_utilization,
                    ),
                },
                None,
            ),
            ManagedVllmKvCachePolicy::Auto { .. } | ManagedVllmKvCachePolicy::Fixed { .. } => (
                ManagedVllmLaunchSpec {
                    kv_transfer_config: String::new(),
                    memory_argument: ManagedVllmMemoryArgument::ExactBytes(0),
                },
                Some(ManagedVllmPlannerInvocation {
                    model_root: model_root.clone(),
                    model_fingerprint: fingerprint.clone(),
                    participant_base: participant_id.clone(),
                    device_ids: device_ids.clone(),
                    tensor_parallel_size,
                    max_model_len: settings.max_model_len,
                    resolved_target_concurrency,
                    policy: settings.kv_cache_policy.clone(),
                    live_resize: settings.live_resize.clone(),
                    connector_capabilities: deployment.connector_capabilities,
                    timeout: settings.startup_timeout,
                    cuda_visible_devices: cuda_visible_devices.clone(),
                    output_path: model_root_log.join("kv-plan.json"),
                    log_path: model_root_log.join("kv-planner.log"),
                }),
            ),
        };
        let telemetry = ManagedVllmTelemetry::new(
            metrics,
            manifest.project_name.clone(),
            replica_id,
            &device_ids,
            resolved_target_concurrency,
        );
        let process = Arc::new(ManagedVllmProcess::new(
            ManagedVllmProcessSpec {
                python: deployment.python.clone(),
                model_root: model_root.clone(),
                served_model_name: manifest.project_name.clone(),
                endpoint,
                port,
                log_path,
                settings,
                connector_capabilities: deployment.connector_capabilities,
                tensor_parallel_size,
                cuda_visible_devices,
                planner_invocation,
            },
            launch,
            Some(telemetry),
        ));
        let cuda_graphs = !process.spec.settings.enforce_eager;
        let memory_report = managed_vllm_memory_report(
            &model_root,
            &device_ids,
            model_id,
            replica_id,
            cuda_graphs,
        )?;
        let cuda_graph_charge = cuda_graphs.then(|| managed_vllm_cuda_graph_bytes(&model_root));
        deployment.register_participant_readiness_fence(&participant_id, &process)?;

        let runtime = Arc::new(ManagedVllmRuntime {
            process: process.clone(),
            model_id,
            replica_id,
            participant_id,
            participant_retired: parking_lot::Mutex::new(false),
        });
        deployment.register_runtime(model_id, &runtime);

        Ok(Box::new(Self {
            deployment,
            process,
            runtime,
            served_model_name: manifest.project_name.clone(),
            memory_report,
            cuda_graph_charge,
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

    /// Compare the per-device CUDA graph charge with what vLLM logged for
    /// this launch. Admission keeps the charge either way: the logged figure
    /// is a free-memory difference that other processes on the device can
    /// distort, so it is only reported, and a larger one is a warning that
    /// `CUDA_GRAPH_BYTES_PER_LAYER` is too low for this model.
    fn report_cuda_graph_charge(&self, charged: usize, log_start: u64) {
        use std::io::{Read, Seek, SeekFrom};

        let log_path = &self.process.spec.log_path;
        let mut text = String::new();
        let read = std::fs::File::open(log_path).and_then(|mut file| {
            file.seek(SeekFrom::Start(log_start))?;
            // Startup output only; a lossy decode keeps one bad byte from
            // hiding the line.
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)?;
            text = String::from_utf8_lossy(&bytes).into_owned();
            Ok(())
        });
        let mib = |bytes: usize| bytes / (1024 * 1024);
        match read.ok().and_then(|()| logged_cuda_graph_bytes(&text)) {
            Some(logged) if logged > charged => log::warn!(
                "managed vLLM model {} logged {} MiB of CUDA graph memory per device, above the {} MiB admission charged; the device budget may be overcommitted by the difference",
                self.served_model_name,
                mib(logged),
                mib(charged)
            ),
            Some(logged) => log::info!(
                "managed vLLM model {} logged {} MiB of CUDA graph memory per device; admission charged {} MiB",
                self.served_model_name,
                mib(logged),
                mib(charged)
            ),
            None => log::info!(
                "managed vLLM model {} is compiled; admission charged {} MiB of CUDA graph memory per device (vLLM logged no capture figure)",
                self.served_model_name,
                mib(charged)
            ),
        }
    }
}
