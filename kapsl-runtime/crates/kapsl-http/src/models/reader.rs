use crate::reply::reply_into_response;
use kapsl_core::ModelInfo;
use kapsl_engine_core::paths::display_path;
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_engine_core::runtime::resources::{
    update_throughput, LifecycleStage, ModelTelemetry, ReplicaStatus, RunningBackend,
};
use kapsl_scheduler::ReplicaScheduler;
use serde::Serialize;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;
use warp::Filter;

/// The backend pack that serves a model, as the model listings show it.
#[derive(Serialize)]
struct ServingPack {
    backend: String,
    profile: String,
    version: String,
    execution_mode: &'static str,
}

impl ServingPack {
    /// `None` for a model that is not loaded, and for one that no backend
    /// pack chosen from the pack manifests serves.
    fn of(models: &ModelManager, base_model_id: u32) -> Option<Self> {
        let pack = models.serving_pack(base_model_id)?;
        Some(Self {
            backend: pack.backend.clone(),
            profile: pack.profile.clone(),
            version: pack.pack_version.clone(),
            execution_mode: pack.execution_mode.as_str(),
        })
    }
}

/// Asks the runtime where the backend of a model's replica runs, where the
/// replica is in its life and what its backend runs in, by the model's ID and
/// the replica's.
pub(crate) type ReplicaStateLookup = Arc<dyn Fn(u32, u32) -> Option<ReplicaStatus> + Send + Sync>;

/// One replica of a model, as the model listings show it.
#[derive(Serialize)]
struct ReplicaView {
    /// Where its backend runs: `native`, `process` or `container`.
    placement: &'static str,
    /// `starting`, `ready`, `restarting`, `idle`, `stopping`, `gone` or
    /// `failed`.
    stage: &'static str,
    /// Why it is restarting or failed; `null` in every other stage.
    reason: Option<String>,
    /// The ID of the process its backend runs in, while a `process`
    /// replica's backend runs; left out otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pid: Option<u32>,
    /// The container its backend runs in, while a `container` replica's
    /// backend runs; left out otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    container: Option<ContainerView>,
}

/// The container the backend of a replica runs in.
#[derive(Serialize)]
struct ContainerView {
    /// The name the engine gave it.
    name: String,
    /// The ID Docker gave it.
    id: String,
    /// Its image, as the pack's manifest names it: by digest.
    image: String,
}

impl ReplicaView {
    /// `None` for a model that is not loaded.
    fn of(replica_state: &ReplicaStateLookup, model: &ModelInfo) -> Option<Self> {
        let ReplicaStatus {
            placement,
            stage,
            running,
        } = replica_state(model.base_model_id, model.replica_id)?;
        let (pid, container) = match running {
            Some(RunningBackend::Process { pid }) => (Some(pid), None),
            Some(RunningBackend::Container { name, id, image }) => {
                (None, Some(ContainerView { name, id, image }))
            }
            None => (None, None),
        };
        Some(Self {
            placement: placement.as_str(),
            stage: stage.as_str(),
            reason: match stage {
                LifecycleStage::Restarting(reason) | LifecycleStage::Failed(reason) => Some(reason),
                _ => None,
            },
            pid,
            container,
        })
    }
}

/// The package a model was loaded from, as a person writes its path; `None`
/// when the runtime does not know it.
fn package_path_of(models: &ModelManager, model: &ModelInfo) -> Option<String> {
    models
        .model_path(model.base_model_id)
        .map(|path| display_path(&path))
}

pub(crate) struct ModelReaderRoutesConfig {
    pub(crate) models: Arc<ModelManager>,
    pub(crate) shared_metrics: kapsl_monitor::metrics::KapslMetrics,
    pub(crate) telemetry: Arc<ModelTelemetry>,
    pub(crate) replica_state: ReplicaStateLookup,
}

pub(crate) fn build_model_reader_routes(
    config: ModelReaderRoutesConfig,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let ModelReaderRoutesConfig {
        models,
        shared_metrics: shared_metrics_clone,
        telemetry,
        replica_state,
    } = config;

    let models_for_list = models.clone();
    let replica_state_for_list = replica_state.clone();
    let replica_state_for_get = replica_state;
    let metrics_for_list = shared_metrics_clone.clone();
    let telemetry_for_list = telemetry.clone();
    let list_models = warp::path!("api" / "models").and(warp::get()).map(move || {
        #[derive(Serialize)]
        struct ModelStatus {
            #[serde(flatten)]
            info: ModelInfo,
            active_inferences: i64,
            total_inferences: u64,
            queue_depth: (usize, usize),
            memory_usage: usize,
            gpu_utilization: f64,
            throughput: f64,
            prompt_tokens_total: u64,
            generated_tokens_total: u64,
            generated_tokens_per_sec: f64,
            total_tokens_per_sec: f64,
            decode_steps_total: u64,
            decode_tokens_evaluated_total: u64,
            avg_tokens_evaluated_per_decode_step: f64,
            kv_partial_reuse_hits_total: u64,
            kv_partial_reuse_tokens_saved_total: u64,
            onnx_session_pool_total: usize,
            onnx_session_pool_idle: usize,
            onnx_session_pool_waits_total: u64,
            onnx_session_pool_wait_seconds_total: f64,
            avg_latency_ms: f64,
            p99_latency_ms: f64,
            time_to_first_token_ms: f64,
            healthy: bool,
            /// The idle unloader stopped this model; `reloads_on_request` says
            /// whether the next request loads it again.
            idle_unloaded: bool,
            reloads_on_request: bool,
            /// The model this one is stopped for, or is being drained for;
            /// the runtime loads it again when there is room. `null` for
            /// every other model.
            preempted_by: Option<u32>,
            /// The model is stopped for memory pressure on its device; the
            /// runtime loads it again when that is over.
            stopped_for_pressure: bool,
            /// Idle timeout that applies to this model, if any.
            idle_unload_seconds: Option<u64>,
            /// Why the model's last load failed, for example a startup model
            /// that did not fit. `null` once it has loaded.
            load_error: Option<String>,
            /// The package the model was loaded from; `null` when the
            /// runtime does not know it.
            package_path: Option<String>,
            /// The backend pack that serves the model; `null` for a model
            /// that is not loaded.
            backend_pack: Option<ServingPack>,
            /// Where the backend of this replica runs and where the replica
            /// is in its life; `null` for a model that is not loaded.
            replica: Option<ReplicaView>,
        }

        let model_infos = models_for_list.registry().list();
        let mut statuses = Vec::new();
        let now = Instant::now();
        let mut seen_ids = HashSet::new();
        let mut throughput_samples = telemetry_for_list.throughput_samples.write();
        let mut latency_samples = telemetry_for_list.latency_samples.write();
        let mut generated_token_samples = telemetry_for_list.generated_token_samples.write();
        let mut total_token_samples = telemetry_for_list.total_token_samples.write();

        for model in model_infos {
            seen_ids.insert(model.id);
            let model_id_str = model.id.to_string();
            let active = metrics_for_list
                .active_inferences
                .with_label_values(&[&model_id_str])
                .get();

            let ok_label = "ok".to_string();
            let err_label = "err".to_string();
            let total = metrics_for_list
                .inference_count
                .with_label_values(&[&model_id_str, &ok_label])
                .get()
                + metrics_for_list
                    .inference_count
                    .with_label_values(&[&model_id_str, &err_label])
                    .get();

            let (
                queue_depth,
                healthy,
                engine_memory,
                engine_gpu_util,
                prompt_tokens_total,
                generated_tokens_total,
                decode_steps_total,
                decode_tokens_evaluated_total,
                kv_partial_reuse_hits_total,
                kv_partial_reuse_tokens_saved_total,
                onnx_session_pool_total,
                onnx_session_pool_idle,
                onnx_session_pool_waits_total,
                onnx_session_pool_wait_seconds_total,
            ) = if let Some(pool) = models_for_list.pool(model.id) {
                let metrics = pool.get_metrics();
                (
                    pool.get_queue_depth(),
                    pool.is_healthy(),
                    metrics.memory_usage,
                    metrics.gpu_utilization,
                    metrics.prompt_tokens_total,
                    metrics.generated_tokens_total,
                    metrics.decode_steps_total,
                    metrics.decode_tokens_evaluated_total,
                    metrics.kv_partial_reuse_hits_total,
                    metrics.kv_partial_reuse_tokens_saved_total,
                    metrics.session_pool().total,
                    metrics.session_pool().idle,
                    metrics.session_pool().waits_total,
                    metrics.session_pool().wait_seconds_total,
                )
            } else {
                ((0, 0), true, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0)
            };

            // `memory_usage` and `gpu_utilization` are engine-reported metrics only.
            // System-level RSS/GPU stats are exposed separately via GET /api/system/stats.
            let memory_usage = engine_memory;
            let gpu_utilization = engine_gpu_util;
            let throughput = update_throughput(&mut throughput_samples, model.id, total, now);
            let generated_tokens_per_sec = update_throughput(
                &mut generated_token_samples,
                model.id,
                generated_tokens_total,
                now,
            );
            let total_tokens_per_sec = update_throughput(
                &mut total_token_samples,
                model.id,
                prompt_tokens_total.saturating_add(generated_tokens_total),
                now,
            );
            let avg_tokens_evaluated_per_decode_step = if decode_steps_total > 0 {
                decode_tokens_evaluated_total as f64 / decode_steps_total as f64
            } else {
                0.0
            };

            let (avg_latency_ms, p99_latency_ms) = latency_samples
                .get(&model.id)
                .map(|window| (window.average_ms(), window.p99_ms()))
                .unwrap_or((0.0, 0.0));
            // Most recent time-to-first-token, recorded by the monitoring
            // middleware into a per-model gauge.
            let time_to_first_token_ms = metrics_for_list
                .model_ttft_ms
                .with_label_values(&[&model_id_str])
                .get();

            let idle_unloaded = models_for_list.is_idle_unloaded(model.base_model_id);
            let reloads_on_request = models_for_list.reloads_on_request(model.base_model_id);
            let preempted_by = models_for_list.preempted_by(model.base_model_id);
            let stopped_for_pressure = models_for_list.stopped_for_pressure(model.base_model_id);
            let idle_unload_seconds = models_for_list
                .idle_timeout(model.base_model_id)
                .map(|timeout| timeout.as_secs());
            let load_error = models_for_list.load_error(model.base_model_id);
            let package_path = package_path_of(&models_for_list, &model);
            let backend_pack = ServingPack::of(&models_for_list, model.base_model_id);
            let replica = ReplicaView::of(&replica_state_for_list, &model);
            statuses.push(ModelStatus {
                info: model,
                active_inferences: active,
                total_inferences: total,
                queue_depth,
                memory_usage,
                gpu_utilization,
                throughput,
                prompt_tokens_total,
                generated_tokens_total,
                generated_tokens_per_sec,
                total_tokens_per_sec,
                decode_steps_total,
                decode_tokens_evaluated_total,
                avg_tokens_evaluated_per_decode_step,
                kv_partial_reuse_hits_total,
                kv_partial_reuse_tokens_saved_total,
                onnx_session_pool_total,
                onnx_session_pool_idle,
                onnx_session_pool_waits_total,
                onnx_session_pool_wait_seconds_total,
                avg_latency_ms,
                p99_latency_ms,
                time_to_first_token_ms,
                healthy,
                idle_unloaded,
                reloads_on_request,
                preempted_by,
                stopped_for_pressure,
                idle_unload_seconds,
                load_error,
                package_path,
                backend_pack,
                replica,
            });
        }

        throughput_samples.retain(|id, _| seen_ids.contains(id));
        latency_samples.retain(|id, _| seen_ids.contains(id));
        generated_token_samples.retain(|id, _| seen_ids.contains(id));
        total_token_samples.retain(|id, _| seen_ids.contains(id));
        warp::reply::json(&statuses)
    });

    let models_for_get = models.clone();
    let metrics_for_get = shared_metrics_clone.clone();
    let telemetry_for_get = telemetry;
    let get_model =
        warp::path!("api" / "models" / u32)
            .and(warp::get())
            .map(move |model_id: u32| {
                #[derive(Serialize)]
                struct ModelDetailStatus {
                    #[serde(flatten)]
                    info: ModelInfo,
                    active_inferences: i64,
                    total_inferences: u64,
                    successful_inferences: u64,
                    failed_inferences: u64,
                    queue_depth: (usize, usize),
                    memory_usage: usize,
                    gpu_utilization: f64,
                    throughput: f64,
                    prompt_tokens_total: u64,
                    generated_tokens_total: u64,
                    generated_tokens_per_sec: f64,
                    total_tokens_per_sec: f64,
                    decode_steps_total: u64,
                    decode_tokens_evaluated_total: u64,
                    avg_tokens_evaluated_per_decode_step: f64,
                    kv_partial_reuse_hits_total: u64,
                    kv_partial_reuse_tokens_saved_total: u64,
                    onnx_session_pool_total: usize,
                    onnx_session_pool_idle: usize,
                    onnx_session_pool_waits_total: u64,
                    onnx_session_pool_wait_seconds_total: f64,
                    healthy: bool,
                    /// The idle unloader stopped this model; `reloads_on_request` says
                    /// whether the next request loads it again.
                    idle_unloaded: bool,
                    reloads_on_request: bool,
                    /// The model this one is stopped for, or is being
                    /// drained for.
                    preempted_by: Option<u32>,
                    /// The model is stopped for memory pressure on its
                    /// device.
                    stopped_for_pressure: bool,
                    /// Idle timeout that applies to this model, if any.
                    idle_unload_seconds: Option<u64>,
                    /// Why the model's last load failed; `null` once it has
                    /// loaded.
                    load_error: Option<String>,
                    /// The package the model was loaded from; `null` when the
                    /// runtime does not know it.
                    package_path: Option<String>,
                    /// The backend pack that serves the model; `null` for a
                    /// model that is not loaded.
                    backend_pack: Option<ServingPack>,
                    /// Where the backend of this replica runs and where the
                    /// replica is in its life; `null` for a model that is not
                    /// loaded.
                    replica: Option<ReplicaView>,
                }

                #[derive(Serialize)]
                struct ErrorResponse {
                    error: String,
                }

                match models_for_get.registry().get(model_id) {
                    Some(model) => {
                        let model_id_str = model.id.to_string();
                        let active = metrics_for_get
                            .active_inferences
                            .with_label_values(&[&model_id_str])
                            .get();

                        let ok_label = "ok".to_string();
                        let err_label = "err".to_string();
                        let successful = metrics_for_get
                            .inference_count
                            .with_label_values(&[&model_id_str, &ok_label])
                            .get();

                        let failed = metrics_for_get
                            .inference_count
                            .with_label_values(&[&model_id_str, &err_label])
                            .get();

                        let (
                            queue_depth,
                            healthy,
                            engine_memory,
                            engine_gpu_util,
                            prompt_tokens_total,
                            generated_tokens_total,
                            decode_steps_total,
                            decode_tokens_evaluated_total,
                            kv_partial_reuse_hits_total,
                            kv_partial_reuse_tokens_saved_total,
                            onnx_session_pool_total,
                            onnx_session_pool_idle,
                            onnx_session_pool_waits_total,
                            onnx_session_pool_wait_seconds_total,
                        ) = if let Some(pool) = models_for_get.pool(model.id) {
                            let metrics = pool.get_metrics();
                            (
                                pool.get_queue_depth(),
                                pool.is_healthy(),
                                metrics.memory_usage,
                                metrics.gpu_utilization,
                                metrics.prompt_tokens_total,
                                metrics.generated_tokens_total,
                                metrics.decode_steps_total,
                                metrics.decode_tokens_evaluated_total,
                                metrics.kv_partial_reuse_hits_total,
                                metrics.kv_partial_reuse_tokens_saved_total,
                                metrics.session_pool().total,
                                metrics.session_pool().idle,
                                metrics.session_pool().waits_total,
                                metrics.session_pool().wait_seconds_total,
                            )
                        } else {
                            ((0, 0), true, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0)
                        };

                        // `memory_usage` and `gpu_utilization` are engine-reported metrics only.
                        // System-level RSS/GPU stats are exposed separately via GET /api/system/stats.
                        let memory_usage = engine_memory;
                        let gpu_utilization = engine_gpu_util;
                        let throughput = {
                            let now = Instant::now();
                            let mut throughput_samples =
                                telemetry_for_get.throughput_samples.write();
                            update_throughput(
                                &mut throughput_samples,
                                model.id,
                                successful + failed,
                                now,
                            )
                        };
                        let (generated_tokens_per_sec, total_tokens_per_sec) = {
                            let now = Instant::now();
                            let mut generated_token_samples =
                                telemetry_for_get.generated_token_samples.write();
                            let mut total_token_samples =
                                telemetry_for_get.total_token_samples.write();
                            (
                                update_throughput(
                                    &mut generated_token_samples,
                                    model.id,
                                    generated_tokens_total,
                                    now,
                                ),
                                update_throughput(
                                    &mut total_token_samples,
                                    model.id,
                                    prompt_tokens_total.saturating_add(generated_tokens_total),
                                    now,
                                ),
                            )
                        };
                        let avg_tokens_evaluated_per_decode_step = if decode_steps_total > 0 {
                            decode_tokens_evaluated_total as f64 / decode_steps_total as f64
                        } else {
                            0.0
                        };

                        let idle_unloaded = models_for_get.is_idle_unloaded(model.base_model_id);
                        let reloads_on_request =
                            models_for_get.reloads_on_request(model.base_model_id);
                        let preempted_by = models_for_get.preempted_by(model.base_model_id);
                        let stopped_for_pressure =
                            models_for_get.stopped_for_pressure(model.base_model_id);
                        let idle_unload_seconds = models_for_get
                            .idle_timeout(model.base_model_id)
                            .map(|timeout| timeout.as_secs());
                        let load_error = models_for_get.load_error(model.base_model_id);
                        let package_path = package_path_of(&models_for_get, &model);
                        let backend_pack = ServingPack::of(&models_for_get, model.base_model_id);
                        let replica = ReplicaView::of(&replica_state_for_get, &model);
                        let status = ModelDetailStatus {
                            info: model,
                            active_inferences: active,
                            total_inferences: successful + failed,
                            successful_inferences: successful,
                            failed_inferences: failed,
                            queue_depth,
                            memory_usage,
                            gpu_utilization,
                            throughput,
                            prompt_tokens_total,
                            generated_tokens_total,
                            generated_tokens_per_sec,
                            total_tokens_per_sec,
                            decode_steps_total,
                            decode_tokens_evaluated_total,
                            avg_tokens_evaluated_per_decode_step,
                            kv_partial_reuse_hits_total,
                            kv_partial_reuse_tokens_saved_total,
                            onnx_session_pool_total,
                            onnx_session_pool_idle,
                            onnx_session_pool_waits_total,
                            onnx_session_pool_wait_seconds_total,
                            healthy,
                            idle_unloaded,
                            reloads_on_request,
                            preempted_by,
                            stopped_for_pressure,
                            idle_unload_seconds,
                            load_error,
                            package_path,
                            backend_pack,
                            replica,
                        };

                        warp::reply::json(&status)
                    }
                    None => warp::reply::json(&ErrorResponse {
                        error: format!("Model {} not found", model_id),
                    }),
                }
            });

    list_models.or(get_model).map(reply_into_response).boxed()
}

#[cfg(test)]
mod tests {
    use super::{build_model_reader_routes, ModelReaderRoutesConfig, ReplicaStateLookup};
    use kapsl_core::{ModelInfo, ModelRegistry};
    use kapsl_engine_core::runtime::model::ModelManager;
    use kapsl_engine_core::runtime::resources::{
        LifecycleStage, ModelTelemetry, Placement, ReplicaStatus, RunningBackend,
    };
    use std::sync::Arc;

    /// The reader routes of a runtime whose models are in `models` and whose
    /// replicas are in `replica_state`.
    fn routes(
        models: Arc<ModelManager>,
        replica_state: ReplicaStateLookup,
    ) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
        build_model_reader_routes(ModelReaderRoutesConfig {
            models,
            shared_metrics: kapsl_monitor::metrics::KapslMetrics::new(&Arc::new(
                prometheus::Registry::new(),
            )),
            telemetry: Arc::new(ModelTelemetry::default()),
            replica_state,
        })
    }

    /// A runtime with one model, ID 3.
    fn echo_model() -> Arc<ModelManager> {
        let registry = Arc::new(ModelRegistry::new());
        registry.register(ModelInfo::new(
            3,
            "echo".to_string(),
            "1".to_string(),
            "onnx".to_string(),
            "cpu".to_string(),
            "all".to_string(),
            "/models/echo/model.onnx".to_string(),
        ));
        ModelManager::new(registry)
    }

    /// The model list and the page of model 3, after checking that both
    /// say the same of its replica and its package.
    async fn list_and_page(
        models: Arc<ModelManager>,
        replica_state: ReplicaStateLookup,
    ) -> (serde_json::Value, serde_json::Value) {
        let routes = routes(models, replica_state);
        let mut answers = Vec::new();
        for path in ["/api/models", "/api/models/3"] {
            let response = warp::test::request()
                .method("GET")
                .path(path)
                .reply(&routes)
                .await;
            assert_eq!(response.status(), 200, "{path}");
            answers.push(serde_json::from_slice::<serde_json::Value>(response.body()).unwrap());
        }
        let page = answers.pop().unwrap();
        let list = answers.pop().unwrap();
        for field in ["replica", "package_path"] {
            assert_eq!(list[0][field], page[field], "{field}");
        }
        (list, page)
    }

    /// The model list of a runtime with one model, ID 3, whose replicas are
    /// in `replica_state`.
    async fn listed(replica_state: ReplicaStateLookup) -> serde_json::Value {
        let (list, _) = list_and_page(echo_model(), replica_state).await;
        list[0].clone()
    }

    fn replica(
        placement: Placement,
        stage: LifecycleStage,
        running: Option<RunningBackend>,
    ) -> ReplicaStateLookup {
        Arc::new(move |_, _| {
            Some(ReplicaStatus {
                placement,
                stage: stage.clone(),
                running: running.clone(),
            })
        })
    }

    #[tokio::test]
    async fn a_model_shows_where_its_replica_runs_and_its_stage() {
        let asked = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = Arc::clone(&asked);
        let ready = listed(Arc::new(move |model_id, replica_id| {
            seen.lock().unwrap().push((model_id, replica_id));
            Some(ReplicaStatus {
                placement: Placement::Process,
                stage: LifecycleStage::Ready,
                running: Some(RunningBackend::Process { pid: 4242 }),
            })
        }))
        .await;
        assert_eq!(
            ready["replica"],
            serde_json::json!({
                "placement": "process",
                "stage": "ready",
                "reason": null,
                "pid": 4242
            })
        );
        // Each page asked for the replica of the entry it shows.
        assert_eq!(*asked.lock().unwrap(), [(3, 0), (3, 0)]);

        let in_container = listed(replica(
            Placement::Container,
            LifecycleStage::Ready,
            Some(RunningBackend::Container {
                name: "kapsl-17-1a2b-0".to_string(),
                id: "4".repeat(64),
                image: "ghcr.io/kapsl-runtime/kapsl-backend@sha256:abc".to_string(),
            }),
        ))
        .await;
        assert_eq!(
            in_container["replica"],
            serde_json::json!({
                "placement": "container",
                "stage": "ready",
                "reason": null,
                "container": {
                    "name": "kapsl-17-1a2b-0",
                    "id": "4".repeat(64),
                    "image": "ghcr.io/kapsl-runtime/kapsl-backend@sha256:abc"
                }
            })
        );

        // A backend that is not running has no process or container, and a
        // native one never has: the fields are left out, as before.
        let restarting = listed(replica(
            Placement::Container,
            LifecycleStage::Restarting("the backend exited".to_string()),
            None,
        ))
        .await;
        assert_eq!(
            restarting["replica"],
            serde_json::json!({
                "placement": "container",
                "stage": "restarting",
                "reason": "the backend exited"
            })
        );
        let native = listed(replica(Placement::Native, LifecycleStage::Ready, None)).await;
        assert_eq!(
            native["replica"],
            serde_json::json!({ "placement": "native", "stage": "ready", "reason": null })
        );

        // No pack host runs a replica of a model that is not loaded.
        let stopped = listed(Arc::new(|_, _| None)).await;
        assert!(stopped.as_object().unwrap()["replica"].is_null());
    }

    #[tokio::test]
    async fn a_model_names_the_package_it_was_loaded_from() {
        let unknown = listed(Arc::new(|_, _| None)).await;
        assert!(unknown.as_object().unwrap()["package_path"].is_null());

        let models = echo_model();
        models.record_load_failure(
            3,
            Some(std::path::PathBuf::from("/models/echo.aimod")),
            "does not fit".to_string(),
        );
        let (_, page) = list_and_page(models, Arc::new(|_, _| None)).await;
        // The package, not the model file the registry lists.
        assert_eq!(page["package_path"], "/models/echo.aimod");
        assert_eq!(page["model_path"], "/models/echo/model.onnx");
        assert_eq!(page["load_error"], "does not fit");
    }

    /// `kapsl try` picks its request from these fields, so a model that lost
    /// them would silently land in the wrong mode.
    #[tokio::test]
    async fn the_model_list_carries_each_models_task_and_input_kind() {
        let registry = Arc::new(ModelRegistry::new());
        registry.register(
            ModelInfo::new(
                3,
                "wav2vec2".to_string(),
                "1".to_string(),
                "onnx".to_string(),
                "cpu".to_string(),
                "all".to_string(),
                "/models/wav2vec2/model.onnx".to_string(),
            )
            .with_model_axes(
                Some("onnx".to_string()),
                Some("opaque".to_string()),
                Some("transcribe".to_string()),
                Some("audio".to_string()),
            ),
        );
        let routes = routes(ModelManager::new(registry), Arc::new(|_, _| None));
        let response = warp::test::request()
            .method("GET")
            .path("/api/models")
            .reply(&routes)
            .await;
        assert_eq!(response.status(), 200);
        let listed: serde_json::Value = serde_json::from_slice(response.body()).unwrap();
        let model = &listed[0];
        assert_eq!(model["id"], 3);
        assert_eq!(model["base_model_id"], 3);
        assert_eq!(model["model_type"], "opaque");
        assert_eq!(model["task"], "transcribe");
        assert_eq!(model["preprocess"], "audio");
        // No backend pack serves a model that is not loaded.
        assert!(model.as_object().unwrap()["backend_pack"].is_null());
    }
}
