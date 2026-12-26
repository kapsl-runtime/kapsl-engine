use crate::memory_views::{MemoryHolderView, RequestedMemory, StartModelReply};
use crate::reply::reply_into_response;
use kapsl_core::{ModelInfo, ModelStatus};
use kapsl_engine_core::paths::display_path;
use kapsl_engine_core::runtime::config::DeviceUnavailable;
use kapsl_engine_core::runtime::memory::{MemoryAdmissionFailure, MemoryHolder};
use kapsl_engine_core::runtime::model::load_plan::ModelLoadOptions;
use kapsl_engine_core::runtime::model::{BackendRequest, ModelRuntime, SettingOverride};
use kapsl_engine_core::runtime::resources::Placement;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use warp::Filter;

/// Final result of an asynchronous model load, reported to `?wait=true` callers.
enum ModelLoadOutcome {
    Active,
    /// Rejected by the memory authority. `requested` is (domain, bytes) per
    /// domain; `held_by` is the models that hold that memory, when releasing
    /// what the load may take did not make room.
    Denied {
        message: String,
        requested: Vec<(String, usize)>,
        held_by: Vec<MemoryHolder>,
    },
    /// The model names a CUDA device this process cannot use.
    DeviceUnavailable {
        message: String,
        device_id: usize,
    },
    Failed {
        message: String,
    },
}

impl ModelLoadOutcome {
    fn from_load_error(error: &(dyn std::error::Error + 'static)) -> Self {
        if let Some(unavailable) = error.downcast_ref::<DeviceUnavailable>() {
            return Self::DeviceUnavailable {
                message: error.to_string(),
                device_id: unavailable.device_id,
            };
        }
        match error.downcast_ref::<MemoryAdmissionFailure>() {
            Some(failure) => Self::Denied {
                message: error.to_string(),
                requested: failure
                    .requested_bytes()
                    .iter()
                    .map(|(domain, bytes)| (domain.to_string(), *bytes))
                    .collect(),
                held_by: failure.holders().to_vec(),
            },
            None => Self::Failed {
                message: error.to_string(),
            },
        }
    }

    /// HTTP status and reply for a waited start request.
    fn into_reply(self, model_id: u32) -> (warp::http::StatusCode, StartModelReply) {
        use warp::http::StatusCode;
        let reply = StartModelReply {
            model_id: Some(model_id),
            ..StartModelReply::default()
        };
        match self {
            Self::Active => (
                StatusCode::OK,
                StartModelReply {
                    message: Some("Model loaded".to_string()),
                    status: Some("active".to_string()),
                    ..reply
                },
            ),
            Self::Denied {
                message,
                requested,
                held_by,
            } => (
                StatusCode::CONFLICT,
                StartModelReply {
                    error: Some(message),
                    held_by: Some(held_by.iter().map(MemoryHolderView::of).collect()),
                    reason: Some("memory_admission".to_string()),
                    requested: Some(
                        requested
                            .into_iter()
                            .map(|(domain, bytes)| RequestedMemory { bytes, domain })
                            .collect(),
                    ),
                    status: Some("denied".to_string()),
                    ..reply
                },
            ),
            Self::DeviceUnavailable { message, device_id } => (
                StatusCode::CONFLICT,
                StartModelReply {
                    device_id: Some(device_id),
                    error: Some(message),
                    reason: Some("device_unavailable".to_string()),
                    status: Some("denied".to_string()),
                    ..reply
                },
            ),
            Self::Failed { message } => (
                StatusCode::INTERNAL_SERVER_ERROR,
                StartModelReply {
                    error: Some(message),
                    status: Some("failed".to_string()),
                    ..reply
                },
            ),
        }
    }
}

impl StartModelReply {
    /// A start request refused before anything is loaded: the error alone.
    fn refused(error: String) -> Self {
        Self {
            error: Some(error),
            ..Self::default()
        }
    }
}

impl MemoryHolderView {
    fn of(holder: &MemoryHolder) -> Self {
        Self {
            busy: holder.busy,
            bytes: holder.bytes,
            domain: holder.domain.to_string(),
            model_id: holder.model_id,
            priority_weight: holder.priority_weight,
        }
    }
}

pub(crate) struct ModelLifecycleRoutesConfig {
    pub(crate) model_runtime: Arc<ModelRuntime>,
}

pub(crate) fn build_model_lifecycle_routes(
    config: ModelLifecycleRoutesConfig,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let ModelLifecycleRoutesConfig { model_runtime } = config;
    let models = model_runtime.models().clone();

    // POST /api/models/start - Start a new model
    #[derive(Deserialize)]
    struct StartModelRequest {
        /// Omitted to start the stopped model `model_id` again: it then loads
        /// the package it had, with the options it had unless the request
        /// names others.
        model_path: Option<String>,
        model_id: Option<u32>,
        topology: Option<String>,
        tp_degree: Option<usize>,
        /// Idle timeout for this model only; 0 keeps it loaded. Omitted
        /// means the runtime's configured timeout applies.
        idle_unload_seconds: Option<u64>,
        /// Backend to serve this model with, in place of the package's
        /// `metadata.serving.backend`: `auto`, `llama_cpp`, `vllm`, `sglang`,
        /// or another backend by pack id or alias. Omitted means the package
        /// decides.
        serving_backend: Option<BackendRequest>,
        /// Where the backend of this model runs, in place of the package's
        /// `metadata.serving.placement`: `native`, `process` or `container`.
        /// Omitted means the package decides, and then the pack.
        placement: Option<Placement>,
        /// Settings for the backend pack that serves this model, on top of
        /// the ones the package holds for it. `null` removes a setting.
        #[serde(default)]
        pack_settings: serde_json::Map<String, serde_json::Value>,
        /// The longest a request of this model waits for its turn before it
        /// is refused with 503 and `Retry-After`, in place of the package's
        /// `metadata.scheduler.max_queue_wait_seconds`; 0 turns it off.
        /// Omitted means the package decides, and without it requests wait.
        max_queue_wait_seconds: Option<f64>,
    }

    /// `?wait=true` holds the response until the load is admitted and active,
    /// denied by the memory authority, or failed. Without it the request
    /// returns 202 as soon as the load is queued (unchanged behaviour).
    #[derive(Deserialize, Default)]
    struct StartModelQuery {
        #[serde(default)]
        wait: bool,
    }

    let models_for_start = models.clone();
    let model_runtime_for_start = model_runtime.clone();

    let start_model = warp::path!("api" / "models" / "start")
        .and(warp::post())
        .and(warp::body::json())
        .and(warp::query::<StartModelQuery>())
        .then(move |req: StartModelRequest, query: StartModelQuery| {
            let models = models_for_start.clone();
            let model_runtime = model_runtime_for_start.clone();

            async move {
                use warp::http::StatusCode;

                if req.model_path.is_none() && req.model_id.is_none() {
                    return warp::reply::with_status(
                        warp::reply::json(&StartModelReply::refused(
                            "Provide `model_path`, or the `model_id` of a stopped model \
                             to start it again"
                                .to_string(),
                        )),
                        StatusCode::BAD_REQUEST,
                    );
                }
                let Ok(max_queue_wait) = req
                    .max_queue_wait_seconds
                    .map(std::time::Duration::try_from_secs_f64)
                    .transpose()
                else {
                    return warp::reply::with_status(
                        warp::reply::json(&StartModelReply::refused(
                            "`max_queue_wait_seconds` must be a number of seconds, 0 or more"
                                .to_string(),
                        )),
                        StatusCode::BAD_REQUEST,
                    );
                };

                // Assign ID if missing
                let (model_id, auto_assigned) = match req.model_id {
                    Some(id) => (id, false),
                    None => (models.allocate_model_id(), true),
                };
                let lifecycle_guard = models.lock_lifecycle(model_id).await;

                // Check if model ID already exists
                if models.contains_pool(model_id) {
                    if auto_assigned {
                        models.release_model_id(model_id);
                    }
                    return warp::reply::with_status(
                        warp::reply::json(&StartModelReply::refused(format!(
                            "Model ID {} already exists",
                            model_id
                        ))),
                        StatusCode::BAD_REQUEST,
                    );
                }
                if let Some(info) = models.registry().get(model_id) {
                    match info.status {
                        ModelStatus::Inactive => {}
                        ModelStatus::Starting | ModelStatus::Loading => {
                            if auto_assigned {
                                models.release_model_id(model_id);
                            }
                            return warp::reply::with_status(
                                warp::reply::json(&StartModelReply::refused(format!(
                                    "Model ID {} is already starting",
                                    model_id
                                ))),
                                StatusCode::BAD_REQUEST,
                            );
                        }
                        _ => {
                            if auto_assigned {
                                models.release_model_id(model_id);
                            }
                            return warp::reply::with_status(
                                warp::reply::json(&StartModelReply::refused(format!(
                                    "Model ID {} already exists (status: {:?})",
                                    model_id, info.status
                                ))),
                                StatusCode::BAD_REQUEST,
                            );
                        }
                    }
                }

                // Load the model
                let load = match req.model_path {
                    Some(path) => Some((
                        PathBuf::from(path),
                        ModelLoadOptions::new("data-parallel", 1),
                    )),
                    None => model_runtime.kept_load(model_id),
                };
                let Some((model_path, options)) = load else {
                    return warp::reply::with_status(
                        warp::reply::json(&StartModelReply::refused(format!(
                            "Model ID {} has no package to start again; send `model_path`",
                            model_id
                        ))),
                        StatusCode::BAD_REQUEST,
                    );
                };
                let pack_settings = req
                    .pack_settings
                    .into_iter()
                    .map(|(key, value)| SettingOverride { key, value })
                    .collect();
                let options = options.overridden_by(
                    req.topology,
                    req.tp_degree,
                    req.serving_backend,
                    req.placement,
                    pack_settings,
                    max_queue_wait,
                );
                log::info!(
                    "Attempting to start model {} from path: {:?}",
                    model_id,
                    model_path
                );

                if !model_path.exists() {
                    log::error!("Model path does not exist: {:?}", model_path);
                    if auto_assigned {
                        models.release_model_id(model_id);
                    }
                    return warp::reply::with_status(
                        warp::reply::json(&StartModelReply::refused(format!(
                            "Model path does not exist: {:?}",
                            model_path
                        ))),
                        StatusCode::BAD_REQUEST,
                    );
                }
                let absolute_path = match model_path.canonicalize() {
                    Ok(p) => p,
                    Err(e) => {
                        log::error!("Failed to canonicalize model path {:?}: {}", model_path, e);
                        if auto_assigned {
                            models.release_model_id(model_id);
                        }
                        return warp::reply::with_status(
                            warp::reply::json(&StartModelReply::refused(format!(
                                "Invalid model path {:?}: {}",
                                model_path, e
                            ))),
                            StatusCode::BAD_REQUEST,
                        );
                    }
                };

                if let Some(info) = models.registry().get(model_id) {
                    if info.status == ModelStatus::Inactive {
                        let _ = models
                            .registry()
                            .set_status(model_id, ModelStatus::Starting);
                    }
                }

                let model_name = absolute_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                // Provider selection happens inside the asynchronous load. Do
                // not claim that the detected fastest device is the selected
                // provider while the model is still starting.
                let device_str = "pending".to_string();
                let optimization_level = "basic".to_string();
                let mut model_info = ModelInfo::new(
                    model_id,
                    model_name,
                    "unknown".to_string(),
                    "unknown".to_string(),
                    device_str,
                    optimization_level,
                    display_path(&absolute_path),
                );
                model_info.status = ModelStatus::Starting;
                models.registry().upsert(model_info);
                let load_task = tokio::spawn({
                    let models = models.clone();
                    let model_registry = models.registry().clone();
                    let model_path = model_path.clone();
                    let idle_unload_seconds = req.idle_unload_seconds;
                    let model_runtime = model_runtime.clone();
                    async move {
                        let _lifecycle_guard = lifecycle_guard;
                        let res = model_runtime
                            .load_model_with_reclaim(model_id, &model_path, &options)
                            .await;

                        match res {
                            Ok(Err(e)) => {
                                log::error!("Failed to load model {}: {}", model_id, e);
                                let outcome = ModelLoadOutcome::from_load_error(e.as_ref());
                                let _ = model_registry.set_status(model_id, ModelStatus::Inactive);
                                if auto_assigned {
                                    model_registry.unregister(model_id);
                                    models.release_model_id(model_id);
                                } else {
                                    // The model stays listed as inactive;
                                    // show why with it. Starting it again
                                    // repeats this load, except that a model
                                    // the next request reloads keeps the
                                    // package that reload loads.
                                    let attempted = (!models.reloads_on_request(model_id))
                                        .then_some(model_path);
                                    if attempted.is_some() {
                                        models.remember_load_options(model_id, options);
                                    }
                                    models.record_load_failure(model_id, attempted, e.to_string());
                                }
                                outcome
                            }
                            Ok(Ok((pool, handles))) => {
                                models.install_loaded(model_id, model_path, pool, handles);
                                // An idle reload repeats this load, so keep
                                // what the request asked for.
                                models.remember_load_options(model_id, options);
                                if let Some(seconds) = idle_unload_seconds {
                                    models.set_idle_timeout_override(
                                        model_id,
                                        (seconds > 0).then(|| Duration::from_secs(seconds)),
                                    );
                                }
                                let _ = model_registry.set_status(model_id, ModelStatus::Active);
                                ModelLoadOutcome::Active
                            }
                            Err(join_err) => {
                                log::error!(
                                    "Loader task panicked/cancelled for {}: {}",
                                    model_id,
                                    join_err
                                );
                                let _ = model_registry.set_status(model_id, ModelStatus::Inactive);
                                if auto_assigned {
                                    model_registry.unregister(model_id);
                                    models.release_model_id(model_id);
                                }
                                ModelLoadOutcome::Failed {
                                    message: format!("loader task failed: {join_err}"),
                                }
                            }
                        }
                    }
                });

                if query.wait {
                    let outcome =
                        load_task
                            .await
                            .unwrap_or_else(|join_err| ModelLoadOutcome::Failed {
                                message: format!("loader task failed: {join_err}"),
                            });
                    let (status, body) = outcome.into_reply(model_id);
                    return warp::reply::with_status(warp::reply::json(&body), status);
                }

                warp::reply::with_status(
                    warp::reply::json(&StartModelReply {
                        message: Some("Model load started".to_string()),
                        model_id: Some(model_id),
                        ..StartModelReply::default()
                    }),
                    StatusCode::ACCEPTED,
                )
            }
        });

    // POST /api/models/:id/stop - Stop a model
    let models_for_stop = models.clone();
    let model_runtime_for_stop = model_runtime.clone();

    let stop_model = warp::path!("api" / "models" / u32 / "stop")
        .and(warp::post())
        .then(move |model_id: u32| {
            let models = models_for_stop.clone();
            let model_runtime = model_runtime_for_stop.clone();
            async move {
                use warp::http::StatusCode;
                let _lifecycle_guard = models.lock_lifecycle(model_id).await;

                #[derive(Serialize)]
                struct SuccessResponse {
                    message: String,
                }

                #[derive(Serialize)]
                struct ErrorResponse {
                    error: String,
                }

                // A model the idle unloader stopped is already down. Stopping
                // it explicitly means "keep it down": cancel the reload that
                // the next request would otherwise trigger.
                if models.clear_idle_unloaded(model_id) {
                    return warp::reply::with_status(
                        warp::reply::json(&SuccessResponse {
                            message: format!(
                                "Model {} was already stopped for being idle; it will stay stopped until started",
                                model_id
                            ),
                        }),
                        StatusCode::OK,
                    );
                }

                // The same for a model that is stopped for one of a higher
                // priority weight: without this it is loaded again as soon
                // as there is room.
                if models.clear_preempted(model_id) {
                    return warp::reply::with_status(
                        warp::reply::json(&SuccessResponse {
                            message: format!(
                                "Model {} was already stopped for a model with a higher priority weight; it will stay stopped until started",
                                model_id
                            ),
                        }),
                        StatusCode::OK,
                    );
                }

                // Check if model exists
                if !models.contains_pool(model_id) {
                    return warp::reply::with_status(
                        warp::reply::json(&ErrorResponse {
                            error: format!("Model ID {} not found", model_id),
                        }),
                        StatusCode::NOT_FOUND,
                    );
                }

                if let Err(error) = model_runtime.stop_model_and_replicas(model_id) {
                    return warp::reply::with_status(
                        warp::reply::json(&ErrorResponse { error }),
                        StatusCode::INTERNAL_SERVER_ERROR,
                    );
                }

                warp::reply::with_status(
                    warp::reply::json(&SuccessResponse {
                        message: format!("Model {} stopped successfully", model_id),
                    }),
                    StatusCode::OK,
                )
            }
        });

    // POST /api/models/:id/remove - Remove a model and its replicas
    let models_for_remove = models.clone();
    let model_runtime_for_remove = model_runtime.clone();

    let remove_model = warp::path!("api" / "models" / u32 / "remove")
        .and(warp::post())
        .then(move |model_id: u32| {
            let models = models_for_remove.clone();
            let model_runtime = model_runtime_for_remove.clone();
            async move {
                use warp::http::StatusCode;

                #[derive(Serialize)]
                struct SuccessResponse {
                    message: String,
                }

                #[derive(Serialize)]
                struct ErrorResponse {
                    error: String,
                }

                let model_info = match models.registry().get(model_id) {
                    Some(info) => info,
                    None => {
                        return warp::reply::with_status(
                            warp::reply::json(&ErrorResponse {
                                error: format!("Model ID {} not found", model_id),
                            }),
                            StatusCode::NOT_FOUND,
                        );
                    }
                };

                let base_model_id = model_info.base_model_id;
                let _lifecycle_guard = models.lock_lifecycle(base_model_id).await;
                let replicas = match model_runtime.stop_model_and_replicas(base_model_id) {
                    Ok(replicas) => replicas,
                    Err(error) => {
                        return warp::reply::with_status(
                            warp::reply::json(&ErrorResponse { error }),
                            StatusCode::INTERNAL_SERVER_ERROR,
                        );
                    }
                };
                models.remove(base_model_id);

                for replica in replicas {
                    models.registry().unregister(replica.id);
                }

                warp::reply::with_status(
                    warp::reply::json(&SuccessResponse {
                        message: format!("Model {} removed successfully", base_model_id),
                    }),
                    StatusCode::OK,
                )
            }
        });

    start_model
        .or(stop_model)
        .or(remove_model)
        .map(reply_into_response)
        .boxed()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hidden_device_request_is_rejected_as_device_unavailable_not_as_a_memory_denial() {
        let error: Box<dyn std::error::Error + Send + Sync> = Box::new(DeviceUnavailable {
            device_id: 1,
            detail: "engine CUDA device 1 is not visible to this process".to_string(),
        });
        let outcome = ModelLoadOutcome::from_load_error(error.as_ref());
        assert!(matches!(
            outcome,
            ModelLoadOutcome::DeviceUnavailable { device_id: 1, .. }
        ));
        let (status, reply) = outcome.into_reply(7);
        let body = serde_json::to_value(reply).unwrap();
        assert_eq!(status, warp::http::StatusCode::CONFLICT);
        assert_eq!(body["reason"], "device_unavailable");
        assert_eq!(body["status"], "denied");
        assert_eq!(body["device_id"], 1);
        assert!(body["error"]
            .as_str()
            .unwrap()
            .contains("requests CUDA device 1"));
    }

    /// Each reply of a waited start keeps the bytes it had when the route
    /// wrote it with `serde_json::json!`, as below: an object that writes its
    /// keys sorted.
    #[test]
    fn each_waited_start_reply_keeps_the_bytes_it_had() {
        use kapsl_engine_core::runtime::memory::MemoryDomain;
        use warp::http::StatusCode;

        let holders = vec![
            MemoryHolder {
                model_id: 2,
                priority_weight: 5,
                busy: true,
                domain: MemoryDomain::Cuda { device_id: 0 },
                bytes: 9_000_000_000,
            },
            MemoryHolder {
                model_id: 6,
                priority_weight: 1,
                busy: false,
                domain: MemoryDomain::Host,
                bytes: 2_000,
            },
        ];
        let requested = vec![
            ("host".to_string(), 120_000_000),
            ("cuda:0".to_string(), 5_300_000_000),
        ];
        let old_denial = |requested: &[(String, usize)], held_by: &[MemoryHolder]| {
            serde_json::json!({
                "error": "memory admission failed",
                "model_id": 3,
                "status": "denied",
                "reason": "memory_admission",
                "requested": requested
                    .iter()
                    .map(|(domain, bytes)| serde_json::json!({"domain": domain, "bytes": bytes}))
                    .collect::<Vec<_>>(),
                "held_by": held_by
                    .iter()
                    .map(|holder| serde_json::json!({
                        "model_id": holder.model_id,
                        "priority_weight": holder.priority_weight,
                        "busy": holder.busy,
                        "domain": holder.domain.to_string(),
                        "bytes": holder.bytes,
                    }))
                    .collect::<Vec<_>>(),
            })
        };
        let denied = |requested: Vec<(String, usize)>, held_by: Vec<MemoryHolder>| {
            ModelLoadOutcome::Denied {
                message: "memory admission failed".to_string(),
                requested,
                held_by,
            }
        };
        let cases = [
            (
                ModelLoadOutcome::Active,
                StatusCode::OK,
                serde_json::json!({"message": "Model loaded", "model_id": 3, "status": "active"}),
            ),
            (
                denied(requested.clone(), holders.clone()),
                StatusCode::CONFLICT,
                old_denial(&requested, &holders),
            ),
            (
                denied(Vec::new(), Vec::new()),
                StatusCode::CONFLICT,
                old_denial(&[], &[]),
            ),
            (
                ModelLoadOutcome::DeviceUnavailable {
                    message: "the model requests CUDA device 1".to_string(),
                    device_id: 1,
                },
                StatusCode::CONFLICT,
                serde_json::json!({
                    "error": "the model requests CUDA device 1",
                    "model_id": 3,
                    "status": "denied",
                    "reason": "device_unavailable",
                    "device_id": 1,
                }),
            ),
            (
                ModelLoadOutcome::Failed {
                    message: "loader task failed".to_string(),
                },
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({"error": "loader task failed", "model_id": 3, "status": "failed"}),
            ),
        ];
        for (outcome, status, old) in cases {
            let (written_status, reply) = outcome.into_reply(3);
            assert_eq!(written_status, status, "{old}");
            assert_eq!(serde_json::to_string(&reply).unwrap(), old.to_string());
        }
    }
}
