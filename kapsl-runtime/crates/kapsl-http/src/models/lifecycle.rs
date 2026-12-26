//! The routes that start, stop and remove a model. They decode the request,
//! have the model runtime do it and encode what came of it.

use crate::memory_views::{MemoryHolderView, RequestedMemory, StartModelReply};
use crate::reply::reply_into_response;
use kapsl_engine_core::runtime::memory::MemoryHolder;
use kapsl_engine_core::runtime::model::{
    BackendRequest, ModelLoadFailure, ModelRuntime, ModelStop, SettingOverride, StartModel,
    StartModelError, StartTarget, StopModelError,
};
use kapsl_engine_core::runtime::resources::Placement;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use warp::http::StatusCode;
use warp::Filter;

/// HTTP status and reply for a waited start request.
fn waited_reply(
    model_id: u32,
    loaded: Result<(), ModelLoadFailure>,
) -> (StatusCode, StartModelReply) {
    let reply = StartModelReply {
        model_id: Some(model_id),
        ..StartModelReply::default()
    };
    match loaded {
        Ok(()) => (
            StatusCode::OK,
            StartModelReply {
                message: Some("Model loaded".to_string()),
                status: Some("active".to_string()),
                ..reply
            },
        ),
        Err(ModelLoadFailure::MemoryDenied {
            message,
            requested,
            held_by,
        }) => (
            StatusCode::CONFLICT,
            StartModelReply {
                error: Some(message),
                held_by: Some(held_by.iter().map(MemoryHolderView::of).collect()),
                reason: Some("memory_admission".to_string()),
                requested: Some(
                    requested
                        .into_iter()
                        .map(|(domain, bytes)| RequestedMemory {
                            bytes,
                            domain: domain.to_string(),
                        })
                        .collect(),
                ),
                status: Some("denied".to_string()),
                ..reply
            },
        ),
        Err(ModelLoadFailure::DeviceUnavailable { message, device_id }) => (
            StatusCode::CONFLICT,
            StartModelReply {
                device_id: Some(device_id),
                error: Some(message),
                reason: Some("device_unavailable".to_string()),
                status: Some("denied".to_string()),
                ..reply
            },
        ),
        Err(ModelLoadFailure::Failed { message }) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            StartModelReply {
                error: Some(message),
                status: Some("failed".to_string()),
                ..reply
            },
        ),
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

impl StartModelRequest {
    /// What the runtime is asked to start, or why the request asks for
    /// nothing it could.
    fn into_start(self) -> Result<StartModel, String> {
        let target =
            match (self.model_path, self.model_id) {
                (Some(path), model_id) => StartTarget::Package {
                    path: PathBuf::from(path),
                    model_id,
                },
                (None, Some(model_id)) => StartTarget::Stopped { model_id },
                (None, None) => return Err(
                    "Provide `model_path`, or the `model_id` of a stopped model to start it again"
                        .to_string(),
                ),
            };
        let max_queue_wait = self
            .max_queue_wait_seconds
            .map(Duration::try_from_secs_f64)
            .transpose()
            .map_err(|_| "`max_queue_wait_seconds` must be a number of seconds, 0 or more")?;
        Ok(StartModel {
            target,
            topology: self.topology,
            tp_degree: self.tp_degree,
            serving_backend: self.serving_backend,
            placement: self.placement,
            pack_settings: self
                .pack_settings
                .into_iter()
                .map(|(key, value)| SettingOverride { key, value })
                .collect(),
            max_queue_wait,
            idle_unload_seconds: self.idle_unload_seconds,
        })
    }
}

/// `?wait=true` holds the response until the load is admitted and active,
/// denied by the memory authority, or failed. Without it the request
/// returns 202 as soon as the load is queued (unchanged behaviour).
#[derive(Deserialize, Default)]
struct StartModelQuery {
    #[serde(default)]
    wait: bool,
}

async fn start_model(
    runtime: Arc<ModelRuntime>,
    request: StartModelRequest,
    query: StartModelQuery,
) -> (StatusCode, StartModelReply) {
    let refused = |error| (StatusCode::BAD_REQUEST, StartModelReply::refused(error));

    let request = match request.into_start() {
        Ok(request) => request,
        Err(error) => return refused(error),
    };
    let starting = match runtime.start_model(request).await {
        Ok(starting) => starting,
        Err(error @ StartModelError::NoPackage { .. }) => {
            return refused(format!("{error}; send `model_path`"))
        }
        Err(error) => return refused(error.to_string()),
    };
    let model_id = starting.model_id();
    if query.wait {
        return waited_reply(model_id, starting.loaded().await);
    }
    (
        StatusCode::ACCEPTED,
        StartModelReply {
            message: Some("Model load started".to_string()),
            model_id: Some(model_id),
            ..StartModelReply::default()
        },
    )
}

/// The reply of a stop or remove request: a message, or the error alone.
fn stopped_reply(
    result: Result<String, StopModelError>,
) -> warp::reply::WithStatus<warp::reply::Json> {
    #[derive(Serialize)]
    struct SuccessResponse {
        message: String,
    }

    #[derive(Serialize)]
    struct ErrorResponse {
        error: String,
    }

    match result {
        Ok(message) => warp::reply::with_status(
            warp::reply::json(&SuccessResponse { message }),
            StatusCode::OK,
        ),
        Err(error) => warp::reply::with_status(
            warp::reply::json(&ErrorResponse {
                error: error.to_string(),
            }),
            match error {
                StopModelError::NotFound { .. } => StatusCode::NOT_FOUND,
                StopModelError::StillRunning { .. } => StatusCode::INTERNAL_SERVER_ERROR,
            },
        ),
    }
}

pub(crate) struct ModelLifecycleRoutesConfig {
    pub(crate) model_runtime: Arc<ModelRuntime>,
}

pub(crate) fn build_model_lifecycle_routes(
    config: ModelLifecycleRoutesConfig,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let ModelLifecycleRoutesConfig { model_runtime } = config;

    // POST /api/models/start - Start a new model
    let runtime_for_start = model_runtime.clone();
    let start_model = warp::path!("api" / "models" / "start")
        .and(warp::post())
        .and(warp::body::json())
        .and(warp::query::<StartModelQuery>())
        .then(move |request: StartModelRequest, query: StartModelQuery| {
            let runtime = runtime_for_start.clone();
            async move {
                let (status, reply) = start_model(runtime, request, query).await;
                warp::reply::with_status(warp::reply::json(&reply), status)
            }
        });

    // POST /api/models/:id/stop - Stop a model
    let runtime_for_stop = model_runtime.clone();
    let stop_model = warp::path!("api" / "models" / u32 / "stop")
        .and(warp::post())
        .then(move |model_id: u32| {
            let runtime = runtime_for_stop.clone();
            async move {
                stopped_reply(runtime.stop_model(model_id).await.map(|stop| match stop {
                    ModelStop::Stopped => format!("Model {model_id} stopped successfully"),
                    ModelStop::WasIdle => format!(
                        "Model {model_id} was already stopped for being idle; it will stay stopped until started"
                    ),
                    ModelStop::WasPreempted => format!(
                        "Model {model_id} was already stopped for a model with a higher priority weight; it will stay stopped until started"
                    ),
                }))
            }
        });

    // POST /api/models/:id/remove - Remove a model and its replicas
    let remove_model = warp::path!("api" / "models" / u32 / "remove")
        .and(warp::post())
        .then(move |model_id: u32| {
            let runtime = model_runtime.clone();
            async move {
                stopped_reply(
                    runtime
                        .remove_model(model_id)
                        .await
                        .map(|base_model_id| format!("Model {base_model_id} removed successfully")),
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
    use kapsl_engine_core::runtime::memory::MemoryDomain;

    #[test]
    fn a_hidden_device_request_is_rejected_as_device_unavailable_not_as_a_memory_denial() {
        let error = kapsl_engine_core::runtime::config::DeviceUnavailable {
            device_id: 1,
            detail: "engine CUDA device 1 is not visible to this process".to_string(),
        };
        let failure = ModelLoadFailure::DeviceUnavailable {
            message: error.to_string(),
            device_id: error.device_id,
        };
        let (status, reply) = waited_reply(7, Err(failure));
        let body = serde_json::to_value(reply).unwrap();
        assert_eq!(status, StatusCode::CONFLICT);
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
        let requested = [("host", 120_000_000), ("cuda:0", 5_300_000_000)];
        let requested_domains = vec![
            (MemoryDomain::Host, 120_000_000),
            (MemoryDomain::Cuda { device_id: 0 }, 5_300_000_000),
        ];
        let old_denial = |requested: &[(&str, usize)], held_by: &[MemoryHolder]| {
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
        let denied = |requested, held_by| {
            Err(ModelLoadFailure::MemoryDenied {
                message: "memory admission failed".to_string(),
                requested,
                held_by,
            })
        };
        let cases = [
            (
                Ok(()),
                StatusCode::OK,
                serde_json::json!({"message": "Model loaded", "model_id": 3, "status": "active"}),
            ),
            (
                denied(requested_domains, holders.clone()),
                StatusCode::CONFLICT,
                old_denial(&requested, &holders),
            ),
            (
                denied(Vec::new(), Vec::new()),
                StatusCode::CONFLICT,
                old_denial(&[], &[]),
            ),
            (
                Err(ModelLoadFailure::DeviceUnavailable {
                    message: "the model requests CUDA device 1".to_string(),
                    device_id: 1,
                }),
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
                Err(ModelLoadFailure::Failed {
                    message: "loader task failed".to_string(),
                }),
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({"error": "loader task failed", "model_id": 3, "status": "failed"}),
            ),
        ];
        for (loaded, status, old) in cases {
            let (written_status, reply) = waited_reply(3, loaded);
            assert_eq!(written_status, status, "{old}");
            assert_eq!(serde_json::to_string(&reply).unwrap(), old.to_string());
        }
    }
}
