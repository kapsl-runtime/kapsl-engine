use super::infer::ModelInferRouteConfig;
use crate::auth::reader_caller;
use crate::infer_adapter::{
    default_request_adapter_registry, parse_inference_request_with_registry,
};
use crate::rag_service::{
    parse_infer_rag_options, validate_infer_rag_options, InferPayloadEnvelope, RagAugmentError,
};
use crate::reply::{
    idle_reload_error_response, log_refused_request, reply_into_response,
    status_code_for_engine_error, with_retry_after,
};
use futures::StreamExt;
use kapsl_auth::ApiCaller;
use kapsl_engine_api::InferenceRequest;
use kapsl_engine_core::runtime::config::validate_inference_request_against_model_info;
use kapsl_engine_core::runtime::model::IdleReloadError;
use kapsl_engine_core::runtime::serving::{redact_identifier_for_logs, RequestLoad};
use kapsl_scheduler::ReplicaScheduler;
use std::sync::Arc;
use warp::Filter;

/// `POST /api/models/:id/infer/stream` — Server-Sent Events token streaming.
///
/// This is the HTTP/SSE sibling of the binary `OP_INFER_STREAM` transport: it
/// drives the same `ReplicaPool::infer_stream` scheduler path and emits each
/// generated token as an SSE `data:` event of the form
/// `{"text": "<token>", "shape": [...], "dtype": "..."}`, terminated by
/// `data: [DONE]`. `text` is the decoded token; the kapsl-enterprise gateway
/// reads it to back OpenAI streaming chat completions.
pub(crate) fn build_model_infer_stream_route(
    config: ModelInferRouteConfig,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let ModelInferRouteConfig {
        models,
        inference,
        log_sensitive_ids,
        rag,
        auth,
    } = config;

    let request_adapters = Arc::new(default_request_adapter_registry());

    warp::path!("api" / "models" / u32 / "infer" / "stream")
        .and(warp::post())
        .and(reader_caller(auth))
        .and(warp::body::bytes())
        .and_then(move |model_id: u32, caller: ApiCaller, body: warp::hyper::body::Bytes| {
            let models = models.clone();
            let inference = inference.clone();
            let request_adapters = request_adapters.clone();
            let rag = rag.clone();
            async move {
                use warp::http::StatusCode;

                // Build a JSON error response as a concrete `warp::reply::Response`
                // so every branch shares the and_then return type.
                let json_error = |status: StatusCode, message: String| {
                    reply_into_response(warp::reply::with_status(
                        warp::reply::json(&serde_json::json!({ "error": message })),
                        status,
                    ))
                };

                // With idle reload on, a model stopped for being idle is
                // loaded again before the stream starts.
                if let Err(error) = inference.ensure_loaded(model_id).await {
                    if error != IdleReloadError::NotLoaded {
                        log_refused_request("Infer-stream", model_id, &error);
                        return Ok::<_, warp::Rejection>(idle_reload_error_response(&error));
                    }
                }

                let Some(pool) = models.pool(model_id) else {
                    log::warn!("Infer-stream request received for unknown model_id={}", model_id);
                    return Ok::<_, warp::Rejection>(json_error(
                        StatusCode::NOT_FOUND,
                        format!("Model {model_id} not found"),
                    ));
                };

                let model_framework = models
                    .registry()
                    .get(model_id)
                    .map(|model| model.framework.clone())
                    .unwrap_or_else(|| "unknown".to_string());

                // Parse the request, preferring the fast-path envelope (what the
                // gateway and SDK send) and falling back to the framework adapter.
                let (payload_has_media, rag_options, mut request) =
                    if let Ok(envelope) = serde_json::from_slice::<
                        InferPayloadEnvelope<InferenceRequest>,
                    >(body.as_ref())
                    {
                        let (envelope_rag, envelope_request) = envelope.into_parts();
                        let rag_options = match validate_infer_rag_options(envelope_rag) {
                            Ok(options) => options,
                            Err(RagAugmentError::BadRequest(error)) => {
                                return Ok(json_error(StatusCode::BAD_REQUEST, error));
                            }
                            Err(RagAugmentError::Internal(error)) => {
                                return Ok(json_error(StatusCode::INTERNAL_SERVER_ERROR, error));
                            }
                        };
                        (false, rag_options, envelope_request)
                    } else {
                        let payload: serde_json::Value = match serde_json::from_slice(body.as_ref())
                        {
                            Ok(payload) => payload,
                            Err(error) => {
                                log::warn!(
                                    "Infer-stream payload rejected (invalid JSON): model_id={} framework={} error={}",
                                    model_id,
                                    model_framework,
                                    error
                                );
                                return Ok(json_error(
                                    StatusCode::BAD_REQUEST,
                                    format!("Invalid infer payload: {error}"),
                                ));
                            }
                        };
                        let payload_has_media = payload.get("media").is_some();
                        let rag_options = match parse_infer_rag_options(&payload) {
                            Ok(options) => options,
                            Err(RagAugmentError::BadRequest(error)) => {
                                return Ok(json_error(StatusCode::BAD_REQUEST, error));
                            }
                            Err(RagAugmentError::Internal(error)) => {
                                return Ok(json_error(StatusCode::INTERNAL_SERVER_ERROR, error));
                            }
                        };
                        let request = match parse_inference_request_with_registry(
                            payload,
                            &model_framework,
                            &request_adapters,
                        ) {
                            Ok(request) => request,
                            Err(parse_error) => {
                                let error_message = parse_error.to_string();
                                let (status, client_error) = if parse_error.is_internal() {
                                    log::error!(
                                        "Infer-stream payload preprocessing failed: model_id={} framework={} error={}",
                                        model_id,
                                        model_framework,
                                        error_message
                                    );
                                    (
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        "Failed to preprocess infer payload".to_string(),
                                    )
                                } else {
                                    log::warn!(
                                        "Infer-stream payload rejected: model_id={} framework={} error={}",
                                        model_id,
                                        model_framework,
                                        error_message
                                    );
                                    (StatusCode::BAD_REQUEST, error_message)
                                };
                                return Ok(json_error(status, client_error));
                            }
                        };
                        (payload_has_media, rag_options, request)
                    };

                // A tensor decoded from media must fit the model's input, as
                // on the synchronous route.
                if payload_has_media {
                    if let Some(model_info) = pool.model_info() {
                        if let Err(error) =
                            validate_inference_request_against_model_info(&request, &model_info)
                        {
                            return Ok(json_error(
                                StatusCode::BAD_REQUEST,
                                format!("Media tensor validation failed: {error}"),
                            ));
                        }
                    }
                }

                if let Some(rag_options) = rag_options {
                    match rag
                        .augment_inference_request(&mut request, &rag_options)
                        .await
                    {
                        Ok(_) => {}
                        Err(RagAugmentError::BadRequest(error)) => {
                            return Ok(json_error(StatusCode::BAD_REQUEST, error));
                        }
                        Err(RagAugmentError::Internal(error)) => {
                            return Ok(json_error(StatusCode::INTERNAL_SERVER_ERROR, error));
                        }
                    }
                }

                request.session_id = caller.scope_session_id(request.session_id.as_deref());
                let request_id = request
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.request_id.as_deref())
                    .unwrap_or("-");
                let request_id_for_log = redact_identifier_for_logs(request_id, log_sensitive_ids);

                let scheduler_priority = inference
                    .priority_for_request(&caller, &request, RequestLoad::of_request(&request, true));
                let force_cpu = request
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.force_cpu)
                    .unwrap_or(false);

                let stream = match inference
                    .infer_stream(model_id, request, scheduler_priority, force_cpu)
                    .await
                {
                    Ok(stream) => stream,
                    Err(error) => {
                        let status = status_code_for_engine_error(&error);
                        log::warn!(
                            "Infer-stream start failed: model_id={} framework={} request_id={} status={} error={}",
                            model_id,
                            model_framework,
                            request_id_for_log,
                            status.as_u16(),
                            error
                        );
                        return Ok(with_retry_after(
                            json_error(status, error.to_string()),
                            &error,
                        ));
                    }
                };

                let worker_label = format!("model-{model_id}");
                let sse = stream
                    .map(move |item| {
                        let payload = match item {
                            // Emit the decoded token text under `text` rather than the
                            // raw packet: `BinaryTensorPacket`'s JSON form carries bytes
                            // as `data_base64`, which the gateway's text extractor can't
                            // read. `text` is its first-choice key and is what any plain
                            // SSE client wants anyway. `shape`/`dtype` are kept for
                            // clients that need the tensor metadata.
                            Ok(packet) => {
                                let text = String::from_utf8_lossy(&packet.data);
                                serde_json::json!({
                                    "text": text,
                                    "shape": packet.shape,
                                    "dtype": packet.dtype,
                                })
                                .to_string()
                            }
                            Err(error) => {
                                // Surface as an SSE comment (`:`), which streaming
                                // clients and the gateway both skip, then let the
                                // stream end rather than emitting a bogus token.
                                log::warn!(
                                    "Infer-stream chunk error on {}: {}",
                                    worker_label,
                                    error
                                );
                                let message = error.to_string().replace(['\n', '\r'], " ");
                                return Ok::<_, std::convert::Infallible>(
                                    warp::hyper::body::Bytes::from(format!(": error {message}\n\n")),
                                );
                            }
                        };
                        Ok(warp::hyper::body::Bytes::from(format!("data: {payload}\n\n")))
                    })
                    .chain(futures::stream::once(async {
                        Ok::<_, std::convert::Infallible>(warp::hyper::body::Bytes::from(
                            "data: [DONE]\n\n",
                        ))
                    }));

                let body = warp::hyper::Body::wrap_stream(sse);
                let response = warp::http::Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream; charset=utf-8")
                    .header("cache-control", "no-cache")
                    // Disable proxy buffering so tokens flush to the client live.
                    .header("x-accel-buffering", "no")
                    .body(body)
                    .expect("SSE response should build");
                Ok(response)
            }
        })
        .map(reply_into_response)
        .boxed()
}
