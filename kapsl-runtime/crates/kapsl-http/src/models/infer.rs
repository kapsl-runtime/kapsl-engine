use crate::auth::reader_caller;
use crate::infer_adapter::{
    apply_top_level_generation_params, default_request_adapter_registry,
    parse_inference_request_with_registry,
};
use crate::reply::{
    idle_reload_error_response, log_refused_request, reply_into_response,
    status_code_for_engine_error, with_retry_after,
};
use kapsl_auth::{ApiCaller, AuthService};
use kapsl_engine_api::InferenceRequest;
use kapsl_engine_core::runtime::config::validate_inference_request_against_model_info;
use kapsl_engine_core::runtime::model::{IdleReloadError, ModelManager};
use kapsl_engine_core::runtime::serving::{
    redact_identifier_for_logs, InferenceService, RequestLoad,
};
use kapsl_retrieval::rag::{
    parse_infer_rag_options, validate_infer_rag_options, InferRagOptions, RagAugmentError,
    RagService,
};
use kapsl_scheduler::ReplicaScheduler;
use serde::Deserialize;
use std::sync::Arc;
use warp::Filter;

/// The body of an infer request: the request itself and what the routes take
/// out of it.
#[derive(Debug, Deserialize)]
pub(crate) struct InferPayloadEnvelope<T> {
    #[serde(default)]
    rag: Option<InferRagOptions>,
    /// Top-level generation parameters (`{"input": ..., "max_tokens": 64, "min_tokens": 20}`). They
    /// are not `InferenceRequest` fields, so the flattened request below would drop them silently.
    #[serde(default)]
    max_tokens: Option<u64>,
    #[serde(default)]
    min_tokens: Option<u64>,
    #[serde(default)]
    min_new_tokens: Option<u64>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(flatten)]
    request: T,
}

impl InferPayloadEnvelope<InferenceRequest> {
    /// The RAG options and the request, with the top-level generation parameters applied to the
    /// request's metadata (see `apply_top_level_generation_params`).
    pub(crate) fn into_parts(self) -> (Option<InferRagOptions>, InferenceRequest) {
        let mut request = self.request;
        apply_top_level_generation_params(
            &mut request,
            self.max_tokens,
            self.min_tokens.or(self.min_new_tokens),
            self.temperature,
        );
        (self.rag, request)
    }
}

/// What the synchronous and the streaming infer routes need.
#[derive(Clone)]
pub(crate) struct ModelInferRouteConfig {
    pub(crate) models: Arc<ModelManager>,
    pub(crate) inference: Arc<InferenceService>,
    pub(crate) log_sensitive_ids: bool,
    pub(crate) rag: RagService,
    /// Authorizes the route's callers.
    pub(crate) auth: AuthService,
}

pub(crate) fn build_model_infer_route(
    config: ModelInferRouteConfig,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let ModelInferRouteConfig {
        models,
        inference,
        log_sensitive_ids: log_sensitive_ids_for_api,
        rag,
        auth,
    } = config;

    // POST /api/models/:id/infer - Synchronous inference
    let models_for_infer = models.clone();
    let inference_for_infer = inference.clone();
    let request_adapters_for_infer = Arc::new(default_request_adapter_registry());
    let log_sensitive_ids_for_infer = log_sensitive_ids_for_api;
    let rag_for_infer = rag.clone();
    let infer_route = warp::path!("api" / "models" / u32 / "infer")
    .and(warp::post())
    .and(reader_caller(auth))
    .and(warp::body::bytes())
    .and_then(move |model_id: u32, caller: ApiCaller, body: warp::hyper::body::Bytes| {
        let models = models_for_infer.clone();
        let inference = inference_for_infer.clone();
        let request_adapters = request_adapters_for_infer.clone();
        let log_sensitive_ids = log_sensitive_ids_for_infer;
        let rag = rag_for_infer.clone();
        async move {
            use warp::http::StatusCode;
            // With idle reload on, a model stopped for being idle is loaded
            // again before the request is served.
            if let Err(error) = inference.ensure_loaded(model_id).await {
                if error != IdleReloadError::NotLoaded {
                    log_refused_request("Infer", model_id, &error);
                    return Ok::<_, warp::Rejection>(idle_reload_error_response(&error));
                }
            }
            let reply: Result<_, warp::Rejection> = async move {
            let scheduler = models.pool(model_id);

            match scheduler {
                Some(pool) => {
                    let source_model_info = models.registry().get(model_id);
                    let model_framework = source_model_info
                        .as_ref()
                        .map(|model| model.framework.clone())
                        .unwrap_or_else(|| "unknown".to_string());
                    // Fast-path tensor JSON inference: avoid an intermediate `serde_json::Value`
                    // for huge tensors (ex: `[1,3,224,224]` float32 represented as a JSON byte
                    // array). Falling back keeps support for other adapters.
                    let (payload_has_media, rag_options, mut request) =
                        if let Ok(envelope) =
                            serde_json::from_slice::<InferPayloadEnvelope<InferenceRequest>>(
                                body.as_ref(),
                            )
                        {
                            let (envelope_rag, envelope_request) = envelope.into_parts();
                            let rag_options = match validate_infer_rag_options(envelope_rag)
                            {
                                Ok(options) => options,
                                Err(RagAugmentError::BadRequest(error)) => {
                                    return Ok::<_, warp::Rejection>(
                                        reply_into_response(warp::reply::with_status(
                                            warp::reply::json(
                                                &serde_json::json!({ "error": error }),
                                            ),
                                            StatusCode::BAD_REQUEST,
                                        )),
                                    );
                                }
                                Err(RagAugmentError::Internal(error)) => {
                                    return Ok::<_, warp::Rejection>(
                                        reply_into_response(warp::reply::with_status(
                                            warp::reply::json(
                                                &serde_json::json!({ "error": error }),
                                            ),
                                            StatusCode::INTERNAL_SERVER_ERROR,
                                        )),
                                    );
                                }
                            };
                            (false, rag_options, envelope_request)
                        } else {
                            let payload: serde_json::Value =
                                match serde_json::from_slice(body.as_ref()) {
                                    Ok(payload) => payload,
                                    Err(error) => {
                                        log::warn!(
                                            "Infer payload rejected (invalid JSON): model_id={} framework={} error={}",
                                            model_id,
                                            model_framework,
                                            error
                                        );
                                        return Ok::<_, warp::Rejection>(
                                            reply_into_response(warp::reply::with_status(
                                                warp::reply::json(&serde_json::json!({
                                                    "error": format!("Invalid infer payload: {}", error)
                                                })),
                                                StatusCode::BAD_REQUEST,
                                            )),
                                        );
                                    }
                                };

                            let payload_has_media = payload.get("media").is_some();
                            let rag_options = match parse_infer_rag_options(&payload) {
                                Ok(options) => options,
                                Err(RagAugmentError::BadRequest(error)) => {
                                    return Ok::<_, warp::Rejection>(
                                        reply_into_response(warp::reply::with_status(
                                            warp::reply::json(
                                                &serde_json::json!({ "error": error }),
                                            ),
                                            StatusCode::BAD_REQUEST,
                                        )),
                                    );
                                }
                                Err(RagAugmentError::Internal(error)) => {
                                    return Ok::<_, warp::Rejection>(
                                        reply_into_response(warp::reply::with_status(
                                            warp::reply::json(
                                                &serde_json::json!({ "error": error }),
                                            ),
                                            StatusCode::INTERNAL_SERVER_ERROR,
                                        )),
                                    );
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
                                    let status = if parse_error.is_internal() {
                                        log::error!(
                                            "Infer payload preprocessing failed: model_id={} framework={} has_media={} error={}",
                                            model_id,
                                            model_framework,
                                            payload_has_media,
                                            error_message
                                        );
                                        StatusCode::INTERNAL_SERVER_ERROR
                                    } else {
                                        log::warn!(
                                            "Infer payload rejected: model_id={} framework={} has_media={} error={}",
                                            model_id,
                                            model_framework,
                                            payload_has_media,
                                            error_message
                                        );
                                        StatusCode::BAD_REQUEST
                                    };
                                    let client_error = if status
                                        == StatusCode::INTERNAL_SERVER_ERROR
                                    {
                                        "Failed to preprocess infer payload".to_string()
                                    } else {
                                        error_message
                                    };
                                    return Ok::<_, warp::Rejection>(
                                        reply_into_response(warp::reply::with_status(
                                            warp::reply::json(&serde_json::json!({
                                                "error": client_error
                                            })),
                                            status,
                                        )),
                                    );
                                }
                            };

                            (payload_has_media, rag_options, request)
                        };
                    if payload_has_media {
                        if let Some(model_info) = pool.model_info() {
                            if let Err(error) = validate_inference_request_against_model_info(
                                &request,
                                &model_info,
                            ) {
                                return Ok::<_, warp::Rejection>(reply_into_response(warp::reply::with_status(
                                    warp::reply::json(
                                        &serde_json::json!({ "error": format!("Media tensor validation failed: {}", error) }),
                                    ),
                                    StatusCode::BAD_REQUEST,
                                )));
                            }
                        }
                    }
                    if let Some(rag_options) = rag_options {
                        match rag
                            .augment_inference_request(&mut request, &rag_options)
                            .await
                        {
                            Ok(chunks_used) => {
                                if chunks_used > 0 {
                                    log::debug!(
                                        "Applied RAG context: model_id={} workspace_id={} chunks_used={}",
                                        model_id,
                                        rag_options.workspace_id,
                                        chunks_used
                                    );
                                }
                            }
                            Err(RagAugmentError::BadRequest(error)) => {
                                return Ok::<_, warp::Rejection>(reply_into_response(warp::reply::with_status(
                                    warp::reply::json(
                                        &serde_json::json!({ "error": error }),
                                    ),
                                    StatusCode::BAD_REQUEST,
                                )));
                            }
                            Err(RagAugmentError::Internal(error)) => {
                                return Ok::<_, warp::Rejection>(reply_into_response(warp::reply::with_status(
                                    warp::reply::json(
                                        &serde_json::json!({ "error": error }),
                                    ),
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                )));
                            }
                        }
                    }
                    request.session_id = caller.scope_session_id(request.session_id.as_deref());
                    let request_id = request
                        .metadata
                        .as_ref()
                        .and_then(|metadata| metadata.request_id.as_deref())
                        .unwrap_or("-");
                    let request_id_for_log =
                        redact_identifier_for_logs(request_id, log_sensitive_ids);
                    let scheduler_priority = inference
                        .priority_for_request(&caller, &request, RequestLoad::of_request(&request, false));
                    let force_cpu = request
                        .metadata
                        .as_ref()
                        .and_then(|metadata| metadata.force_cpu)
                        .unwrap_or(false);
                    let infer_result = inference
                        .infer(model_id, request, scheduler_priority, force_cpu)
                        .await;

                    match infer_result {
                        Ok(output) => Ok::<_, warp::Rejection>(reply_into_response(warp::reply::with_status(
                            warp::reply::json(&output),
                            StatusCode::OK,
                        ))),
                        Err(e) => {
                            let status = status_code_for_engine_error(&e);
                            if status == StatusCode::INTERNAL_SERVER_ERROR {
                                log::error!(
                                    "Infer execution failed: model_id={} framework={} request_id={} status={} error={}",
                                    model_id,
                                    model_framework,
                                    request_id_for_log,
                                    status.as_u16(),
                                    e
                                );
                            } else {
                                log::warn!(
                                    "Infer execution rejected: model_id={} framework={} request_id={} status={} error={}",
                                    model_id,
                                    model_framework,
                                    request_id_for_log,
                                    status.as_u16(),
                                    e
                                );
                            }
                            Ok(with_retry_after(
                                reply_into_response(warp::reply::with_status(
                                    warp::reply::json(&serde_json::json!({ "error": e.to_string() })),
                                    status,
                                )),
                                &e,
                            ))
                        }
                    }
                }
                None => {
                    log::warn!("Infer request received for unknown model_id={}", model_id);
                    Ok(reply_into_response(warp::reply::with_status(
                        warp::reply::json(
                            &serde_json::json!({ "error": format!("Model {} not found", model_id) }),
                        ),
                        StatusCode::NOT_FOUND,
                    )))
                }
            }
            }
            .await;
            reply.map(reply_into_response)
        }
    });

    infer_route.map(reply_into_response).boxed()
}
