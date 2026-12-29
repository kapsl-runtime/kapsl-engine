//! OpenAI-compatible HTTP surface.
//!
//! These routes exist so an existing OpenAI client can be pointed at a Kapsl
//! runtime by changing its base URL and nothing else. Every request ends up on
//! the same `ReplicaPool` paths as `/api/models/:id/infer`, with the same
//! admission, runtime-pressure shedding, and cancellation behaviour. Managed
//! vLLM may use a typed byte-relay path after those policies have run; other
//! engines retain the tensor translation path.

use crate::reply::{idle_reload_status_and_reason, reply_into_response};
use kapsl_auth::AuthService;
use kapsl_core::ModelInfo;
use kapsl_engine_core::runtime::model::{IdleReloadError, ModelManager};
use kapsl_engine_core::runtime::serving::InferenceService;
use std::sync::Arc;
use warp::Filter;

mod chat;
mod embeddings;
mod rerank;
mod responses;
pub(crate) mod types;

use types::{openai_error, openai_error_with_code};

/// A client's explicit queue choice on the OpenAI routes: `latency` (or `0`)
/// asks for the latency-critical queue, `throughput` (or `1`) for the
/// throughput queue. Anyone may ask for throughput; `latency` counts only
/// for a caller whose credential allows it (an admin, or an API key with the
/// `priority:latency` scope). Otherwise the engine decides from the request's
/// deadline, streaming, item count and generation length
/// (`kapsl_engine_core::runtime::serving::request_priority`).
pub(crate) const PRIORITY_HEADER: &str = "x-kapsl-priority";

pub(crate) fn priority_header(
) -> impl Filter<Extract = (Option<String>,), Error = warp::Rejection> + Clone {
    warp::header::optional::<String>(PRIORITY_HEADER)
}

/// The explicit priority in an `x-kapsl-priority` value, in the engine-api
/// convention (0 = latency-critical, 1 = throughput); `None` when absent.
pub(crate) fn parse_priority_header(value: Option<&str>) -> Result<Option<u8>, String> {
    let Some(value) = value.map(str::trim) else {
        return Ok(None);
    };
    match value.to_ascii_lowercase().as_str() {
        "latency" | "latency-critical" | "0" => Ok(Some(0)),
        "throughput" | "1" => Ok(Some(1)),
        _ => Err(format!(
            "{PRIORITY_HEADER} must be `latency` or `throughput`, got `{value}`"
        )),
    }
}

pub(crate) struct OpenAiRoutesConfig {
    pub(crate) models: Arc<ModelManager>,
    pub(crate) inference: Arc<InferenceService>,
    /// Authorizes the inference routes' callers.
    pub(crate) auth: AuthService,
}

/// A model that takes inference requests: it has a live pool, it was stopped
/// for being idle and the next request reloads it, or it is stopped for a
/// higher priority weight and its requests are told to retry.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedModel {
    pub(crate) id: u32,
    /// The name echoed back to the client, so `model` in the response matches
    /// what `/v1/models` advertises rather than whatever alias was sent.
    pub(crate) name: String,
}

/// Resolve the OpenAI `model` field to a loaded model.
///
/// OpenAI clients address models by name; the runtime addresses them by a u32
/// id. Accepted forms, in order: the exact advertised name, `name:version`,
/// and a bare numeric id (which is what `/api/models/:id/infer` takes, and is
/// convenient when scripting against both surfaces).
pub(crate) fn resolve_model(
    models: &ModelManager,
    requested: &str,
) -> Result<ResolvedModel, String> {
    let served = served_models(models);
    resolve_model_from(&served, requested)
}

/// The models that are registered and take requests: backed by a live pool,
/// stopped for being idle with reload on request, or stopped for a higher
/// priority weight until there is room again. Anything else is not
/// addressable and not advertised.
fn served_models(models: &ModelManager) -> Vec<ModelInfo> {
    models
        .registry()
        .list()
        .into_iter()
        .filter(|model| models.can_serve(model.id))
        .collect()
}

/// Reload the resolved model first when the idle unloader stopped it. `Err`
/// is the response to send when that reload fails. A model that is simply
/// not loaded is left to each route's existing handling.
async fn ensure_model_loaded(
    inference: &InferenceService,
    model: &ResolvedModel,
) -> Result<(), warp::reply::Response> {
    match inference.ensure_loaded(model.id).await {
        Ok(()) | Err(IdleReloadError::NotLoaded) => Ok(()),
        Err(error) => Err(model_not_ready(&model.name, &error)),
    }
}

/// The answer for a model that is stopped, with the reason the Kapsl routes
/// give as its `code`.
fn model_not_ready(model_name: &str, error: &IdleReloadError) -> warp::reply::Response {
    use warp::http::{header::RETRY_AFTER, HeaderValue};

    let (status, reason) = idle_reload_status_and_reason(error);
    let mut response = openai_error_with_code(
        status,
        format!("The model '{model_name}' is not ready: {error}"),
        "server_error",
        Some(reason),
    );
    if let Some(seconds) = error.retry_after_seconds() {
        response
            .headers_mut()
            .insert(RETRY_AFTER, HeaderValue::from(seconds));
    }
    response
}

fn resolve_model_from(served: &[ModelInfo], requested: &str) -> Result<ResolvedModel, String> {
    let requested = requested.trim();
    if requested.is_empty() {
        return Err("model is required".to_string());
    }

    // Primary replicas first: replicas share a name, and the primary is the
    // one whose id the rest of the API treats as canonical.
    let by_preference = |a: &ModelInfo, b: &ModelInfo| {
        let primary = |model: &ModelInfo| model.id == model.base_model_id;
        primary(b).cmp(&primary(a)).then(a.id.cmp(&b.id))
    };

    let pick = |mut candidates: Vec<ModelInfo>| -> Option<ResolvedModel> {
        candidates.sort_by(by_preference);
        candidates.into_iter().next().map(|model| ResolvedModel {
            id: model.id,
            name: model.name,
        })
    };

    let by_name: Vec<ModelInfo> = served
        .iter()
        .filter(|model| model.name.eq_ignore_ascii_case(requested))
        .cloned()
        .collect();
    if let Some(resolved) = pick(by_name) {
        return Ok(resolved);
    }

    if let Some((name, version)) = requested.rsplit_once(':') {
        let by_name_version: Vec<ModelInfo> = served
            .iter()
            .filter(|model| {
                model.name.eq_ignore_ascii_case(name) && model.version.eq_ignore_ascii_case(version)
            })
            .cloned()
            .collect();
        if let Some(resolved) = pick(by_name_version) {
            return Ok(resolved);
        }
    }

    if let Ok(id) = requested.parse::<u32>() {
        if let Some(model) = served.iter().find(|model| model.id == id) {
            return Ok(ResolvedModel {
                id: model.id,
                name: model.name.clone(),
            });
        }
    }

    // Name the alternatives: a bare "not found" leaves the caller guessing at
    // a string they cannot see from the client side.
    let mut available: Vec<String> = served.iter().map(|model| model.name.clone()).collect();
    available.sort();
    available.dedup();
    if available.is_empty() {
        return Err(format!(
            "The model '{requested}' does not exist: no models are currently loaded"
        ));
    }
    Err(format!(
        "The model '{requested}' does not exist. Available models: {}",
        available.join(", ")
    ))
}

fn model_object(model: &ModelInfo) -> serde_json::Value {
    serde_json::json!({
        "id": model.name,
        "object": "model",
        "created": model.loaded_at,
        "owned_by": "kapsl",
    })
}

pub(crate) fn build_openai_routes(
    config: OpenAiRoutesConfig,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let OpenAiRoutesConfig {
        models,
        inference,
        auth,
    } = config;

    // GET /v1/models
    let models_for_list = models.clone();
    let list_models = warp::path!("v1" / "models").and(warp::get()).map(move || {
        let mut served = served_models(&models_for_list);
        // Only advertise primaries: replicas duplicate the name and are an
        // internal scaling detail.
        served.retain(|model| model.id == model.base_model_id);
        served.sort_by(|a, b| a.name.cmp(&b.name));
        let data: Vec<serde_json::Value> = served.iter().map(model_object).collect();
        reply_into_response(warp::reply::json(&serde_json::json!({
            "object": "list",
            "data": data,
        })))
    });

    // GET /v1/models/:model
    let models_for_get = models.clone();
    let get_model =
        warp::path!("v1" / "models" / String)
            .and(warp::get())
            .map(
                move |requested: String| match resolve_model(&models_for_get, &requested) {
                    Ok(resolved) => match models_for_get.registry().get(resolved.id) {
                        Some(model) => {
                            reply_into_response(warp::reply::json(&model_object(&model)))
                        }
                        None => openai_error(
                            warp::http::StatusCode::NOT_FOUND,
                            format!("The model '{requested}' does not exist"),
                            "invalid_request_error",
                        ),
                    },
                    Err(message) => openai_error(
                        warp::http::StatusCode::NOT_FOUND,
                        message,
                        "invalid_request_error",
                    ),
                },
            );

    let chat_completions = chat::build_chat_completions_route(chat::ChatCompletionsConfig {
        models: models.clone(),
        inference: inference.clone(),
        auth: auth.clone(),
    });
    let embeddings = embeddings::build_embeddings_route(embeddings::EmbeddingsConfig {
        models: models.clone(),
        inference: inference.clone(),
        auth: auth.clone(),
    });
    let rerank = rerank::build_rerank_route(rerank::RerankConfig {
        models: models.clone(),
        inference: inference.clone(),
        auth: auth.clone(),
    });
    let responses = responses::build_responses_route(responses::ResponsesConfig {
        models,
        inference,
        auth,
    });

    list_models
        .or(get_model)
        .unify()
        .or(chat_completions)
        .unify()
        .or(embeddings)
        .unify()
        .or(rerank)
        .unify()
        .or(responses)
        .unify()
        .map(reply_into_response)
        .boxed()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priority_header_values() {
        assert_eq!(parse_priority_header(None), Ok(None));
        assert_eq!(parse_priority_header(Some("latency")), Ok(Some(0)));
        assert_eq!(
            parse_priority_header(Some(" Latency-Critical ")),
            Ok(Some(0))
        );
        assert_eq!(parse_priority_header(Some("0")), Ok(Some(0)));
        assert_eq!(parse_priority_header(Some("THROUGHPUT")), Ok(Some(1)));
        assert_eq!(parse_priority_header(Some("1")), Ok(Some(1)));
        let error = parse_priority_header(Some("urgent")).unwrap_err();
        assert!(error.contains("x-kapsl-priority"), "{error}");
        assert!(parse_priority_header(Some("2")).is_err());
        assert!(parse_priority_header(Some("")).is_err());
    }

    #[tokio::test]
    async fn a_model_stopped_for_another_is_refused_with_its_reason() {
        let error = IdleReloadError::Preempted {
            message: "model 1 was stopped to make room for model 2".to_string(),
        };
        let response = model_not_ready("chat", &error);
        assert_eq!(
            response.status(),
            warp::http::StatusCode::SERVICE_UNAVAILABLE
        );
        assert!(response.headers().contains_key("retry-after"));
        let body = warp::hyper::body::to_bytes(response.into_body())
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["code"], "model_preempted");
        assert_eq!(body["error"]["type"], "server_error");
    }

    fn model(id: u32, name: &str, version: &str) -> ModelInfo {
        ModelInfo::new(
            id,
            name.to_string(),
            version.to_string(),
            "gguf".to_string(),
            "CPU".to_string(),
            "none".to_string(),
            format!("/models/{name}.aimod"),
        )
    }

    fn replica(id: u32, base_model_id: u32, name: &str) -> ModelInfo {
        ModelInfo::new_replica(
            id,
            id - base_model_id,
            base_model_id,
            name.to_string(),
            "1".to_string(),
            "gguf".to_string(),
            "CPU".to_string(),
            "none".to_string(),
            format!("/models/{name}.aimod"),
        )
    }

    #[test]
    fn resolves_by_advertised_name() {
        let served = vec![model(7, "qwen2.5-7b-instruct", "1")];
        let resolved = resolve_model_from(&served, "qwen2.5-7b-instruct").expect("should resolve");
        assert_eq!(resolved.id, 7);
        assert_eq!(resolved.name, "qwen2.5-7b-instruct");
    }

    #[test]
    fn resolves_case_insensitively_and_ignores_surrounding_space() {
        let served = vec![model(7, "Qwen2.5-7B-Instruct", "1")];
        assert_eq!(
            resolve_model_from(&served, "  qwen2.5-7b-instruct ")
                .expect("should resolve")
                .id,
            7
        );
    }

    #[test]
    fn resolves_name_and_version() {
        let served = vec![model(1, "gemma", "2"), model(2, "gemma", "3")];
        assert_eq!(
            resolve_model_from(&served, "gemma:3")
                .expect("should resolve")
                .id,
            2
        );
    }

    #[test]
    fn resolves_a_bare_numeric_id() {
        let served = vec![model(42, "gemma", "3")];
        let resolved = resolve_model_from(&served, "42").expect("should resolve");
        assert_eq!(resolved.id, 42);
        // The advertised name is echoed back, not the numeric alias.
        assert_eq!(resolved.name, "gemma");
    }

    #[test]
    fn prefers_the_primary_over_its_replicas() {
        // Replicas share a name; the primary is the canonical id.
        let served = vec![replica(9, 3, "gemma"), model(3, "gemma", "1")];
        assert_eq!(
            resolve_model_from(&served, "gemma")
                .expect("should resolve")
                .id,
            3
        );
    }

    #[test]
    fn a_name_matching_nothing_lists_the_alternatives() {
        let served = vec![model(1, "gemma", "1"), model(2, "qwen", "1")];
        let error = resolve_model_from(&served, "gpt-4o").expect_err("should not resolve");
        assert!(error.contains("gpt-4o"), "{error}");
        assert!(error.contains("gemma") && error.contains("qwen"), "{error}");
    }

    #[test]
    fn an_empty_runtime_says_so_rather_than_listing_nothing() {
        let error = resolve_model_from(&[], "gemma").expect_err("should not resolve");
        assert!(error.contains("no models are currently loaded"), "{error}");
    }

    #[test]
    fn an_empty_model_field_is_rejected() {
        let served = vec![model(1, "gemma", "1")];
        assert!(resolve_model_from(&served, "   ").is_err());
    }
}
