//! Text and token `POST /v1/embeddings` compatibility.
//!
//! Kapsl's ONNX embedding backend already owns forward execution, masked-mean
//! pooling, and normalization. This adapter supplies the missing protocol edge:
//! OpenAI input parsing, package tokenizer lookup, integer tensor construction,
//! exact token accounting, and float/base64 response encoding.
//!
//! GGUF embedding models report a text input contract instead: they take one
//! UTF-8 tensor per input (or token IDs in the model's vocabulary), tokenize
//! with their embedded vocabulary, and embed all inputs of a request in one
//! call. Their usage counts only token-ID inputs.

use crate::auth::reader_caller;
use crate::openai::types::openai_error;
use crate::openai::{ensure_model_loaded, parse_priority_header, priority_header, resolve_model};
use crate::reply::{reply_into_response, status_code_for_engine_error, with_retry_after};
use kapsl_auth::{ApiCaller, AuthService};
use kapsl_core::ModelInfo;
use kapsl_engine_api::{EngineError, RequestMetadata};
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_engine_core::runtime::serving::{InferenceService, RequestLoad};
use kapsl_scheduler::ReplicaScheduler;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;
use warp::Filter;

mod contract;
mod input;
mod output;
mod requests;
mod text_contract;
mod tokenizer;
use contract::*;
use input::*;
use output::*;
use requests::*;
use text_contract::*;
use tokenizer::*;

const MAX_INPUTS: usize = 2_048;
const MAX_TOKENS_PER_INPUT: usize = 8_192;
const MAX_TOKENS_PER_REQUEST: usize = 300_000;

pub(crate) struct EmbeddingsConfig {
    pub(crate) models: Arc<ModelManager>,
    pub(crate) inference: Arc<InferenceService>,
    /// Authorizes the route's callers.
    pub(crate) auth: AuthService,
}

pub(crate) fn build_embeddings_route(
    config: EmbeddingsConfig,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let EmbeddingsConfig {
        models,
        inference,
        auth,
    } = config;
    let tokenizer_cache = Arc::new(TokenizerCache::default());

    warp::path!("v1" / "embeddings")
        .and(warp::post())
        .and(reader_caller(auth))
        .and(warp::body::bytes())
        .and(warp::header::optional::<String>("x-kapsl-session"))
        .and(priority_header())
        .and_then(
            move |caller: ApiCaller,
                  body: warp::hyper::body::Bytes,
                  session_header: Option<String>,
                  priority_header: Option<String>| {
                let models = models.clone();
                let inference = inference.clone();
                let tokenizer_cache = tokenizer_cache.clone();
                async move {
                    Ok::<_, warp::Rejection>(
                        handle_embeddings(
                            body,
                            session_header,
                            priority_header,
                            caller,
                            &models,
                            &inference,
                            &tokenizer_cache,
                        )
                        .await,
                    )
                }
            },
        )
        .map(reply_into_response)
        .boxed()
}

#[derive(Debug, Deserialize)]
struct CreateEmbeddingRequest {
    model: String,
    #[serde(default)]
    input: serde_json::Value,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    user: Option<String>,
}

fn supports_embeddings(model: &ModelInfo) -> bool {
    model
        .task
        .as_deref()
        .is_some_and(|task| task.eq_ignore_ascii_case("embed"))
        || (model.task.is_none()
            && model
                .model_type
                .as_deref()
                .is_some_and(|kind| kind.eq_ignore_ascii_case("embedding")))
}

async fn handle_embeddings(
    body: warp::hyper::body::Bytes,
    session_header: Option<String>,
    priority_header: Option<String>,
    caller: ApiCaller,
    models: &Arc<ModelManager>,
    inference: &Arc<InferenceService>,
    tokenizer_cache: &Arc<TokenizerCache>,
) -> warp::reply::Response {
    use warp::http::StatusCode;

    let explicit_priority = match parse_priority_header(priority_header.as_deref()) {
        Ok(priority) => priority,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    };

    let embedding_request: CreateEmbeddingRequest = match serde_json::from_slice(body.as_ref()) {
        Ok(request) => request,
        Err(error) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("Invalid embeddings payload: {error}"),
                "invalid_request_error",
            );
        }
    };
    let encoding = match EmbeddingEncoding::parse(embedding_request.encoding_format.as_deref()) {
        Ok(encoding) => encoding,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    };
    if embedding_request.dimensions == Some(0) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "dimensions must be at least 1",
            "invalid_request_error",
        );
    }
    let parsed_input = match ParsedEmbeddingInput::parse(&embedding_request.input) {
        Ok(input) => input,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    };

    let resolved = match resolve_model(models, &embedding_request.model) {
        Ok(resolved) => resolved,
        Err(message) => {
            return openai_error(StatusCode::NOT_FOUND, message, "invalid_request_error");
        }
    };
    let Some(model) = models.registry().get(resolved.id) else {
        return openai_error(
            StatusCode::NOT_FOUND,
            format!("The model '{}' does not exist", embedding_request.model),
            "invalid_request_error",
        );
    };
    if !supports_embeddings(&model) {
        let task = model.task.as_deref().unwrap_or("unspecified");
        return openai_error(
            StatusCode::BAD_REQUEST,
            format!(
                "The model '{}' cannot serve embeddings (task={task}); load an ONNX or GGUF model packaged with task=embed",
                resolved.name
            ),
            "invalid_request_error",
        );
    }

    if let Err(response) = ensure_model_loaded(inference, &resolved).await {
        return response;
    }
    let Some(pool) = models.pool(resolved.id) else {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("The model '{}' is not currently loaded", resolved.name),
            "server_error",
        );
    };
    let Some(engine_info) = pool.model_info() else {
        return openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!(
                "The embedding model '{}' did not report its tensor contract",
                resolved.name
            ),
            "server_error",
        );
    };
    if is_text_input_contract(&engine_info) {
        let session_id =
            embedding_session_id(session_header, embedding_request.user.as_deref(), &caller);
        return embed_with_text_contract(
            parsed_input,
            &engine_info,
            embedding_request.dimensions,
            encoding,
            session_id,
            explicit_priority,
            &caller,
            &resolved,
            inference,
        )
        .await;
    }
    let contract = match EmbeddingModelContract::from_engine_info(&engine_info) {
        Ok(contract) => contract,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    };
    if let (Some(requested), Some(native)) = (
        embedding_request.dimensions,
        contract.native_output_dimensions,
    ) {
        if requested > native {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "dimensions={requested} exceeds the model's native embedding size of {native}"
                ),
                "invalid_request_error",
            );
        }
    }

    let prepared = match parsed_input {
        ParsedEmbeddingInput::Tokens(token_ids) => PreparedInputs {
            token_ids,
            pad_token_id: None,
            tokenizer_max_length: None,
        },
        ParsedEmbeddingInput::Text(texts) => {
            let cache = tokenizer_cache.clone();
            let model_path = PathBuf::from(&model.model_path);
            match tokio::task::spawn_blocking(move || {
                tokenize_text_inputs(&cache, &model_path, texts)
            })
            .await
            {
                Ok(Ok(prepared)) => prepared,
                Ok(Err(message)) => {
                    return openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        message,
                        "server_error",
                    );
                }
                Err(error) => {
                    return openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Embedding tokenization task failed: {error}"),
                        "server_error",
                    );
                }
            }
        }
    };
    let prompt_tokens = match validate_token_limits(
        &prepared.token_ids,
        prepared.tokenizer_max_length,
        contract.fixed_sequence_length,
    ) {
        Ok(tokens) => tokens,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    };

    let session_id =
        embedding_session_id(session_header, embedding_request.user.as_deref(), &caller);
    let requests = match build_inference_requests(
        prepared.token_ids,
        prepared.pad_token_id,
        &contract,
        session_id.as_deref(),
    ) {
        Ok(requests) => requests,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    };

    let mut embeddings = Vec::with_capacity(requests.len());
    let load = RequestLoad::items(requests.len());
    for mut request in requests {
        if explicit_priority.is_some() {
            request
                .metadata
                .get_or_insert_with(RequestMetadata::default)
                .priority = explicit_priority;
        }
        let priority = inference.priority_for_request(&caller, &request, load);
        let output = match inference.infer(resolved.id, request, priority, false).await {
            Ok(output) => output,
            Err(error) => return embedding_inference_error(resolved.id, &error),
        };
        let mut rows = match decode_embedding_output(output, 1) {
            Ok(rows) => rows,
            Err(message) => {
                log::error!(
                    "Invalid embedding output: model_id={} error={}",
                    resolved.id,
                    message
                );
                return openai_error(StatusCode::INTERNAL_SERVER_ERROR, message, "server_error");
            }
        };
        let mut vector = rows.pop().expect("one row was validated");
        if let Err(message) = apply_dimensions(&mut vector, embedding_request.dimensions) {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
        embeddings.push(vector);
    }

    embeddings_response(&resolved.name, &embeddings, encoding, prompt_tokens)
}

/// The session id for an embedding request: the `x-kapsl-session` header,
/// else the OpenAI `user` field, scoped to the caller's credential.
fn embedding_session_id(
    session_header: Option<String>,
    user: Option<&str>,
    caller: &ApiCaller,
) -> Option<String> {
    let client_session_id = session_header
        .map(|session| session.trim().to_string())
        .filter(|session| !session.is_empty())
        .or_else(|| {
            user.map(|user| user.trim().to_string())
                .filter(|user| !user.is_empty())
        });
    caller.scope_session_id(client_session_id.as_deref())
}

fn embedding_inference_error(model_id: u32, error: &EngineError) -> warp::reply::Response {
    use warp::http::StatusCode;

    let status = status_code_for_engine_error(error);
    if status == StatusCode::INTERNAL_SERVER_ERROR {
        log::error!(
            "Embedding failed: model_id={} status={} error={}",
            model_id,
            status.as_u16(),
            error
        );
    } else {
        log::warn!(
            "Embedding rejected: model_id={} status={} error={}",
            model_id,
            status.as_u16(),
            error
        );
    }
    let error_type = if status == StatusCode::BAD_REQUEST {
        "invalid_request_error"
    } else {
        "server_error"
    };
    with_retry_after(openai_error(status, error.to_string(), error_type), error)
}

fn embeddings_response(
    model_name: &str,
    embeddings: &[Vec<f32>],
    encoding: EmbeddingEncoding,
    prompt_tokens: u64,
) -> warp::reply::Response {
    let data = embeddings
        .iter()
        .enumerate()
        .map(|(index, embedding)| {
            serde_json::json!({
                "object": "embedding",
                "embedding": encoded_embedding(embedding, encoding),
                "index": index,
            })
        })
        .collect::<Vec<_>>();
    reply_into_response(warp::reply::json(&serde_json::json!({
        "object": "list",
        "data": data,
        "model": model_name,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens,
        },
    })))
}

#[cfg(test)]
mod tests;
