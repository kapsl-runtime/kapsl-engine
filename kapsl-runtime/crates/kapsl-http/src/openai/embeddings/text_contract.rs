//! Models that take text and tokenize it themselves (GGUF): one engine
//! call embeds every input of a request.

use crate::openai::embeddings::{
    apply_dimensions, decode_embedding_output, embedding_inference_error, embedding_request_id,
    embeddings_response, integer_packet, EmbeddingEncoding, ParsedEmbeddingInput,
    MAX_TOKENS_PER_INPUT, MAX_TOKENS_PER_REQUEST,
};
use crate::openai::types::openai_error;
use crate::openai::ResolvedModel;
use kapsl_auth::ApiCaller;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineModelInfo, InferenceRequest, NamedTensor, RequestMetadata,
    TensorDtype,
};
use kapsl_engine_core::runtime::serving::{InferenceService, RequestLoad};
use std::str::FromStr;
use std::sync::Arc;

/// Whether the engine takes UTF-8 text and tokenizes it itself, as GGUF
/// pooled embedding models do with their embedded vocabulary, instead of
/// `input_ids` from a package tokenizer.
pub(super) fn is_text_input_contract(info: &EngineModelInfo) -> bool {
    info.input_names.first().is_some_and(|name| name == "text")
        && info
            .input_dtypes
            .first()
            .and_then(|dtype| TensorDtype::from_str(dtype).ok())
            == Some(TensorDtype::Utf8)
}

/// One input tensor per OpenAI input item, and the exact prompt-token count
/// when the client sent token IDs. Text is tokenized inside the engine, which
/// does not report per-request token counts, so text inputs count as zero.
pub(super) fn text_contract_inputs(
    parsed: ParsedEmbeddingInput,
) -> Result<(Vec<BinaryTensorPacket>, usize), String> {
    match parsed {
        ParsedEmbeddingInput::Text(texts) => texts
            .into_iter()
            .map(|text| {
                BinaryTensorPacket::new(
                    vec![text.len() as i64],
                    TensorDtype::Utf8,
                    text.into_bytes(),
                )
                .map_err(|error| format!("Failed to build embedding input tensor: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|inputs| (inputs, 0)),
        ParsedEmbeddingInput::Tokens(token_arrays) => {
            let mut total = 0usize;
            let mut inputs = Vec::with_capacity(token_arrays.len());
            for (index, token_ids) in token_arrays.iter().enumerate() {
                if token_ids.len() > MAX_TOKENS_PER_INPUT {
                    return Err(format!(
                        "input[{index}] has {} tokens; at most {MAX_TOKENS_PER_INPUT} are supported",
                        token_ids.len()
                    ));
                }
                total = total.saturating_add(token_ids.len());
                inputs.push(integer_packet(
                    vec![token_ids.len() as i64],
                    TensorDtype::Int32,
                    token_ids,
                )?);
            }
            if total > MAX_TOKENS_PER_REQUEST {
                return Err(format!(
                    "request has {total} tokens; at most {MAX_TOKENS_PER_REQUEST} are supported"
                ));
            }
            Ok((inputs, total))
        }
    }
}

/// Embed every input of one request in a single engine call (the engine
/// batches them internally) for a model that takes text directly.
pub(super) async fn embed_with_text_contract(
    parsed: ParsedEmbeddingInput,
    info: &EngineModelInfo,
    dimensions: Option<usize>,
    encoding: EmbeddingEncoding,
    session_id: Option<String>,
    explicit_priority: Option<u8>,
    caller: &ApiCaller,
    resolved: &ResolvedModel,
    inference: &Arc<InferenceService>,
) -> warp::reply::Response {
    use warp::http::StatusCode;

    let native = info
        .output_shapes
        .first()
        .and_then(|shape| shape.last())
        .copied()
        .filter(|dimension| *dimension > 0)
        .map(|dimension| dimension as usize);
    if let (Some(requested), Some(native)) = (dimensions, native) {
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

    let count = parsed.len();
    let (inputs, prompt_tokens) = match text_contract_inputs(parsed) {
        Ok(prepared) => prepared,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    };
    let mut inputs = inputs.into_iter();
    let first = inputs.next().expect("parsed input has at least one item");
    let mut request = InferenceRequest::new(first).with_metadata(RequestMetadata {
        request_id: Some(embedding_request_id()),
        priority: explicit_priority,
        ..RequestMetadata::default()
    });
    request.session_id = session_id;
    request.additional_inputs = inputs
        .enumerate()
        .map(|(index, tensor)| NamedTensor {
            name: format!("text.{}", index + 1),
            tensor,
        })
        .collect();

    let priority = inference.priority_for_request(caller, &request, RequestLoad::items(count));
    let output = match inference.infer(resolved.id, request, priority, false).await {
        Ok(output) => output,
        Err(error) => return embedding_inference_error(resolved.id, &error),
    };
    let mut embeddings = match decode_embedding_output(output, count) {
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
    for embedding in &mut embeddings {
        if let Err(message) = apply_dimensions(embedding, dimensions) {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    }
    embeddings_response(&resolved.name, &embeddings, encoding, prompt_tokens as u64)
}
