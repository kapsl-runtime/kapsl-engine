//! From inputs to inference requests: tokenizing text, the token
//! limits, and the integer tensors of one request per input.

use crate::openai::embeddings::{
    AuxiliaryInputKind, EmbeddingModelContract, TokenizerCache, MAX_TOKENS_PER_INPUT,
    MAX_TOKENS_PER_REQUEST,
};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, NamedTensor, RequestMetadata, TensorDtype,
};
use rand::rngs::OsRng;
use rand::RngCore;
use std::path::Path;

pub(super) struct PreparedInputs {
    pub(super) token_ids: Vec<Vec<u32>>,
    pub(super) pad_token_id: Option<u32>,
    pub(super) tokenizer_max_length: Option<usize>,
}

pub(super) fn tokenize_text_inputs(
    cache: &TokenizerCache,
    model_path: &Path,
    texts: Vec<String>,
) -> Result<PreparedInputs, String> {
    let tokenizer = cache.load(model_path)?;
    let token_ids = texts
        .iter()
        .enumerate()
        .map(|(index, text)| {
            tokenizer
                .tokenizer
                .encode(text.as_str(), true)
                .map_err(|error| format!("Failed to tokenize input[{index}]: {error}"))
                .and_then(|encoding| {
                    let ids = encoding.get_ids().to_vec();
                    if ids.is_empty() {
                        Err(format!("input[{index}] produced no tokens"))
                    } else {
                        Ok(ids)
                    }
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PreparedInputs {
        token_ids,
        pad_token_id: tokenizer.pad_token_id,
        tokenizer_max_length: tokenizer.max_length,
    })
}

pub(super) fn validate_token_limits(
    inputs: &[Vec<u32>],
    tokenizer_max_length: Option<usize>,
    fixed_sequence_length: Option<usize>,
) -> Result<u64, String> {
    let per_input_limit = [
        Some(MAX_TOKENS_PER_INPUT),
        tokenizer_max_length,
        fixed_sequence_length,
    ]
    .into_iter()
    .flatten()
    .min()
    .expect("the API limit is always present");

    let mut total = 0usize;
    for (index, tokens) in inputs.iter().enumerate() {
        if tokens.is_empty() {
            return Err(format!("input[{index}] must contain at least one token ID"));
        }
        if tokens.len() > per_input_limit {
            return Err(format!(
                "input[{index}] contains {} tokens; this model accepts at most {per_input_limit}",
                tokens.len()
            ));
        }
        total = total
            .checked_add(tokens.len())
            .ok_or_else(|| "input token count overflow".to_string())?;
    }
    if total > MAX_TOKENS_PER_REQUEST {
        return Err(format!(
            "input contains {total} tokens in total; at most {MAX_TOKENS_PER_REQUEST} are supported"
        ));
    }
    Ok(total as u64)
}

pub(super) fn build_inference_requests(
    inputs: Vec<Vec<u32>>,
    pad_token_id: Option<u32>,
    contract: &EmbeddingModelContract,
    session_id: Option<&str>,
) -> Result<Vec<InferenceRequest>, String> {
    inputs
        .into_iter()
        .enumerate()
        .map(|(index, token_ids)| {
            let actual_length = token_ids.len();
            let target_length = contract.fixed_sequence_length.unwrap_or(actual_length);
            let mut padded_ids = token_ids;
            if target_length > actual_length {
                if !contract
                    .auxiliary_inputs
                    .iter()
                    .any(|input| matches!(input.kind, AuxiliaryInputKind::AttentionMask))
                {
                    return Err(format!(
                        "input[{index}] requires padding to the model's fixed sequence length, but the model exposes no attention_mask input"
                    ));
                }
                let pad_token_id = pad_token_id.ok_or_else(|| {
                    format!(
                        "input[{index}] has {actual_length} tokens but the model requires {target_length}; its tokenizer does not define a padding token"
                    )
                })?;
                padded_ids.resize(target_length, pad_token_id);
            }

            let shape = vec![1, target_length as i64];
            let input = integer_packet(shape.clone(), contract.input_dtype, &padded_ids)?;
            let mut request = InferenceRequest::new(input).with_metadata(RequestMetadata {
                request_id: Some(embedding_request_id()),
                ..RequestMetadata::default()
            });
            if let Some(session_id) = session_id {
                request.session_id = Some(session_id.to_string());
            }

            for auxiliary in &contract.auxiliary_inputs {
                let values = match auxiliary.kind {
                    AuxiliaryInputKind::AttentionMask => (0..target_length)
                        .map(|position| u32::from(position < actual_length))
                        .collect(),
                    AuxiliaryInputKind::TokenTypeIds => vec![0; target_length],
                    AuxiliaryInputKind::PositionIds => (0..target_length)
                        .map(|position| {
                            if position < actual_length {
                                position as u32
                            } else {
                                0
                            }
                        })
                        .collect(),
                };
                request.additional_inputs.push(NamedTensor {
                    name: auxiliary.name.clone(),
                    tensor: integer_packet(shape.clone(), auxiliary.dtype, &values)?,
                });
            }
            Ok(request)
        })
        .collect()
}

pub(super) fn integer_packet(
    shape: Vec<i64>,
    dtype: TensorDtype,
    values: &[u32],
) -> Result<BinaryTensorPacket, String> {
    let mut data = Vec::with_capacity(values.len().saturating_mul(dtype.size_bytes()));
    match dtype {
        TensorDtype::Int64 => {
            for value in values {
                data.extend_from_slice(&i64::from(*value).to_ne_bytes());
            }
        }
        TensorDtype::Int32 => {
            for value in values {
                let value = i32::try_from(*value).map_err(|_| {
                    format!("token ID {value} does not fit the model's int32 input dtype")
                })?;
                data.extend_from_slice(&value.to_ne_bytes());
            }
        }
        _ => return Err(format!("Unsupported embedding input dtype {dtype}")),
    }
    BinaryTensorPacket::new(shape, dtype, data)
        .map_err(|error| format!("Failed to build embedding input tensor: {error}"))
}

pub(super) fn embedding_request_id() -> String {
    let mut bytes = [0u8; 12];
    OsRng.fill_bytes(&mut bytes);
    format!("embd_{}", URL_SAFE_NO_PAD.encode(bytes))
}
