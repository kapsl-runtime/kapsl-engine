//! Translating between engine requests and the server's OpenAI
//! completions API: the request payload, the output packet and the
//! response stream.

use crate::runtime::managed::bridge::{ManagedVllmByteStream, ManagedVllmSseStream};
use crate::runtime::managed::estimate_vllm_tokens;
use crate::runtime::managed::server::ManagedServerProcess;
use crate::runtime::serving::MANAGED_VLLM_CHAT_MARKER;
use futures::{stream, StreamExt};
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, EngineStream, InferenceRequest, OpenAiWireStream, TensorDtype,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Translate a Kapsl inference request into an OpenAI completion or chat
/// request. A chat request arrives as the JSON envelope the OpenAI route
/// builds for managed servers.
pub(super) fn managed_server_request_payload(
    served_model_name: &str,
    request: &InferenceRequest,
    stream: bool,
) -> Result<(String, String), EngineError> {
    if request.input.dtype != TensorDtype::Utf8 {
        return Err(EngineError::invalid_input(format!(
            "a managed server expects a UTF-8 prompt tensor, got {}",
            request.input.dtype
        )));
    }
    let prompt = std::str::from_utf8(&request.input.data)
        .map_err(|error| EngineError::invalid_input(format!("prompt is not UTF-8: {error}")))?;
    let envelope = serde_json::from_str::<serde_json::Value>(prompt).ok();
    let messages = envelope.as_ref().and_then(|value| {
        value
            .get(MANAGED_VLLM_CHAT_MARKER)
            .and_then(serde_json::Value::as_bool)
            .filter(|enabled| *enabled)
            .and_then(|_| value.get("messages"))
            .cloned()
    });
    let chat = messages.is_some();
    let mut payload = match messages {
        Some(messages) => serde_json::json!({
            "model": served_model_name,
            "messages": messages,
            "stream": stream,
        }),
        None => serde_json::json!({
            "model": served_model_name,
            "prompt": prompt,
            "stream": stream,
        }),
    };
    let endpoint_path = if chat {
        if let Some(stop) = envelope
            .as_ref()
            .and_then(|value| value.get("stop"))
            .filter(|stop| !stop.as_array().is_some_and(Vec::is_empty))
        {
            payload["stop"] = stop.clone();
        }
        "/v1/chat/completions"
    } else {
        "/v1/completions"
    };
    let metadata = request.metadata.as_ref();
    payload["max_tokens"] = serde_json::json!(metadata
        .and_then(|value| value.max_new_tokens)
        .unwrap_or(256));
    if let Some(value) = metadata.and_then(|value| value.temperature) {
        payload["temperature"] = serde_json::json!(value);
    }
    if let Some(value) = metadata.and_then(|value| value.top_p) {
        payload["top_p"] = serde_json::json!(value);
    }
    if let Some(value) = metadata.and_then(|value| value.top_k) {
        payload["top_k"] = serde_json::json!(value);
    }
    if let Some(value) = metadata.and_then(|value| value.repetition_penalty) {
        payload["repetition_penalty"] = serde_json::json!(value);
    }
    if let Some(value) = metadata.and_then(|value| value.seed) {
        payload["seed"] = serde_json::json!(value);
    }
    if let Some(value) = metadata.and_then(|value| value.stop_token_ids.as_ref()) {
        payload["stop_token_ids"] = serde_json::json!(value);
    }
    serde_json::to_string(&payload)
        .map(|body| (endpoint_path.to_string(), body))
        .map_err(|error| EngineError::backend(format!("serialize managed server request: {error}")))
}

pub(super) fn managed_server_output_packet(
    name: &str,
    text: String,
) -> Result<BinaryTensorPacket, EngineError> {
    if text.is_empty() {
        return Err(EngineError::backend(format!(
            "managed {name} returned an empty completion"
        )));
    }
    let data = text.into_bytes();
    BinaryTensorPacket::new(vec![1, data.len() as i64], TensorDtype::Utf8, data)
}

pub(super) fn managed_server_completion_text(
    name: &str,
    value: &serde_json::Value,
    chat: bool,
) -> Result<String, EngineError> {
    let choice = value
        .get("choices")
        .and_then(serde_json::Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| EngineError::backend(format!("managed {name} response has no choices")))?;
    let text = if chat {
        choice
            .get("message")
            .and_then(|message| message.get("content"))
            .and_then(serde_json::Value::as_str)
    } else {
        choice.get("text").and_then(serde_json::Value::as_str)
    };
    text.map(str::to_string).ok_or_else(|| {
        EngineError::backend(format!("managed {name} response has no textual completion"))
    })
}

pub(super) fn relay_managed_server_wire_stream(
    upstream: ManagedVllmByteStream,
    process: Arc<ManagedServerProcess>,
    errors: Arc<AtomicU64>,
) -> OpenAiWireStream {
    Box::pin(upstream.map(move |item| {
        item.map_err(|error| {
            errors.fetch_add(1, Ordering::Relaxed);
            process.request_error(error, "wire stream read")
        })
    }))
}

struct ManagedServerTranslatedStream {
    upstream: ManagedVllmSseStream,
    process: Arc<ManagedServerProcess>,
    errors: Arc<AtomicU64>,
    generated_tokens: Arc<AtomicU64>,
    chat: bool,
    terminal: bool,
}

impl ManagedServerTranslatedStream {
    fn fail(
        mut self,
        error: EngineError,
    ) -> Option<(Result<BinaryTensorPacket, EngineError>, Self)> {
        self.errors.fetch_add(1, Ordering::Relaxed);
        self.terminal = true;
        Some((Err(error), self))
    }
}

/// Turn an OpenAI SSE completion stream into Kapsl text packets.
pub(super) fn translate_managed_server_stream(
    upstream: ManagedVllmSseStream,
    process: Arc<ManagedServerProcess>,
    errors: Arc<AtomicU64>,
    generated_tokens: Arc<AtomicU64>,
    chat: bool,
) -> EngineStream {
    let state = ManagedServerTranslatedStream {
        upstream,
        process,
        errors,
        generated_tokens,
        chat,
        terminal: false,
    };
    Box::pin(stream::unfold(state, |mut state| async move {
        if state.terminal {
            return None;
        }
        let name = state.process.name();
        loop {
            let data = match state.upstream.next().await {
                Some(Ok(data)) => data,
                Some(Err(error)) => {
                    let error = state.process.request_error(error, "stream read");
                    return state.fail(error);
                }
                None => {
                    return state.fail(EngineError::backend(format!(
                        "managed {name} stream ended before the terminal [DONE] event"
                    )));
                }
            };
            if data == b"[DONE]" {
                return None;
            }
            if data.is_empty() {
                continue;
            }
            let value: serde_json::Value = match serde_json::from_slice(&data) {
                Ok(value) => value,
                Err(error) => {
                    return state.fail(EngineError::backend(format!(
                        "decode managed {name} stream event: {error}"
                    )));
                }
            };
            if let Some(upstream_error) = value.get("error") {
                let error = EngineError::backend(format!(
                    "managed {name} stream returned an upstream error: {upstream_error}"
                ));
                return state.fail(error);
            }
            let choice = value
                .get("choices")
                .and_then(serde_json::Value::as_array)
                .and_then(|choices| choices.first());
            let text = if state.chat {
                choice
                    .and_then(|choice| choice.get("delta"))
                    .and_then(|delta| delta.get("content"))
                    .and_then(serde_json::Value::as_str)
            } else {
                choice
                    .and_then(|choice| choice.get("text"))
                    .and_then(serde_json::Value::as_str)
            };
            let Some(text) = text.filter(|text| !text.is_empty()) else {
                continue;
            };
            state
                .generated_tokens
                .fetch_add(estimate_vllm_tokens(text), Ordering::Relaxed);
            return Some((managed_server_output_packet(name, text.to_string()), state));
        }
    }))
}
