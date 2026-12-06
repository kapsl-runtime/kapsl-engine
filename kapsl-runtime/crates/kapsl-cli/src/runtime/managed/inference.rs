//! One inference through the managed process: building the request and
//! reading the completion.

use crate::runtime::managed::bridge::map_ureq_body_error;
use crate::runtime::managed::{
    bridge_error_is_transport_failure, bridge_error_to_engine, managed_vllm_request_timeouts,
    ManagedVllmEngine, MANAGED_VLLM_CHAT_MARKER,
};
use kapsl_engine_api::{
    BinaryTensorPacket, CancellationToken, EngineError, InferenceRequest, TensorDtype,
};
use std::sync::atomic::Ordering;

pub(super) fn estimate_vllm_tokens(text: &str) -> u64 {
    if text.is_empty() {
        0
    } else {
        ((text.chars().count() as f64) / 4.0).ceil() as u64
    }
}

/// One chat message as the managed server's chat envelope carries it. The
/// transport that received the request borrows its own message type into this.
pub(crate) struct ManagedChatMessage<'a> {
    pub(crate) role: &'a str,
    pub(crate) content: &'a serde_json::Value,
}

pub(crate) fn managed_vllm_chat_input(
    messages: &[ManagedChatMessage<'_>],
    stops: &[String],
) -> Result<Vec<u8>, String> {
    if messages.is_empty() {
        return Err("messages must contain at least one item".to_string());
    }
    let messages = messages
        .iter()
        .map(|message| {
            serde_json::json!({
                "role": message.role,
                "content": message.content,
            })
        })
        .collect::<Vec<_>>();
    serde_json::to_vec(&serde_json::json!({
        "__kapsl_managed_vllm_chat_v1": true,
        "messages": messages,
        "stop": stops,
    }))
    .map_err(|error| format!("serialize managed vLLM chat request: {error}"))
}

impl ManagedVllmEngine {
    pub(super) fn request_payload(
        &self,
        request: &InferenceRequest,
        stream: bool,
    ) -> Result<(String, String), EngineError> {
        if request.input.dtype != TensorDtype::Utf8 {
            return Err(EngineError::invalid_input(format!(
                "managed vLLM expects a UTF-8 prompt tensor, got {}",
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
        let mut payload = if let Some(messages) = messages {
            serde_json::json!({
                "model": self.served_model_name,
                "messages": messages,
                "stream": stream,
            })
        } else {
            serde_json::json!({
                "model": self.served_model_name,
                "prompt": prompt,
                "stream": stream,
            })
        };
        let endpoint_path = if payload.get("messages").is_some() {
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
            .map_err(|error| EngineError::backend(format!("serialize vLLM request: {error}")))
    }

    pub(super) fn output_packet(text: String) -> Result<BinaryTensorPacket, EngineError> {
        if text.is_empty() {
            return Err(EngineError::backend(
                "managed vLLM returned an empty completion".to_string(),
            ));
        }
        let data = text.into_bytes();
        BinaryTensorPacket::new(vec![1, data.len() as i64], TensorDtype::Utf8, data)
    }

    fn parse_completion(value: &serde_json::Value, chat: bool) -> Result<String, EngineError> {
        let choice = value
            .get("choices")
            .and_then(serde_json::Value::as_array)
            .and_then(|choices| choices.first())
            .ok_or_else(|| EngineError::backend("vLLM response has no choices".to_string()))?;
        let text = if chat {
            choice
                .get("message")
                .and_then(|message| message.get("content"))
                .and_then(serde_json::Value::as_str)
        } else {
            choice.get("text").and_then(serde_json::Value::as_str)
        };
        text.map(str::to_string).ok_or_else(|| {
            EngineError::backend("vLLM response has no textual completion".to_string())
        })
    }

    pub(super) fn infer_inner(
        &self,
        request: &InferenceRequest,
    ) -> Result<BinaryTensorPacket, EngineError> {
        self.process.ensure_routable()?;
        if request
            .cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(EngineError::cancelled(
                "managed vLLM request was cancelled before dispatch".to_string(),
            ));
        }
        let (path, payload) = self.request_payload(request, false)?;
        let chat = path.contains("chat");
        let mut response = match self.process.bridge.post_json_sync(
            &path,
            payload.as_bytes(),
            managed_vllm_request_timeouts(request),
        ) {
            Ok(response) => response,
            Err(error) => {
                if bridge_error_is_transport_failure(&error) {
                    self.process.mark_suspect();
                }
                return Err(bridge_error_to_engine(
                    error,
                    "dispatch managed vLLM request",
                ));
            }
        };
        let status = response.status();
        let body = match response.body_mut().read_to_string() {
            Ok(body) => body,
            Err(error) => {
                let error = map_ureq_body_error(error);
                if bridge_error_is_transport_failure(&error) {
                    self.process.mark_suspect();
                }
                return Err(bridge_error_to_engine(error, "read managed vLLM response"));
            }
        };
        if !status.is_success() {
            return Err(EngineError::backend(format!(
                "managed vLLM returned upstream HTTP {status}: {body}"
            )));
        }
        let value: serde_json::Value = serde_json::from_str(&body)
            .map_err(|error| EngineError::backend(format!("decode vLLM response: {error}")))?;
        let text = Self::parse_completion(&value, chat)?;
        self.generated_tokens
            .fetch_add(estimate_vllm_tokens(&text), Ordering::Relaxed);
        Self::output_packet(text)
    }
}
