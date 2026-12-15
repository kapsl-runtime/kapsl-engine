//! The OpenAI wire to the managed process: timeouts, response heads,
//! bridge errors and relaying or translating a stream.

use crate::bridge::{
    ManagedVllmBridgeError, ManagedVllmByteStream, ManagedVllmRequestTimeouts, ManagedVllmSseStream,
};
use crate::{
    estimate_vllm_tokens, ManagedVllmEngine, ManagedVllmProcess, BRIDGE_HEADER_TIMEOUT,
    BRIDGE_IDLE_BODY_TIMEOUT, DEFAULT_REQUEST_TIMEOUT,
};
use futures::{stream, StreamExt};
use kapsl_engine_api::{
    EngineError, EngineStream, InferenceRequest, OpenAiWireHeader, OpenAiWireHeaderName,
    OpenAiWireRequest, OpenAiWireResponseHead, OpenAiWireStream,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// How the managed server answers a request, which decides how long to wait
/// for its response headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ManagedReply {
    /// One JSON body. vLLM and SGLang send its headers only once the whole
    /// completion is generated, so the header wait is the request's whole
    /// budget: a shorter one fails every request that takes longer, however
    /// healthy the server (issue #433).
    Unary,
    /// Server-sent events. The headers come before the first token, so a
    /// server that sends none within `BRIDGE_HEADER_TIMEOUT` is stuck.
    Stream,
}

pub(super) fn managed_vllm_request_timeouts(
    request: &InferenceRequest,
    reply: ManagedReply,
) -> ManagedVllmRequestTimeouts {
    managed_vllm_timeouts(
        request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.timeout_ms),
        reply,
    )
}

pub(super) fn managed_vllm_wire_request_timeouts(
    request: &OpenAiWireRequest,
    reply: ManagedReply,
) -> ManagedVllmRequestTimeouts {
    managed_vllm_timeouts(
        request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.timeout_ms),
        reply,
    )
}

fn managed_vllm_timeouts(
    timeout_ms: Option<u64>,
    reply: ManagedReply,
) -> ManagedVllmRequestTimeouts {
    let total = timeout_ms
        .filter(|timeout_ms| *timeout_ms > 0)
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_REQUEST_TIMEOUT);
    let headers = match reply {
        ManagedReply::Unary => total,
        ManagedReply::Stream => BRIDGE_HEADER_TIMEOUT.min(total),
    };
    ManagedVllmRequestTimeouts::new(headers, BRIDGE_IDLE_BODY_TIMEOUT.min(total), total)
}

pub(super) fn managed_vllm_wire_response_head(
    status: hyper::StatusCode,
    headers: &hyper::HeaderMap,
) -> Result<OpenAiWireResponseHead, EngineError> {
    let mut forwarded = Vec::new();
    for (source, target) in [
        (
            hyper::header::CONTENT_TYPE,
            OpenAiWireHeaderName::ContentType,
        ),
        (
            hyper::header::CACHE_CONTROL,
            OpenAiWireHeaderName::CacheControl,
        ),
        (
            hyper::header::HeaderName::from_static("x-request-id"),
            OpenAiWireHeaderName::RequestId,
        ),
        (hyper::header::RETRY_AFTER, OpenAiWireHeaderName::RetryAfter),
        (
            hyper::header::HeaderName::from_static("openai-processing-ms"),
            OpenAiWireHeaderName::ProcessingMilliseconds,
        ),
    ] {
        for value in headers.get_all(source).iter() {
            forwarded.push(OpenAiWireHeader::new(target, value.as_bytes().to_vec())?);
        }
    }
    OpenAiWireResponseHead::new(status.as_u16(), forwarded)
}

pub(super) fn bridge_error_is_transport_failure(error: &ManagedVllmBridgeError) -> bool {
    matches!(
        error,
        ManagedVllmBridgeError::Request(_) | ManagedVllmBridgeError::Body(_)
    )
}

pub(super) fn bridge_error_to_engine(error: ManagedVllmBridgeError, context: &str) -> EngineError {
    match error {
        ManagedVllmBridgeError::Cancelled => {
            EngineError::cancelled(format!("{context}: request was cancelled"))
        }
        ManagedVllmBridgeError::HeaderTimeout
        | ManagedVllmBridgeError::IdleBodyTimeout
        | ManagedVllmBridgeError::TotalTimeout => {
            EngineError::timeout(format!("{context}: {error}"))
        }
        ManagedVllmBridgeError::UpstreamStatus { status, body } => EngineError::backend(format!(
            "{context}: upstream HTTP {status}: {}",
            String::from_utf8_lossy(&body),
        )),
        error => EngineError::backend(format!("{context}: {error}")),
    }
}

pub(super) fn relay_managed_vllm_wire_stream(
    upstream: ManagedVllmByteStream,
    process: Arc<ManagedVllmProcess>,
    errors: Arc<AtomicU64>,
) -> OpenAiWireStream {
    Box::pin(upstream.map(move |item| {
        item.map_err(|error| {
            if bridge_error_is_transport_failure(&error) {
                process.mark_suspect();
            }
            errors.fetch_add(1, Ordering::Relaxed);
            bridge_error_to_engine(error, "read managed vLLM wire stream")
        })
    }))
}

struct ManagedVllmTranslatedStreamState {
    upstream: ManagedVllmSseStream,
    process: Arc<ManagedVllmProcess>,
    errors: Arc<AtomicU64>,
    generated_tokens: Arc<AtomicU64>,
    chat: bool,
    terminal: bool,
}

pub(super) fn translate_managed_vllm_stream(
    upstream: ManagedVllmSseStream,
    process: Arc<ManagedVllmProcess>,
    errors: Arc<AtomicU64>,
    generated_tokens: Arc<AtomicU64>,
    chat: bool,
) -> EngineStream {
    let state = ManagedVllmTranslatedStreamState {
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
        loop {
            let event = match state.upstream.next().await {
                Some(event) => event,
                None => {
                    state.errors.fetch_add(1, Ordering::Relaxed);
                    state.terminal = true;
                    return Some((
                        Err(EngineError::backend(
                            "managed vLLM stream ended before the terminal [DONE] event"
                                .to_string(),
                        )),
                        state,
                    ));
                }
            };
            let data = match event {
                Ok(data) => data,
                Err(error) => {
                    if bridge_error_is_transport_failure(&error) {
                        state.process.mark_suspect();
                    }
                    state.errors.fetch_add(1, Ordering::Relaxed);
                    state.terminal = true;
                    return Some((
                        Err(bridge_error_to_engine(error, "read managed vLLM stream")),
                        state,
                    ));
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
                    state.errors.fetch_add(1, Ordering::Relaxed);
                    state.terminal = true;
                    return Some((
                        Err(EngineError::backend(format!(
                            "decode managed vLLM stream event: {error}"
                        ))),
                        state,
                    ));
                }
            };
            if let Some(upstream_error) = value.get("error") {
                state.errors.fetch_add(1, Ordering::Relaxed);
                state.terminal = true;
                return Some((
                    Err(EngineError::backend(format!(
                        "managed vLLM stream returned an upstream error: {upstream_error}"
                    ))),
                    state,
                ));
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
            return Some((ManagedVllmEngine::output_packet(text.to_string()), state));
        }
    }))
}
