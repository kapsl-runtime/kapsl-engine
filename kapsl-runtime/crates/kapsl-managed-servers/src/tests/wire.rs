//! The OpenAI wire: request timeouts, response heads, transport failures
//! and stream translation.

use crate::bridge::{ManagedVllmBridgeError, ManagedVllmSseStream};
use crate::tests::test_managed_process;
use crate::{
    bridge_error_is_transport_failure, managed_vllm_request_timeouts,
    managed_vllm_wire_request_timeouts, managed_vllm_wire_response_head,
    translate_managed_vllm_stream, ManagedReply, BRIDGE_HEADER_TIMEOUT, BRIDGE_IDLE_BODY_TIMEOUT,
    DEFAULT_REQUEST_TIMEOUT,
};
use futures::{stream, StreamExt};
use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, OpenAiWireFormat, OpenAiWireHeaderName,
    OpenAiWireRequest, TensorDtype,
};
use kapsl_engine_core::runtime::serving::{
    managed_vllm_chat_input, ManagedChatMessage, MANAGED_VLLM_CHAT_MARKER,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[test]
fn zero_request_timeout_uses_the_default_instead_of_disabling_dispatch() {
    let input = BinaryTensorPacket::new(vec![1], TensorDtype::Uint8, vec![1]).unwrap();
    let request = InferenceRequest::new(input).with_metadata(kapsl_engine_api::RequestMetadata {
        timeout_ms: Some(0),
        ..Default::default()
    });

    let timeouts = managed_vllm_request_timeouts(&request, ManagedReply::Stream);

    assert_eq!(timeouts.total, DEFAULT_REQUEST_TIMEOUT);
    assert_eq!(timeouts.headers, BRIDGE_HEADER_TIMEOUT);
    assert_eq!(timeouts.idle_body, BRIDGE_IDLE_BODY_TIMEOUT);
}

/// Issue #433: vLLM and SGLang send a non-streaming reply's headers only once
/// the completion is done, so a unary request waits for headers as long as it
/// may run at all; a stream keeps the short header deadline.
#[test]
fn unary_replies_wait_for_headers_for_the_whole_request() {
    let input = || BinaryTensorPacket::new(vec![1], TensorDtype::Uint8, vec![1]).unwrap();
    let default_budget = InferenceRequest::new(input());
    let unary = managed_vllm_request_timeouts(&default_budget, ManagedReply::Unary);
    assert_eq!(unary.total, DEFAULT_REQUEST_TIMEOUT);
    assert_eq!(unary.headers, DEFAULT_REQUEST_TIMEOUT);
    assert_eq!(unary.idle_body, BRIDGE_IDLE_BODY_TIMEOUT);
    let stream = managed_vllm_request_timeouts(&default_budget, ManagedReply::Stream);
    assert_eq!(stream.headers, BRIDGE_HEADER_TIMEOUT);

    // A caller's own budget, longer than the header deadline, bounds the
    // unary header wait instead of the 30 s one.
    let two_minutes =
        InferenceRequest::new(input()).with_metadata(kapsl_engine_api::RequestMetadata {
            timeout_ms: Some(120_000),
            ..Default::default()
        });
    let unary = managed_vllm_request_timeouts(&two_minutes, ManagedReply::Unary);
    assert_eq!(unary.headers, Duration::from_secs(120));
    assert!(unary.headers > BRIDGE_HEADER_TIMEOUT);
    let stream = managed_vllm_request_timeouts(&two_minutes, ManagedReply::Stream);
    assert_eq!(stream.headers, BRIDGE_HEADER_TIMEOUT);

    let mut wire = OpenAiWireRequest::new(
        kapsl_engine_api::OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        b"{}".to_vec(),
    );
    assert_eq!(
        managed_vllm_wire_request_timeouts(&wire, ManagedReply::Unary).headers,
        DEFAULT_REQUEST_TIMEOUT
    );
    wire.metadata = Some(kapsl_engine_api::OpenAiWireMetadata {
        timeout_ms: Some(120_000),
        ..Default::default()
    });
    assert_eq!(
        managed_vllm_wire_request_timeouts(&wire, ManagedReply::Unary).headers,
        Duration::from_secs(120)
    );
    assert_eq!(
        managed_vllm_wire_request_timeouts(&wire, ManagedReply::Stream).headers,
        BRIDGE_HEADER_TIMEOUT
    );
}

#[test]
fn wire_timeout_uses_internal_metadata_and_zero_retains_default() {
    let mut request = OpenAiWireRequest::new(
        kapsl_engine_api::OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        b"{}".to_vec(),
    );
    request.metadata = Some(kapsl_engine_api::OpenAiWireMetadata {
        timeout_ms: Some(1250),
        ..Default::default()
    });
    for reply in [ManagedReply::Unary, ManagedReply::Stream] {
        let timeouts = managed_vllm_wire_request_timeouts(&request, reply);
        assert_eq!(timeouts.total, Duration::from_millis(1250));
        assert_eq!(timeouts.headers, Duration::from_millis(1250));
        assert_eq!(timeouts.idle_body, Duration::from_millis(1250));
    }

    request.metadata.as_mut().unwrap().timeout_ms = Some(0);
    assert_eq!(
        managed_vllm_wire_request_timeouts(&request, ManagedReply::Unary).total,
        DEFAULT_REQUEST_TIMEOUT
    );
}

#[test]
fn wire_response_head_forwards_only_allowlisted_headers() {
    let mut headers = hyper::HeaderMap::new();
    headers.insert(
        hyper::header::CONTENT_TYPE,
        "application/json".parse().unwrap(),
    );
    headers.insert(hyper::header::CACHE_CONTROL, "no-store".parse().unwrap());
    headers.insert("x-request-id", "request-7".parse().unwrap());
    headers.insert("retry-after", "2".parse().unwrap());
    headers.insert("openai-processing-ms", "3.5".parse().unwrap());
    headers.insert("authorization", "secret".parse().unwrap());
    headers.insert("set-cookie", "private=true".parse().unwrap());

    let head = managed_vllm_wire_response_head(hyper::StatusCode::TOO_MANY_REQUESTS, &headers)
        .expect("allowlisted response head");
    assert_eq!(head.status, 429);
    assert_eq!(head.headers.len(), 5);
    assert!(head
        .headers
        .iter()
        .all(|header| header.value != b"secret" && header.value != b"private=true"));
    assert!(head.headers.iter().any(|header| {
        header.name == OpenAiWireHeaderName::RequestId && header.value == b"request-7"
    }));
}

#[test]
fn oversized_response_is_not_treated_as_process_transport_failure() {
    assert!(!bridge_error_is_transport_failure(
        &ManagedVllmBridgeError::ResponseBodyExceeded { limit: 1 }
    ));
}

#[test]
fn request_deadlines_do_not_evict_an_otherwise_healthy_replica() {
    for error in [
        ManagedVllmBridgeError::HeaderTimeout,
        ManagedVllmBridgeError::IdleBodyTimeout,
        ManagedVllmBridgeError::TotalTimeout,
    ] {
        assert!(!bridge_error_is_transport_failure(&error));
    }
    assert!(bridge_error_is_transport_failure(
        &ManagedVllmBridgeError::Request("connection reset".to_string())
    ));
    assert!(bridge_error_is_transport_failure(
        &ManagedVllmBridgeError::Body("connection reset".to_string())
    ));
}

#[tokio::test]
async fn translated_stream_fails_if_upstream_eof_arrives_before_done() {
    let upstream: ManagedVllmSseStream = Box::pin(stream::iter(vec![Ok(
        br#"{"choices":[{"delta":{"content":"hello"}}]}"#.to_vec(),
    )]));
    let errors = Arc::new(AtomicU64::new(0));
    let generated_tokens = Arc::new(AtomicU64::new(0));
    let output = translate_managed_vllm_stream(
        upstream,
        test_managed_process(),
        errors.clone(),
        generated_tokens,
        true,
    )
    .collect::<Vec<_>>()
    .await;

    assert_eq!(output.len(), 2);
    assert_eq!(output[0].as_ref().unwrap().data, b"hello");
    assert!(output[1]
        .as_ref()
        .unwrap_err()
        .to_string()
        .contains("before the terminal [DONE]"));
    assert_eq!(errors.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn translated_stream_accepts_done_and_surfaces_upstream_error_events() {
    let successful: ManagedVllmSseStream = Box::pin(stream::iter(vec![
        Ok(br#"{"choices":[{"delta":{"content":"ok"}}]}"#.to_vec()),
        Ok(b"[DONE]".to_vec()),
    ]));
    let successful_errors = Arc::new(AtomicU64::new(0));
    let output = translate_managed_vllm_stream(
        successful,
        test_managed_process(),
        successful_errors.clone(),
        Arc::new(AtomicU64::new(0)),
        true,
    )
    .collect::<Vec<_>>()
    .await;
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].as_ref().unwrap().data, b"ok");
    assert_eq!(successful_errors.load(Ordering::Relaxed), 0);

    let failed: ManagedVllmSseStream = Box::pin(stream::iter(vec![Ok(
        br#"{"error":{"message":"engine failed"}}"#.to_vec(),
    )]));
    let failed_errors = Arc::new(AtomicU64::new(0));
    let output = translate_managed_vllm_stream(
        failed,
        test_managed_process(),
        failed_errors.clone(),
        Arc::new(AtomicU64::new(0)),
        true,
    )
    .collect::<Vec<_>>()
    .await;
    assert_eq!(output.len(), 1);
    assert!(output[0]
        .as_ref()
        .unwrap_err()
        .to_string()
        .contains("engine failed"));
    assert_eq!(failed_errors.load(Ordering::Relaxed), 1);
}

#[test]
fn chat_envelope_uses_the_internal_marker() {
    let content = serde_json::json!("hello");
    let messages = [ManagedChatMessage {
        role: "user",
        content: &content,
    }];
    let encoded = managed_vllm_chat_input(&messages, &["stop".to_string()]).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(value[MANAGED_VLLM_CHAT_MARKER], true);
    assert_eq!(value["messages"][0]["role"], "user");
    assert_eq!(value["stop"][0], "stop");
}
