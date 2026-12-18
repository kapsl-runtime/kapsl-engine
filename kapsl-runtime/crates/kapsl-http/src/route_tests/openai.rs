//! The OpenAI-compatible routes: models, chat completions, responses
//! and embeddings, with the shapes of their replies and errors.

use crate::route_tests::{
    local_request, test_openai_routes, test_openai_routes_with_embedding_model,
    test_openai_routes_with_model, test_openai_routes_with_session_capture,
    test_openai_routes_with_wire_engine, unique_temp_path,
};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use warp::http::StatusCode;

async fn post_chat_completion(body: &str) -> warp::http::Response<warp::hyper::body::Bytes> {
    local_request()
        .method("POST")
        .path("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(body)
        .reply(&test_openai_routes())
        .await
}

async fn post_response(body: &str) -> warp::http::Response<warp::hyper::body::Bytes> {
    local_request()
        .method("POST")
        .path("/v1/responses")
        .header("content-type", "application/json")
        .body(body)
        .reply(&test_openai_routes())
        .await
}

async fn post_embeddings(body: &str) -> warp::http::Response<warp::hyper::body::Bytes> {
    local_request()
        .method("POST")
        .path("/v1/embeddings")
        .header("content-type", "application/json")
        .body(body)
        .reply(&test_openai_routes())
        .await
}

#[tokio::test]
async fn test_openai_models_route_returns_an_empty_list_shape() {
    let response = local_request()
        .path("/v1/models")
        .reply(&test_openai_routes())
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("models json");
    assert_eq!(body["object"], "list");
    assert_eq!(
        body["data"].as_array().expect("data array").len(),
        0,
        "no pools are registered, so nothing should be advertised"
    );
}

#[tokio::test]
async fn test_openai_chat_rejects_malformed_json_in_openai_error_shape() {
    let response = post_chat_completion("{ not json").await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    // The official SDKs read the nested object, not a bare string.
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("Invalid chat completion payload"));
}

#[tokio::test]
async fn test_openai_chat_returns_not_found_for_unknown_model() {
    let response =
        post_chat_completion(r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#)
            .await;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("no models are currently loaded"));
}

#[tokio::test]
async fn test_openai_chat_rejects_multiple_choices_before_touching_the_pool() {
    let response = post_chat_completion(
        r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"n":3}"#,
    )
    .await;

    // `n` is rejected rather than silently honoured as n=1, and it is checked
    // before model resolution so the message is about the real problem.
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("n=3 is not supported"));
}

#[tokio::test]
async fn test_openai_chat_scopes_same_session_id_to_authorization_credential() {
    let observed_sessions = Arc::new(Mutex::new(Vec::new()));
    let route = test_openai_routes_with_session_capture(Arc::clone(&observed_sessions));
    let body = r#"{"model":"session-test-model","messages":[{"role":"user","content":"hi"}]}"#;

    for credential in ["Bearer key-a", "Bearer key-b"] {
        let response = local_request()
            .method("POST")
            .path("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("authorization", credential)
            .header("x-kapsl-session", "shared-session")
            .body(body)
            .reply(&route)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
    }

    let observed = observed_sessions.lock();
    assert_eq!(observed.len(), 2);
    let first = observed[0].as_deref().expect("first scoped session");
    let second = observed[1].as_deref().expect("second scoped session");
    assert_ne!(first, second);
    assert!(first.starts_with("ks1_"));
    assert!(!first.contains("shared-session"));
    assert!(!first.contains("key-a"));
}

/// What decides is the engine, not what the model's device is called: a
/// backend pack that declares `openai_wire` runs on `cpu` or `cuda` like any
/// other.
#[tokio::test]
async fn test_openai_chat_relays_the_request_to_an_engine_that_takes_openai_requests() {
    let body =
        r#"{"model":"wire-model","messages":[{"role":"user","content":"hi"}],"temperature":0.5}"#;
    let chat = |openai_wire: bool| async move {
        local_request()
            .method("POST")
            .path("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(body)
            .reply(&test_openai_routes_with_wire_engine(openai_wire))
            .await
    };

    // The engine was sent the request itself, which it echoes.
    let relayed = chat(true).await;
    assert_eq!(relayed.status(), StatusCode::OK);
    let echoed: serde_json::Value = serde_json::from_slice(relayed.body()).unwrap();
    assert_eq!(echoed["model"], "wire-model");
    assert_eq!(echoed["messages"][0]["content"], "hi");
    assert_eq!(echoed["temperature"], 0.5);

    // An engine that does not take them is sent a prompt, and Kapsl writes
    // the completion.
    let rendered = chat(false).await;
    assert_eq!(rendered.status(), StatusCode::OK);
    let completion: serde_json::Value = serde_json::from_slice(rendered.body()).unwrap();
    assert_eq!(completion["object"], "chat.completion");
    assert_eq!(completion["choices"][0]["message"]["content"], "translated");
}

#[tokio::test]
async fn test_openai_responses_rejects_malformed_json_in_openai_error_shape() {
    let response = post_response("{ not json").await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("Invalid response payload"));
}

#[tokio::test]
async fn test_openai_responses_rejects_explicit_storage() {
    let response = post_response(r#"{"model":"test-model","input":"hi","store":true}"#).await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("stateless"));
}

#[tokio::test]
async fn test_openai_responses_returns_not_found_for_unknown_model() {
    let response = post_response(r#"{"model":"missing","input":"hi"}"#).await;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("no models are currently loaded"));
}

#[tokio::test]
async fn test_openai_responses_non_streaming_uses_response_object_shape() {
    let response = local_request()
        .method("POST")
        .path("/v1/responses")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-model","input":"hi","max_output_tokens":20}"#)
        .reply(&test_openai_routes_with_model())
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("response json");
    assert_eq!(body["object"], "response");
    assert_eq!(body["status"], "completed");
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["store"], false);
    assert_eq!(body["max_output_tokens"], 20);
    assert_eq!(body["output"][0]["type"], "message");
    assert_eq!(body["output"][0]["content"][0]["type"], "output_text");
    assert_eq!(body["output"][0]["content"][0]["text"], "hello from Kapsl");
}

#[tokio::test]
async fn test_openai_responses_streams_typed_lifecycle_events() {
    let response = local_request()
        .method("POST")
        .path("/v1/responses")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-model","input":"hi","stream":true}"#)
        .reply(&test_openai_routes_with_model())
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.headers()["content-type"]
        .to_str()
        .expect("content type")
        .starts_with("text/event-stream"));
    let stream = String::from_utf8_lossy(response.body());
    assert!(stream.contains("event: response.created"));
    assert!(stream.contains("event: response.completed"));
    let events: Vec<serde_json::Value> = stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).expect("stream data should be JSON"))
        .collect();
    let types: Vec<&str> = events
        .iter()
        .map(|event| event["type"].as_str().expect("event type"))
        .collect();
    assert_eq!(types.first(), Some(&"response.created"));
    assert_eq!(types.last(), Some(&"response.completed"));
    let text: String = events
        .iter()
        .filter(|event| event["type"] == "response.output_text.delta")
        .filter_map(|event| event["delta"].as_str())
        .collect();
    assert_eq!(text, "hello from Kapsl");
    assert_eq!(
        events.last().expect("completed event")["response"]["output"][0]["content"][0]["text"],
        "hello from Kapsl"
    );
    assert!(!stream.contains("[DONE]"));
}

#[tokio::test]
async fn test_openai_embeddings_rejects_malformed_json_in_openai_error_shape() {
    let response = post_embeddings("{ not json").await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("Invalid embeddings payload"));
}

#[tokio::test]
async fn test_openai_embeddings_returns_not_found_for_unknown_model() {
    let response = post_embeddings(r#"{"model":"missing","input":"hello"}"#).await;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("no models are currently loaded"));
}

#[tokio::test]
async fn test_openai_embeddings_rejects_a_generation_model() {
    let response = local_request()
        .method("POST")
        .path("/v1/embeddings")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-model","input":[1,2]}"#)
        .reply(&test_openai_routes_with_model())
        .await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("cannot serve embeddings"));
}

#[tokio::test]
async fn test_openai_embeddings_accepts_token_arrays_and_preserves_order() {
    let route = test_openai_routes_with_embedding_model(PathBuf::from("/tmp/embedding.onnx"));
    let response = local_request()
        .method("POST")
        .path("/v1/embeddings")
        .header("content-type", "application/json")
        .body(
            r#"{"model":"test-embedding-model","input":[[11,12],[21]],"encoding_format":"float"}"#,
        )
        .reply(&route)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("embedding json");
    assert_eq!(body["object"], "list");
    assert_eq!(body["model"], "test-embedding-model");
    assert_eq!(body["data"][0]["object"], "embedding");
    assert_eq!(body["data"][0]["index"], 0);
    assert_eq!(body["data"][0]["embedding"][0], 11.0);
    assert_eq!(body["data"][1]["index"], 1);
    assert_eq!(body["data"][1]["embedding"][0], 21.0);
    assert_eq!(body["usage"]["prompt_tokens"], 3);
    assert_eq!(body["usage"]["total_tokens"], 3);
}

#[tokio::test]
async fn test_openai_embeddings_tokenizes_strings_with_packaged_tokenizer() {
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    let root = unique_temp_path("openai-embedding-tokenizer");
    fs::create_dir_all(&root).expect("create tokenizer fixture dir");
    let model_path = root.join("model.onnx");
    fs::write(&model_path, []).expect("create placeholder model");
    let vocabulary = HashMap::from([
        ("[UNK]".to_string(), 0),
        ("[PAD]".to_string(), 1),
        ("hello".to_string(), 2),
        ("world".to_string(), 3),
    ]);
    let model = WordLevel::builder()
        .vocab(vocabulary)
        .unk_token("[UNK]".to_string())
        .build()
        .expect("word-level model");
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer
        .save(root.join("tokenizer.json"), false)
        .expect("save tokenizer fixture");

    let route = test_openai_routes_with_embedding_model(model_path);
    let response = local_request()
        .method("POST")
        .path("/v1/embeddings")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-embedding-model","input":"hello world"}"#)
        .reply(&route)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("embedding json");
    assert_eq!(body["data"][0]["embedding"][0], 2.0);
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    fs::remove_dir_all(root).expect("remove tokenizer fixture dir");
}

#[tokio::test]
async fn test_openai_embeddings_base64_encodes_requested_dimensions() {
    let route = test_openai_routes_with_embedding_model(PathBuf::from("/tmp/embedding.onnx"));
    let response = local_request()
        .method("POST")
        .path("/v1/embeddings")
        .header("content-type", "application/json")
        .body(
            r#"{"model":"test-embedding-model","input":[3,4],"dimensions":2,"encoding_format":"base64"}"#,
        )
        .reply(&route)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("embedding json");
    let encoded = body["data"][0]["embedding"]
        .as_str()
        .expect("base64 embedding");
    let bytes = BASE64.decode(encoded).expect("decode embedding");
    assert_eq!(bytes.len(), 2 * std::mem::size_of::<f32>());
    let first = f32::from_le_bytes(bytes[..4].try_into().expect("first float"));
    let second = f32::from_le_bytes(bytes[4..].try_into().expect("second float"));
    assert!((first - (3.0 / 13.0f32.sqrt())).abs() < 1e-6);
    assert!((second - (2.0 / 13.0f32.sqrt())).abs() < 1e-6);
}
