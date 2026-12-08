//! What the inference routes check about the caller: authorization
//! before the body is read, and who may set the priority header.

use crate::auth::map_api_auth_rejection;
use crate::models::{
    build_model_infer_route, build_model_infer_stream_route, ModelInferRouteConfig,
    ModelInferStreamRouteConfig,
};
use crate::openai::{build_openai_routes, OpenAiRoutesConfig};
use crate::route_tests::{
    embedding_routes, generation_rag, local_request, test_inference_service, test_openai_routes,
    token_auth,
};
use kapsl_core::ModelRegistry;
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_engine_core::runtime::resources::RuntimePressureState;
use std::path::PathBuf;
use std::sync::Arc;
use warp::http::StatusCode;
use warp::Filter;

#[tokio::test]
async fn an_unknown_priority_header_is_rejected_on_every_openai_route() {
    let routes = test_openai_routes();
    for (path, body) in [
        (
            "/v1/chat/completions",
            r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#,
        ),
        ("/v1/embeddings", r#"{"model":"test-model","input":"hi"}"#),
        (
            "/v1/rerank",
            r#"{"model":"test-model","query":"q","documents":["d"]}"#,
        ),
        ("/v1/responses", r#"{"model":"test-model","input":"hi"}"#),
    ] {
        let response = local_request()
            .method("POST")
            .path(path)
            .header("content-type", "application/json")
            .header("x-kapsl-priority", "urgent")
            .body(body)
            .reply(&routes)
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
        let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
        let message = body["error"]["message"].as_str().expect("message");
        assert!(message.contains("x-kapsl-priority"), "{path}: {message}");
    }
}

/// Every inference route authorizes its caller after its path and method and
/// before its body: without a credential the answer is 401 even for a body
/// that is not JSON, and a reader gets past authorization.
#[tokio::test]
async fn every_inference_route_authorizes_its_caller_before_reading_the_body() {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    let inference = test_inference_service(models.clone());
    let auth = token_auth();
    let infer = build_model_infer_route(ModelInferRouteConfig {
        models: models.clone(),
        inference: inference.clone(),
        log_sensitive_ids: false,
        rag: generation_rag("auth-before-body-infer-rag"),
        auth: auth.clone(),
    });
    let stream = build_model_infer_stream_route(ModelInferStreamRouteConfig {
        models: models.clone(),
        inference: inference.clone(),
        log_sensitive_ids: false,
        rag: generation_rag("auth-before-body-stream-rag"),
        auth: auth.clone(),
    });
    let openai = build_openai_routes(OpenAiRoutesConfig {
        models,
        inference,
        auth,
    });
    let routes = infer
        .or(stream)
        .unify()
        .or(openai)
        .unify()
        .or_else(map_api_auth_rejection);

    for path in [
        "/api/models/7/infer",
        "/api/models/7/infer/stream",
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v1/rerank",
        "/v1/responses",
    ] {
        let anonymous = local_request()
            .method("POST")
            .path(path)
            .header("content-type", "application/json")
            .body("{not json")
            .reply(&routes)
            .await;
        assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED, "{path}");

        let reader = local_request()
            .method("POST")
            .path(path)
            .header("authorization", "Bearer reader-token")
            .header("content-type", "application/json")
            .body("{not json")
            .reply(&routes)
            .await;
        assert!(
            !matches!(
                reader.status(),
                StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
            ),
            "{path}: {}",
            reader.status()
        );
    }
}

/// Emergency memory pressure turns throughput work away, so whether a call
/// is served shows its queue. Eight inputs are bulk work: throughput, unless
/// a caller that may raise its priority asks for `latency`.
#[tokio::test]
async fn only_a_caller_allowed_to_raise_priority_moves_bulk_work_with_the_header() {
    async fn embed(
        routes: &warp::filters::BoxedFilter<(warp::reply::Response,)>,
        token: &str,
        priority: Option<&str>,
        input: &str,
    ) -> StatusCode {
        let mut request = local_request()
            .method("POST")
            .path("/v1/embeddings")
            .header("authorization", format!("Bearer {token}"))
            .header("content-type", "application/json")
            .body(format!(
                r#"{{"model":"test-embedding-model","input":{input},"encoding_format":"float"}}"#
            ));
        if let Some(priority) = priority {
            request = request.header("x-kapsl-priority", priority);
        }
        request.reply(routes).await.status()
    }

    let routes = embedding_routes(
        PathBuf::from("/tmp/priority-embedding.onnx"),
        RuntimePressureState::Emergency,
        token_auth(),
    );
    let bulk = "[[1],[2],[3],[4],[5],[6],[7],[8]]";
    let single = "[[1]]";
    assert_eq!(
        embed(&routes, "reader-token", Some("latency"), bulk).await,
        StatusCode::TOO_MANY_REQUESTS,
        "a reader may not raise bulk work"
    );
    assert_eq!(
        embed(&routes, "admin-token", Some("latency"), bulk).await,
        StatusCode::OK,
        "an admin may"
    );
    assert_eq!(
        embed(&routes, "admin-token", None, bulk).await,
        StatusCode::TOO_MANY_REQUESTS,
        "bulk work without the header is throughput for everyone"
    );
    assert_eq!(
        embed(&routes, "reader-token", None, single).await,
        StatusCode::OK,
        "small work is latency-critical for everyone"
    );
    assert_eq!(
        embed(&routes, "reader-token", Some("throughput"), single).await,
        StatusCode::TOO_MANY_REQUESTS,
        "anyone may lower"
    );
}
