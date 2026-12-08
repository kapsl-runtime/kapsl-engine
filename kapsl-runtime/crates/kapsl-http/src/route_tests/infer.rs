//! The native infer routes: an unknown model, and the generation
//! parameters a request carries to the backend.

use crate::models::{
    build_model_infer_route, build_model_infer_stream_route, ModelInferRouteConfig,
    ModelInferStreamRouteConfig,
};
use crate::rag_service::RagService;
use crate::route_tests::{
    generation_models, generation_rag, local_request, open_auth, test_inference_service,
    unique_temp_path, GEN_INPUT,
};
use kapsl_core::ModelRegistry;
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_rag::vector::SqliteVectorStore;
use kapsl_rag::FsDocStore;
use parking_lot::Mutex;
use std::fs;
use std::sync::Arc;
use warp::http::StatusCode;

#[tokio::test]
async fn test_infer_stream_route_returns_not_found_for_unknown_model() {
    let rag_root = unique_temp_path("infer-stream-rag");
    let docs_root = rag_root.join("docs");
    fs::create_dir_all(&docs_root).expect("create rag docs dir");
    let rag = RagService::new(
        Arc::new(
            SqliteVectorStore::open(&rag_root.join("vectors.sqlite3")).expect("open vector store"),
        ),
        Arc::new(FsDocStore::new(&docs_root)),
    );

    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    let route = build_model_infer_stream_route(ModelInferStreamRouteConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: test_inference_service(models),
        log_sensitive_ids: false,
        rag,
    });

    let response = local_request()
        .method("POST")
        .path("/api/models/0/infer/stream")
        .header("content-type", "application/json")
        .body(r#"{"input":{"shape":[1],"dtype":"string","data":[104,105]}}"#)
        .reply(&route)
        .await;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body: serde_json::Value =
        serde_json::from_slice(response.body()).expect("infer-stream json");
    assert_eq!(body["error"], "Model 0 not found");
}

/// Run 9b, check l, through the real HTTP handlers: the body the harness posts (top-level
/// `max_tokens`, `min_tokens`, `temperature` beside `input`) must reach the backend. Before the fix
/// the handlers' fast path deserialized the body straight into an `InferenceRequest`, never reached
/// the adapter, and dropped all three: a real GGUF answered `5 times 3 is 15.` (16 bytes) to
/// `max_tokens: 3` and to `min_tokens: 20` alike.
#[tokio::test]
async fn the_infer_route_delivers_top_level_generation_parameters_to_the_backend() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let models = generation_models(seen.clone());
    let route = build_model_infer_route(ModelInferRouteConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: test_inference_service(models),
        log_sensitive_ids: false,
        rag: generation_rag("gen-infer-rag"),
    });
    let post = |body: String| {
        let route = route.clone();
        async move {
            local_request()
                .method("POST")
                .path("/api/models/4/infer")
                .header("content-type", "application/json")
                .body(body)
                .reply(&route)
                .await
        }
    };
    let response = post(format!(
        r#"{{{GEN_INPUT},"max_tokens":3,"min_tokens":20,"temperature":0}}"#
    ))
    .await;
    assert_eq!(response.status(), StatusCode::OK, "{:?}", response.body());
    // the other spelling
    post(format!(r#"{{{GEN_INPUT},"min_new_tokens":7}}"#)).await;
    // a value the body carries in its own `metadata` object wins over the top-level one
    post(format!(
        r#"{{{GEN_INPUT},"max_tokens":3,"metadata":{{"max_new_tokens":9}}}}"#
    ))
    .await;
    // nothing generation-related: nothing invented
    post(format!(r#"{{{GEN_INPUT}}}"#)).await;
    assert_eq!(
        *seen.lock(),
        vec![
            (Some(3), Some(20), Some(0.0)),
            (None, Some(7), None),
            (Some(9), None, None),
            (None, None, None),
        ]
    );
}

#[tokio::test]
async fn the_infer_stream_route_delivers_top_level_generation_parameters_to_the_backend() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let models = generation_models(seen.clone());
    let route = build_model_infer_stream_route(ModelInferStreamRouteConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: test_inference_service(models),
        log_sensitive_ids: false,
        rag: generation_rag("gen-stream-rag"),
    });
    let response = local_request()
        .method("POST")
        .path("/api/models/4/infer/stream")
        .header("content-type", "application/json")
        .body(format!(
            r#"{{{GEN_INPUT},"max_tokens":3,"min_tokens":20,"temperature":0}}"#
        ))
        .reply(&route)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    // the stream is consumed with the body
    let _ = response.body();
    assert_eq!(*seen.lock(), vec![(Some(3), Some(20), Some(0.0))]);
}
