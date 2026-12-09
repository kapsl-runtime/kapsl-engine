//! The native infer routes: an unknown model, the generation parameters a
//! request carries to the backend, and media checked against the model.

use crate::models::{
    build_model_infer_route, build_model_infer_stream_route, ModelInferRouteConfig,
};
use crate::rag_service::RagService;
use crate::route_tests::{
    generation_models, generation_rag, local_request, open_auth, test_inference_service,
    unique_temp_path, GEN_INPUT,
};
use base64::Engine as _;
use image::{DynamicImage, ImageFormat, RgbImage};
use kapsl_core::{ModelInfo, ModelRegistry};
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineHandle, EngineMetrics, EngineModelInfo,
    InferenceRequest, TensorDtype,
};
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_rag::vector::SqliteVectorStore;
use kapsl_rag::FsDocStore;
use kapsl_scheduler::{ReplicaPool, Scheduler};
use parking_lot::Mutex;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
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
    let route = build_model_infer_stream_route(ModelInferRouteConfig {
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
    let route = build_model_infer_stream_route(ModelInferRouteConfig {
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

/// A model whose one input is a float32 `[1, 3, 2, 2]` image. It counts the
/// requests that reach it.
struct TwoByTwoImageEngine {
    calls: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl Engine for TwoByTwoImageEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, _request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        BinaryTensorPacket::new(vec![1, 2], TensorDtype::Utf8, b"ok".to_vec())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
        let result = self.infer(request);
        Box::pin(futures::stream::once(async move { result }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        Some(EngineModelInfo {
            input_names: vec!["pixel_values".to_string()],
            output_names: vec!["label".to_string()],
            input_shapes: vec![vec![1, 3, 2, 2]],
            output_shapes: vec![vec![1, -1]],
            input_dtypes: vec!["float32".to_string()],
            output_dtypes: vec!["string".to_string()],
            framework: Some("onnx".to_string()),
            model_version: Some("1".to_string()),
            peak_concurrency: Some(1),
        })
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

fn two_by_two_image_models(calls: Arc<AtomicUsize>) -> Arc<ModelManager> {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    models.registry().register(ModelInfo::new(
        5,
        "image".into(),
        "1".into(),
        "onnx".into(),
        "cpu".into(),
        "all".into(),
        "/unused".into(),
    ));
    let engine: EngineHandle = Arc::new(TwoByTwoImageEngine { calls });
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(5, PathBuf::from("/unused"), Arc::new(pool), vec![]);
    models
}

/// An infer body carrying a black RGB PNG of the given size as media, decoded
/// to a float32 NCHW tensor.
fn image_media_body(width: u32, height: u32) -> String {
    let image = RgbImage::new(width, height);
    let mut png = Cursor::new(Vec::<u8>::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut png, ImageFormat::Png)
        .expect("encode png");
    serde_json::json!({
        "media": {
            "kind": "image",
            "base64": base64::engine::general_purpose::STANDARD.encode(png.into_inner()),
        },
        "tensor_options": {
            "dtype": "float32",
            "layout": "nchw",
            "channels": "rgb",
            "normalize": "zero_to_one",
        },
    })
    .to_string()
}

/// Both infer routes check a tensor decoded from media against the model's
/// input before the request reaches the backend. The streaming route used to
/// skip that check.
#[tokio::test]
async fn both_infer_routes_check_media_against_the_model_input() {
    for (rag_name, stream) in [("media-infer-rag", false), ("media-stream-rag", true)] {
        let calls = Arc::new(AtomicUsize::new(0));
        let models = two_by_two_image_models(calls.clone());
        let config = ModelInferRouteConfig {
            auth: open_auth(),
            models: models.clone(),
            inference: test_inference_service(models),
            log_sensitive_ids: false,
            rag: generation_rag(rag_name),
        };
        let (route, path) = if stream {
            (
                build_model_infer_stream_route(config),
                "/api/models/5/infer/stream",
            )
        } else {
            (build_model_infer_route(config), "/api/models/5/infer")
        };
        let post = |body: String| {
            let route = route.clone();
            async move {
                local_request()
                    .method("POST")
                    .path(path)
                    .header("content-type", "application/json")
                    .body(body)
                    .reply(&route)
                    .await
            }
        };

        // A 1x1 image decodes to [1, 3, 1, 1]; the model takes [1, 3, 2, 2].
        let response = post(image_media_body(1, 1)).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
        let body: serde_json::Value = serde_json::from_slice(response.body()).expect("json error");
        let error = body["error"].as_str().unwrap_or_default();
        assert!(
            error.starts_with(
                "Media tensor validation failed: primary input `pixel_values` shape mismatch"
            ),
            "{path}: {error}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0, "{path}");

        // An image of the right size reaches the backend.
        let response = post(image_media_body(2, 2)).await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "{path}: {:?}",
            response.body()
        );
        // the stream is consumed with the body
        assert_eq!(calls.load(Ordering::SeqCst), 1, "{path}");
    }
}
