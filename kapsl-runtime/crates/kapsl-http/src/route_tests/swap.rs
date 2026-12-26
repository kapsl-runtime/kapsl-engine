//! The hot-swap routes: POST /api/models/:id/stage and /swap, and GET
//! /api/models/:id/swap-status.

use crate::models::{build_model_swap_routes, ModelSwapRoutesConfig};
use crate::route_tests::local_request;
use kapsl_core::ModelRegistry;
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineHandle, EngineMetrics, InferenceRequest,
};
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_scheduler::ReplicaPool;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use warp::http::StatusCode;

/// An engine that takes staged weights when `swaps`, unless they are at the
/// path `broken`.
struct SwapEngine {
    swaps: bool,
    staged: AtomicBool,
}

#[async_trait::async_trait]
impl Engine for SwapEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
        let result = self.infer(request);
        Box::pin(futures::stream::once(async move { result }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }

    fn supports_swap(&self) -> bool {
        self.swaps
    }

    fn is_staged(&self) -> bool {
        self.staged.load(Ordering::SeqCst)
    }

    async fn stage(&self, path: &Path) -> Result<(), EngineError> {
        if path == Path::new("broken") {
            return Err(EngineError::backend("no weights there"));
        }
        self.staged.store(true, Ordering::SeqCst);
        Ok(())
    }

    async fn swap(&self) -> Result<(), EngineError> {
        if self.staged.swap(false, Ordering::SeqCst) {
            Ok(())
        } else {
            Err(EngineError::backend("nothing staged"))
        }
    }
}

/// Model 1 swaps weights, model 2 does not.
fn models() -> Arc<ModelManager> {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    for (model_id, swaps) in [(1, true), (2, false)] {
        let engine: EngineHandle = Arc::new(SwapEngine {
            swaps,
            staged: AtomicBool::new(false),
        });
        models.install_loaded(
            model_id,
            PathBuf::from("/unused"),
            Arc::new(ReplicaPool::new()),
            vec![engine],
        );
    }
    models
}

#[tokio::test]
async fn weights_are_staged_then_swapped_in() {
    let routes = build_model_swap_routes(ModelSwapRoutesConfig { models: models() });
    let bad_backend = |message: &str| {
        serde_json::json!({ "error": EngineError::backend(message).to_string() }).to_string()
    };
    let stage = |path: &str| Some(serde_json::json!({ "model_path": path }));

    for (path, body, status, reply) in [
        (
            "/api/models/1/swap-status",
            None,
            StatusCode::OK,
            r#"{"model_id":1,"supports_swap":true,"staged":false}"#.to_string(),
        ),
        (
            "/api/models/1/swap",
            Some(serde_json::json!({})),
            StatusCode::INTERNAL_SERVER_ERROR,
            bad_backend("nothing staged"),
        ),
        (
            "/api/models/1/stage",
            Some(serde_json::json!({"path": "next.gguf"})),
            StatusCode::BAD_REQUEST,
            r#"{"error":"missing model_path"}"#.to_string(),
        ),
        (
            "/api/models/1/stage",
            stage("broken"),
            StatusCode::INTERNAL_SERVER_ERROR,
            bad_backend("no weights there"),
        ),
        (
            "/api/models/1/stage",
            stage("next.gguf"),
            StatusCode::OK,
            r#"{"message":"model 1 staged from next.gguf; call /swap when ready"}"#.to_string(),
        ),
        (
            "/api/models/1/swap-status",
            None,
            StatusCode::OK,
            r#"{"model_id":1,"supports_swap":true,"staged":true}"#.to_string(),
        ),
        (
            "/api/models/1/swap",
            Some(serde_json::json!({})),
            StatusCode::OK,
            r#"{"message":"model 1 swapped to staged weights"}"#.to_string(),
        ),
        (
            "/api/models/2/swap-status",
            None,
            StatusCode::OK,
            r#"{"model_id":2,"supports_swap":false,"staged":false}"#.to_string(),
        ),
        (
            "/api/models/2/stage",
            stage("next.gguf"),
            StatusCode::BAD_REQUEST,
            r#"{"error":"backend does not support hot-swap"}"#.to_string(),
        ),
        (
            "/api/models/9/stage",
            stage("next.gguf"),
            StatusCode::NOT_FOUND,
            r#"{"error":"model 9 not found"}"#.to_string(),
        ),
        (
            "/api/models/9/swap",
            Some(serde_json::json!({})),
            StatusCode::NOT_FOUND,
            r#"{"error":"model 9 not found"}"#.to_string(),
        ),
        (
            "/api/models/9/swap-status",
            None,
            StatusCode::NOT_FOUND,
            r#"{"error":"model 9 not found"}"#.to_string(),
        ),
    ] {
        let mut request = local_request().path(path);
        if let Some(body) = &body {
            request = request.method("POST").json(body);
        }
        let response = request.reply(&routes).await;
        assert_eq!(
            (response.status(), String::from_utf8_lossy(response.body())),
            (status, reply.into()),
            "{path} {body:?}"
        );
    }
}
