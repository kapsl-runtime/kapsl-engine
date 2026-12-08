//! A prompt a pack refuses as over-long: status 400 with the pack's
//! message, or the same message inside the stream.

use crate::models::{
    build_model_infer_route, build_model_infer_stream_route, ModelInferRouteConfig,
    ModelInferStreamRouteConfig,
};
use crate::openai::{build_openai_routes, OpenAiRoutesConfig};
use crate::route_tests::{
    generation_rag, local_request, open_auth, test_inference_service, GEN_INPUT,
};
use kapsl_core::{ModelInfo, ModelRegistry};
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineHandle, EngineMetrics, InferenceRequest,
};
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_scheduler::{ReplicaPool, Scheduler};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use warp::http::StatusCode;

/// How a TensorRT pack words its up-front refusal of a prompt longer than the shape profile.
const OVER_LONG_PACK_ERROR: &str = "Backend error: LLM execution error: Invalid input: prompt is 12002 tokens; this model's TensorRT profile allows up to 1024 (set metadata.llm.tensorrt.max_sequence_length or KAPSL_TRT_PROFILE_MAX_SEQ to raise it)";
const OVER_LONG_MESSAGE: &str = "prompt is 12002 tokens; this model's TensorRT profile allows up to 1024 (set metadata.llm.tensorrt.max_sequence_length or KAPSL_TRT_PROFILE_MAX_SEQ to raise it)";

/// An engine behind a native pack: the pack refuses the request with the generic backend status
/// and kapsl-llm's text, which the engine classifies where it reads the pack's error.
struct OverLongPackEngine;

fn over_long_pack_error() -> EngineError {
    kapsl_backend_host::status_engine_error(
        kapsl_backend_abi::KAPSL_STATUS_BACKEND_ERROR,
        OVER_LONG_PACK_ERROR.to_string(),
    )
}

#[async_trait::async_trait]
impl Engine for OverLongPackEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, _request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Err(over_long_pack_error())
    }

    fn infer_stream(&self, _request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
        Box::pin(futures::stream::once(async { Err(over_long_pack_error()) }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

/// The TensorRT refusal of a prompt longer than the profile is the client's error. A request that
/// is answered in one piece (`/api/models/{id}/infer`, chat completions and responses without
/// `stream`) gets 400 with the message. The streaming routes answer immediately with 200, as they
/// always did, and deliver the refusal inside the stream with the same message.
#[tokio::test]
async fn an_over_long_prompt_refused_by_a_pack_is_400_with_its_message_when_the_reply_is_not_streamed(
) {
    let (infer, _stream, openai) = over_long_routes();
    let native_body = format!(r#"{{{GEN_INPUT}}}"#);
    let replies = [
        (
            "/api/models/12/infer",
            local_request()
                .method("POST")
                .path("/api/models/12/infer")
                .header("content-type", "application/json")
                .body(native_body.clone())
                .reply(&infer)
                .await,
        ),
        (
            "/v1/chat/completions",
            local_request()
                .method("POST")
                .path("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(r#"{"model":"over-long-model","messages":[{"role":"user","content":"hi"}]}"#)
                .reply(&openai)
                .await,
        ),
        (
            "/v1/responses",
            local_request()
                .method("POST")
                .path("/v1/responses")
                .header("content-type", "application/json")
                .body(r#"{"model":"over-long-model","input":"hi"}"#)
                .reply(&openai)
                .await,
        ),
    ];
    for (path, response) in replies {
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "{path}: {:?}",
            String::from_utf8_lossy(response.body())
        );
        let body = String::from_utf8_lossy(response.body());
        assert!(
            body.contains(OVER_LONG_MESSAGE),
            "{path} keeps the message: {body}"
        );
        assert!(
            !body.contains("LLM execution error"),
            "{path} does not repeat the pack's wrapper: {body}"
        );
    }
}

#[tokio::test]
async fn an_over_long_prompt_refused_by_a_pack_is_delivered_inside_the_stream_on_the_streaming_routes(
) {
    let (_infer, stream, openai) = over_long_routes();
    let native_body = format!(r#"{{{GEN_INPUT}}}"#);
    let replies = [
        (
            "/api/models/12/infer/stream",
            local_request()
                .method("POST")
                .path("/api/models/12/infer/stream")
                .header("content-type", "application/json")
                .body(native_body)
                .reply(&stream)
                .await,
        ),
        (
            "/v1/chat/completions (stream)",
            local_request()
                .method("POST")
                .path("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(r#"{"model":"over-long-model","stream":true,"messages":[{"role":"user","content":"hi"}]}"#)
                .reply(&openai)
                .await,
        ),
        (
            "/v1/responses (stream)",
            local_request()
                .method("POST")
                .path("/v1/responses")
                .header("content-type", "application/json")
                .body(r#"{"model":"over-long-model","stream":true,"input":"hi"}"#)
                .reply(&openai)
                .await,
        ),
    ];
    for (path, response) in replies {
        // the response starts at once, so the status line is 200 and the error travels in the stream
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "{path}: {:?}",
            String::from_utf8_lossy(response.body())
        );
        let body = String::from_utf8_lossy(response.body());
        assert!(
            body.contains(OVER_LONG_MESSAGE),
            "{path} delivers the message inside the stream: {body}"
        );
        assert!(
            !body.contains("LLM execution error"),
            "{path} does not repeat the pack's wrapper: {body}"
        );
    }
}

/// The three route sets over one model served by [`OverLongPackEngine`].
type TestRoute = warp::filters::BoxedFilter<(warp::reply::Response,)>;

fn over_long_routes() -> (TestRoute, TestRoute, TestRoute) {
    const MODEL_ID: u32 = 12;
    let registry = Arc::new(ModelRegistry::new());
    registry.register(ModelInfo::new(
        MODEL_ID,
        "over-long-model".to_string(),
        "1".to_string(),
        "llm".to_string(),
        "cpu".to_string(),
        "all".to_string(),
        "/tmp/over-long-model.aimod".to_string(),
    ));
    let models = ModelManager::new(registry);
    let engine: EngineHandle = Arc::new(OverLongPackEngine);
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/tmp/over-long-model.aimod"),
        Arc::new(pool),
        vec![],
    );
    let inference = test_inference_service(models.clone());
    let infer = build_model_infer_route(ModelInferRouteConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: inference.clone(),
        log_sensitive_ids: false,
        rag: generation_rag("over-long-infer-rag"),
    });
    let stream = build_model_infer_stream_route(ModelInferStreamRouteConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: inference.clone(),
        log_sensitive_ids: false,
        rag: generation_rag("over-long-stream-rag"),
    });
    let openai = build_openai_routes(OpenAiRoutesConfig {
        models,
        inference,
        auth: open_auth(),
    });
    (infer, stream, openai)
}
