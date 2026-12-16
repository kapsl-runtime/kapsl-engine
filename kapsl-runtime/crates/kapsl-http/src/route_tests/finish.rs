//! How a reply ended: the `finish_reason` and token counts of chat
//! completions and responses, from what the backend reports.

use crate::openai::{build_openai_routes, OpenAiRoutesConfig};
use crate::route_tests::{local_request, open_auth, test_inference_service};
use futures::StreamExt;
use kapsl_core::{ModelInfo, ModelRegistry};
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineHandle, EngineMetrics, EngineStream,
    GenerationFinishReason, GenerationOutcome, InferenceRequest, TensorDtype,
};
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_scheduler::{ReplicaPool, Scheduler};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use warp::http::StatusCode;

const PIECES: [&str; 2] = ["one ", "two"];

/// Replies `one two` in two chunks and reports the outcome it was given.
struct ReportingEngine(Option<GenerationOutcome>);

fn text(piece: &str) -> BinaryTensorPacket {
    BinaryTensorPacket::new(
        vec![1, piece.len() as i64],
        TensorDtype::Utf8,
        piece.as_bytes().to_vec(),
    )
    .expect("text packet")
}

fn report(request: &InferenceRequest, outcome: Option<GenerationOutcome>) {
    if let (Some(caller), Some(outcome)) = (request.cancellation.as_ref(), outcome) {
        caller.report_generation(outcome);
    }
}

#[async_trait::async_trait]
impl Engine for ReportingEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        report(request, self.0);
        Ok(text(&PIECES.concat()))
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let (request, outcome) = (request.clone(), self.0);
        // The report comes after the last chunk and before the stream's end.
        let end = futures::stream::once(async move { report(&request, outcome) })
            .filter_map(|()| async { None });
        Box::pin(futures::stream::iter(PIECES.map(|piece| Ok(text(piece)))).chain(end))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

async fn post(outcome: Option<GenerationOutcome>, path: &str, body: serde_json::Value) -> String {
    const MODEL_ID: u32 = 12;
    let registry = Arc::new(ModelRegistry::new());
    registry.register(ModelInfo::new(
        MODEL_ID,
        "m".to_string(),
        "1".to_string(),
        "llm".to_string(),
        "cpu".to_string(),
        "all".to_string(),
        "/tmp/m.aimod".to_string(),
    ));
    let models = ModelManager::new(registry);
    let engine: EngineHandle = Arc::new(ReportingEngine(outcome));
    let pool = ReplicaPool::new();
    pool.add_replica(
        0,
        Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None)),
    );
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/tmp/m.aimod"),
        Arc::new(pool),
        vec![],
    );
    let routes = build_openai_routes(OpenAiRoutesConfig {
        inference: test_inference_service(models.clone()),
        models,
        auth: open_auth(),
    });
    let response = local_request()
        .method("POST")
        .path(path)
        .header("content-type", "application/json")
        .body(body.to_string())
        .reply(&routes)
        .await;
    let body = String::from_utf8_lossy(response.body()).into_owned();
    assert_eq!(response.status(), StatusCode::OK, "{path}: {body}");
    body
}

async fn chat(
    outcome: Option<GenerationOutcome>,
    extra: serde_json::Value,
) -> (String, serde_json::Value) {
    let mut body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
    });
    let extra = extra.as_object().expect("object").clone();
    body.as_object_mut().expect("object").extend(extra);
    let reply = post(outcome, "/v1/chat/completions", body.clone()).await;
    if body["stream"] != true {
        let reply: serde_json::Value = serde_json::from_str(&reply).expect("chat json");
        return (
            reply["choices"][0]["finish_reason"]
                .as_str()
                .expect("finish reason")
                .to_string(),
            reply["usage"].clone(),
        );
    }
    let chunks: Vec<serde_json::Value> = reply
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("chunk json"))
        .collect();
    let finish = chunks
        .iter()
        .find_map(|chunk| chunk["choices"][0]["finish_reason"].as_str())
        .expect("finish reason");
    (
        finish.to_string(),
        chunks.last().expect("usage chunk")["usage"].clone(),
    )
}

fn outcome(finish_reason: GenerationFinishReason) -> Option<GenerationOutcome> {
    Some(GenerationOutcome::new(finish_reason, 12, 8))
}

/// Both ways to answer a chat completion, with usage.
fn reply_modes() -> [serde_json::Value; 2] {
    [
        serde_json::json!({}),
        serde_json::json!({"stream": true, "stream_options": {"include_usage": true}}),
    ]
}

#[tokio::test]
async fn chat_says_why_the_backend_stopped_and_counts_its_tokens() {
    for mode in reply_modes() {
        for (reason, expected) in [
            (GenerationFinishReason::Length, "length"),
            (GenerationFinishReason::Stop, "stop"),
        ] {
            let (finish, usage) = chat(outcome(reason), mode.clone()).await;
            assert_eq!(finish, expected, "{mode}");
            assert_eq!(usage["prompt_tokens"], 12, "{mode}");
            assert_eq!(usage["completion_tokens"], 8, "{mode}");
            assert_eq!(usage["total_tokens"], 20, "{mode}");
        }
    }
}

#[tokio::test]
async fn chat_without_a_report_falls_back_to_stop_and_estimates() {
    for mode in reply_modes() {
        let (finish, usage) = chat(None, mode.clone()).await;
        assert_eq!(finish, "stop", "{mode}");
        assert_eq!(usage["completion_tokens"], 2, "{mode}");
    }
}

#[tokio::test]
async fn a_stop_sequence_ends_a_reply_the_token_limit_also_cut() {
    for mut mode in reply_modes() {
        mode["stop"] = serde_json::json!("two");
        let (finish, _usage) = chat(outcome(GenerationFinishReason::Length), mode.clone()).await;
        assert_eq!(finish, "stop", "{mode}");
    }
}

#[tokio::test]
async fn a_response_cut_by_the_token_limit_is_incomplete() {
    let body = |stream: bool| serde_json::json!({"model": "m", "input": "hi", "stream": stream});
    for (reason, status) in [
        (GenerationFinishReason::Length, "incomplete"),
        (GenerationFinishReason::Stop, "completed"),
    ] {
        let reply = post(outcome(reason), "/v1/responses", body(false)).await;
        let reply: serde_json::Value = serde_json::from_str(&reply).expect("response json");
        assert_eq!(reply["status"], status);
        assert_eq!(reply["usage"]["input_tokens"], 12);
        assert_eq!(reply["usage"]["output_tokens"], 8);

        let reply = post(outcome(reason), "/v1/responses", body(true)).await;
        assert!(
            reply.contains(&format!("event: response.{status}\n")),
            "{reply}"
        );
    }
}
