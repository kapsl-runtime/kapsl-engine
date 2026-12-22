//! A request for a model that was unloaded while idle: the reload it
//! starts, and what each route answers when the reload is refused.

use crate::models::{
    build_model_infer_route, build_model_infer_stream_route, ModelInferRouteConfig,
};
use crate::openai::{build_openai_routes, OpenAiRoutesConfig};
use crate::route_tests::{
    generation_rag, local_request, open_auth, test_pressure_config, OpenAiTestEngine, GEN_INPUT,
};
use kapsl_core::{ModelInfo, ModelRegistry};
use kapsl_engine_api::{EngineError, EngineHandle};
use kapsl_engine_core::runtime::memory::DevicePoolError;
use kapsl_engine_core::runtime::model::{
    BackendLoadFailure, IdleReloadError, IdleReloader, IdleUnloadConfig, LoadedModel, ModelManager,
    Preempted,
};
use kapsl_engine_core::runtime::resources::{
    ModelTelemetry, ResourcePressure, RuntimePressureState,
};
use kapsl_engine_core::runtime::serving::InferenceService;
use kapsl_engine_core::DynError;
use kapsl_scheduler::{ReplicaPool, Scheduler};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use warp::http::StatusCode;

/// A model the idle unloader stopped, with idle reload on. `reload` decides
/// how the reload a request triggers ends.
fn idle_unloaded_model(
    reload: Result<(), IdleReloadError>,
) -> (Arc<ModelManager>, Arc<InferenceService>) {
    let (models, inference, _) = counted_idle_unloaded_model(reload);
    (models, inference)
}

/// [`idle_unloaded_model`], also counting the loads its reloader starts.
fn counted_idle_unloaded_model(
    reload: Result<(), IdleReloadError>,
) -> (Arc<ModelManager>, Arc<InferenceService>, Arc<AtomicUsize>) {
    const MODEL_ID: u32 = 7;
    let loads = Arc::new(AtomicUsize::new(0));
    let registry = Arc::new(ModelRegistry::new());
    registry.register(ModelInfo::new(
        MODEL_ID,
        "test-model".to_string(),
        "1".to_string(),
        "gguf".to_string(),
        "cpu".to_string(),
        "all".to_string(),
        "/tmp/test-model.aimod".to_string(),
    ));
    let models = ModelManager::new(registry);
    models.configure_idle_unload(IdleUnloadConfig {
        reload_on_request: true,
        ..IdleUnloadConfig::default()
    });
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/tmp/test-model.aimod"),
        Arc::new(ReplicaPool::new()),
        vec![],
    );
    models.begin_idle_unload(MODEL_ID);
    models.stop_runtime(MODEL_ID);

    let reloader = IdleReloader::new(models.clone(), Duration::from_secs(10), {
        let loads = loads.clone();
        move |_,
              _,
              _|
              -> futures::future::BoxFuture<'static, Result<LoadedModel, IdleReloadError>> {
            loads.fetch_add(1, Ordering::SeqCst);
            let reload = reload.clone();
            Box::pin(async move {
                reload.map(|()| {
                    let engine: EngineHandle = Arc::new(OpenAiTestEngine);
                    let scheduler =
                        Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
                    let pool = ReplicaPool::new();
                    pool.add_replica(0, scheduler);
                    (Arc::new(pool), Vec::new())
                })
            })
        }
    });
    let inference = InferenceService::new_with_idle_reloader(
        models.clone(),
        ResourcePressure::new(
            Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
            test_pressure_config(),
        ),
        Arc::new(ModelTelemetry::default()),
        reloader,
    );
    (models, inference, loads)
}

fn memory_held_by_training() -> IdleReloadError {
    IdleReloadError::MemoryUnavailable {
        message: "model 7 was stopped for being idle and cannot be reloaded right now: the memory it needs is in use, possibly by a training job".to_string(),
    }
}

#[tokio::test]
async fn an_idle_unloaded_model_stays_advertised_and_a_chat_request_reloads_it() {
    let (models, inference) = idle_unloaded_model(Ok(()));
    let routes = build_openai_routes(OpenAiRoutesConfig {
        auth: open_auth(),
        models: models.clone(),
        inference,
    });

    let listed = local_request().path("/v1/models").reply(&routes).await;
    let listed: serde_json::Value = serde_json::from_slice(listed.body()).expect("models json");
    assert_eq!(listed["data"].as_array().expect("data array").len(), 1);
    assert!(!models.contains_pool(7));

    let response = local_request()
        .method("POST")
        .path("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#)
        .reply(&routes)
        .await;
    assert_eq!(response.status(), StatusCode::OK, "{:?}", response.body());
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("chat json");
    assert_eq!(body["choices"][0]["message"]["content"], "hello from Kapsl");
    assert!(models.contains_pool(7));
    assert!(!models.is_idle_unloaded(7));
}

#[tokio::test]
async fn openai_requests_get_503_and_retry_after_when_the_idle_reload_is_denied() {
    let (models, inference) = idle_unloaded_model(Err(memory_held_by_training()));
    let routes = build_openai_routes(OpenAiRoutesConfig {
        auth: open_auth(),
        models: models.clone(),
        inference,
    });

    for (path, body) in [
        (
            "/v1/chat/completions",
            r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#,
        ),
        ("/v1/responses", r#"{"model":"test-model","input":"hi"}"#),
    ] {
        let response = local_request()
            .method("POST")
            .path(path)
            .header("content-type", "application/json")
            .body(body)
            .reply(&routes)
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE, "{path}");
        assert_eq!(response.headers()["retry-after"], "10", "{path}");
        let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
        assert_eq!(body["error"]["type"], "server_error", "{path}");
        let message = body["error"]["message"].as_str().expect("message");
        assert!(message.contains("test-model"), "{message}");
        assert!(message.contains("training job"), "{message}");
    }
    assert!(!models.contains_pool(7));
    assert!(models.reloads_on_request(7), "a later request tries again");
}

#[tokio::test]
async fn native_infer_routes_report_a_denied_idle_reload_as_unavailable() {
    let (models, inference) = idle_unloaded_model(Err(memory_held_by_training()));
    let infer = build_model_infer_route(ModelInferRouteConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: inference.clone(),
        log_sensitive_ids: false,
        rag: generation_rag("idle-reload-infer-rag"),
    });
    let stream = build_model_infer_stream_route(ModelInferRouteConfig {
        auth: open_auth(),
        models: models.clone(),
        inference,
        log_sensitive_ids: false,
        rag: generation_rag("idle-reload-stream-rag"),
    });

    let responses = [
        local_request()
            .method("POST")
            .path("/api/models/7/infer")
            .header("content-type", "application/json")
            .body(format!(r#"{{{GEN_INPUT}}}"#))
            .reply(&infer)
            .await,
        local_request()
            .method("POST")
            .path("/api/models/7/infer/stream")
            .header("content-type", "application/json")
            .body(format!(r#"{{{GEN_INPUT}}}"#))
            .reply(&stream)
            .await,
    ];
    for response in responses {
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        // The header matches the OpenAI routes; the body keeps its field.
        assert_eq!(response.headers()["retry-after"], "10");
        let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
        assert_eq!(body["reason"], "idle_reload_memory_unavailable");
        assert_eq!(body["retry_after_seconds"], 10);
        assert!(body["error"]
            .as_str()
            .expect("error")
            .contains("training job"));
    }

    // A model that is simply unknown keeps its 404.
    let unknown = local_request()
        .method("POST")
        .path("/api/models/99/infer")
        .header("content-type", "application/json")
        .body(format!(r#"{{{GEN_INPUT}}}"#))
        .reply(&infer)
        .await;
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
    assert!(unknown.headers().get("retry-after").is_none());
}

/// The failure seen on a GPU shared with training: the backend pack of an
/// idle reload ran out of CUDA memory and refused the load.
#[tokio::test]
async fn a_backend_out_of_memory_idle_reload_is_503_with_retry_after_also_when_cached() {
    let load_error: DynError = Box::new(BackendLoadFailure::new(
        "Failed to load model 7 on device 0",
        EngineError::resource_exhausted(
            "CUDA out of memory. Tried to allocate 260.00 MiB. Process 27985 has 21.83 GiB memory in use.",
        ),
    ));
    let (models, inference, loads) = counted_idle_unloaded_model(Err(
        IdleReloadError::from_load_error(7, load_error.as_ref()),
    ));
    let routes = build_openai_routes(OpenAiRoutesConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: inference.clone(),
    });

    // The first request runs the reload; the second gets its cached failure.
    for attempt in 1..=2 {
        let response = local_request()
            .method("POST")
            .path("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#)
            .reply(&routes)
            .await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "attempt {attempt}"
        );
        assert_eq!(response.headers()["retry-after"], "10", "attempt {attempt}");
        let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
        let message = body["error"]["message"].as_str().expect("message");
        assert!(
            message.contains("cannot be reloaded right now"),
            "{message}"
        );
        assert!(message.contains("CUDA out of memory"), "{message}");
        assert!(message.contains("21.83 GiB memory in use"), "{message}");
    }
    assert_eq!(loads.load(Ordering::SeqCst), 1);

    let infer = build_model_infer_route(ModelInferRouteConfig {
        auth: open_auth(),
        models: models.clone(),
        inference,
        log_sensitive_ids: false,
        rag: generation_rag("idle-reload-planner-oom-rag"),
    });
    let response = local_request()
        .method("POST")
        .path("/api/models/7/infer")
        .header("content-type", "application/json")
        .body(format!(r#"{{{GEN_INPUT}}}"#))
        .reply(&infer)
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["reason"], "idle_reload_memory_unavailable");
    assert_eq!(body["retry_after_seconds"], 10);
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(models.reloads_on_request(7), "a later request tries again");
}

/// The failure seen on a GPU that another process had filled: the CUDA pool
/// sizing refused the reload, and the route answered 500 without Retry-After.
#[tokio::test]
async fn a_pool_sizing_refusal_of_an_idle_reload_is_503_with_retry_after_also_when_cached() {
    let load_error: DynError = Box::new(DevicePoolError::capacity_refused(
        "automatic CUDA pool sizing failed on device 0: planned external memory (759835488) leaves no safe pool capacity in the 446850663-byte budget",
    ));
    let (models, inference, loads) = counted_idle_unloaded_model(Err(
        IdleReloadError::from_load_error(7, load_error.as_ref()),
    ));
    let routes = build_openai_routes(OpenAiRoutesConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: inference.clone(),
    });

    // The first request runs the reload; the second gets its cached failure.
    for attempt in 1..=2 {
        let response = local_request()
            .method("POST")
            .path("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#)
            .reply(&routes)
            .await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "attempt {attempt}"
        );
        assert_eq!(response.headers()["retry-after"], "10", "attempt {attempt}");
        let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
        let message = body["error"]["message"].as_str().expect("message");
        assert!(message.contains("no safe pool capacity"), "{message}");
    }
    assert_eq!(loads.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn an_internal_device_pool_fault_of_an_idle_reload_stays_500_without_retry_after() {
    let load_error: DynError = Box::new(DevicePoolError::from(
        "CUDA device 0 has no runtime memory authority".to_string(),
    ));
    let (models, inference) = idle_unloaded_model(Err(IdleReloadError::from_load_error(
        7,
        load_error.as_ref(),
    )));
    let routes = build_openai_routes(OpenAiRoutesConfig {
        models,
        inference,
        auth: open_auth(),
    });

    let response = local_request()
        .method("POST")
        .path("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#)
        .reply(&routes)
        .await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(response.headers().get("retry-after").is_none());
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    let message = body["error"]["message"].as_str().expect("message");
    assert!(message.contains("no runtime memory authority"), "{message}");
}

#[tokio::test]
async fn other_backend_failures_of_an_idle_reload_stay_500_without_retry_after() {
    let load_error: DynError = Box::new(BackendLoadFailure::new(
        "Failed to load model 7 on device 0",
        EngineError::backend("--max-model-len must be positive"),
    ));
    let (models, inference) = idle_unloaded_model(Err(IdleReloadError::from_load_error(
        7,
        load_error.as_ref(),
    )));
    let routes = build_openai_routes(OpenAiRoutesConfig {
        models,
        inference,
        auth: open_auth(),
    });

    let response = local_request()
        .method("POST")
        .path("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#)
        .reply(&routes)
        .await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(response.headers().get("retry-after").is_none());
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    let message = body["error"]["message"].as_str().expect("message");
    assert!(message.contains("could not be reloaded"), "{message}");
    assert!(
        message.contains("--max-model-len must be positive"),
        "{message}"
    );
}

/// A model that memory reclaim stopped, on an engine started without
/// `--idle-reload`: no request reloads it, so the runtime does, and until it
/// has the request is told to retry. The 0.3.3 answer was a 404.
fn reclaim_stopped_model() -> (Arc<ModelManager>, Arc<InferenceService>) {
    reclaim_stopped_model_for(Some(9))
}

fn reclaim_stopped_model_for(by_model: Option<u32>) -> (Arc<ModelManager>, Arc<InferenceService>) {
    const MODEL_ID: u32 = 7;
    let registry = Arc::new(ModelRegistry::new());
    registry.register(ModelInfo::new(
        MODEL_ID,
        "test-model".to_string(),
        "1".to_string(),
        "gguf".to_string(),
        "cpu".to_string(),
        "all".to_string(),
        "/tmp/test-model.aimod".to_string(),
    ));
    let models = ModelManager::new(registry);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/tmp/test-model.aimod"),
        Arc::new(ReplicaPool::new()),
        vec![],
    );
    models.begin_preemption(
        MODEL_ID,
        Preempted {
            by_model,
            held: Vec::new(),
        },
    );
    models.stop_runtime(MODEL_ID);
    let inference = InferenceService::new(
        models.clone(),
        ResourcePressure::new(
            Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
            test_pressure_config(),
        ),
        Arc::new(ModelTelemetry::default()),
    );
    (models, inference)
}

#[tokio::test]
async fn openai_requests_for_a_model_reclaim_stopped_get_503_and_retry_after_not_404() {
    let (models, inference) = reclaim_stopped_model();
    let routes = build_openai_routes(OpenAiRoutesConfig {
        auth: open_auth(),
        models,
        inference,
    });
    for (path, body) in [
        (
            "/v1/chat/completions",
            r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#,
        ),
        ("/v1/responses", r#"{"model":"7","input":"hi"}"#),
    ] {
        let response = local_request()
            .method("POST")
            .path(path)
            .header("content-type", "application/json")
            .body(body)
            .reply(&routes)
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE, "{path}");
        assert_eq!(response.headers()["retry-after"], "15", "{path}");
    }
}

#[tokio::test]
async fn native_infer_for_a_model_reclaim_stopped_is_503_with_retry_after_not_404() {
    let (models, inference) = reclaim_stopped_model();
    let infer = build_model_infer_route(ModelInferRouteConfig {
        auth: open_auth(),
        models,
        inference,
        log_sensitive_ids: false,
        rag: generation_rag("reclaim-stopped-infer-rag"),
    });
    let response = local_request()
        .method("POST")
        .path("/api/models/7/infer")
        .header("content-type", "application/json")
        .body(format!(r#"{{{GEN_INPUT}}}"#))
        .reply(&infer)
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()["retry-after"], "15");
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["reason"], "model_preempted");
}

/// Memory pressure with no model loading stops a model for no model in
/// particular. It is still a 503 with `Retry-After`, not a 404.
#[tokio::test]
async fn requests_for_a_model_pressure_stopped_with_nothing_loading_are_503_not_404() {
    let (models, inference) = reclaim_stopped_model_for(None);
    let routes = build_openai_routes(OpenAiRoutesConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: inference.clone(),
    });
    let response = local_request()
        .method("POST")
        .path("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#)
        .reply(&routes)
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()["retry-after"], "15");
    let infer = build_model_infer_route(ModelInferRouteConfig {
        auth: open_auth(),
        models,
        inference,
        log_sensitive_ids: false,
        rag: generation_rag("pressure-stopped-infer-rag"),
    });
    let response = local_request()
        .method("POST")
        .path("/api/models/7/infer")
        .header("content-type", "application/json")
        .body(format!(r#"{{{GEN_INPUT}}}"#))
        .reply(&infer)
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()["retry-after"], "15");
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["reason"], "model_preempted");
    assert!(body["error"]
        .as_str()
        .expect("error")
        .contains("memory pressure"));
}
