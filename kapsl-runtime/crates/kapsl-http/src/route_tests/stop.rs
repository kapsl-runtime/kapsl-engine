//! POST /api/models/:id/stop and /remove, and the refusals of a start that
//! loads nothing: the status and the body, as written, of each reply, and
//! what the request leaves behind.

use crate::models::{build_model_lifecycle_routes, ModelLifecycleRoutesConfig};
use crate::route_tests::local_request;
use crate::route_tests::start::{runtime_and_model, start_bytes};
use kapsl_core::{ModelInfo, ModelStatus};
use kapsl_engine_core::runtime::model::ModelRuntime;
use kapsl_scheduler::ReplicaPool;
use std::path::Path;
use std::sync::Arc;
use warp::http::StatusCode;

async fn post(runtime: &Arc<ModelRuntime>, path: &str) -> (StatusCode, String) {
    let routes = build_model_lifecycle_routes(ModelLifecycleRoutesConfig {
        model_runtime: runtime.clone(),
    });
    let response = local_request()
        .method("POST")
        .path(path)
        .reply(&routes)
        .await;
    let written = String::from_utf8(response.body().to_vec()).expect("UTF-8 reply");
    (response.status(), written)
}

fn listed(model_id: u32) -> ModelInfo {
    ModelInfo::new(
        model_id,
        "model".to_string(),
        "1".to_string(),
        "gguf".to_string(),
        "cpu".to_string(),
        "basic".to_string(),
        "/cache/extracted.gguf".to_string(),
    )
}

/// List model `model_id` as loaded from `package`, with no replica.
fn install(runtime: &ModelRuntime, model_id: u32, package: &Path) {
    let models = runtime.models();
    models.registry().upsert(listed(model_id));
    models.install_loaded(
        model_id,
        package.to_path_buf(),
        Arc::new(ReplicaPool::new()),
        Vec::new(),
    );
}

#[tokio::test]
async fn a_stopped_model_stays_listed_and_keeps_its_package() {
    let (runtime, package) = runtime_and_model("stop-loaded");
    install(&runtime, 3, &package);

    let (status, reply) = post(&runtime, "/api/models/3/stop").await;

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply, r#"{"message":"Model 3 stopped successfully"}"#);
    let models = runtime.models();
    assert!(!models.contains_pool(3));
    assert_eq!(
        models.registry().get(3).expect("still listed").status,
        ModelStatus::Inactive
    );
    assert_eq!(models.model_path(3), Some(package));

    let (status, reply) = post(&runtime, "/api/models/3/stop").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(reply, r#"{"error":"Model ID 3 not found"}"#);
}

/// Stopping a model the idle unloader stopped cancels the reload its next
/// request would start.
#[tokio::test]
async fn stopping_an_idle_unloaded_model_keeps_it_down() {
    let (runtime, package) = runtime_and_model("stop-idle");
    install(&runtime, 3, &package);
    runtime.models().begin_idle_unload(3);
    runtime.stop_model_and_replicas(3).expect("idle stop");
    assert!(runtime.models().is_idle_unloaded(3));

    let (status, reply) = post(&runtime, "/api/models/3/stop").await;

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(
        reply,
        r#"{"message":"Model 3 was already stopped for being idle; it will stay stopped until started"}"#
    );
    assert!(!runtime.models().is_idle_unloaded(3));
}

/// A replica is removed with its model and the model's other replicas.
#[tokio::test]
async fn removing_a_replica_removes_its_model() {
    let (runtime, package) = runtime_and_model("remove-replica");
    install(&runtime, 3, &package);
    runtime.models().registry().upsert(ModelInfo::new_replica(
        1001,
        1,
        3,
        "model".to_string(),
        "1".to_string(),
        "gguf".to_string(),
        "cpu".to_string(),
        "basic".to_string(),
        "/cache/extracted.gguf".to_string(),
    ));

    let (status, reply) = post(&runtime, "/api/models/1001/remove").await;

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply, r#"{"message":"Model 3 removed successfully"}"#);
    let models = runtime.models();
    assert!(models.registry().list().is_empty());
    assert!(!models.contains_pool(3));
    assert_eq!(models.model_path(3), None);

    let (status, reply) = post(&runtime, "/api/models/1001/remove").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(reply, r#"{"error":"Model ID 1001 not found"}"#);
}

#[tokio::test]
async fn a_start_under_a_taken_id_is_refused() {
    let (runtime, package) = runtime_and_model("start-taken");
    install(&runtime, 3, &package);
    let request = serde_json::json!({"model_id": 3, "model_path": package.to_string_lossy()});

    let (status, reply) = start_bytes(&runtime, "/api/models/start", request.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(reply, r#"{"error":"Model ID 3 already exists"}"#);

    // Without a pool, what the registry lists decides.
    let models = runtime.models();
    models.stop_runtime(3);
    for (steps, expected) in [
        (
            &[ModelStatus::Active][..],
            r#"{"error":"Model ID 3 already exists (status: Active)"}"#,
        ),
        (
            &[
                ModelStatus::Stopping,
                ModelStatus::Inactive,
                ModelStatus::Starting,
            ],
            r#"{"error":"Model ID 3 is already starting"}"#,
        ),
    ] {
        for step in steps {
            models
                .registry()
                .set_status(3, *step)
                .expect("a step the registry allows");
        }
        let (status, reply) = start_bytes(&runtime, "/api/models/start", request.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(reply, expected);
    }
}

/// A stopped model is listed as starting from the reply on: its load has not
/// run yet on this test's one thread.
#[tokio::test]
async fn a_model_started_again_is_listed_as_starting() {
    let (runtime, package) = runtime_and_model("start-again-listed");
    install(&runtime, 3, &package);
    let (status, reply) = post(&runtime, "/api/models/3/stop").await;
    assert_eq!(status, StatusCode::OK, "{reply}");

    let (status, reply) = start_bytes(
        &runtime,
        "/api/models/start",
        serde_json::json!({"model_id": 3}),
    )
    .await;

    assert_eq!(status, StatusCode::ACCEPTED, "{reply}");
    let listed = runtime.models().registry().get(3).expect("still listed");
    assert_eq!(listed.status, ModelStatus::Starting);
    assert_eq!(listed.device, "pending");
}

/// A start that gave the model its ID gives the ID back when it loads
/// nothing, so the next start gets it.
#[tokio::test]
async fn a_failed_start_gives_its_id_back() {
    let (runtime, package) = runtime_and_model("start-gives-back");
    let missing = package.with_file_name("missing.gguf");
    let next = runtime.models().allocate_model_id();
    runtime.models().release_model_id(next);

    let (status, reply) = start_bytes(
        &runtime,
        "/api/models/start",
        serde_json::json!({"model_path": missing.to_string_lossy()}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let refusal: serde_json::Value = serde_json::from_str(&reply).expect("JSON reply");
    assert_eq!(
        refusal,
        serde_json::json!({"error": format!("Model path does not exist: {missing:?}")})
    );

    // The file is no usable model, so this one fails while it loads.
    let (status, reply) = start_bytes(
        &runtime,
        "/api/models/start?wait=true",
        serde_json::json!({"model_path": package.to_string_lossy()}),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{reply}");
    assert!(runtime.models().registry().list().is_empty());
    assert_eq!(runtime.models().allocate_model_id(), next);
}
