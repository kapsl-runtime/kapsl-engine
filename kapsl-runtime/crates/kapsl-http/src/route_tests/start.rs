//! POST /api/models/start: a serving backend chosen by the request, and
//! starting a stopped model again by its ID.

use crate::models::{build_model_lifecycle_routes, ModelLifecycleRoutesConfig};
use crate::route_tests::{local_request, unique_temp_path};
use kapsl_core::{ModelInfo, ModelRegistry};
use kapsl_engine_core::runtime::model::load_plan::{
    ModelLoadDefaults, ModelLoadOptions, ModelLoadPlanner,
};
use kapsl_engine_core::runtime::model::{ModelManager, ModelRuntime};
use kapsl_engine_core::runtime::resources::RuntimeResources;
use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
use kapsl_scheduler::ReplicaPool;
use std::path::PathBuf;
use std::sync::Arc;
use warp::http::StatusCode;

fn cpu_host() -> Arc<DeviceInfo> {
    Arc::new(DeviceInfo {
        cpu_cores: 4,
        total_memory: 8 * 1024 * 1024 * 1024,
        os_type: "linux".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: vec![Device {
            id: 0,
            name: "test-cpu".to_string(),
            backend: DeviceBackend::Cpu,
            memory_mb: 0,
            compute_units: 4,
            pci_bus_id: None,
            partition_id: None,
            driver_version: None,
            cuda_version: None,
            compute_capability: None,
            utilization_gpu_pct: None,
            temperature_c: None,
            supports_fp16: false,
            supports_int8: false,
        }],
    })
}

/// A CPU runtime whose defaults name no serving backend, and a raw GGUF
/// model file, which names none either.
pub(super) fn runtime_and_model(name: &str) -> (Arc<ModelRuntime>, PathBuf) {
    let device_info = cpu_host();
    let planner = Arc::new(ModelLoadPlanner::new(
        device_info.clone(),
        ModelLoadDefaults {
            batch_size: 1,
            scheduler_queue_size: 1,
            scheduler_max_micro_batch: 1,
            scheduler_queue_delay_ms: 0,
            options: ModelLoadOptions::new("data-parallel", 1),
        },
    ));
    let resources = RuntimeResources::new(device_info.as_ref()).expect("runtime resources");
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    let metrics = kapsl_monitor::metrics::KapslMetrics::new(&Arc::new(prometheus::Registry::new()));
    let runtime = Arc::new(ModelRuntime::new(planner, resources, models, metrics));

    let dir = unique_temp_path(name);
    std::fs::create_dir_all(&dir).expect("model directory");
    let model = dir.join("model.gguf");
    std::fs::write(&model, b"GGUF").expect("model file");
    (runtime, model)
}

/// A value that cannot be a backend id, and pack settings that are not an
/// object, are refused before anything is loaded.
#[tokio::test]
async fn a_serving_backend_that_is_no_backend_id_is_a_bad_request() {
    let (runtime, model) = runtime_and_model("start-unknown-backend");
    let routes = build_model_lifecycle_routes(ModelLifecycleRoutesConfig {
        model_runtime: runtime.clone(),
    });

    for request in [
        serde_json::json!({"serving_backend": "not a backend!"}),
        serde_json::json!({"serving_backend": 7}),
        serde_json::json!({"placement": "vm"}),
        serde_json::json!({"pack_settings": ["threads=4"]}),
    ] {
        let mut body = request.clone();
        body["model_path"] = model.to_string_lossy().into();
        let response = local_request()
            .method("POST")
            .path("/api/models/start?wait=true")
            .json(&body)
            .reply(&routes)
            .await;

        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{request}");
        assert!(runtime.models().registry().list().is_empty(), "{request}");
    }
}

/// The reply of a start request whose load failed, and its error.
async fn failed_start(name: &str, request: serde_json::Value) -> String {
    let (runtime, model) = runtime_and_model(name);
    let routes = build_model_lifecycle_routes(ModelLifecycleRoutesConfig {
        model_runtime: runtime.clone(),
    });
    let mut body = request;
    body["model_path"] = model.to_string_lossy().into();

    let response = local_request()
        .method("POST")
        .path("/api/models/start?wait=true")
        .json(&body)
        .reply(&routes)
        .await;

    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("JSON reply");
    assert_eq!(
        response.status(),
        StatusCode::INTERNAL_SERVER_ERROR,
        "{body}"
    );
    assert_eq!(body["status"], "failed", "{body}");
    body["error"].as_str().expect("error message").to_string()
}

/// Every model is served by a backend pack. This runtime has no pack index
/// to find one in, so a start fails and says so, whatever backend or pack
/// settings it asks for: nothing is served in-process instead.
#[tokio::test]
async fn a_start_without_backend_packs_fails_and_says_so() {
    for request in [
        serde_json::json!({}),
        serde_json::json!({"serving_backend": "tensorrt"}),
        serde_json::json!({"serving_backend": "llama_cpp"}),
        serde_json::json!({"serving_backend": "vllm"}),
        serde_json::json!({"pack_settings": {"threads": 4}}),
    ] {
        let error = failed_start("start-without-packs", request.clone()).await;
        assert!(
            error.contains("this engine has no backend packs to serve model `model`"),
            "{request}: {error}"
        );
    }
}

async fn start(runtime: &Arc<ModelRuntime>, body: serde_json::Value) -> (StatusCode, String) {
    let routes = build_model_lifecycle_routes(ModelLifecycleRoutesConfig {
        model_runtime: runtime.clone(),
    });
    let response = local_request()
        .method("POST")
        .path("/api/models/start?wait=true")
        .json(&body)
        .reply(&routes)
        .await;
    let reply: serde_json::Value = serde_json::from_slice(response.body()).expect("JSON reply");
    (
        response.status(),
        reply["error"].as_str().unwrap_or_default().to_string(),
    )
}

#[tokio::test]
async fn a_start_without_a_path_needs_a_model_that_has_one() {
    let (runtime, _model) = runtime_and_model("start-no-path");

    let (status, error) = start(&runtime, serde_json::json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.contains("`model_path`"), "{error}");

    let (status, error) = start(&runtime, serde_json::json!({"model_id": 7})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.contains("no package to start again"), "{error}");
    assert!(runtime.models().registry().list().is_empty());
}

/// The registry lists a loaded package by its extracted model file, which has
/// no manifest. Starting the model again must load the package.
#[tokio::test]
async fn a_stopped_model_starts_again_from_its_package() {
    let (runtime, package) = runtime_and_model("start-again-package");
    let models = runtime.models();
    models.registry().register(ModelInfo::new(
        3,
        "model".to_string(),
        "1".to_string(),
        "gguf".to_string(),
        "cpu".to_string(),
        "basic".to_string(),
        "/cache/extracted.gguf".to_string(),
    ));
    models.install_loaded(3, package.clone(), Arc::new(ReplicaPool::new()), Vec::new());
    runtime.stop_model_and_replicas(3).expect("stop");

    // The file is no usable model, so the load fails after it was looked up.
    let (status, error) = start(&runtime, serde_json::json!({"model_id": 3})).await;

    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
    let listed = models.registry().get(3).expect("still listed").model_path;
    assert_eq!(
        PathBuf::from(listed).canonicalize().expect("listed path"),
        package.canonicalize().expect("package path")
    );
}

/// Starting a failed model again repeats the load that failed, with the
/// options and pack settings it asked for, unless the request names others.
#[tokio::test]
async fn starting_a_failed_model_again_keeps_its_options() {
    let (runtime, model) = runtime_and_model("start-again-options");
    let kept = || format!("{:?}", runtime.kept_load(7).expect("a kept load").1);

    let first = serde_json::json!({
        "model_id": 7,
        "model_path": model.to_string_lossy(),
        "serving_backend": "vllm",
        "pack_settings": {"threads": 4},
    });
    let (status, error) = start(&runtime, first).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");

    let (status, error) = start(&runtime, serde_json::json!({"model_id": 7})).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
    let options = kept();
    assert!(
        options.contains("vllm") && options.contains("threads"),
        "{options}"
    );

    let other = serde_json::json!({"model_id": 7, "serving_backend": "sglang"});
    let (status, error) = start(&runtime, other).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
    let options = kept();
    assert!(options.contains("sglang"), "{options}");
    assert!(!options.contains("threads"), "{options}");
}

/// The status and the body, as written, of a start request.
pub(super) async fn start_bytes(
    runtime: &Arc<ModelRuntime>,
    path: &str,
    body: serde_json::Value,
) -> (StatusCode, String) {
    let routes = build_model_lifecycle_routes(ModelLifecycleRoutesConfig {
        model_runtime: runtime.clone(),
    });
    let response = local_request()
        .method("POST")
        .path(path)
        .json(&body)
        .reply(&routes)
        .await;
    let written = String::from_utf8(response.body().to_vec()).expect("UTF-8 reply");
    (response.status(), written)
}

/// The start route's replies keep the bytes they had before they were a
/// `StartModelReply`: a refusal is its error alone and a queued load its
/// message and ID, as inline structs wrote them, and a failed waited load
/// has the keys `serde_json::json!` wrote, sorted.
#[tokio::test]
async fn start_replies_keep_their_bytes() {
    let (runtime, model) = runtime_and_model("start-reply-bytes");
    let model_path = model.to_string_lossy().to_string();

    let (status, refused) = start_bytes(&runtime, "/api/models/start", serde_json::json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        refused,
        r#"{"error":"Provide `model_path`, or the `model_id` of a stopped model to start it again"}"#
    );

    let (status, refused) = start_bytes(
        &runtime,
        "/api/models/start",
        serde_json::json!({"model_path": model_path, "max_queue_wait_seconds": -1.0}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        refused,
        r#"{"error":"`max_queue_wait_seconds` must be a number of seconds, 0 or more"}"#
    );

    let (status, failed) = start_bytes(
        &runtime,
        "/api/models/start?wait=true",
        serde_json::json!({"model_path": model_path, "model_id": 5}),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{failed}");
    let error = serde_json::from_str::<serde_json::Value>(&failed).unwrap()["error"].clone();
    assert!(error.is_string(), "{failed}");
    assert_eq!(
        failed,
        serde_json::json!({"error": error, "model_id": 5, "status": "failed"}).to_string()
    );

    // Last, as its load goes on after the reply.
    let (status, queued) = start_bytes(
        &runtime,
        "/api/models/start",
        serde_json::json!({"model_path": model_path, "model_id": 4}),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{queued}");
    assert_eq!(queued, r#"{"message":"Model load started","model_id":4}"#);
}
