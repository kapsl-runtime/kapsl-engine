//! POST /api/models/start with a serving backend chosen by the request.

use crate::models::{build_model_lifecycle_routes, ModelLifecycleRoutesConfig};
use crate::route_tests::{local_request, unique_temp_path};
use kapsl_core::{EngineKind, ModelRegistry};
use kapsl_engine_core::runtime::model::load_plan::{
    BackendLoadTuning, BackendTuningProvider, ModelLoadDefaults, ModelLoadOptions, ModelLoadPlanner,
};
use kapsl_engine_core::runtime::model::{ModelManager, ModelRuntime, NoBackendPacks};
use kapsl_engine_core::runtime::resources::RuntimeResources;
use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
use std::path::PathBuf;
use std::sync::Arc;
use warp::http::StatusCode;

struct NoTuning;

impl BackendTuningProvider for NoTuning {
    fn resolve(&self, _model_id: u32, _engine_kind: EngineKind) -> BackendLoadTuning {
        BackendLoadTuning::None
    }
}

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
fn runtime_and_model(name: &str) -> (Arc<ModelRuntime>, PathBuf) {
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
        Arc::new(NoTuning),
    ));
    let resources = RuntimeResources::new(device_info.as_ref(), NoBackendPacks::shared())
        .expect("runtime resources");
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

/// Any backend id is a request for the backend pack that declares it. This
/// runtime has no pack index to find one in, and the load says so.
#[tokio::test]
async fn a_requested_backend_pack_needs_a_pack_index() {
    let error = failed_start(
        "start-pack-backend",
        serde_json::json!({"serving_backend": "tensorrt"}),
    )
    .await;
    assert!(
        error.contains("the requested serving backend `tensorrt` is served by a backend pack"),
        "{error}"
    );
}

/// Pack settings are for a backend pack chosen from the pack manifests: a
/// load that no such pack serves does not drop them silently.
#[tokio::test]
async fn pack_settings_are_refused_for_a_load_no_backend_pack_serves() {
    let error = failed_start(
        "start-pack-settings",
        serde_json::json!({"pack_settings": {"threads": 4}}),
    )
    .await;
    assert!(
        error.contains("`threads` was given as a pack setting"),
        "{error}"
    );
}

/// The request decides instead of the package, and is held to the model's
/// contract: a GGUF model cannot be served by vLLM, and the error says the
/// request asked for it.
#[tokio::test]
async fn a_requested_serving_backend_is_checked_against_the_model() {
    let (runtime, model) = runtime_and_model("start-requested-backend");
    let routes = build_model_lifecycle_routes(ModelLifecycleRoutesConfig {
        model_runtime: runtime.clone(),
    });

    let response = local_request()
        .method("POST")
        .path("/api/models/start?wait=true")
        .json(&serde_json::json!({
            "model_path": model.to_string_lossy(),
            "serving_backend": "vllm",
        }))
        .reply(&routes)
        .await;

    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("JSON reply");
    assert_eq!(
        response.status(),
        StatusCode::INTERNAL_SERVER_ERROR,
        "{body}"
    );
    assert_eq!(body["status"], "failed", "{body}");
    let error = body["error"].as_str().expect("error message");
    assert!(
        error.contains("the requested serving backend `vllm`"),
        "{error}"
    );
}
