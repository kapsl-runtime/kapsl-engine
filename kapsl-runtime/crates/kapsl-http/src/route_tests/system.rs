//! The routes around the inference API: static files, system state and
//! health, RAG queries and the engine's model browser.

use crate::engine::{build_engine_routes, PackageOperations};
use crate::memory_views::MemoryAuthorityView;
use crate::rag::build_rag_routes;
use crate::rag_service::RagService;
use crate::route_tests::{local_request, test_device_info, unique_temp_path, Keys};
use crate::static_files::build_static_routes;
use crate::system::build_system_routes;
use kapsl_core::{ModelInfo, ModelRegistry};
use kapsl_engine_core::runtime::memory::{
    MemoryAllocationClass, MemoryClaim, MemoryDomain, MemoryOwner, MemoryPlan,
};
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_engine_core::runtime::resources::{
    RuntimePressureState, RuntimeResources, RuntimeSamples,
};
use kapsl_rag::vector::SqliteVectorStore;
use kapsl_rag::FsDocStore;
use parking_lot::RwLock;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicU8;
use std::sync::Arc;
use warp::http::StatusCode;

#[tokio::test]
async fn test_static_routes_serve_embedded_index() {
    let routes = build_static_routes();

    let response = local_request().path("/").reply(&routes).await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = String::from_utf8_lossy(response.body());
    assert!(body.contains("<!doctype html") || body.contains("<!DOCTYPE html"));
}

#[tokio::test]
async fn test_system_routes_report_health_and_pressure_state() {
    let registry = Arc::new(ModelRegistry::new());
    registry.register(ModelInfo::new(
        7,
        "alpha".to_string(),
        "1".to_string(),
        "onnx".to_string(),
        "cpu".to_string(),
        "all".to_string(),
        "/tmp/alpha.aimod".to_string(),
    ));
    registry.register(ModelInfo::new(
        9,
        "beta".to_string(),
        "1".to_string(),
        "onnx".to_string(),
        "cpu".to_string(),
        "all".to_string(),
        "/tmp/beta.aimod".to_string(),
    ));
    let models = ModelManager::new(registry);
    let device_info = test_device_info();
    let resources = RuntimeResources::new(device_info.as_ref()).expect("runtime resources");
    let mut memory_plan = MemoryPlan::new();
    memory_plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        MemoryOwner::new(7, 0),
        MemoryAllocationClass::PersistentWeights,
        300,
    ));
    memory_plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        MemoryOwner::new(7, 1),
        MemoryAllocationClass::KvCache,
        100,
    ));
    memory_plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        MemoryOwner::new(9, 0),
        MemoryAllocationClass::ModelSession,
        100,
    ));
    memory_plan.push(MemoryClaim::runtime(
        MemoryDomain::HostPinned {
            provider: "onnx".to_string(),
            device_id: Some(0),
        },
        MemoryOwner::new(7, 0),
        MemoryAllocationClass::TransientWorkspace,
        500,
    ));
    let _memory_lease = resources
        .memory()
        .admit(&memory_plan)
        .expect("memory plan admitted");
    let runtime_samples = Arc::new(RwLock::new(RuntimeSamples {
        process_memory_bytes: 123,
        total_system_memory_bytes: Some(456),
        gpu_utilization: 7.5,
        gpu_memory_bytes: Some(10),
        gpu_memory_total_bytes: Some(20),
        foreign_gpu_memory_bytes: Some(4),
        collected_at_ms: 789,
    }));
    let pressure_state = Arc::new(AtomicU8::new(RuntimePressureState::Conserve as u8));
    let routes = build_system_routes(
        models,
        device_info,
        runtime_samples,
        pressure_state,
        resources,
    );

    let health = local_request().path("/api/health").reply(&routes).await;
    assert_eq!(health.status(), StatusCode::OK);
    let health_json: serde_json::Value =
        serde_json::from_slice(health.body()).expect("health json");
    assert_eq!(health_json["status"], "healthy");
    assert_eq!(health_json["total_models"], 2);
    assert_eq!(health_json["failed_models"], 0);

    let stats = local_request()
        .path("/api/system/stats")
        .reply(&routes)
        .await;
    assert_eq!(stats.status(), StatusCode::OK);
    let stats_json: serde_json::Value = serde_json::from_slice(stats.body()).expect("stats json");
    assert_eq!(stats_json["process_memory_bytes"], 123);
    assert_eq!(stats_json["total_system_memory_bytes"], 456);
    assert_eq!(stats_json["gpu_memory_total_bytes"], 20);
    assert_eq!(stats_json["foreign_gpu_memory_bytes"], 4);
    assert_eq!(stats_json["pressure_state"], "conserve");
    // CUDA driver/runtime versions and the GPU sample freshness are served
    // here; the values are null/"fresh" on a host without a GPU.
    for key in ["driver_version", "driver_cuda_version", "runtime_version"] {
        assert!(
            stats_json["cuda"].get(key).is_some(),
            "stats `cuda` lacks `{key}`: {}",
            stats_json["cuda"]
        );
    }
    assert_eq!(stats_json["gpu_sampling"], "fresh");
    assert!(stats_json["gpu_sampling_age_secs"].is_null());
    for domain in stats_json["memory_authority"]["domains"]
        .as_array()
        .unwrap()
    {
        assert_eq!(
            domain["available_bytes"],
            domain["authority_available_bytes"]
        );
    }
    assert_eq!(stats_json["memory_authority"]["model_bytes"], 1000);
    assert_eq!(stats_json["memory_authority"]["domain_used_bytes"], 1000);
    assert_eq!(
        stats_json["memory_authority"]["domains"]
            .as_array()
            .map(Vec::len),
        Some(2)
    );
    assert_eq!(
        stats_json["memory_authority"]["domain_budget_bytes"],
        stats_json["memory_authority"]["domains"][0]["budget_bytes"]
    );
    assert_eq!(stats_json["memory_authority"]["models"][0]["model_id"], 7);
    assert_eq!(stats_json["memory_authority"]["models"][0]["name"], "alpha");
    assert_eq!(
        stats_json["memory_authority"]["models"][0]["replica_count"],
        2
    );
    assert_eq!(
        stats_json["memory_authority"]["models"][0]["percentage"],
        90.0
    );
    assert_eq!(stats_json["memory_authority"]["models"][1]["model_id"], 9);
    assert_eq!(
        stats_json["memory_authority"]["models"][1]["percentage"],
        10.0
    );
}

/// `GET /api/system/stats` writes its fields, those of its memory authority,
/// and those of each model and domain in it, in the order they had before
/// the memory authority's types were shared with clients
/// (`crate::memory_views`); and a client reads back the model it wrote.
#[tokio::test]
async fn system_stats_write_their_fields_in_their_order() {
    let registry = Arc::new(ModelRegistry::new());
    registry.register(ModelInfo::new(
        7,
        "alpha".to_string(),
        "1".to_string(),
        "onnx".to_string(),
        "cpu".to_string(),
        "all".to_string(),
        "/tmp/alpha.aimod".to_string(),
    ));
    let device_info = test_device_info();
    let resources = RuntimeResources::new(device_info.as_ref()).expect("runtime resources");
    let mut memory_plan = MemoryPlan::new();
    memory_plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        MemoryOwner::new(7, 0),
        MemoryAllocationClass::PersistentWeights,
        300,
    ));
    let _memory_lease = resources
        .memory()
        .admit(&memory_plan)
        .expect("memory plan admitted");
    let routes = build_system_routes(
        ModelManager::new(registry),
        device_info,
        Arc::new(RwLock::new(RuntimeSamples {
            process_memory_bytes: 123,
            total_system_memory_bytes: Some(456),
            gpu_utilization: 0.0,
            gpu_memory_bytes: None,
            gpu_memory_total_bytes: None,
            foreign_gpu_memory_bytes: None,
            collected_at_ms: 789,
        })),
        Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
        resources,
    );

    let stats = local_request()
        .path("/api/system/stats")
        .reply(&routes)
        .await;
    assert_eq!(stats.status(), StatusCode::OK);
    let body = stats.body();

    // The stats, with their memory authority read as `T`.
    #[derive(serde::Deserialize)]
    struct Stats<T> {
        memory_authority: T,
    }
    // The keys of each model and each domain of the memory authority.
    #[derive(serde::Deserialize)]
    struct Rows {
        models: Vec<Keys>,
        domains: Vec<Keys>,
    }
    let top = serde_json::from_slice::<Keys>(body).unwrap().0;
    let authority = serde_json::from_slice::<Stats<Keys>>(body)
        .unwrap()
        .memory_authority
        .0;
    let rows = serde_json::from_slice::<Stats<Rows>>(body)
        .unwrap()
        .memory_authority;

    assert_eq!(
        top,
        [
            "pid",
            "process_memory_bytes",
            "total_system_memory_bytes",
            "gpu_utilization",
            "gpu_memory_bytes",
            "gpu_memory_total_bytes",
            "foreign_gpu_memory_bytes",
            "pressure_state",
            "collected_at_ms",
            "cuda",
            "gpu_sampling",
            "gpu_sampling_age_secs",
            "memory_authority",
            "memory_reclaim",
        ]
    );
    assert_eq!(
        authority,
        [
            "model_bytes",
            "domain_used_bytes",
            "domain_budget_bytes",
            "domain_available_bytes",
            "foreign_pressure_active",
            "models",
            "domains",
        ]
    );
    assert!(!rows.models.is_empty() && !rows.domains.is_empty());
    for model in rows.models {
        assert_eq!(
            model.0,
            [
                "model_id",
                "owner_kind",
                "name",
                "replica_count",
                "planned_bytes",
                "reserved_bytes",
                "committed_bytes",
                "observed_bytes",
                "used_bytes",
                "percentage",
            ]
        );
    }
    for domain in rows.domains {
        assert_eq!(
            domain.0,
            [
                "domain",
                "budget_bytes",
                "planned_bytes",
                "reserved_bytes",
                "committed_bytes",
                "observed_bytes",
                "used_bytes",
                "available_bytes",
                "authority_available_bytes",
            ]
        );
    }

    let read = serde_json::from_slice::<Stats<MemoryAuthorityView>>(body)
        .unwrap()
        .memory_authority;
    let model = &read.models[0];
    assert_eq!(
        (
            model.model_id,
            model.owner_kind.as_str(),
            model.name.as_str()
        ),
        (7, "model", "alpha")
    );
    assert_eq!(model.used_bytes, 300);
    assert_eq!(read.model_bytes, 300);
    assert!(read.domains.iter().any(|domain| domain.domain == "host"));
}

#[tokio::test]
async fn health_reports_a_model_whose_startup_load_failed() {
    // #359: since #344 a model that fails to load at startup stays registered
    // without a worker pool. Health must not count it as healthy.
    let registry = Arc::new(ModelRegistry::new());
    for (id, name) in [(1, "qwen15"), (2, "coder15")] {
        registry.register(ModelInfo::new(
            id,
            name.to_string(),
            "1".to_string(),
            "vllm".to_string(),
            "cuda".to_string(),
            "all".to_string(),
            format!("/tmp/{name}.aimod"),
        ));
    }
    let models = ModelManager::new(registry);
    models.record_load_failure(
        2,
        Some(PathBuf::from("/tmp/coder15.aimod")),
        "managed vLLM KV grant: memory authority rejected every candidate".to_string(),
    );
    let device_info = test_device_info();
    let resources = RuntimeResources::new(device_info.as_ref()).expect("runtime resources");
    let runtime_samples = Arc::new(RwLock::new(RuntimeSamples::default()));
    let pressure_state = Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8));
    let routes = build_system_routes(
        models.clone(),
        device_info,
        runtime_samples,
        pressure_state,
        resources,
    );

    let health = local_request().path("/api/health").reply(&routes).await;
    assert_eq!(health.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(health.body()).expect("health json");
    assert_eq!(body["status"], "degraded", "{body}");
    assert_eq!(body["total_models"], 2);
    // Model 1 has no pool and no load error: stopped, so still healthy.
    assert_eq!(body["healthy_models"], 1);
    assert_eq!(body["unhealthy_models"], 1);
    assert_eq!(body["failed_models"], 1);

    // A stop keeps the reason; removing the model clears it.
    models.stop_runtime(2);
    assert!(
        models.load_error(2).is_some(),
        "a stop alone keeps the reason"
    );
    models.remove(2);
    let health = local_request().path("/api/health").reply(&routes).await;
    let body: serde_json::Value = serde_json::from_slice(health.body()).expect("health json");
    assert_eq!(body["status"], "healthy", "{body}");
    assert_eq!(body["failed_models"], 0);
}

#[tokio::test]
async fn test_rag_query_route_rejects_missing_workspace_before_store_access() {
    let rag_root = unique_temp_path("rag");
    let docs_root = rag_root.join("docs");
    fs::create_dir_all(&docs_root).expect("create rag docs dir");
    let rag = RagService::new(
        Arc::new(
            SqliteVectorStore::open(&rag_root.join("vectors.sqlite3")).expect("open vector store"),
        ),
        Arc::new(FsDocStore::new(&docs_root)),
    );
    let routes = build_rag_routes(rag);

    let response = local_request()
        .method("POST")
        .path("/api/rag/query")
        .header("content-type", "application/json")
        .body(r#"{"workspace_id":"","query":"hello"}"#)
        .reply(&routes)
        .await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("rag json");
    assert_eq!(body["error"], "workspace_id is required");
}

/// Stands in for the application's packaging. The routes these tests call do
/// not reach it.
struct NoPackaging;

impl PackageOperations for NoPackaging {
    type PackageRequest = serde_json::Value;
    type PackageResponse = serde_json::Value;
    type PushRequest = serde_json::Value;
    type PushResponse = serde_json::Value;
    type PullRequest = serde_json::Value;
    type PullResponse = serde_json::Value;
    type RemoteArtifacts = serde_json::Value;

    fn default_remote_url(&self) -> &str {
        "http://127.0.0.1:9"
    }

    fn package(&self, _request: &serde_json::Value) -> Result<serde_json::Value, String> {
        Err("no packaging in this test".to_string())
    }

    fn push(&self, _request: &serde_json::Value) -> Result<serde_json::Value, String> {
        Err("no packaging in this test".to_string())
    }

    fn pull(&self, _request: &serde_json::Value) -> Result<serde_json::Value, String> {
        Err("no packaging in this test".to_string())
    }

    fn remote_artifacts(&self, _remote_url: Option<&str>) -> Result<serde_json::Value, String> {
        Err("no packaging in this test".to_string())
    }
}

#[tokio::test]
async fn test_engine_browse_route_lists_model_relevant_files() {
    let browse_root = unique_temp_path("browse");
    fs::create_dir_all(&browse_root).expect("create browse dir");
    fs::write(browse_root.join("model.gguf"), b"test").expect("write model file");
    fs::write(browse_root.join("notes.txt"), b"ignore").expect("write ignored file");

    let routes = build_engine_routes(Arc::new(NoPackaging)).admin;
    let response = local_request()
        .path(&format!(
            "/api/engine/browse?path={}",
            browse_root.to_string_lossy()
        ))
        .reply(&routes)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("browse json");
    let names = body["entries"]
        .as_array()
        .expect("entries array")
        .iter()
        .filter_map(|entry| entry["name"].as_str())
        .collect::<Vec<_>>();
    assert!(names.contains(&"model.gguf"));
    assert!(!names.contains(&"notes.txt"));
    // On Windows `canonicalize` gives verbatim paths, which are not shown.
    assert!(
        !String::from_utf8_lossy(response.body()).contains(r"\\\\?\\"),
        "{body}"
    );
}
