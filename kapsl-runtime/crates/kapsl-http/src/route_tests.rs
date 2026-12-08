use crate::auth::{api_auth_filter, build_auth_routes, map_api_auth_rejection};
use crate::engine::{build_engine_routes, PackageOperations};
use crate::metrics::build_metrics_route;
use crate::models::{
    build_model_infer_route, build_model_infer_stream_route, ModelInferRouteConfig,
    ModelInferStreamRouteConfig,
};
use crate::openai::{build_openai_routes, OpenAiRoutesConfig};
use crate::rag::build_rag_routes;
use crate::rag_service::RagService;
use crate::static_files::build_static_routes;
use crate::system::build_system_routes;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use kapsl_auth::{
    now_unix_seconds, sha256_hex, ApiAuthKey, ApiAuthState, ApiAuthStoreFile, ApiAuthUser, ApiRole,
    ApiRoleTokenConfig, ApiScope, ApiUserStatus, AuthService,
};
use kapsl_core::{ModelInfo, ModelRegistry};
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineHandle, EngineMetrics, EngineModelInfo,
    InferenceRequest, TensorDtype,
};
use kapsl_engine_core::runtime::managed::managed_vllm_planner_load_error_for_tests;
use kapsl_engine_core::runtime::memory::{
    DevicePoolError, MemoryAllocationClass, MemoryClaim, MemoryDomain, MemoryOwner, MemoryPlan,
};
use kapsl_engine_core::runtime::model::{
    IdleReloadError, IdleReloader, IdleUnloadConfig, LoadedModel, ModelManager, NoBackendPacks,
};
use kapsl_engine_core::runtime::resources::{
    ModelTelemetry, ResourcePressure, RuntimePressureConfig, RuntimePressureState,
    RuntimeResources, RuntimeSamples,
};
use kapsl_engine_core::runtime::serving::InferenceService;
use kapsl_engine_core::DynError;
use kapsl_hal::device::DeviceInfo;
use kapsl_rag::vector::SqliteVectorStore;
use kapsl_rag::FsDocStore;
use kapsl_scheduler::{ReplicaPool, Scheduler};
use parking_lot::{Mutex, RwLock};
use prometheus::Registry;
use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use warp::http::StatusCode;
use warp::{Filter, Reply};

fn test_device_info() -> Arc<DeviceInfo> {
    Arc::new(DeviceInfo {
        cpu_cores: 1,
        total_memory: 10 * 1024 * 1024,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: Vec::new(),
    })
}

fn test_pressure_config() -> Arc<RuntimePressureConfig> {
    Arc::new(RuntimePressureConfig {
        memory_conserve_ratio: 0.7,
        memory_emergency_ratio: 0.9,
        gpu_util_conserve_ratio: 0.8,
        gpu_util_emergency_ratio: 0.95,
        gpu_mem_conserve_ratio: 0.8,
        gpu_mem_emergency_ratio: 0.95,
        conserve_max_new_tokens: Some(256),
        emergency_max_new_tokens: Some(128),
    })
}

fn test_inference_service(models: Arc<ModelManager>) -> Arc<InferenceService> {
    InferenceService::new(
        models,
        ResourcePressure::new(
            Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
            test_pressure_config(),
        ),
        Arc::new(ModelTelemetry::default()),
    )
}

fn unique_temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("kapsl-route-test-{}-{}", name, std::process::id()))
}

/// API authentication disabled, as on an engine without API keys or role
/// tokens: loopback clients only.
fn open_auth() -> AuthService {
    AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig::default(),
        store_path: unique_temp_path("open-auth").join("auth-store.json"),
        store: ApiAuthStoreFile::default(),
        key_hash_index: HashMap::new(),
    })
}

/// API authentication enabled by two role tokens, `reader-token` and
/// `admin-token`.
fn token_auth() -> AuthService {
    AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig {
            reader_token: Some("reader-token".to_string()),
            writer_token: None,
            admin_token: Some("admin-token".to_string()),
        },
        store_path: unique_temp_path("token-auth").join("auth-store.json"),
        store: ApiAuthStoreFile::default(),
        key_hash_index: HashMap::new(),
    })
}

/// A request from a loopback client. The inference routes authorize their
/// callers, and while API authentication is disabled only loopback clients
/// pass.
fn local_request() -> warp::test::RequestBuilder {
    warp::test::request().remote_addr(SocketAddr::from(([127, 0, 0, 1], 45_000)))
}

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
    let resources = RuntimeResources::new(device_info.as_ref(), NoBackendPacks::shared())
        .expect("runtime resources");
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
    let resources = RuntimeResources::new(device_info.as_ref(), NoBackendPacks::shared())
        .expect("runtime resources");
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
async fn test_auth_login_route_allows_local_loopback_when_auth_disabled() {
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig::default(),
        store_path: unique_temp_path("auth-store").join("auth-store.json"),
        store: ApiAuthStoreFile::default(),
        key_hash_index: HashMap::new(),
    });
    let routes = build_auth_routes(auth).login;

    let response = local_request()
        .method("POST")
        .path("/api/auth/login")
        .remote_addr(SocketAddr::from(([127, 0, 0, 1], 45_001)))
        .header("content-type", "application/json")
        .body("{}")
        .reply(&routes)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("login json");
    assert_eq!(body["authenticated"], true);
    assert_eq!(body["mode"], "local-loopback");
    assert_eq!(body["access"]["admin"], true);
}

#[tokio::test]
async fn test_metrics_auth_does_not_intercept_login_or_role_routes() {
    let now = now_unix_seconds();
    let credentials = [
        ("reader-user", "reader-api-key", ApiRole::Reader),
        ("writer-user", "writer-api-key", ApiRole::Writer),
        ("admin-user", "admin-api-key", ApiRole::Admin),
    ];
    let store = ApiAuthStoreFile {
        users: credentials
            .iter()
            .map(|(user_id, _, role)| ApiAuthUser {
                id: (*user_id).to_string(),
                username: (*user_id).to_string(),
                display_name: None,
                role: *role,
                status: ApiUserStatus::Active,
                created_at: now,
                updated_at: now,
            })
            .collect(),
        api_keys: credentials
            .iter()
            .enumerate()
            .map(|(index, (user_id, token, _))| ApiAuthKey {
                id: format!("key-{index}"),
                user_id: (*user_id).to_string(),
                name: format!("key-{index}"),
                key_prefix: token.chars().take(8).collect(),
                key_hash: sha256_hex(token),
                scopes: Vec::new(),
                created_at: now,
                created_by: None,
                last_used_at: None,
                expires_at: None,
                revoked_at: None,
            })
            .collect(),
    };
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig::default(),
        store_path: unique_temp_path("role-route-auth-store").join("auth-store.json"),
        key_hash_index: ApiAuthState::build_key_hash_index(&store),
        store,
    });
    let resources = RuntimeResources::new(test_device_info().as_ref(), NoBackendPacks::shared())
        .expect("runtime resources");
    let metrics_route = build_metrics_route(Arc::new(Registry::new()), auth.clone(), resources);
    let login_route = build_auth_routes(auth.clone()).login;

    let reader_route = warp::path!("api" / "reader-probe")
        .and(warp::get())
        .map(|| warp::reply::json(&serde_json::json!({ "role": "reader" })).into_response());
    let reader_route = api_auth_filter(ApiRole::Reader, ApiScope::Read, auth.clone())
        .and(reader_route)
        .map(|response: warp::reply::Response| response);
    let writer_route = warp::path!("api" / "writer-probe")
        .and(warp::post())
        .map(|| warp::reply::json(&serde_json::json!({ "role": "writer" })).into_response());
    let writer_route = api_auth_filter(ApiRole::Writer, ApiScope::Write, auth)
        .and(writer_route)
        .map(|response: warp::reply::Response| response);
    let api_routes = reader_route
        .or(writer_route)
        .unify()
        .or_else(map_api_auth_rejection);
    let routes = metrics_route.or(login_route).or(api_routes);

    let login = local_request()
        .method("POST")
        .path("/api/auth/login")
        .remote_addr(SocketAddr::from(([127, 0, 0, 1], 45_002)))
        .header("content-type", "application/json")
        .body(r#"{"token":"reader-api-key"}"#)
        .reply(&routes)
        .await;
    assert_eq!(login.status(), StatusCode::OK);
    let login_body: serde_json::Value =
        serde_json::from_slice(login.body()).expect("login response json");
    assert_eq!(login_body["role"], "reader");
    assert_eq!(login_body["mode"], "api-key");

    let reader = local_request()
        .path("/api/reader-probe")
        .header("authorization", "Bearer reader-api-key")
        .reply(&routes)
        .await;
    assert_eq!(reader.status(), StatusCode::OK);

    let writer_read = local_request()
        .path("/api/reader-probe")
        .header("authorization", "Bearer writer-api-key")
        .reply(&routes)
        .await;
    assert_eq!(writer_read.status(), StatusCode::OK);

    let writer = local_request()
        .method("POST")
        .path("/api/writer-probe")
        .header("authorization", "Bearer writer-api-key")
        .reply(&routes)
        .await;
    assert_eq!(writer.status(), StatusCode::OK);

    let reader_write = local_request()
        .method("POST")
        .path("/api/writer-probe")
        .header("authorization", "Bearer reader-api-key")
        .reply(&routes)
        .await;
    assert_eq!(reader_write.status(), StatusCode::FORBIDDEN);

    let reader_metrics = local_request()
        .path("/metrics")
        .header("authorization", "Bearer reader-api-key")
        .reply(&routes)
        .await;
    assert_eq!(reader_metrics.status(), StatusCode::FORBIDDEN);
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
}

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

/// What a backend receives of a request's generation parameters.
type SeenGeneration = (Option<u32>, Option<u32>, Option<f32>);

struct GenerationCaptureEngine {
    seen: Arc<Mutex<Vec<SeenGeneration>>>,
}

#[async_trait::async_trait]
impl Engine for GenerationCaptureEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        let metadata = request.metadata.as_ref();
        self.seen.lock().push((
            metadata.and_then(|m| m.max_new_tokens),
            metadata.and_then(|m| m.min_new_tokens),
            metadata.and_then(|m| m.temperature),
        ));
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

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

fn generation_models(seen: Arc<Mutex<Vec<SeenGeneration>>>) -> Arc<ModelManager> {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    models.registry().register(ModelInfo::new(
        4,
        "gen".into(),
        "1".into(),
        "llm".into(),
        "cpu".into(),
        "all".into(),
        "/unused".into(),
    ));
    let engine: EngineHandle = Arc::new(GenerationCaptureEngine { seen });
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(4, PathBuf::from("/unused"), Arc::new(pool), vec![]);
    models
}

fn generation_rag(name: &str) -> RagService {
    let root = unique_temp_path(name);
    let docs = root.join("docs");
    fs::create_dir_all(&docs).expect("create rag docs dir");
    RagService::new(
        Arc::new(
            SqliteVectorStore::open(&root.join("vectors.sqlite3")).expect("open vector store"),
        ),
        Arc::new(FsDocStore::new(&docs)),
    )
}

const GEN_INPUT: &str = r#""input":{"shape":[2],"dtype":"string","data":[104,105]}"#;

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

fn test_openai_routes() -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    build_openai_routes(OpenAiRoutesConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: test_inference_service(models),
    })
}

struct OpenAiTestEngine;

#[async_trait::async_trait]
impl Engine for OpenAiTestEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, _request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        BinaryTensorPacket::new(vec![1, 16], TensorDtype::Utf8, b"hello from Kapsl".to_vec())
    }

    fn infer_stream(&self, _request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
        let packets = ["hello ", "from ", "Kapsl"].map(|text| {
            BinaryTensorPacket::new(
                vec![1, text.len() as i64],
                TensorDtype::Utf8,
                text.as_bytes().to_vec(),
            )
        });
        Box::pin(futures::stream::iter(packets))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

struct SessionCaptureEngine {
    observed_sessions: Arc<Mutex<Vec<Option<String>>>>,
}

#[async_trait::async_trait]
impl Engine for SessionCaptureEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.observed_sessions
            .lock()
            .push(request.session_id.clone());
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

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

struct OpenAiEmbeddingTestEngine;

#[async_trait::async_trait]
impl Engine for OpenAiEmbeddingTestEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        if request.input.dtype != TensorDtype::Int64 || request.input.shape.len() != 2 {
            return Err(EngineError::InvalidInput {
                message: "embedding test engine expected a rank-2 int64 input".to_string(),
                source: None,
            });
        }
        for required in ["attention_mask", "token_type_ids"] {
            if !request
                .additional_inputs
                .iter()
                .any(|input| input.name == required)
            {
                return Err(EngineError::InvalidInput {
                    message: format!("embedding test engine is missing {required}"),
                    source: None,
                });
            }
        }

        let first_token = request
            .input
            .data
            .as_chunks::<8>()
            .0
            .first()
            .map(|bytes| i64::from_ne_bytes(*bytes))
            .unwrap_or_default() as f32;
        let values = [first_token, 2.0, 3.0, 4.0];
        let data = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        BinaryTensorPacket::new(vec![1, values.len() as i64], TensorDtype::Float32, data)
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
            input_names: vec![
                "input_ids".to_string(),
                "attention_mask".to_string(),
                "token_type_ids".to_string(),
            ],
            output_names: vec!["sentence_embedding".to_string()],
            input_shapes: vec![vec![-1, -1], vec![-1, -1], vec![-1, -1]],
            output_shapes: vec![vec![-1, 4]],
            input_dtypes: vec![
                "int64".to_string(),
                "int64".to_string(),
                "int64".to_string(),
            ],
            output_dtypes: vec!["float32".to_string()],
            framework: Some("onnx".to_string()),
            model_version: Some("1".to_string()),
            peak_concurrency: Some(1),
        })
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

fn test_openai_routes_with_model() -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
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
    let engine: EngineHandle = Arc::new(OpenAiTestEngine);
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/tmp/test-model.aimod"),
        Arc::new(pool),
        vec![],
    );
    build_openai_routes(OpenAiRoutesConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: test_inference_service(models),
    })
}

fn test_openai_routes_with_session_capture(
    observed_sessions: Arc<Mutex<Vec<Option<String>>>>,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    const MODEL_ID: u32 = 9;
    let registry = Arc::new(ModelRegistry::new());
    registry.register(ModelInfo::new(
        MODEL_ID,
        "session-test-model".to_string(),
        "1".to_string(),
        "gguf".to_string(),
        "cpu".to_string(),
        "all".to_string(),
        "/tmp/session-test-model.aimod".to_string(),
    ));
    let models = ModelManager::new(registry);
    let engine: EngineHandle = Arc::new(SessionCaptureEngine { observed_sessions });
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/tmp/session-test-model.aimod"),
        Arc::new(pool),
        vec![],
    );
    build_openai_routes(OpenAiRoutesConfig {
        auth: open_auth(),
        models: models.clone(),
        inference: test_inference_service(models),
    })
}

fn test_openai_routes_with_embedding_model(
    model_path: PathBuf,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    embedding_routes(model_path, RuntimePressureState::Normal, open_auth())
}

/// The OpenAI routes over one embedding model, under `pressure`, with
/// callers authorized by `auth`.
fn embedding_routes(
    model_path: PathBuf,
    pressure: RuntimePressureState,
    auth: AuthService,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    const MODEL_ID: u32 = 8;
    let registry = Arc::new(ModelRegistry::new());
    registry.register(
        ModelInfo::new(
            MODEL_ID,
            "test-embedding-model".to_string(),
            "1".to_string(),
            "onnx".to_string(),
            "cpu".to_string(),
            "all".to_string(),
            model_path.to_string_lossy().to_string(),
        )
        .with_model_axes(
            Some("onnx".to_string()),
            Some("embedding".to_string()),
            Some("embed".to_string()),
            None,
        ),
    );
    let models = ModelManager::new(registry);
    let engine: EngineHandle = Arc::new(OpenAiEmbeddingTestEngine);
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(MODEL_ID, model_path, Arc::new(pool), vec![]);
    let inference = InferenceService::new(
        models.clone(),
        ResourcePressure::new(
            Arc::new(AtomicU8::new(pressure as u8)),
            test_pressure_config(),
        ),
        Arc::new(ModelTelemetry::default()),
    );
    build_openai_routes(OpenAiRoutesConfig {
        models,
        inference,
        auth,
    })
}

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
    let stream = build_model_infer_stream_route(ModelInferStreamRouteConfig {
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

/// The failure seen on a GPU shared with training: the managed vLLM planner
/// of an idle reload ran out of CUDA memory.
#[tokio::test]
async fn a_planner_out_of_memory_idle_reload_is_503_with_retry_after_also_when_cached() {
    let load_error = managed_vllm_planner_load_error_for_tests(
        "runtime_geometry_unavailable",
        "certified runtime geometry provider failed: CUDA out of memory. Tried to allocate 260.00 MiB. Process 27985 has 21.83 GiB memory in use.",
    );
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
async fn other_planner_failures_of_an_idle_reload_stay_500_without_retry_after() {
    let load_error = managed_vllm_planner_load_error_for_tests(
        "planning_failed",
        "--max-model-len must be positive",
    );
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

#[tokio::test]
async fn an_unknown_priority_header_is_rejected_on_every_openai_route() {
    let routes = test_openai_routes();
    for (path, body) in [
        (
            "/v1/chat/completions",
            r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#,
        ),
        ("/v1/embeddings", r#"{"model":"test-model","input":"hi"}"#),
        (
            "/v1/rerank",
            r#"{"model":"test-model","query":"q","documents":["d"]}"#,
        ),
        ("/v1/responses", r#"{"model":"test-model","input":"hi"}"#),
    ] {
        let response = local_request()
            .method("POST")
            .path(path)
            .header("content-type", "application/json")
            .header("x-kapsl-priority", "urgent")
            .body(body)
            .reply(&routes)
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
        let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
        let message = body["error"]["message"].as_str().expect("message");
        assert!(message.contains("x-kapsl-priority"), "{path}: {message}");
    }
}

/// Every inference route authorizes its caller after its path and method and
/// before its body: without a credential the answer is 401 even for a body
/// that is not JSON, and a reader gets past authorization.
#[tokio::test]
async fn every_inference_route_authorizes_its_caller_before_reading_the_body() {
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    let inference = test_inference_service(models.clone());
    let auth = token_auth();
    let infer = build_model_infer_route(ModelInferRouteConfig {
        models: models.clone(),
        inference: inference.clone(),
        log_sensitive_ids: false,
        rag: generation_rag("auth-before-body-infer-rag"),
        auth: auth.clone(),
    });
    let stream = build_model_infer_stream_route(ModelInferStreamRouteConfig {
        models: models.clone(),
        inference: inference.clone(),
        log_sensitive_ids: false,
        rag: generation_rag("auth-before-body-stream-rag"),
        auth: auth.clone(),
    });
    let openai = build_openai_routes(OpenAiRoutesConfig {
        models,
        inference,
        auth,
    });
    let routes = infer
        .or(stream)
        .unify()
        .or(openai)
        .unify()
        .or_else(map_api_auth_rejection);

    for path in [
        "/api/models/7/infer",
        "/api/models/7/infer/stream",
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v1/rerank",
        "/v1/responses",
    ] {
        let anonymous = local_request()
            .method("POST")
            .path(path)
            .header("content-type", "application/json")
            .body("{not json")
            .reply(&routes)
            .await;
        assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED, "{path}");

        let reader = local_request()
            .method("POST")
            .path(path)
            .header("authorization", "Bearer reader-token")
            .header("content-type", "application/json")
            .body("{not json")
            .reply(&routes)
            .await;
        assert!(
            !matches!(
                reader.status(),
                StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
            ),
            "{path}: {}",
            reader.status()
        );
    }
}

/// Emergency memory pressure turns throughput work away, so whether a call
/// is served shows its queue. Eight inputs are bulk work: throughput, unless
/// a caller that may raise its priority asks for `latency`.
#[tokio::test]
async fn only_a_caller_allowed_to_raise_priority_moves_bulk_work_with_the_header() {
    async fn embed(
        routes: &warp::filters::BoxedFilter<(warp::reply::Response,)>,
        token: &str,
        priority: Option<&str>,
        input: &str,
    ) -> StatusCode {
        let mut request = local_request()
            .method("POST")
            .path("/v1/embeddings")
            .header("authorization", format!("Bearer {token}"))
            .header("content-type", "application/json")
            .body(format!(
                r#"{{"model":"test-embedding-model","input":{input},"encoding_format":"float"}}"#
            ));
        if let Some(priority) = priority {
            request = request.header("x-kapsl-priority", priority);
        }
        request.reply(routes).await.status()
    }

    let routes = embedding_routes(
        PathBuf::from("/tmp/priority-embedding.onnx"),
        RuntimePressureState::Emergency,
        token_auth(),
    );
    let bulk = "[[1],[2],[3],[4],[5],[6],[7],[8]]";
    let single = "[[1]]";
    assert_eq!(
        embed(&routes, "reader-token", Some("latency"), bulk).await,
        StatusCode::TOO_MANY_REQUESTS,
        "a reader may not raise bulk work"
    );
    assert_eq!(
        embed(&routes, "admin-token", Some("latency"), bulk).await,
        StatusCode::OK,
        "an admin may"
    );
    assert_eq!(
        embed(&routes, "admin-token", None, bulk).await,
        StatusCode::TOO_MANY_REQUESTS,
        "bulk work without the header is throughput for everyone"
    );
    assert_eq!(
        embed(&routes, "reader-token", None, single).await,
        StatusCode::OK,
        "small work is latency-critical for everyone"
    );
    assert_eq!(
        embed(&routes, "reader-token", Some("throughput"), single).await,
        StatusCode::TOO_MANY_REQUESTS,
        "anyone may lower"
    );
}

async fn post_chat_completion(body: &str) -> warp::http::Response<warp::hyper::body::Bytes> {
    local_request()
        .method("POST")
        .path("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(body)
        .reply(&test_openai_routes())
        .await
}

async fn post_response(body: &str) -> warp::http::Response<warp::hyper::body::Bytes> {
    local_request()
        .method("POST")
        .path("/v1/responses")
        .header("content-type", "application/json")
        .body(body)
        .reply(&test_openai_routes())
        .await
}

async fn post_embeddings(body: &str) -> warp::http::Response<warp::hyper::body::Bytes> {
    local_request()
        .method("POST")
        .path("/v1/embeddings")
        .header("content-type", "application/json")
        .body(body)
        .reply(&test_openai_routes())
        .await
}

#[tokio::test]
async fn test_openai_models_route_returns_an_empty_list_shape() {
    let response = local_request()
        .path("/v1/models")
        .reply(&test_openai_routes())
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("models json");
    assert_eq!(body["object"], "list");
    assert_eq!(
        body["data"].as_array().expect("data array").len(),
        0,
        "no pools are registered, so nothing should be advertised"
    );
}

#[tokio::test]
async fn test_openai_chat_rejects_malformed_json_in_openai_error_shape() {
    let response = post_chat_completion("{ not json").await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    // The official SDKs read the nested object, not a bare string.
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("Invalid chat completion payload"));
}

#[tokio::test]
async fn test_openai_chat_returns_not_found_for_unknown_model() {
    let response =
        post_chat_completion(r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#)
            .await;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("no models are currently loaded"));
}

#[tokio::test]
async fn test_openai_chat_rejects_multiple_choices_before_touching_the_pool() {
    let response = post_chat_completion(
        r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"n":3}"#,
    )
    .await;

    // `n` is rejected rather than silently honoured as n=1, and it is checked
    // before model resolution so the message is about the real problem.
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("n=3 is not supported"));
}

#[tokio::test]
async fn test_openai_chat_scopes_same_session_id_to_authorization_credential() {
    let observed_sessions = Arc::new(Mutex::new(Vec::new()));
    let route = test_openai_routes_with_session_capture(Arc::clone(&observed_sessions));
    let body = r#"{"model":"session-test-model","messages":[{"role":"user","content":"hi"}]}"#;

    for credential in ["Bearer key-a", "Bearer key-b"] {
        let response = local_request()
            .method("POST")
            .path("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("authorization", credential)
            .header("x-kapsl-session", "shared-session")
            .body(body)
            .reply(&route)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
    }

    let observed = observed_sessions.lock();
    assert_eq!(observed.len(), 2);
    let first = observed[0].as_deref().expect("first scoped session");
    let second = observed[1].as_deref().expect("second scoped session");
    assert_ne!(first, second);
    assert!(first.starts_with("ks1_"));
    assert!(!first.contains("shared-session"));
    assert!(!first.contains("key-a"));
}

#[tokio::test]
async fn test_openai_responses_rejects_malformed_json_in_openai_error_shape() {
    let response = post_response("{ not json").await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("Invalid response payload"));
}

#[tokio::test]
async fn test_openai_responses_rejects_explicit_storage() {
    let response = post_response(r#"{"model":"test-model","input":"hi","store":true}"#).await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("stateless"));
}

#[tokio::test]
async fn test_openai_responses_returns_not_found_for_unknown_model() {
    let response = post_response(r#"{"model":"missing","input":"hi"}"#).await;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("no models are currently loaded"));
}

#[tokio::test]
async fn test_openai_responses_non_streaming_uses_response_object_shape() {
    let response = local_request()
        .method("POST")
        .path("/v1/responses")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-model","input":"hi","max_output_tokens":20}"#)
        .reply(&test_openai_routes_with_model())
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("response json");
    assert_eq!(body["object"], "response");
    assert_eq!(body["status"], "completed");
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["store"], false);
    assert_eq!(body["max_output_tokens"], 20);
    assert_eq!(body["output"][0]["type"], "message");
    assert_eq!(body["output"][0]["content"][0]["type"], "output_text");
    assert_eq!(body["output"][0]["content"][0]["text"], "hello from Kapsl");
}

#[tokio::test]
async fn test_openai_responses_streams_typed_lifecycle_events() {
    let response = local_request()
        .method("POST")
        .path("/v1/responses")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-model","input":"hi","stream":true}"#)
        .reply(&test_openai_routes_with_model())
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.headers()["content-type"]
        .to_str()
        .expect("content type")
        .starts_with("text/event-stream"));
    let stream = String::from_utf8_lossy(response.body());
    assert!(stream.contains("event: response.created"));
    assert!(stream.contains("event: response.completed"));
    let events: Vec<serde_json::Value> = stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).expect("stream data should be JSON"))
        .collect();
    let types: Vec<&str> = events
        .iter()
        .map(|event| event["type"].as_str().expect("event type"))
        .collect();
    assert_eq!(types.first(), Some(&"response.created"));
    assert_eq!(types.last(), Some(&"response.completed"));
    let text: String = events
        .iter()
        .filter(|event| event["type"] == "response.output_text.delta")
        .filter_map(|event| event["delta"].as_str())
        .collect();
    assert_eq!(text, "hello from Kapsl");
    assert_eq!(
        events.last().expect("completed event")["response"]["output"][0]["content"][0]["text"],
        "hello from Kapsl"
    );
    assert!(!stream.contains("[DONE]"));
}

#[tokio::test]
async fn test_openai_embeddings_rejects_malformed_json_in_openai_error_shape() {
    let response = post_embeddings("{ not json").await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("Invalid embeddings payload"));
}

#[tokio::test]
async fn test_openai_embeddings_returns_not_found_for_unknown_model() {
    let response = post_embeddings(r#"{"model":"missing","input":"hello"}"#).await;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("no models are currently loaded"));
}

#[tokio::test]
async fn test_openai_embeddings_rejects_a_generation_model() {
    let response = local_request()
        .method("POST")
        .path("/v1/embeddings")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-model","input":[1,2]}"#)
        .reply(&test_openai_routes_with_model())
        .await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("error json");
    assert!(body["error"]["message"]
        .as_str()
        .expect("message")
        .contains("cannot serve embeddings"));
}

#[tokio::test]
async fn test_openai_embeddings_accepts_token_arrays_and_preserves_order() {
    let route = test_openai_routes_with_embedding_model(PathBuf::from("/tmp/embedding.onnx"));
    let response = local_request()
        .method("POST")
        .path("/v1/embeddings")
        .header("content-type", "application/json")
        .body(
            r#"{"model":"test-embedding-model","input":[[11,12],[21]],"encoding_format":"float"}"#,
        )
        .reply(&route)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("embedding json");
    assert_eq!(body["object"], "list");
    assert_eq!(body["model"], "test-embedding-model");
    assert_eq!(body["data"][0]["object"], "embedding");
    assert_eq!(body["data"][0]["index"], 0);
    assert_eq!(body["data"][0]["embedding"][0], 11.0);
    assert_eq!(body["data"][1]["index"], 1);
    assert_eq!(body["data"][1]["embedding"][0], 21.0);
    assert_eq!(body["usage"]["prompt_tokens"], 3);
    assert_eq!(body["usage"]["total_tokens"], 3);
}

#[tokio::test]
async fn test_openai_embeddings_tokenizes_strings_with_packaged_tokenizer() {
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    let root = unique_temp_path("openai-embedding-tokenizer");
    fs::create_dir_all(&root).expect("create tokenizer fixture dir");
    let model_path = root.join("model.onnx");
    fs::write(&model_path, []).expect("create placeholder model");
    let vocabulary = HashMap::from([
        ("[UNK]".to_string(), 0),
        ("[PAD]".to_string(), 1),
        ("hello".to_string(), 2),
        ("world".to_string(), 3),
    ]);
    let model = WordLevel::builder()
        .vocab(vocabulary)
        .unk_token("[UNK]".to_string())
        .build()
        .expect("word-level model");
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer
        .save(root.join("tokenizer.json"), false)
        .expect("save tokenizer fixture");

    let route = test_openai_routes_with_embedding_model(model_path);
    let response = local_request()
        .method("POST")
        .path("/v1/embeddings")
        .header("content-type", "application/json")
        .body(r#"{"model":"test-embedding-model","input":"hello world"}"#)
        .reply(&route)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("embedding json");
    assert_eq!(body["data"][0]["embedding"][0], 2.0);
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    fs::remove_dir_all(root).expect("remove tokenizer fixture dir");
}

#[tokio::test]
async fn test_openai_embeddings_base64_encodes_requested_dimensions() {
    let route = test_openai_routes_with_embedding_model(PathBuf::from("/tmp/embedding.onnx"));
    let response = local_request()
        .method("POST")
        .path("/v1/embeddings")
        .header("content-type", "application/json")
        .body(
            r#"{"model":"test-embedding-model","input":[3,4],"dimensions":2,"encoding_format":"base64"}"#,
        )
        .reply(&route)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("embedding json");
    let encoded = body["data"][0]["embedding"]
        .as_str()
        .expect("base64 embedding");
    let bytes = BASE64.decode(encoded).expect("decode embedding");
    assert_eq!(bytes.len(), 2 * std::mem::size_of::<f32>());
    let first = f32::from_le_bytes(bytes[..4].try_into().expect("first float"));
    let second = f32::from_le_bytes(bytes[4..].try_into().expect("second float"));
    assert!((first - (3.0 / 13.0f32.sqrt())).abs() < 1e-6);
    assert!((second - (2.0 / 13.0f32.sqrt())).abs() < 1e-6);
}

#[tokio::test]
async fn test_role_token_routes_never_return_token_values() {
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig {
            reader_token: Some("reader-secret-value".into()),
            writer_token: None,
            admin_token: Some("admin-secret-value".into()),
        },
        store_path: unique_temp_path("role-token-redaction").join("auth-store.json"),
        store: ApiAuthStoreFile::default(),
        key_hash_index: HashMap::new(),
    });
    let routes = build_auth_routes(auth).admin;

    let read = local_request()
        .method("GET")
        .path("/api/auth/roles")
        .reply(&routes)
        .await;
    assert_eq!(read.status(), StatusCode::OK);
    let body = String::from_utf8_lossy(read.body()).to_string();
    for secret in ["reader-secret-value", "admin-secret-value"] {
        assert!(!body.contains(secret), "GET leaked a token: {body}");
    }
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["reader"]["configured"], true);
    assert_eq!(json["writer"]["configured"], false);
    assert_eq!(json["admin"]["configured"], true);

    let update = local_request()
        .method("POST")
        .path("/api/auth/roles")
        .json(&serde_json::json!({
            "reader_token": "rotated-reader-value",
            "writer_token": "rotated-writer-value",
            "admin_token": "rotated-admin-value",
        }))
        .reply(&routes)
        .await;
    assert_eq!(update.status(), StatusCode::OK);
    let body = String::from_utf8_lossy(update.body()).to_string();
    assert!(!body.contains("rotated-"), "POST leaked a token: {body}");
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["writer"]["configured"], true);
}

/// A refused update of the role tokens changes none of them: the admin token
/// that was in force keeps working, and the refused token grants nothing.
#[tokio::test]
async fn test_refused_role_token_update_keeps_the_tokens_in_force() {
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig {
            reader_token: Some("reader-token".into()),
            writer_token: None,
            admin_token: Some("admin-token".into()),
        },
        store_path: unique_temp_path("role-token-refused").join("auth-store.json"),
        store: ApiAuthStoreFile::default(),
        key_hash_index: HashMap::new(),
    });
    let routes = build_auth_routes(auth.clone()).admin;

    let refused = local_request()
        .method("POST")
        .path("/api/auth/roles")
        .json(&serde_json::json!({ "reader_token": "new-reader" }))
        .reply(&routes)
        .await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);

    let peer = Some(std::net::IpAddr::from([10, 0, 0, 1]));
    assert!(auth
        .authorize(
            ApiRole::Admin,
            ApiScope::Admin,
            Some("Bearer admin-token"),
            peer
        )
        .is_ok());
    assert!(auth
        .authorize(
            ApiRole::Reader,
            ApiScope::Read,
            Some("Bearer reader-token"),
            peer
        )
        .is_ok());
    assert!(auth
        .authorize(
            ApiRole::Reader,
            ApiScope::Read,
            Some("Bearer new-reader"),
            peer
        )
        .is_err());
}

/// The access-management routes answer 404 when the user or key named in the
/// path does not exist, and 400 when the request itself is refused.
#[tokio::test]
async fn test_access_routes_tell_a_missing_user_or_key_from_a_refused_request() {
    let dir = tempfile::tempdir().unwrap();
    let now = now_unix_seconds();
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig::default(),
        store_path: dir.path().join("auth-store.json"),
        store: ApiAuthStoreFile {
            users: vec![ApiAuthUser {
                id: "user-reader".into(),
                username: "reader".into(),
                display_name: None,
                role: ApiRole::Reader,
                status: ApiUserStatus::Active,
                created_at: now,
                updated_at: now,
            }],
            api_keys: Vec::new(),
        },
        key_hash_index: HashMap::new(),
    });
    let routes = build_auth_routes(auth).admin;

    let cases = [
        (
            "PATCH",
            "/api/auth/access/users/missing",
            Some(serde_json::json!({ "role": "writer" })),
            StatusCode::NOT_FOUND,
            "user `missing` not found",
        ),
        (
            "POST",
            "/api/auth/access/users/missing/keys",
            Some(serde_json::json!({ "name": "key" })),
            StatusCode::NOT_FOUND,
            "user `missing` not found",
        ),
        (
            "POST",
            "/api/auth/access/keys/missing/revoke",
            None,
            StatusCode::NOT_FOUND,
            "api key `missing` not found",
        ),
        (
            "POST",
            "/api/auth/access/users",
            Some(serde_json::json!({ "username": "Reader", "role": "reader" })),
            StatusCode::BAD_REQUEST,
            "user `reader` already exists",
        ),
        (
            "POST",
            "/api/auth/access/users",
            Some(serde_json::json!({ "username": "  ", "role": "reader" })),
            StatusCode::BAD_REQUEST,
            "username is required",
        ),
        (
            "POST",
            "/api/auth/access/users/user-reader/keys",
            Some(serde_json::json!({ "name": "key" })),
            StatusCode::BAD_REQUEST,
            "first API key must belong to an admin user",
        ),
        (
            "POST",
            "/api/auth/roles",
            Some(serde_json::json!({ "reader_token": "reader-only" })),
            StatusCode::BAD_REQUEST,
            "admin_token is required when role auth is enabled",
        ),
    ];
    for (method, path, body, status, error) in cases {
        let request = local_request().method(method).path(path);
        let request = match &body {
            Some(body) => request.json(body),
            None => request,
        };
        let response = request.reply(&routes).await;
        assert_eq!(response.status(), status, "{method} {path}");
        let json: serde_json::Value = serde_json::from_slice(response.body()).unwrap();
        assert_eq!(
            json,
            serde_json::json!({ "error": error }),
            "{method} {path}"
        );
    }
}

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
