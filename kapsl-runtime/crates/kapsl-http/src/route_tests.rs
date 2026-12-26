use crate::openai::{build_openai_routes, OpenAiRoutesConfig};
use crate::rag_service::RagService;
use kapsl_auth::{ApiAuthState, ApiAuthStoreFile, ApiRoleTokenConfig, AuthService};
use kapsl_core::{ModelInfo, ModelRegistry};
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineHandle, EngineMetrics, EngineModelInfo,
    InferenceRequest, OpenAiWireRequest, OpenAiWireResponse, OpenAiWireResponseHead, TensorDtype,
};
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_engine_core::runtime::resources::{
    ModelTelemetry, ResourcePressure, RuntimePressureConfig, RuntimePressureState,
};
use kapsl_engine_core::runtime::serving::InferenceService;
use kapsl_hal::device::DeviceInfo;
use kapsl_rag::vector::SqliteVectorStore;
use kapsl_rag::FsDocStore;
use kapsl_scheduler::{ReplicaPool, Scheduler};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU8;
use std::sync::Arc;

mod auth;
mod blocking;
mod caller;
mod extensions;
mod finish;
mod idle_reload;
mod infer;
mod openai;
mod over_long;
mod start;
mod stop;
mod swap;
mod system;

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
        gpu_util_emergency_ratio: Some(0.95),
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

/// The keys of a JSON object, in the order they are written. A
/// `serde_json::Value` cannot tell: its objects sort their keys.
pub(crate) struct Keys(pub(crate) Vec<String>);

impl<'de> serde::Deserialize<'de> for Keys {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct InOrder;

        impl<'de> serde::de::Visitor<'de> for InOrder {
            type Value = Keys;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Keys, A::Error> {
                let mut keys = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    map.next_value::<serde::de::IgnoredAny>()?;
                    keys.push(key);
                }
                Ok(Keys(keys))
            }
        }

        deserializer.deserialize_map(InOrder)
    }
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

/// An engine that answers an OpenAI request it is relayed with the request's
/// own body, and a prompt with the text `translated`.
struct OpenAiWireEchoEngine {
    openai_wire: bool,
}

#[async_trait::async_trait]
impl Engine for OpenAiWireEchoEngine {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, _request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        BinaryTensorPacket::new(vec![1, 10], TensorDtype::Utf8, b"translated".to_vec())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
        let result = self.infer(request);
        Box::pin(futures::stream::once(async move { result }))
    }

    fn supports_openai_wire(&self) -> bool {
        self.openai_wire
    }

    async fn infer_openai_wire(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, EngineError> {
        Ok(OpenAiWireResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: request.body.clone(),
        })
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

/// The OpenAI routes over the CPU model `wire-model`, whose engine takes
/// OpenAI requests as they come when `openai_wire` says so.
fn test_openai_routes_with_wire_engine(
    openai_wire: bool,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    const MODEL_ID: u32 = 11;
    let registry = Arc::new(ModelRegistry::new());
    registry.register(ModelInfo::new(
        MODEL_ID,
        "wire-model".to_string(),
        "1".to_string(),
        "kapsl-fake".to_string(),
        "cpu".to_string(),
        "all".to_string(),
        "/tmp/wire-model.aimod".to_string(),
    ));
    let models = ModelManager::new(registry);
    let engine: EngineHandle = Arc::new(OpenAiWireEchoEngine { openai_wire });
    let scheduler = Arc::new(Scheduler::new(
        vec![engine.clone()],
        1,
        1,
        8,
        true,
        1,
        0,
        None,
    ));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(
        MODEL_ID,
        PathBuf::from("/tmp/wire-model.aimod"),
        Arc::new(pool),
        vec![engine],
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
