//! The gRPC adapter over a real model manager, scheduler and auth service:
//! what every protocol shares must hold for gRPC too.

use crate::transport::grpc::{GrpcAuthorizer, GrpcEngine};
use kapsl_auth::{ApiAuthState, ApiAuthStoreFile, ApiPrincipal, ApiRoleTokenConfig, AuthService};
use kapsl_core::{ModelInfo, ModelRegistry};
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineHandle, EngineMetrics, InferenceRequest,
    TensorDtype,
};
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_engine_core::runtime::resources::{
    ModelTelemetry, ResourcePressure, RuntimePressureConfig, RuntimePressureState,
};
use kapsl_engine_core::runtime::serving::InferenceService;
use kapsl_scheduler::{ReplicaPool, Scheduler};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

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

/// Records the session id of every request it serves.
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

#[tokio::test]
async fn grpc_uses_shared_scheduler_pressure_and_session_isolation() {
    use kapsl_grpc::{
        inference::{
            infer_parameter::ParameterChoice, model_infer_request::InferInputTensor,
            InferParameter, InferTensorContents, ModelInferRequest,
        },
        kapsl::v1::kapsl_inference_client::KapslInferenceClient,
        tonic::{Code, Request},
    };
    let captured = Arc::new(Mutex::new(Vec::new()));
    let models = ModelManager::new(Arc::new(ModelRegistry::new()));
    models.registry().register(ModelInfo::new(
        9,
        "sessions".into(),
        "1".into(),
        "test".into(),
        "cpu".into(),
        "all".into(),
        "/unused".into(),
    ));
    let engine: EngineHandle = Arc::new(SessionCaptureEngine {
        observed_sessions: captured.clone(),
    });
    let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
    let pool = ReplicaPool::new();
    pool.add_replica(0, scheduler);
    models.install_loaded(9, PathBuf::from("/unused"), Arc::new(pool), vec![]);
    let pressure_state = Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8));
    let inference = InferenceService::new(
        models.clone(),
        ResourcePressure::new(pressure_state.clone(), test_pressure_config()),
        Arc::new(ModelTelemetry::default()),
    );
    let dir = tempfile::tempdir().unwrap();
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig {
            reader_token: Some("reader-token".into()),
            writer_token: None,
            admin_token: Some("admin-token".into()),
        },
        store_path: dir.path().join("auth.json"),
        store: ApiAuthStoreFile::default(),
        key_hash_index: HashMap::new(),
    });
    let mut server = kapsl_grpc::start_server(
        kapsl_grpc::GrpcServerConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            max_message_bytes: 1024 * 1024,
            server_version: "test".into(),
        },
        Arc::new(GrpcEngine { models, inference }),
        Arc::new(GrpcAuthorizer(auth.clone())),
    )
    .await
    .unwrap();
    let mut client = KapslInferenceClient::connect(format!("http://{}", server.bound_addr()))
        .await
        .unwrap();
    let wire = || {
        let mut wire = ModelInferRequest {
            model_name: "sessions".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "BYTES".into(),
                shape: vec![1],
                contents: Some(InferTensorContents {
                    bytes_contents: vec![b"hello".to_vec()],
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        wire.parameters.insert(
            "session_id".into(),
            InferParameter {
                parameter_choice: Some(ParameterChoice::StringParam("same-session".into())),
            },
        );
        wire
    };
    for token in ["reader-token", "admin-token"] {
        let mut request = Request::new(wire());
        request
            .metadata_mut()
            .insert("authorization", format!("Bearer {token}").parse().unwrap());
        let mut stream = client.infer_stream(request).await.unwrap().into_inner();
        let packet = stream.message().await.unwrap().unwrap();
        assert_eq!(&packet.raw_output_contents[0][4..], b"ok");
        assert!(stream.message().await.unwrap().is_none());
    }
    let sessions = captured.lock().clone();
    assert_eq!(sessions.len(), 2);
    assert_ne!(sessions[0], sessions[1]);
    assert_eq!(
        sessions[0],
        ApiPrincipal::from_authorization(Some("Bearer reader-token"))
            .scope_session_id(Some("same-session"))
    );
    // Emergency pressure rejects throughput work at the shared inference boundary.
    pressure_state.store(RuntimePressureState::Emergency as u8, Ordering::SeqCst);
    let mut request = wire();
    request.inputs[0].datatype = "UINT8".into();
    request.inputs[0].shape = vec![8, 75_000];
    request.inputs[0].contents = None;
    request.raw_input_contents = vec![vec![0; 600_000]];
    let mut request = Request::new(request);
    request
        .metadata_mut()
        .insert("authorization", "Bearer reader-token".parse().unwrap());
    let error = client.infer_stream(request).await.unwrap_err();
    assert_eq!(error.code(), Code::ResourceExhausted);
    assert_eq!(captured.lock().len(), 2);
    auth.state().write().role_tokens.reader_token = None;
    let mut request = Request::new(wire());
    request
        .metadata_mut()
        .insert("authorization", "Bearer reader-token".parse().unwrap());
    assert_eq!(
        client.infer_stream(request).await.unwrap_err().code(),
        Code::Unauthenticated
    );
    server.shutdown().await;
}
