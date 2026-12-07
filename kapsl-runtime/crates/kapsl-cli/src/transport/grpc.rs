//! Compose the gRPC adapter with the runtime's policy and inference services.

use kapsl_auth::{ApiAuthorizationError, ApiPrincipal, ApiRole, ApiScope, AuthService};
use kapsl_engine_api::{BinaryTensorPacket, EngineError, InferenceRequest};
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_engine_core::runtime::serving::{InferenceService, RequestLoad};
use kapsl_grpc::tonic::Status;
use kapsl_grpc::{EngineFacade, EngineStream, Principal, RequestAuthorizer};
use kapsl_scheduler::ReplicaScheduler;
use std::net::IpAddr;
use std::sync::Arc;

/// Scopes a gRPC client's session id to the principal issued by
/// [`GrpcAuthorizer`], using the same derivation as HTTP and MCP.
pub(crate) fn scope_grpc_session_id(
    principal: &Principal,
    session_id: Option<&str>,
) -> Result<Option<String>, EngineError> {
    let principal = principal.downcast_ref::<ApiPrincipal>().ok_or_else(|| {
        EngineError::backend("gRPC request principal was not issued by the engine")
    })?;
    Ok(principal.scope_session_id(session_id))
}

pub(crate) struct GrpcEngine {
    pub(crate) models: Arc<ModelManager>,
    pub(crate) inference: Arc<InferenceService>,
}

#[async_trait::async_trait]
impl EngineFacade for GrpcEngine {
    fn models(&self) -> Vec<kapsl_grpc::Model> {
        self.models
            .registry()
            .list()
            .into_iter()
            .filter(|model| model.replica_id == 0)
            .map(|model| {
                let pool = self.models.pool(model.id);
                kapsl_grpc::Model {
                    id: model.id,
                    name: model.name,
                    version: model.version,
                    ready: pool.as_ref().is_some_and(|pool| pool.is_healthy()),
                    info: pool.and_then(|pool| pool.model_info()),
                }
            })
            .collect()
    }

    async fn infer(
        &self,
        principal: &Principal,
        model_id: u32,
        mut request: InferenceRequest,
    ) -> Result<BinaryTensorPacket, EngineError> {
        request.session_id = scope_grpc_session_id(principal, request.session_id.as_deref())?;
        let priority = self
            .inference
            .priority_for_request(&request, RequestLoad::of_request(&request, false));
        self.inference
            .infer(model_id, request, priority, false)
            .await
    }

    async fn infer_stream(
        &self,
        principal: &Principal,
        model_id: u32,
        mut request: InferenceRequest,
    ) -> Result<EngineStream, EngineError> {
        request.session_id = scope_grpc_session_id(principal, request.session_id.as_deref())?;
        let priority = self
            .inference
            .priority_for_request(&request, RequestLoad::of_request(&request, true));
        self.inference
            .infer_stream(model_id, request, priority, false)
            .await
    }
}

pub(crate) struct GrpcAuthorizer(pub(crate) AuthService);

impl RequestAuthorizer for GrpcAuthorizer {
    fn authorize_reader(
        &self,
        authorization: Option<&str>,
        remote_ip: Option<IpAddr>,
    ) -> Result<Principal, Status> {
        self.0
            .authorize(ApiRole::Reader, ApiScope::Read, authorization, remote_ip)
            .map(|access| Principal::new(access.principal))
            .map_err(|error| match error {
                ApiAuthorizationError::Unauthorized => {
                    Status::unauthenticated("Invalid or missing API token")
                }
                ApiAuthorizationError::Forbidden => {
                    Status::permission_denied("Token does not grant reader access")
                }
                ApiAuthorizationError::LocalOnly => {
                    Status::permission_denied("Authentication is disabled; loopback clients only")
                }
            })
    }
}
