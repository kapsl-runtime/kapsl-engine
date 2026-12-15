//! Runtime adapters for the backend-neutral MCP ingress crate.

use kapsl_auth::{ApiAuthorizationError, ApiCaller, ApiRole, ApiScope, AuthService};
use kapsl_engine_core::runtime::model::{IdleReloadError, ModelManager};
use kapsl_engine_core::runtime::serving::{InferenceService, RequestLoad};
use kapsl_http::infer_adapter::{
    default_request_adapter_registry, parse_inference_request_with_registry, RequestAdapterRegistry,
};
use kapsl_mcp::{
    AuthorizationError as McpAuthorizationError, EngineFacade, McpServerConfig, McpServerHandle,
    Principal, RequestAuthorizer,
};
use std::net::IpAddr;
use std::sync::Arc;

/// The caller [`RuntimeMcpAuthorizer`] issued for a request. Its principal
/// scopes the client's session ids, as for HTTP and gRPC, and its credential
/// decides whether the request may raise its own priority.
pub(crate) fn mcp_caller(principal: &Principal) -> Result<&ApiCaller, String> {
    principal
        .downcast_ref::<ApiCaller>()
        .ok_or_else(|| "MCP request principal was not issued by the engine".to_string())
}

struct RuntimeMcpEngine {
    models: Arc<ModelManager>,
    inference: Arc<InferenceService>,
    request_adapters: RequestAdapterRegistry,
}

impl RuntimeMcpEngine {
    fn new(models: Arc<ModelManager>, inference: Arc<InferenceService>) -> Self {
        Self {
            models,
            inference,
            request_adapters: default_request_adapter_registry(),
        }
    }
}

#[async_trait::async_trait]
impl EngineFacade for RuntimeMcpEngine {
    async fn list_models(&self) -> Result<serde_json::Value, String> {
        let models = self
            .models
            .registry()
            .list()
            .into_iter()
            .filter(|model| self.models.can_serve(model.id))
            .collect::<Vec<_>>();
        serde_json::to_value(models).map_err(|error| error.to_string())
    }

    async fn infer(
        &self,
        principal: &Principal,
        model_id: u32,
        payload: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        // With idle reload on, a model stopped for being idle is loaded
        // again before the request is served.
        match self.inference.ensure_loaded(model_id).await {
            Ok(()) => {}
            Err(IdleReloadError::NotLoaded) => {
                return Err(format!("Model {model_id} is not loaded"));
            }
            Err(error) => return Err(error.to_string()),
        }
        let model = self
            .models
            .registry()
            .get(model_id)
            .ok_or_else(|| format!("Model {model_id} is not registered"))?;
        let mut request = parse_inference_request_with_registry(
            payload,
            &model.framework,
            &self.request_adapters,
        )
        .map_err(|error| error.to_string())?;

        let caller = mcp_caller(principal)?;
        request.session_id = caller.scope_session_id(request.session_id.as_deref());
        let priority = self.inference.priority_for_request(
            caller,
            &request,
            RequestLoad::of_request(&request, false),
        );
        let force_cpu = request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.force_cpu)
            .unwrap_or(false);
        let response = self
            .inference
            .infer(model_id, request, priority, force_cpu)
            .await
            .map_err(|error| error.to_string())?;
        serde_json::to_value(response).map_err(|error| error.to_string())
    }
}

pub(crate) struct RuntimeMcpAuthorizer {
    auth: AuthService,
}

impl RuntimeMcpAuthorizer {
    pub(crate) fn new(auth: AuthService) -> Self {
        Self { auth }
    }
}

impl RequestAuthorizer for RuntimeMcpAuthorizer {
    fn authorize_reader(
        &self,
        authorization: Option<&str>,
        remote_ip: IpAddr,
    ) -> Result<Principal, McpAuthorizationError> {
        self.auth
            .authorize(
                ApiRole::Reader,
                ApiScope::Read,
                authorization,
                Some(remote_ip),
            )
            .map(|access| Principal::new(access.caller()))
            .map_err(|error| match error {
                ApiAuthorizationError::Unauthorized => McpAuthorizationError::Unauthorized,
                ApiAuthorizationError::Forbidden => McpAuthorizationError::Forbidden,
                ApiAuthorizationError::LocalOnly => McpAuthorizationError::LocalOnly,
            })
    }
}

pub(crate) async fn start_runtime_mcp_server(
    bind_addr: IpAddr,
    port: u16,
    allowed_hosts: Vec<String>,
    models: Arc<ModelManager>,
    inference: Arc<InferenceService>,
    auth: AuthService,
) -> Result<McpServerHandle, std::io::Error> {
    kapsl_mcp::start_mcp_server(
        McpServerConfig::new(bind_addr, port).with_allowed_hosts(allowed_hosts),
        Arc::new(RuntimeMcpEngine::new(models, inference)),
        Arc::new(RuntimeMcpAuthorizer::new(auth)),
    )
    .await
}
