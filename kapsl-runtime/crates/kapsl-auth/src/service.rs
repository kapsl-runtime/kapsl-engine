//! The one entry point to authentication and access management.
//!
//! [`AuthService`] owns the shared auth state and its lock. A protocol
//! adapter (HTTP, gRPC, MCP) holds a clone, passes in the credential and the
//! peer address it extracted, and maps the result to its own protocol. The
//! native transports go through [`NativeAccess`](crate::NativeAccess), which
//! holds a clone too. No code outside this module locks the state.

use crate::contracts::{
    ApiAuthKeyView, ApiAuthStatusResponse, ApiAuthUserView, ApiRoleSummary, CreateApiKeyRequest,
    CreateApiKeyResponse, CreateAuthUserRequest, UpdateAuthUserRequest,
};
use crate::error::AuthError;
use crate::model::{
    ApiAuthGrant, ApiAuthorizationError, ApiRole, ApiRoleTokenConfig, ApiRoleTokenStatus, ApiScope,
    AuthorizedAccess, LOCAL_LOOPBACK_MODE,
};
use crate::session::ApiPrincipal;
use crate::state::{now_unix_seconds, ApiAuthState};
use parking_lot::RwLock;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;

/// Shared handle to the auth state. Cloning it is cheap, and every clone
/// sees the same users, API keys and role tokens.
#[derive(Clone)]
pub struct AuthService {
    state: Arc<RwLock<ApiAuthState>>,
}

impl AuthService {
    /// Loads the auth store at `store_path` and starts with the role tokens
    /// the operator configured.
    pub fn from_store_path(store_path: PathBuf, role_tokens: ApiRoleTokenConfig) -> Self {
        Self::new(ApiAuthState::from_store_path(store_path, role_tokens))
    }

    fn new(state: ApiAuthState) -> Self {
        Self {
            state: Arc::new(RwLock::new(state)),
        }
    }

    /// A service over a state built by hand, for tests.
    #[cfg(any(test, feature = "test-util"))]
    pub fn from_state(state: ApiAuthState) -> Self {
        Self::new(state)
    }

    /// The live state, for tests that set up or inspect users, keys and role
    /// tokens directly.
    #[cfg(any(test, feature = "test-util"))]
    pub fn state(&self) -> &RwLock<ApiAuthState> {
        &self.state
    }

    /// Apply the shared API authorization policy for any northbound protocol.
    ///
    /// Protocol adapters extract credentials and the peer address; this method
    /// owns the loopback fallback, role hierarchy, API-key scopes, and usage touch,
    /// and issues the access whose [`AuthorizedAccess::caller`] the request is
    /// served as.
    pub fn authorize(
        &self,
        required_role: ApiRole,
        required_scope: ApiScope,
        authorization: Option<&str>,
        remote_ip: Option<IpAddr>,
    ) -> Result<AuthorizedAccess, ApiAuthorizationError> {
        let result =
            self.evaluate_api_access(required_role, required_scope, authorization, remote_ip);
        // Warp can evaluate more than one role group before selecting a route.
        // These are policy evaluations, not completed request audit records.
        tracing::debug!(
            target: "kapsl::authorization",
            ?required_role,
            ?required_scope,
            outcome = match &result {
                Ok(_) => "allowed",
                Err(ApiAuthorizationError::Unauthorized) => "unauthorized",
                Err(ApiAuthorizationError::Forbidden) => "forbidden",
                Err(ApiAuthorizationError::LocalOnly) => "local_only",
            },
            "authorization evaluated"
        );
        result
    }

    /// Authorize by the presented credential alone, without the loopback
    /// fallback of [`Self::authorize`]: while authentication is disabled no
    /// credential can be accepted, so the request is unauthorized.
    ///
    /// For a listener with its own rule for callers that present no API
    /// credential, such as the native transports.
    pub(crate) fn authorize_credential(
        &self,
        required_role: ApiRole,
        required_scope: ApiScope,
        authorization: Option<&str>,
    ) -> Result<AuthorizedAccess, ApiAuthorizationError> {
        self.evaluate_credential(required_role, required_scope, authorization)
            .unwrap_or(Err(ApiAuthorizationError::Unauthorized))
    }

    fn evaluate_api_access(
        &self,
        required_role: ApiRole,
        required_scope: ApiScope,
        authorization: Option<&str>,
        remote_ip: Option<IpAddr>,
    ) -> Result<AuthorizedAccess, ApiAuthorizationError> {
        match self.evaluate_credential(required_role, required_scope, authorization) {
            Some(result) => result,
            // Authentication is disabled: loopback clients only.
            None if remote_ip.is_some_and(|ip| ip.is_loopback()) => Ok(AuthorizedAccess {
                grant: ApiAuthGrant {
                    role: ApiRole::Admin,
                    scopes: None,
                },
                mode: LOCAL_LOOPBACK_MODE,
                principal: ApiPrincipal::from_authorization(authorization),
            }),
            None => Err(ApiAuthorizationError::LocalOnly),
        }
    }

    /// Evaluate the presented credential against the role tokens and API
    /// keys. `None` while authentication is disabled, when there is nothing
    /// to evaluate it against; the state is read once, so the answer and the
    /// evaluation agree.
    fn evaluate_credential(
        &self,
        required_role: ApiRole,
        required_scope: ApiScope,
        authorization: Option<&str>,
    ) -> Option<Result<AuthorizedAccess, ApiAuthorizationError>> {
        let auth_state = &self.state;
        let grant_match = {
            let state = auth_state.read();
            if !state.auth_enabled() {
                return None;
            }
            state.grant_from_authorization_header_read(authorization)
        };

        let Some(grant_match) = grant_match else {
            return Some(Err(ApiAuthorizationError::Unauthorized));
        };
        if !grant_match.grant.allows(required_role, required_scope) {
            return Some(Err(ApiAuthorizationError::Forbidden));
        }
        if let Some(key_index) = grant_match.matched_key_index {
            if let Some(mut state) = auth_state.try_write() {
                state.touch_key_last_used_by_index(key_index, now_unix_seconds());
            }
        }
        Some(Ok(AuthorizedAccess {
            mode: if grant_match.matched_key_index.is_some() {
                "api-key"
            } else {
                "role-token"
            },
            grant: grant_match.grant,
            principal: ApiPrincipal::from_authorization(authorization),
        }))
    }

    /// Whether a role token or an active API key exists. Without one the API
    /// is open to loopback clients only.
    pub fn auth_enabled(&self) -> bool {
        self.state.read().auth_enabled()
    }

    pub fn status(&self) -> ApiAuthStatusResponse {
        self.state.read().status_response()
    }

    pub fn role_summaries(&self) -> Vec<ApiRoleSummary> {
        self.state.read().role_summaries()
    }

    pub fn role_token_status(&self) -> ApiRoleTokenStatus {
        self.state.read().role_token_status()
    }

    pub fn update_role_token_config(
        &self,
        payload: ApiRoleTokenConfig,
    ) -> Result<ApiRoleTokenStatus, AuthError> {
        self.state.write().update_role_token_config(payload)
    }

    pub fn list_users(&self) -> Vec<ApiAuthUserView> {
        self.state.read().list_users()
    }

    pub fn create_user(
        &self,
        request: CreateAuthUserRequest,
    ) -> Result<ApiAuthUserView, AuthError> {
        self.state.write().create_user(request)
    }

    pub fn update_user(
        &self,
        user_id: &str,
        request: UpdateAuthUserRequest,
    ) -> Result<ApiAuthUserView, AuthError> {
        self.state.write().update_user(user_id, request)
    }

    pub fn list_keys(&self, user_id: Option<&str>) -> Vec<ApiAuthKeyView> {
        self.state.read().list_keys(user_id)
    }

    pub fn create_api_key(
        &self,
        user_id: &str,
        request: CreateApiKeyRequest,
    ) -> Result<CreateApiKeyResponse, AuthError> {
        self.state.write().create_api_key(user_id, request)
    }

    pub fn revoke_api_key(&self, key_id: &str) -> Result<ApiAuthKeyView, AuthError> {
        self.state.write().revoke_api_key(key_id)
    }
}
