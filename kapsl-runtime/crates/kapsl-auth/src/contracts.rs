//! Request and response contracts exposed by the authentication API.

use crate::model::{ApiRole, ApiUserStatus};
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize)]
pub struct ApiAuthStatusResponse {
    pub auth_enabled: bool,
    pub role_token_auth_enabled: bool,
    pub store_path: String,
    pub user_count: usize,
    pub key_count: usize,
    pub active_key_count: usize,
    pub active_admin_key_count: usize,
}

#[derive(Debug, Serialize)]
pub struct ApiRoleSummary {
    pub role: ApiRole,
    pub description: String,
    pub user_count: usize,
    pub active_key_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ApiAuthUserView {
    pub id: String,
    pub username: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    pub role: ApiRole,
    pub status: ApiUserStatus,
    pub created_at: u64,
    pub updated_at: u64,
    pub key_count: usize,
    pub active_key_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ApiAuthKeyView {
    pub id: String,
    pub user_id: String,
    pub username: String,
    pub user_role: ApiRole,
    pub name: String,
    pub key_prefix: String,
    pub scopes: Vec<String>,
    pub created_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_used_at: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revoked_at: Option<u64>,
    pub active: bool,
}

#[derive(Debug, Deserialize)]
pub struct CreateAuthUserRequest {
    pub username: String,
    #[serde(default)]
    pub display_name: Option<String>,
    pub role: ApiRole,
    #[serde(default)]
    pub status: Option<ApiUserStatus>,
}

#[derive(Debug, Deserialize)]
pub struct UpdateAuthUserRequest {
    #[serde(default)]
    pub display_name: Option<Option<String>>,
    #[serde(default)]
    pub role: Option<ApiRole>,
    #[serde(default)]
    pub status: Option<ApiUserStatus>,
}

#[derive(Debug, Deserialize)]
pub struct CreateApiKeyRequest {
    pub name: String,
    #[serde(default)]
    pub scopes: Option<Vec<String>>,
    #[serde(default)]
    pub expires_in_days: Option<u32>,
}

#[derive(Debug, Serialize)]
pub struct CreateApiKeyResponse {
    pub api_key: ApiAuthKeyView,
    pub raw_key: String,
}

#[derive(Debug, Deserialize, Default)]
pub struct ApiAuthLoginRequest {
    #[serde(default)]
    pub token: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ApiAuthLoginAccess {
    pub read: bool,
    pub write: bool,
    pub admin: bool,
}

#[derive(Debug, Serialize)]
pub struct ApiAuthLoginResponse {
    pub authenticated: bool,
    pub auth_enabled: bool,
    pub role_token_auth_enabled: bool,
    pub role: ApiRole,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<String>,
    pub mode: String,
    pub access: ApiAuthLoginAccess,
}
