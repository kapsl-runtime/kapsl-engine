//! Core authentication and authorization types.

use crate::credentials::constant_time_eq;
use crate::error::AuthError;
use crate::policy::{key_scopes_allow, normalize_optional_text};
use crate::session::ApiPrincipal;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApiRole {
    Reader,
    Writer,
    Admin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiScope {
    Read,
    Write,
    Admin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiAuthorizationError {
    Unauthorized,
    Forbidden,
    LocalOnly,
}

/// Granted access contains policy metadata only, never the presented token.
pub struct AuthorizedAccess {
    pub grant: ApiAuthGrant,
    pub mode: &'static str,
    /// Hashed identity of the authorizing credential, for session scoping.
    /// The MCP adapter carries it to its tools. An HTTP route gets the same
    /// principal for the same header from the `api_principal` filter, and gRPC
    /// scopes through `scope_session_id_for_authorization`, because the SDK's
    /// authorizer trait hands it the raw header.
    pub principal: ApiPrincipal,
}

impl ApiAuthGrant {
    pub fn allows(&self, role: ApiRole, scope: ApiScope) -> bool {
        self.role.allows(role)
            && self
                .scopes
                .as_ref()
                .is_none_or(|scopes| key_scopes_allow(scopes, scope))
    }
}

impl ApiRole {
    pub fn allows(self, required: ApiRole) -> bool {
        use ApiRole::{Admin, Reader, Writer};
        matches!(
            (self, required),
            (Admin, _) | (Writer, Reader) | (Writer, Writer) | (Reader, Reader)
        )
    }
}

/// Environment variables that hold the three role tokens of the HTTP API. The
/// application reads them into an [`ApiRoleTokenConfig`].
pub const API_READER_TOKEN_ENV: &str = "KAPSL_API_TOKEN_READER";
pub const API_WRITER_TOKEN_ENV: &str = "KAPSL_API_TOKEN_WRITER";
pub const API_ADMIN_TOKEN_ENV: &str = "KAPSL_API_TOKEN_ADMIN";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ApiRoleTokenConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reader_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub writer_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub admin_token: Option<String>,
}

impl ApiRoleTokenConfig {
    pub fn has_configured_tokens(&self) -> bool {
        self.reader_token.is_some() || self.writer_token.is_some() || self.admin_token.is_some()
    }

    pub(super) fn role_for_token(&self, presented_token: &str) -> Option<ApiRole> {
        [
            (ApiRole::Admin, self.admin_token.as_deref()),
            (ApiRole::Writer, self.writer_token.as_deref()),
            (ApiRole::Reader, self.reader_token.as_deref()),
        ]
        .into_iter()
        .find_map(|(role, expected_token)| {
            expected_token
                .is_some_and(|expected| constant_time_eq(presented_token, expected))
                .then_some(role)
        })
    }

    /// Replaces the three tokens with the payload's, or changes nothing when
    /// the payload is refused.
    pub fn update_from_payload(&mut self, payload: ApiRoleTokenConfig) -> Result<(), AuthError> {
        let updated = ApiRoleTokenConfig {
            reader_token: normalize_optional_text(payload.reader_token),
            writer_token: normalize_optional_text(payload.writer_token),
            admin_token: normalize_optional_text(payload.admin_token),
        };
        if updated.has_configured_tokens() && updated.admin_token.is_none() {
            return Err(AuthError::rejected(
                "admin_token is required when role auth is enabled",
            ));
        }
        *self = updated;
        Ok(())
    }
}

/// Whether one role has a token configured. Responses carry this instead of
/// the token, so reading the role configuration never reveals a credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ApiRoleTokenState {
    pub configured: bool,
}

/// What `GET` and `POST /api/auth/roles` return. Token values are accepted on
/// `POST` through [`ApiRoleTokenConfig`] and are never serialized back out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ApiRoleTokenStatus {
    pub reader: ApiRoleTokenState,
    pub writer: ApiRoleTokenState,
    pub admin: ApiRoleTokenState,
}

impl ApiRoleTokenConfig {
    pub fn status(&self) -> ApiRoleTokenStatus {
        ApiRoleTokenStatus {
            reader: ApiRoleTokenState {
                configured: self.reader_token.is_some(),
            },
            writer: ApiRoleTokenState {
                configured: self.writer_token.is_some(),
            },
            admin: ApiRoleTokenState {
                configured: self.admin_token.is_some(),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ApiUserStatus {
    #[default]
    Active,
    Suspended,
}

impl ApiUserStatus {
    pub fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiAuthUser {
    pub id: String,
    pub username: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    pub role: ApiRole,
    #[serde(default)]
    pub status: ApiUserStatus,
    pub created_at: u64,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiAuthKey {
    pub id: String,
    pub user_id: String,
    pub name: String,
    pub key_prefix: String,
    pub key_hash: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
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
}

#[derive(Debug, Clone)]
pub struct ApiAuthGrant {
    pub role: ApiRole,
    pub scopes: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct ApiAuthGrantMatch {
    pub grant: ApiAuthGrant,
    pub matched_key_index: Option<usize>,
}

pub fn role_description(role: ApiRole) -> &'static str {
    match role {
        ApiRole::Admin => "Full control of runtime and access management",
        ApiRole::Writer => "Can modify runtime state and extensions",
        ApiRole::Reader => "Read-only runtime access",
    }
}
