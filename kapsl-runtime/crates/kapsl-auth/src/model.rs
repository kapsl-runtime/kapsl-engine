//! Core authentication and authorization types.

use crate::credentials::constant_time_eq;
use crate::error::AuthError;
use crate::policy::{key_scopes_allow, normalize_optional_text, scopes_grant_latency_priority};
use crate::session::{ApiCaller, ApiPrincipal};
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

/// [`AuthorizedAccess::mode`] of a request admitted without a credential
/// because API authentication is disabled and the peer is on loopback.
pub(crate) const LOCAL_LOOPBACK_MODE: &str = "local-loopback";

/// Granted access contains policy metadata only, never the presented token.
pub struct AuthorizedAccess {
    pub grant: ApiAuthGrant,
    pub mode: &'static str,
    /// Hashed identity of the authorizing credential, for session scoping.
    pub principal: ApiPrincipal,
}

impl AuthorizedAccess {
    /// The caller an inference request runs as: this access's principal,
    /// whether a credential of its own identifies it (not so for the
    /// loopback access of a runtime without authentication), and whether its
    /// grant may raise the request's priority. The HTTP, gRPC and MCP
    /// adapters carry it to the inference service.
    pub fn caller(&self) -> ApiCaller {
        ApiCaller::new(
            self.principal.clone(),
            self.mode != LOCAL_LOOPBACK_MODE,
            self.grant.may_raise_priority(),
        )
    }
}

impl ApiAuthGrant {
    pub fn allows(&self, role: ApiRole, scope: ApiScope) -> bool {
        self.role.allows(role)
            && self
                .scopes
                .as_ref()
                .is_none_or(|scopes| key_scopes_allow(scopes, scope))
    }

    /// Whether requests under this grant may ask for the latency-critical
    /// scheduler queue themselves: admin access (the admin role, with no key
    /// scope that narrows it below admin; also the loopback access of a
    /// runtime without authentication), or a key scope that grants
    /// [`LATENCY_PRIORITY_SCOPE`](crate::LATENCY_PRIORITY_SCOPE).
    pub fn may_raise_priority(&self) -> bool {
        self.allows(ApiRole::Admin, ApiScope::Admin)
            || self
                .scopes
                .as_deref()
                .is_some_and(scopes_grant_latency_priority)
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

    /// The environment variable that holds this role's token.
    pub fn token_env(self) -> &'static str {
        match self {
            ApiRole::Reader => API_READER_TOKEN_ENV,
            ApiRole::Writer => API_WRITER_TOKEN_ENV,
            ApiRole::Admin => API_ADMIN_TOKEN_ENV,
        }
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
    pub(crate) fn has_configured_tokens(&self) -> bool {
        self.reader_token.is_some() || self.writer_token.is_some() || self.admin_token.is_some()
    }

    /// The token a client presents for an endpoint that needs `required`:
    /// the least-privileged configured token whose role allows it. The
    /// client commands use the runtime's own role tokens this way, so on the
    /// machine that runs the runtime they need no `--auth-token`.
    pub fn token_for(&self, required: ApiRole) -> Option<&str> {
        [
            (ApiRole::Reader, self.reader_token.as_deref()),
            (ApiRole::Writer, self.writer_token.as_deref()),
            (ApiRole::Admin, self.admin_token.as_deref()),
        ]
        .into_iter()
        .find_map(|(role, token)| token.filter(|_| role.allows(required)))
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
    pub(crate) fn update_from_payload(
        &mut self,
        payload: ApiRoleTokenConfig,
    ) -> Result<(), AuthError> {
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
    pub(crate) fn is_active(self) -> bool {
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
pub(crate) struct ApiAuthGrantMatch {
    pub grant: ApiAuthGrant,
    pub(crate) matched_key_index: Option<usize>,
}

pub(crate) fn role_description(role: ApiRole) -> &'static str {
    match role {
        ApiRole::Admin => "Full control of runtime and access management",
        ApiRole::Writer => "Can modify runtime state and extensions",
        ApiRole::Reader => "Read-only runtime access",
    }
}
