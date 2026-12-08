//! Input normalization and API-key scope policy.

use crate::model::ApiScope;
use std::collections::HashSet;
use std::net::IpAddr;

/// Environment variable that holds the token of the native TCP transport.
pub const TCP_AUTH_TOKEN_ENV: &str = "KAPSL_TCP_AUTH_TOKEN";

/// The startup check of the native TCP listener: without the dedicated token
/// it may only bind loopback. Requests are authorized one by one by
/// [`NativeAccess`](crate::NativeAccess).
pub fn validate_native_tcp_exposure(
    bind_ip: IpAddr,
    auth_token: Option<&str>,
) -> Result<(), String> {
    if bind_ip.is_loopback() || auth_token.is_some_and(|token| !token.trim().is_empty()) {
        return Ok(());
    }
    Err(format!(
        "Refusing unauthenticated TCP inference on non-loopback address {bind_ip}. Set {TCP_AUTH_TOKEN_ENV} to a dedicated native-transport token, or bind --bind to a loopback address. Raw TCP is plaintext; use a trusted network or TLS tunnel for cross-host serving."
    ))
}

pub(crate) fn normalize_required_text(value: &str, field: &str) -> Result<String, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        Err(format!("{} is required", field))
    } else {
        Ok(trimmed.to_string())
    }
}

pub fn normalize_optional_text(value: Option<String>) -> Option<String> {
    value.and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

pub(crate) fn normalize_username(username: &str) -> Result<String, String> {
    let normalized = normalize_required_text(username, "username")?;
    Ok(normalized.to_ascii_lowercase())
}

pub(crate) fn normalize_scopes(scopes: Option<Vec<String>>) -> Vec<String> {
    let mut seen = HashSet::new();
    scopes
        .unwrap_or_default()
        .into_iter()
        .filter_map(|scope| {
            let trimmed = scope.trim();
            if trimmed.is_empty() {
                None
            } else {
                let normalized = trimmed.to_string();
                if seen.insert(normalized.clone()) {
                    Some(normalized)
                } else {
                    None
                }
            }
        })
        .collect()
}

pub(crate) fn scope_token_allows(scope: &str, required: ApiScope) -> bool {
    let normalized = scope.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return false;
    }
    if normalized == "*" || normalized == "*:*" {
        return true;
    }

    match required {
        ApiScope::Read => matches!(
            normalized.as_str(),
            "api:read" | "read" | "api:write" | "write" | "api:admin" | "admin" | "api:*"
        ),
        ApiScope::Write => {
            matches!(
                normalized.as_str(),
                "api:write" | "write" | "api:admin" | "admin" | "api:*"
            )
        }
        ApiScope::Admin => matches!(normalized.as_str(), "api:admin" | "admin" | "api:*"),
    }
}

/// The API-key scope that lets the key's requests ask for the latency-critical
/// scheduler queue themselves (`metadata.priority: 0`, `X-Kapsl-Priority:
/// latency`). It grants no API access of its own: a key needs `read` (or
/// more) as well to run inference.
pub(crate) const LATENCY_PRIORITY_SCOPE: &str = "priority:latency";

/// Whether a key's scopes grant [`LATENCY_PRIORITY_SCOPE`]: that scope, or
/// one of the all-scopes wildcards `*` and `*:*`. Not `api:*`, which covers
/// the API scopes only, and not an empty list: an unscoped key keeps exactly
/// what its role allows, and no role but admin may raise priority.
pub(crate) fn scopes_grant_latency_priority(scopes: &[String]) -> bool {
    scopes.iter().any(|scope| {
        matches!(
            scope.trim().to_ascii_lowercase().as_str(),
            LATENCY_PRIORITY_SCOPE | "*" | "*:*"
        )
    })
}

pub(crate) fn key_scopes_allow(scopes: &[String], required: ApiScope) -> bool {
    // Backward compatibility: empty scopes behave like unrestricted role-based keys.
    scopes.is_empty()
        || scopes
            .iter()
            .any(|scope| scope_token_allows(scope, required))
}
