//! Isolation of client session identifiers by authenticated principal.

use crate::credentials::{parse_authorization_token, sha256_hex};

const LOCAL_LOOPBACK_PRINCIPAL: &str = "local-loopback";

/// Stable, non-secret identity of the credential that authenticated a request.
///
/// Only this module derives it from a credential. Protocol adapters receive it
/// from the authorization evaluator or from [`ApiPrincipal::from_authorization`]
/// and carry it opaquely, so every northbound protocol maps the same credential
/// to the same session namespace.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ApiPrincipal(String);

impl ApiPrincipal {
    /// Derives the principal for a presented `Authorization` value.
    ///
    /// The token is hashed so it is never copied into backend session maps.
    /// Requests without a token share the local trust domain, which matches
    /// the API's local-only policy when authentication is disabled.
    pub fn from_authorization(authorization: Option<&str>) -> Self {
        Self(
            parse_authorization_token(authorization)
                .map(|token| sha256_hex(&format!("kapsl-principal-v1\0{token}")))
                .unwrap_or_else(|| LOCAL_LOOPBACK_PRINCIPAL.to_string()),
        )
    }

    /// Converts a client-controlled session id into an internal KV-cache key
    /// scoped to this principal. Blank session ids mean "no session".
    pub fn scope_session_id(&self, session_id: Option<&str>) -> Option<String> {
        let session_id = session_id?.trim();
        if session_id.is_empty() {
            return None;
        }

        Some(format!(
            "ks1_{}",
            sha256_hex(&format!("kapsl-session-v1\0{}\0{session_id}", self.0))
        ))
    }
}

/// Who an inference request is served as, and what the authorization that
/// admitted it lets the request ask of the scheduler.
///
/// Issued by [`AuthorizedAccess::caller`](crate::AuthorizedAccess::caller) and
/// [`NativeAccess::authorize`](crate::NativeAccess::authorize). Protocol
/// adapters carry it opaquely to the inference service, which only reads it:
/// every decision in it is made in this crate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiCaller {
    principal: ApiPrincipal,
    identified: bool,
    may_raise_priority: bool,
}

impl ApiCaller {
    pub(crate) fn new(principal: ApiPrincipal, identified: bool, may_raise_priority: bool) -> Self {
        Self {
            principal,
            identified,
            may_raise_priority,
        }
    }

    /// A caller no credential vouched for: a native peer that presented none,
    /// or a credential this crate did not accept. Its principal only selects
    /// a session namespace.
    pub(crate) fn unverified(principal: ApiPrincipal) -> Self {
        Self::new(principal, false, false)
    }

    /// Any combination of the two facts, for tests of the code that reads
    /// them.
    #[cfg(any(test, feature = "test-util"))]
    pub fn for_tests(principal: ApiPrincipal, identified: bool, may_raise_priority: bool) -> Self {
        Self::new(principal, identified, may_raise_priority)
    }

    /// The identity the request's sessions are scoped to.
    pub fn principal(&self) -> &ApiPrincipal {
        &self.principal
    }

    /// Whether the request was authorized by a credential of its own, an API
    /// key or a role token, so it can be told apart from other callers.
    /// Requests admitted without one (API authentication disabled, a native
    /// peer without a credential, the shared native TCP token) all have the
    /// same identity.
    pub fn is_identified(&self) -> bool {
        self.identified
    }

    /// Whether the request may ask for the latency-critical queue itself.
    /// Anyone may ask for the throughput queue.
    pub fn may_raise_priority(&self) -> bool {
        self.may_raise_priority
    }

    /// [`ApiPrincipal::scope_session_id`] of this caller's principal.
    pub fn scope_session_id(&self, session_id: Option<&str>) -> Option<String> {
        self.principal.scope_session_id(session_id)
    }
}
