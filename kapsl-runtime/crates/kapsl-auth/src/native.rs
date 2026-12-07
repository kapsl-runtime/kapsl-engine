//! Who may use the native inference transports, and as whom.
//!
//! The native transports are the Unix socket or Windows named pipe, shared
//! memory, their hybrid, and native TCP. Their adapter passes every request's
//! credential and peer to [`NativeAccess::authorize`] before the request is
//! dispatched, and serves the request as the [`ApiPrincipal`] it returns.
//!
//! | Peer | Dedicated TCP token | Admitted |
//! |---|---|---|
//! | local socket, pipe or shared memory | not used | always: the operating system decides who can open it |
//! | TCP | configured | that token, or an API credential with reader access |
//! | TCP from loopback | none | always: without the token the listener only binds loopback |
//! | TCP from elsewhere | none | an API credential with reader access |
//!
//! Every admitted request is served as the principal of the credential it
//! presented, and as the local principal when it presented none. So a client
//! that presents its API key sees the same sessions over the native
//! transports as over HTTP, gRPC and MCP, and nobody else's.

use crate::credentials::constant_time_eq;
use crate::model::{ApiAuthorizationError, ApiRole, ApiScope};
use crate::service::AuthService;
use crate::session::ApiPrincipal;
use std::net::IpAddr;

/// Where a native-transport request came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativePeer {
    /// A Unix socket, Windows named pipe or shared-memory mapping on this
    /// host.
    Local,
    /// A native TCP connection from this address.
    Tcp(IpAddr),
}

/// The authorization policy of the native inference transports.
pub struct NativeAccess {
    auth: AuthService,
    tcp_token: Option<String>,
}

impl NativeAccess {
    /// `tcp_token` is the operator's dedicated native TCP token
    /// ([`TCP_AUTH_TOKEN_ENV`](crate::TCP_AUTH_TOKEN_ENV)). A blank one counts
    /// as none, as it does for [`validate_native_tcp_exposure`](crate::validate_native_tcp_exposure).
    pub fn new(auth: AuthService, tcp_token: Option<&str>) -> Self {
        Self {
            auth,
            tcp_token: tcp_token
                .filter(|token| !token.trim().is_empty())
                .map(str::to_owned),
        }
    }

    /// Decide whether a native-transport request may run inference, and as
    /// whom. `credential` is the token the request carried, if any.
    pub fn authorize(
        &self,
        credential: Option<&str>,
        peer: NativePeer,
    ) -> Result<ApiPrincipal, ApiAuthorizationError> {
        let result = self.evaluate(credential, peer);
        tracing::debug!(
            target: "kapsl::authorization",
            transport = "native",
            local_peer = peer == NativePeer::Local,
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

    fn evaluate(
        &self,
        credential: Option<&str>,
        peer: NativePeer,
    ) -> Result<ApiPrincipal, ApiAuthorizationError> {
        let admitted_by_transport = match peer {
            NativePeer::Local => true,
            NativePeer::Tcp(address) => match self.tcp_token.as_deref() {
                Some(token) => {
                    credential.is_some_and(|presented| constant_time_eq(presented, token))
                }
                None => address.is_loopback(),
            },
        };
        if admitted_by_transport {
            return Ok(ApiPrincipal::from_authorization(credential));
        }
        // Not admitted by the transport's own rule: an API credential with
        // reader access is. The API's loopback fallback does not apply here,
        // or a local client could skip a configured token while API
        // authentication is disabled.
        self.auth
            .authorize_credential(ApiRole::Reader, ApiScope::Read, credential)
            .map(|access| access.principal)
    }
}
