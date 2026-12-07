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
//! | TCP | none | as the HTTP API: an API credential with reader access, or any loopback peer while API authentication is disabled |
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
        let address = match peer {
            // The operating system already decided who can open a socket,
            // pipe or mapping. A credential only selects the session
            // namespace here.
            NativePeer::Local => return Ok(ApiPrincipal::from_authorization(credential)),
            NativePeer::Tcp(address) => address,
        };
        let access = match self.tcp_token.as_deref() {
            Some(token) if credential.is_some_and(|sent| constant_time_eq(sent, token)) => {
                return Ok(ApiPrincipal::from_authorization(credential));
            }
            // Not the dedicated token: an API credential with reader access.
            // The API's loopback fallback does not apply, or a local client
            // could skip the configured token while API authentication is
            // disabled.
            Some(_) => self
                .auth
                .authorize_credential(ApiRole::Reader, ApiScope::Read, credential),
            // No dedicated token: the API's own policy, as for HTTP and gRPC.
            // An API credential with reader access when API authentication is
            // enabled, loopback peers only when it is disabled.
            None => self
                .auth
                .authorize(ApiRole::Reader, ApiScope::Read, credential, Some(address)),
        };
        access.map(|access| access.principal)
    }
}
