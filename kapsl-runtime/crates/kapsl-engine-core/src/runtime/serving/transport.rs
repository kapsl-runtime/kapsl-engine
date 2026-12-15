//! Settings of the native inference transport: the Unix socket or named
//! pipe, shared memory, their hybrid, and native TCP. The adapter that
//! builds and runs it from these settings is `kapsl-cli`'s
//! `transport/native.rs`.

use crate::runtime::serving::support::{parse_bind_ip, preflight_ipc_socket};
use crate::DynError;
use kapsl_auth::validate_native_tcp_exposure;
use kapsl_communication::shm::ShmServer;
use std::net::IpAddr;

/// Supported native inference transports after CLI parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeTransportMode {
    Socket,
    Tcp,
    Shm,
    Hybrid,
    Auto,
}

impl RuntimeTransportMode {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "socket" => Ok(Self::Socket),
            "tcp" => Ok(Self::Tcp),
            "shm" => Ok(Self::Shm),
            "hybrid" => Ok(Self::Hybrid),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "Invalid transport mode: {other}. Use 'socket', 'tcp', 'shm', 'hybrid', or 'auto'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Socket => "socket",
            Self::Tcp => "tcp",
            Self::Shm => "shm",
            Self::Hybrid => "hybrid",
            Self::Auto => "auto",
        }
    }

    pub(crate) fn uses_ipc_socket(self) -> bool {
        matches!(self, Self::Socket | Self::Hybrid)
            || (self == Self::Auto && !ShmServer::is_available())
    }
}

/// Immutable settings needed to validate and construct the native transport.
#[derive(Clone, Debug)]
pub struct RuntimeTransportConfig {
    pub mode: RuntimeTransportMode,
    pub socket_path: String,
    pub tcp_bind: String,
    pub tcp_port: u16,
    pub tcp_auth_token: Option<String>,
    pub shm_size_bytes: usize,
}

impl RuntimeTransportConfig {
    pub fn preflight(&self) -> Result<(), DynError> {
        if self.mode.uses_ipc_socket() {
            preflight_ipc_socket(&self.socket_path)?;
        }
        Ok(())
    }

    pub fn validate_tcp_exposure(&self) -> Result<(), DynError> {
        if self.mode != RuntimeTransportMode::Tcp {
            return Ok(());
        }
        let bind_addr = parse_bind_ip(&self.tcp_bind, IpAddr::from([127, 0, 0, 1]), "bind");
        validate_native_tcp_exposure(bind_addr, self.tcp_auth_token.as_deref())?;
        if !bind_addr.is_loopback() {
            log::warn!(
                "Native TCP inference is bound to {} with token authentication. Traffic remains plaintext; use a trusted network or TLS tunnel.",
                bind_addr
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_transport_modes() {
        assert_eq!(
            RuntimeTransportMode::parse("socket").unwrap(),
            RuntimeTransportMode::Socket
        );
        assert_eq!(
            RuntimeTransportMode::parse("AUTO").unwrap(),
            RuntimeTransportMode::Auto
        );
        assert!(RuntimeTransportMode::parse("invalid").is_err());
    }
}
