//! Construction and lifecycle state for the native inference transport.

use crate::runtime::serving::inference::InferenceService;
use crate::runtime::serving::support::{parse_bind_ip, preflight_ipc_socket};
use crate::DynError;
use kapsl_auth::{
    validate_native_tcp_exposure, ApiAuthorizationError, ApiPrincipal, AuthService, NativeAccess,
    NativePeer,
};
use kapsl_communication::ipc::{
    AuthorizationError, IpcServer, Peer, Principal, PrincipalSchedulerLookup, RequestAuthorizer,
    TcpServer,
};
use kapsl_communication::shm::memory::ShmManager;
use kapsl_communication::shm::{SchedulerSnapshot, ShmServer};
use kapsl_communication::transport::TransportServer;
use kapsl_scheduler::ReplicaScheduler;
use prometheus::Registry;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Arc;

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

/// Hands each native request's credential and peer to the engine's auth
/// module and its answer back to the transport server. Every rule is
/// [`NativeAccess`]'s; this only translates between the two crates' types.
struct NativeAuthorizer(Arc<NativeAccess>);

impl RequestAuthorizer for NativeAuthorizer {
    fn authorize(
        &self,
        credential: Option<&str>,
        peer: Peer,
    ) -> Result<Principal, AuthorizationError> {
        let peer = match peer {
            Peer::Local => NativePeer::Local,
            Peer::Tcp(address) => NativePeer::Tcp(address),
            // A kind of peer this engine has no rule for is not admitted.
            _ => return Err(AuthorizationError::Forbidden),
        };
        self.0
            .authorize(credential, peer)
            .map(Principal::new)
            .map_err(|error| match error {
                ApiAuthorizationError::Unauthorized => AuthorizationError::Unauthorized,
                ApiAuthorizationError::Forbidden | ApiAuthorizationError::LocalOnly => {
                    AuthorizationError::Forbidden
                }
            })
    }
}

/// Constructed native transport and the endpoint advertised at startup.
pub struct RuntimeTransport {
    server: Arc<dyn TransportServer>,
    endpoint: String,
}

impl RuntimeTransport {
    /// Build the configured native transport. Its requests are authorized
    /// by `auth`'s native policy and served as the principal it issues.
    pub fn build(
        config: &RuntimeTransportConfig,
        inference: Arc<InferenceService>,
        auth: AuthService,
        registry: Arc<Registry>,
    ) -> Result<Self, DynError> {
        log::info!("=== Starting Transport Server ===");
        log::info!("Transport mode: {}", config.mode.as_str());

        let access = Arc::new(NativeAccess::new(auth, config.tcp_auth_token.as_deref()));
        // Socket, pipe, hybrid and TCP: the server asks the authorizer about
        // each request and passes the principal it issued to the lookup.
        let authorizer =
            || Arc::new(NativeAuthorizer(access.clone())) as Arc<dyn RequestAuthorizer>;
        let scheduler_lookup = || {
            let inference = inference.clone();
            Arc::new(move |principal: &Principal, model_id: u32| {
                let Some(principal) = principal.downcast_ref::<ApiPrincipal>() else {
                    log::error!("Native request principal was not issued by the engine");
                    return None;
                };
                inference.scheduler_for_transport(principal, model_id)
            }) as PrincipalSchedulerLookup
        };
        // The shared-memory server has no credential and no peer to show: its
        // lookups ask the same policy as a local peer without a credential.
        let shm_scheduler_lookup = || {
            let inference = inference.clone();
            let access = access.clone();
            Arc::new(move |model_id: u32| {
                let principal = access.authorize(None, NativePeer::Local).ok()?;
                inference.scheduler_for_transport(&principal, model_id)
            })
                as Arc<dyn Fn(u32) -> Option<Arc<dyn ReplicaScheduler + Send + Sync>> + Send + Sync>
        };
        let scheduler_snapshot = || {
            let inference = inference.clone();
            let access = access.clone();
            Arc::new(move || match access.authorize(None, NativePeer::Local) {
                Ok(principal) => inference.scheduler_snapshot(&principal),
                Err(_) => HashMap::new(),
            }) as SchedulerSnapshot
        };

        let (server, endpoint): (Arc<dyn TransportServer>, String) = match config.mode {
            RuntimeTransportMode::Socket => {
                log::info!("Socket: {}", config.socket_path);
                (
                    Arc::new(IpcServer::new_with_authorizer(
                        &config.socket_path,
                        authorizer(),
                        scheduler_lookup(),
                        None,
                    )),
                    config.socket_path.clone(),
                )
            }
            RuntimeTransportMode::Tcp => {
                log::info!("TCP Address: {}:{}", config.tcp_bind, config.tcp_port);
                // The dedicated token, when configured, is part of the
                // authorizer's policy; the server holds no token of its own.
                (
                    Arc::new(TcpServer::new_with_authorizer(
                        &config.tcp_bind,
                        config.tcp_port,
                        authorizer(),
                        scheduler_lookup(),
                    )),
                    format!("{}:{}", config.tcp_bind, config.tcp_port),
                )
            }
            RuntimeTransportMode::Shm => {
                log::info!("Using shared memory transport");
                let shm_name = process_shm_name();
                log::info!("Shared memory: {shm_name}");
                (
                    Arc::new(ShmServer::new_with_lookup_and_registry(
                        &shm_name,
                        config.shm_size_bytes,
                        shm_scheduler_lookup(),
                        scheduler_snapshot(),
                        Some(registry.clone()),
                    )),
                    shm_name,
                )
            }
            RuntimeTransportMode::Hybrid => {
                log::info!("Using hybrid transport (Socket + SHM)");
                log::info!("Socket: {}", config.socket_path);
                let shm_name = process_shm_name();
                log::info!("Shared memory: {shm_name}");
                let shm_manager = Arc::new(
                    ShmManager::create(&shm_name, config.shm_size_bytes)
                        .map_err(|error| format!("Failed to create SHM manager: {error}"))?,
                );
                (
                    Arc::new(IpcServer::new_with_authorizer(
                        &config.socket_path,
                        authorizer(),
                        scheduler_lookup(),
                        Some(shm_manager),
                    )),
                    format!("{} (shm: {})", config.socket_path, shm_name),
                )
            }
            RuntimeTransportMode::Auto if ShmServer::is_available() => {
                log::info!("Auto-selecting transport: shared memory");
                let shm_name = process_shm_name();
                log::info!("Shared memory: {shm_name}");
                (
                    Arc::new(ShmServer::new_with_lookup_and_registry(
                        &shm_name,
                        config.shm_size_bytes,
                        shm_scheduler_lookup(),
                        scheduler_snapshot(),
                        Some(registry),
                    )),
                    shm_name,
                )
            }
            RuntimeTransportMode::Auto => {
                log::info!("Auto-selecting transport: socket");
                log::info!("Socket: {}", config.socket_path);
                (
                    Arc::new(IpcServer::new_with_authorizer(
                        &config.socket_path,
                        authorizer(),
                        scheduler_lookup(),
                        None,
                    )),
                    config.socket_path.clone(),
                )
            }
        };

        Ok(Self { server, endpoint })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub async fn run(&self) -> Result<(), kapsl_communication::transport::TransportError> {
        self.server.run().await
    }
}

fn process_shm_name() -> String {
    format!("/kapsl_shm_{}", std::process::id())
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

    use crate::runtime::serving::inference::test_support::{session_recording_service, MODEL_ID};
    use kapsl_auth::ApiRoleTokenConfig;
    use kapsl_communication::transport::connection_pool::PoolConfig;
    use kapsl_communication::transport::tcp::TcpClient;
    use kapsl_communication::transport::TransportError;
    use kapsl_engine_api::{BinaryTensorPacket, InferenceRequest, RequestMetadata, TensorDtype};
    use std::time::Duration;

    /// An auth service with one reader role token, so API authentication is
    /// enabled. The directory holds its store file.
    fn auth_with_reader_token() -> (AuthService, tempfile::TempDir) {
        let store = tempfile::tempdir().expect("auth store directory");
        let auth = AuthService::from_store_path(
            store.path().join("auth.json"),
            ApiRoleTokenConfig {
                reader_token: Some("reader-token".to_string()),
                writer_token: None,
                admin_token: None,
            },
        );
        (auth, store)
    }

    #[test]
    fn authorizer_passes_peer_and_credential_to_the_auth_module_and_maps_its_answer() {
        let (auth, _store) = auth_with_reader_token();
        let authorizer = NativeAuthorizer(Arc::new(NativeAccess::new(auth, Some("native-secret"))));
        let remote = Peer::Tcp(IpAddr::from([10, 0, 0, 1]));

        let issued = authorizer
            .authorize(Some("reader-token"), remote)
            .expect("an API credential with reader access");
        assert_eq!(
            issued.downcast_ref::<ApiPrincipal>(),
            Some(&ApiPrincipal::from_authorization(Some(
                "Bearer reader-token"
            ))),
            "the principal HTTP, gRPC and MCP derive for the same token"
        );
        let local = authorizer
            .authorize(None, Peer::Local)
            .expect("local peers are admitted");
        assert_eq!(
            local.downcast_ref::<ApiPrincipal>(),
            Some(&ApiPrincipal::from_authorization(None))
        );
        assert_eq!(
            authorizer.authorize(None, remote).err(),
            Some(AuthorizationError::Unauthorized)
        );
        assert_eq!(
            authorizer.authorize(Some("unknown"), remote).err(),
            Some(AuthorizationError::Unauthorized)
        );

        // Without the dedicated token native TCP follows the API policy.
        let (auth, _store) = auth_with_reader_token();
        let authorizer = NativeAuthorizer(Arc::new(NativeAccess::new(auth, None)));
        let loopback = Peer::Tcp(IpAddr::from([127, 0, 0, 1]));
        assert_eq!(
            authorizer.authorize(None, loopback).err(),
            Some(AuthorizationError::Unauthorized),
            "loopback needs a credential while API authentication is enabled"
        );
        assert!(authorizer.authorize(Some("reader-token"), loopback).is_ok());

        // API authentication disabled: loopback only, anything else is forbidden.
        let store = tempfile::tempdir().expect("auth store directory");
        let disabled = AuthService::from_store_path(
            store.path().join("auth.json"),
            ApiRoleTokenConfig::default(),
        );
        let authorizer = NativeAuthorizer(Arc::new(NativeAccess::new(disabled, None)));
        assert!(authorizer.authorize(None, loopback).is_ok());
        assert_eq!(
            authorizer.authorize(None, remote).err(),
            Some(AuthorizationError::Forbidden)
        );
    }

    fn request_as(credential: Option<&str>) -> InferenceRequest {
        InferenceRequest::new(BinaryTensorPacket {
            shape: vec![1],
            dtype: TensorDtype::Uint8,
            data: vec![1],
        })
        .with_session_id("chat")
        .with_metadata(RequestMetadata {
            auth_token: credential.map(str::to_string),
            ..RequestMetadata::default()
        })
    }

    #[tokio::test]
    async fn native_tcp_requests_are_authorized_per_request_and_served_as_their_caller() {
        let (auth, _store) = auth_with_reader_token();
        let (inference, sessions) = session_recording_service();
        // The transport binds inside `run`, so the test picks a port that was
        // free a moment ago.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|listener| listener.local_addr())
            .expect("a free loopback port")
            .port();
        let config = RuntimeTransportConfig {
            mode: RuntimeTransportMode::Tcp,
            socket_path: String::new(),
            tcp_bind: "127.0.0.1".to_string(),
            tcp_port: port,
            tcp_auth_token: Some("native-secret".to_string()),
            shm_size_bytes: 0,
        };
        let transport =
            RuntimeTransport::build(&config, inference, auth, Arc::new(Registry::new()))
                .expect("build the native TCP transport");
        let server = tokio::spawn(async move { transport.run().await });
        let client = TcpClient::new("127.0.0.1".to_string(), port, PoolConfig::default());

        // An API token with reader access works over native TCP. The first
        // request also waits for the listener.
        let started = std::time::Instant::now();
        loop {
            match client
                .infer_request(MODEL_ID, &request_as(Some("reader-token")))
                .await
            {
                Ok(_) => break,
                Err(TransportError::ServerError(message)) => {
                    panic!("an API reader token was refused: {message}")
                }
                Err(error) => {
                    assert!(
                        started.elapsed() < Duration::from_secs(10) && !server.is_finished(),
                        "the native TCP transport did not start: {error}"
                    );
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
        }
        // So does the dedicated token.
        client
            .infer_request(MODEL_ID, &request_as(Some("native-secret")))
            .await
            .expect("the dedicated native TCP token");
        // Nothing else does, from loopback either.
        for credential in [None, Some("unknown-token")] {
            let refused = client
                .infer_request(MODEL_ID, &request_as(credential))
                .await;
            assert!(
                matches!(&refused, Err(TransportError::ServerError(message)) if message == "Unauthorized"),
                "{credential:?} must be refused"
            );
        }

        server.abort();
        // Each admitted request reached the engine with its session id scoped
        // to its own caller; the token's key is the one HTTP derives for it.
        assert_eq!(
            *sessions.lock(),
            vec![
                ApiPrincipal::from_authorization(Some("Bearer reader-token"))
                    .scope_session_id(Some("chat")),
                ApiPrincipal::from_authorization(Some("native-secret"))
                    .scope_session_id(Some("chat")),
            ]
        );
    }
}
