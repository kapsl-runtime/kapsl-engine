use crate::app::cli::{
    parse_runtime_args_and_matches, AppliedPerformanceTuning, Args, OAuthProvider,
    PerformanceProfile,
};
use crate::app::config::constants::{
    DEFAULT_REMOTE_URL, GGUF_PREFILL_CHUNK_SIZE_ENV, MODEL_PEAK_CONCURRENCY_ENV,
    ORT_BUCKET_DIM_GRANULARITY_ENV, ORT_BUCKET_MAX_DIMS_ENV, ORT_DISABLE_CPU_MEM_ARENA_ENV,
    ORT_MEMORY_PATTERN_ENV, ORT_SESSION_BUCKETS_ENV, REMOTE_URL_ENV, TCP_AUTH_TOKEN_ENV,
};
use crate::app::config::onnx_session::{
    auto_onnx_runtime_tuning, build_onnx_session_config_profile,
};
use crate::app::config::performance::apply_performance_profile;
#[cfg(feature = "mcp-server")]
use crate::features::auth::ApiPrincipal;
use crate::features::auth::{
    format_authorization_header, generate_random_id, key_scopes_allow, now_unix_seconds,
    parse_authorization_token, scope_session_id_for_authorization, validate_native_tcp_exposure,
    ApiAuthGrant, ApiAuthGrantMatch, ApiAuthState, ApiAuthStoreFile, ApiAuthUser,
    ApiAuthorizationError, ApiRole, ApiRoleTokenConfig, ApiScope, ApiUserStatus, AuthService,
    CreateApiKeyRequest,
};
use crate::features::packaging::{
    auth_base_url_from_remote_url, is_likely_headless_session, perform_device_code_login_flow,
    resolved_login_remote_url, resolved_remote_token, store_remote_token_for_remote,
};
use crate::runtime::config::{
    auto_tuned_gguf_prefill_chunk_size, manifest_llm_pipeline_stages,
    manifest_queue_overflow_policy, parse_queue_overflow_policy_literal,
    resolve_effective_topology_choice, select_mesh_devices,
    validate_inference_request_against_model_info,
};
use crate::runtime::memory::{MemoryDomain, MemoryDomainSnapshot, MemorySnapshot};
use crate::runtime::resources::{
    evaluate_authority_pressure_state, system_memory_bytes_from_sysinfo, RuntimePressureConfig,
    RuntimePressureState,
};
use crate::runtime::serving::redact_identifier_for_logs;
#[cfg(feature = "grpc-server")]
use crate::transport::grpc::GrpcAuthorizer;
use crate::transport::http::auth::{api_auth_filter, build_auth_routes};
use crate::transport::http::reply::status_code_for_engine_error;
#[cfg(feature = "mcp-server")]
use crate::transport::mcp::{scope_mcp_session_id, RuntimeMcpAuthorizer};
use kapsl_core::loader::Manifest;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, EngineModelInfo, InferenceRequest, TensorDtype,
};
use kapsl_hal::device::DeviceInfo;
use std::collections::HashMap;
use std::fs::{self, File};
use std::net::IpAddr;

#[cfg(target_pointer_width = "64")]
#[test]
fn test_sysinfo_total_memory_is_already_reported_in_bytes() {
    let sixteen_gib = 16_u64 * 1024 * 1024 * 1024;
    assert_eq!(
        system_memory_bytes_from_sysinfo(sixteen_gib),
        Some(sixteen_gib as usize)
    );
}

#[test]
fn test_parse_authorization_token_plain_and_bearer() {
    assert_eq!(
        parse_authorization_token(Some("token123")),
        Some("token123")
    );
    assert_eq!(
        parse_authorization_token(Some("Bearer token123")),
        Some("token123")
    );
    assert_eq!(
        parse_authorization_token(Some("bearer\ttoken123")),
        Some("token123")
    );
    assert_eq!(parse_authorization_token(Some("Bearer  ")), None);
    assert_eq!(parse_authorization_token(Some("  ")), None);
    assert_eq!(parse_authorization_token(None), None);
}

#[test]
fn test_session_scope_is_stable_and_normalizes_bearer_authorization() {
    let plain = scope_session_id_for_authorization(Some(" session-1 "), Some("token123"));
    let bearer = scope_session_id_for_authorization(Some("session-1"), Some("Bearer token123"));

    assert_eq!(plain, bearer);
    assert!(plain.as_deref().is_some_and(|id| id.starts_with("ks1_")));
}

#[test]
fn test_session_scope_prevents_cross_credential_collisions() {
    let first = scope_session_id_for_authorization(Some("shared-session"), Some("Bearer key-a"));
    let second = scope_session_id_for_authorization(Some("shared-session"), Some("Bearer key-b"));

    assert_ne!(first, second);
}

#[test]
fn test_session_scope_separates_session_ids_and_hides_source_values() {
    let first = scope_session_id_for_authorization(Some("session-a"), Some("secret-key"))
        .expect("scoped session");
    let second = scope_session_id_for_authorization(Some("session-b"), Some("secret-key"))
        .expect("scoped session");

    assert_ne!(first, second);
    assert!(!first.contains("session-a"));
    assert!(!first.contains("secret-key"));
    assert_eq!(first.len(), 68);
}

#[test]
fn test_session_scope_ignores_empty_session_ids() {
    assert_eq!(
        scope_session_id_for_authorization(Some("  "), Some("token123")),
        None
    );
    assert_eq!(
        scope_session_id_for_authorization(None, Some("token123")),
        None
    );
}

#[test]
fn test_session_scope_derivation_is_pinned() {
    // HTTP, gRPC, and MCP must agree on this derivation, and changing it
    // silently re-keys every existing session. Values computed independently.
    assert_eq!(
        scope_session_id_for_authorization(Some("session-1"), Some("Bearer token123")).as_deref(),
        Some("ks1_08907f28bfd280fc97054a9e8d7efd625ca6a09463ffed3ff2b4e4d0e5f6ab00")
    );
    assert_eq!(
        scope_session_id_for_authorization(Some("session-1"), None).as_deref(),
        Some("ks1_efb8e5379f8b1c98f411c20b73e944034d42be6d6d0f5fa8c7e8ad0752fe3498")
    );
}

#[cfg(feature = "mcp-server")]
#[test]
fn test_mcp_session_scope_requires_engine_issued_principal() {
    let issued = kapsl_mcp::Principal::new(ApiPrincipal::from_authorization(Some("Bearer key-a")));
    assert_eq!(
        scope_mcp_session_id(&issued, Some("session-1")),
        Ok(scope_session_id_for_authorization(
            Some("session-1"),
            Some("Bearer key-a")
        ))
    );
    assert_eq!(scope_mcp_session_id(&issued, Some("  ")), Ok(None));

    let foreign = kapsl_mcp::Principal::new("Bearer key-a".to_string());
    assert!(scope_mcp_session_id(&foreign, Some("session-1")).is_err());
}

#[test]
fn test_format_authorization_header_from_remote_token() {
    assert_eq!(
        format_authorization_header(Some("abc123")),
        Some("Bearer abc123".to_string())
    );
    assert_eq!(
        format_authorization_header(Some("Bearer abc123")),
        Some("Bearer abc123".to_string())
    );
}

#[test]
fn test_resolved_remote_token_prefers_explicit_token() {
    assert_eq!(
        resolved_remote_token(DEFAULT_REMOTE_URL, Some("abc123")),
        Some("Bearer abc123".to_string())
    );
    assert_eq!(
        resolved_remote_token(DEFAULT_REMOTE_URL, Some("Bearer abc123")),
        Some("Bearer abc123".to_string())
    );
}

#[test]
fn test_auth_base_url_from_remote_url() {
    assert_eq!(
        auth_base_url_from_remote_url("https://api.kapsl.net/v1").expect("valid"),
        "https://api.kapsl.net"
    );
    assert_eq!(
        auth_base_url_from_remote_url("https://idx.example.com/api/v1").expect("valid"),
        "https://idx.example.com"
    );
    assert!(auth_base_url_from_remote_url("ftp://registry.example.com").is_err());
}

#[test]
fn test_resolved_login_remote_url_uses_store_fallback() {
    let old_home = std::env::var_os("HOME");
    let old_remote_url = std::env::var_os(REMOTE_URL_ENV);
    let unique = format!("test-home-{}", std::process::id());
    let temp_home = std::env::temp_dir().join(unique);
    fs::create_dir_all(&temp_home).expect("create temp home");
    std::env::set_var("HOME", &temp_home);
    std::env::remove_var(REMOTE_URL_ENV);

    let expected = "https://idx.example.com/v1";
    store_remote_token_for_remote(expected, "Bearer abc").expect("store token");

    assert_eq!(resolved_login_remote_url(None), expected);

    if let Some(value) = old_home {
        std::env::set_var("HOME", value);
    } else {
        std::env::remove_var("HOME");
    }
    if let Some(value) = old_remote_url {
        std::env::set_var(REMOTE_URL_ENV, value);
    } else {
        std::env::remove_var(REMOTE_URL_ENV);
    }
}

#[test]
fn test_is_likely_headless_session_detects_ssh_env() {
    let old_ssh_connection = std::env::var_os("SSH_CONNECTION");
    let old_ssh_client = std::env::var_os("SSH_CLIENT");
    let old_ssh_tty = std::env::var_os("SSH_TTY");
    std::env::remove_var("SSH_CONNECTION");
    std::env::remove_var("SSH_CLIENT");
    std::env::remove_var("SSH_TTY");
    assert!(!is_likely_headless_session());

    std::env::set_var("SSH_CONNECTION", "1");
    assert!(is_likely_headless_session());

    if let Some(value) = old_ssh_connection {
        std::env::set_var("SSH_CONNECTION", value);
    } else {
        std::env::remove_var("SSH_CONNECTION");
    }
    if let Some(value) = old_ssh_client {
        std::env::set_var("SSH_CLIENT", value);
    } else {
        std::env::remove_var("SSH_CLIENT");
    }
    if let Some(value) = old_ssh_tty {
        std::env::set_var("SSH_TTY", value);
    } else {
        std::env::remove_var("SSH_TTY");
    }
}

#[test]
fn test_device_code_login_rejects_non_github_provider() {
    let error = perform_device_code_login_flow(
        "https://idx.example.com/v1",
        OAuthProvider::Google,
        60,
        true,
    )
    .expect_err("expected provider restriction error");
    assert!(error.contains("supports only --provider github"));
}

#[test]
fn test_api_role_resolution_and_hierarchy() {
    let mut state = make_test_auth_state();
    state.role_tokens = ApiRoleTokenConfig {
        reader_token: Some("reader-token".to_string()),
        writer_token: Some("writer-token".to_string()),
        admin_token: Some("admin-token".to_string()),
    };

    let resolve_role = |authorization| {
        state
            .grant_from_authorization_header_read(authorization)
            .map(|matched| matched.grant.role)
    };
    assert_eq!(
        resolve_role(Some("Bearer reader-token")),
        Some(ApiRole::Reader)
    );
    assert_eq!(resolve_role(Some("writer-token")), Some(ApiRole::Writer));
    assert_eq!(
        resolve_role(Some("Bearer admin-token")),
        Some(ApiRole::Admin)
    );
    assert_eq!(resolve_role(Some("invalid")), None);

    assert!(ApiRole::Admin.allows(ApiRole::Admin));
    assert!(ApiRole::Admin.allows(ApiRole::Writer));
    assert!(ApiRole::Admin.allows(ApiRole::Reader));
    assert!(ApiRole::Writer.allows(ApiRole::Writer));
    assert!(ApiRole::Writer.allows(ApiRole::Reader));
    assert!(!ApiRole::Writer.allows(ApiRole::Admin));
    assert!(!ApiRole::Reader.allows(ApiRole::Writer));
}

#[test]
fn test_api_key_scope_hierarchy_and_wildcards() {
    assert!(key_scopes_allow(&["*:*".to_string()], ApiScope::Admin));
    assert!(key_scopes_allow(&["api:*".to_string()], ApiScope::Write));
    assert!(key_scopes_allow(&["api:admin".to_string()], ApiScope::Read));
    assert!(key_scopes_allow(&["write".to_string()], ApiScope::Read));
    assert!(!key_scopes_allow(
        &["api:read".to_string()],
        ApiScope::Write
    ));
    assert!(!key_scopes_allow(&["read".to_string()], ApiScope::Admin));
    assert!(key_scopes_allow(&[], ApiScope::Admin));
}

#[test]
fn test_loopback_remote_detection() {
    let auth = AuthService::from_state(make_test_auth_state());
    for (peer, expected) in [
        (Some("127.0.0.1"), true),
        (Some("::1"), true),
        (Some("10.1.2.3"), false),
        (None, false),
    ] {
        let result = auth.authorize(
            ApiRole::Reader,
            ApiScope::Read,
            None,
            peer.map(|ip| ip.parse().unwrap()),
        );
        assert_eq!(result.is_ok(), expected);
    }
}

#[test]
fn test_native_tcp_non_loopback_requires_authentication() {
    let loopback: IpAddr = "127.0.0.1".parse().unwrap();
    let wildcard: IpAddr = "0.0.0.0".parse().unwrap();

    assert!(validate_native_tcp_exposure(loopback, None).is_ok());
    assert!(validate_native_tcp_exposure(wildcard, Some("native-secret")).is_ok());
    let error = validate_native_tcp_exposure(wildcard, None).unwrap_err();
    assert!(error.contains(TCP_AUTH_TOKEN_ENV));
}

#[test]
fn test_api_role_update_requires_admin_token_when_enabled() {
    let mut config = ApiRoleTokenConfig::default();

    let result = config.update_from_payload(ApiRoleTokenConfig {
        reader_token: Some("reader-token".to_string()),
        writer_token: None,
        admin_token: None,
    });
    assert!(result.is_err());

    let result = config.update_from_payload(ApiRoleTokenConfig {
        reader_token: Some("reader-token".to_string()),
        writer_token: Some("writer-token".to_string()),
        admin_token: Some("admin-token".to_string()),
    });
    assert!(result.is_ok());
    assert!(config.has_configured_tokens());
}

#[test]
fn test_refused_role_token_update_leaves_the_stored_tokens_unchanged() {
    let mut config = ApiRoleTokenConfig {
        reader_token: Some("reader-token".to_string()),
        writer_token: None,
        admin_token: Some("admin-token".to_string()),
    };

    let result = config.update_from_payload(ApiRoleTokenConfig {
        reader_token: Some("other-reader".to_string()),
        writer_token: Some("other-writer".to_string()),
        admin_token: None,
    });

    assert!(result.is_err());
    assert_eq!(config.reader_token.as_deref(), Some("reader-token"));
    assert_eq!(config.writer_token, None);
    assert_eq!(config.admin_token.as_deref(), Some("admin-token"));
}

#[test]
fn test_redact_identifier_for_logs() {
    assert_eq!(
        redact_identifier_for_logs("request-abcde", false),
        "requ...[redacted]"
    );
    assert_eq!(
        redact_identifier_for_logs("request-abcde", true),
        "request-abcde"
    );
    assert_eq!(redact_identifier_for_logs("-", false), "-");
}

fn make_test_auth_state() -> ApiAuthState {
    let now = now_unix_seconds();
    let store_path = std::env::temp_dir().join(format!("{}.json", generate_random_id("auth-test")));
    ApiAuthState {
        role_tokens: ApiRoleTokenConfig::default(),
        store_path,
        store: ApiAuthStoreFile {
            users: vec![
                ApiAuthUser {
                    id: "user-admin".to_string(),
                    username: "admin".to_string(),
                    display_name: Some("Admin".to_string()),
                    role: ApiRole::Admin,
                    status: ApiUserStatus::Active,
                    created_at: now,
                    updated_at: now,
                },
                ApiAuthUser {
                    id: "user-reader".to_string(),
                    username: "reader".to_string(),
                    display_name: Some("Reader".to_string()),
                    role: ApiRole::Reader,
                    status: ApiUserStatus::Active,
                    created_at: now,
                    updated_at: now,
                },
            ],
            api_keys: Vec::new(),
        },
        key_hash_index: HashMap::new(),
    }
}

#[cfg(feature = "grpc-server")]
#[tokio::test]
async fn grpc_http_and_login_share_live_key_scope_expiry_and_revocation() {
    use kapsl_grpc::{tonic::Code, RequestAuthorizer};
    let dir = tempfile::tempdir().unwrap();
    let mut state = make_test_auth_state();
    state.store_path = dir.path().join("auth.json");
    state
        .create_api_key(
            "user-admin",
            CreateApiKeyRequest {
                name: "admin".into(),
                scopes: None,
                expires_in_days: None,
            },
        )
        .unwrap();
    let key = state
        .create_api_key(
            "user-reader",
            CreateApiKeyRequest {
                name: "reader".into(),
                scopes: Some(vec!["api:read".into()]),
                expires_in_days: None,
            },
        )
        .unwrap();
    let token = format!("Bearer {}", key.raw_key);
    let auth = AuthService::from_state(state);
    let grpc = GrpcAuthorizer(auth.clone());
    let http = api_auth_filter(ApiRole::Reader, ApiScope::Read, auth.clone());
    let login = build_auth_routes(auth.clone()).login;
    let peer: std::net::SocketAddr = "127.0.0.1:40000".parse().unwrap();
    for scenario in ["allowed", "scope", "expired", "suspended", "revoked"] {
        {
            let mut state = auth.state().write();
            let reader = state
                .store
                .api_keys
                .iter_mut()
                .find(|stored| stored.id == key.api_key.id)
                .unwrap();
            reader.scopes = if scenario == "scope" {
                vec!["unrelated:read".into()]
            } else {
                vec!["api:read".into()]
            };
            reader.expires_at = (scenario == "expired").then(|| now_unix_seconds() - 1);
            reader.revoked_at = (scenario == "revoked").then(now_unix_seconds);
            state
                .store
                .users
                .iter_mut()
                .find(|user| user.id == "user-reader")
                .unwrap()
                .status = if scenario == "suspended" {
                ApiUserStatus::Suspended
            } else {
                ApiUserStatus::Active
            };
        }
        let grpc_result = grpc.authorize_reader(Some(&token), Some(peer.ip()));
        let http_result = warp::test::request()
            .remote_addr(peer)
            .header("authorization", &token)
            .filter(&http)
            .await;
        let login_result = warp::test::request()
            .method("POST")
            .path("/api/auth/login")
            .remote_addr(peer)
            .header("authorization", &token)
            .header("content-type", "application/json")
            .body("{}")
            .reply(&login)
            .await;
        if scenario == "allowed" {
            assert!(grpc_result.is_ok());
            assert!(http_result.is_ok());
            assert_eq!(login_result.status(), 200);
        } else {
            let forbidden = scenario == "scope";
            assert_eq!(
                grpc_result.unwrap_err().code(),
                if forbidden {
                    Code::PermissionDenied
                } else {
                    Code::Unauthenticated
                }
            );
            assert!(http_result.is_err());
            assert_eq!(login_result.status(), if forbidden { 403 } else { 401 });
        }
    }
}

#[test]
fn test_shared_authorization_enforces_loopback_role_and_scope_policy() {
    let auth = AuthService::from_state(make_test_auth_state());
    assert_eq!(
        auth.authorize(
            ApiRole::Reader,
            ApiScope::Read,
            None,
            Some(IpAddr::from([127, 0, 0, 1])),
        )
        .map(|_| ()),
        Ok(())
    );
    assert_eq!(
        auth.authorize(
            ApiRole::Reader,
            ApiScope::Read,
            None,
            Some(IpAddr::from([10, 0, 0, 1])),
        )
        .map(|_| ()),
        Err(ApiAuthorizationError::LocalOnly)
    );

    auth.state().write().role_tokens = ApiRoleTokenConfig {
        reader_token: Some("reader-token".to_string()),
        writer_token: None,
        admin_token: Some("admin-token".to_string()),
    };
    assert_eq!(
        auth.authorize(
            ApiRole::Reader,
            ApiScope::Read,
            Some("Bearer reader-token"),
            Some(IpAddr::from([10, 0, 0, 1])),
        )
        .map(|_| ()),
        Ok(())
    );
    assert_eq!(
        auth.authorize(
            ApiRole::Admin,
            ApiScope::Admin,
            Some("Bearer reader-token"),
            Some(IpAddr::from([10, 0, 0, 1])),
        )
        .map(|_| ()),
        Err(ApiAuthorizationError::Forbidden)
    );
}

#[test]
fn test_first_api_key_must_be_admin() {
    let mut state = make_test_auth_state();
    let result = state.create_api_key(
        "user-reader",
        CreateApiKeyRequest {
            name: "reader-key".to_string(),
            scopes: None,
            expires_in_days: None,
        },
    );
    assert!(result.is_err());
    let _ = fs::remove_file(&state.store_path);
}

#[tokio::test]
async fn test_shared_authorization_and_login_track_live_key_policy() {
    let mut initial = make_test_auth_state();
    initial.role_tokens.admin_token = Some("bootstrap-admin".to_string());
    let created = initial
        .create_api_key(
            "user-admin",
            CreateApiKeyRequest {
                name: "scoped-key".to_string(),
                scopes: Some(vec!["api:read".to_string()]),
                expires_in_days: None,
            },
        )
        .unwrap();
    let original_key = initial.store.api_keys[0].clone();
    let auth = AuthService::from_state(initial);
    let authorization = format!("Bearer {}", created.raw_key);
    let login = build_auth_routes(auth.clone()).login;
    let reader = api_auth_filter(ApiRole::Reader, ApiScope::Read, auth.clone());
    #[cfg(feature = "mcp-server")]
    let mcp = RuntimeMcpAuthorizer::new(auth.clone());
    for (case, expected_status) in [
        ("active", 200),
        ("scope", 403),
        ("expired", 401),
        ("revoked", 401),
        ("suspended", 401),
    ] {
        {
            let mut state = auth.state().write();
            state.store.api_keys[0] = original_key.clone();
            state.store.users[0].status = ApiUserStatus::Active;
            match case {
                "scope" => state.store.api_keys[0].scopes = vec!["unrelated:read".to_string()],
                "expired" => state.store.api_keys[0].expires_at = Some(1),
                "revoked" => state.store.api_keys[0].revoked_at = Some(1),
                "suspended" => state.store.users[0].status = ApiUserStatus::Suspended,
                _ => {}
            }
        }
        let peer = "10.0.0.1:1234".parse::<std::net::SocketAddr>().unwrap();
        let direct = auth.authorize(
            ApiRole::Reader,
            ApiScope::Read,
            Some(&authorization),
            Some(peer.ip()),
        );
        assert_eq!(direct.is_ok(), expected_status == 200, "{case}");
        #[cfg(feature = "mcp-server")]
        {
            let decision = kapsl_mcp::RequestAuthorizer::authorize_reader(
                &mcp,
                Some(&authorization),
                peer.ip(),
            );
            let status = match &decision {
                Ok(_) => 200,
                Err(kapsl_mcp::AuthorizationError::Unauthorized) => 401,
                Err(kapsl_mcp::AuthorizationError::Forbidden)
                | Err(kapsl_mcp::AuthorizationError::LocalOnly) => 403,
            };
            assert_eq!(status, expected_status, "MCP {case}");
            if let Ok(principal) = decision {
                // MCP sessions land in the namespace HTTP and gRPC use for this key.
                assert_eq!(
                    scope_mcp_session_id(&principal, Some("shared-session")),
                    Ok(scope_session_id_for_authorization(
                        Some("shared-session"),
                        Some(&authorization)
                    )),
                    "MCP {case}"
                );
            }
        }
        let filtered = warp::test::request()
            .header("authorization", &authorization)
            .remote_addr(peer)
            .filter(&reader)
            .await;
        assert_eq!(filtered.is_ok(), expected_status == 200, "{case}");
        let response = warp::test::request()
            .method("POST")
            .path("/api/auth/login")
            .header("authorization", &authorization)
            .remote_addr(peer)
            .json(&serde_json::json!({}))
            .reply(&login)
            .await;
        assert_eq!(response.status().as_u16(), expected_status, "{case}");
        if case == "active" {
            let payload: serde_json::Value = serde_json::from_slice(response.body()).unwrap();
            assert_eq!(payload["mode"], "api-key");
            assert_eq!(
                payload["access"],
                serde_json::json!({"read": true, "write": false, "admin": false})
            );
            assert!(auth.state().read().store.api_keys[0].last_used_at.is_some());
        }
    }
    let _ = fs::remove_file(&auth.state().read().store_path);
}

#[test]
fn test_generated_api_key_authenticates_user_role() {
    let mut state = make_test_auth_state();
    let created = state
        .create_api_key(
            "user-admin",
            CreateApiKeyRequest {
                name: "admin-key".to_string(),
                scopes: Some(vec!["*:*".to_string()]),
                expires_in_days: Some(30),
            },
        )
        .expect("create key");
    let role = state
        .grant_from_authorization_header_read(Some(&format!("Bearer {}", created.raw_key)))
        .map(|matched| matched.grant.role);
    assert_eq!(role, Some(ApiRole::Admin));
    let _ = fs::remove_file(&state.store_path);
}

#[test]
fn test_generated_api_key_preserves_scopes_for_authorization() {
    let mut state = make_test_auth_state();
    let created = state
        .create_api_key(
            "user-admin",
            CreateApiKeyRequest {
                name: "scoped-admin-key".to_string(),
                scopes: Some(vec!["api:read".to_string()]),
                expires_in_days: Some(30),
            },
        )
        .expect("create key");

    let grant = state
        .grant_from_authorization_header_read(Some(&format!("Bearer {}", created.raw_key)))
        .expect("grant");
    let ApiAuthGrantMatch {
        grant: ApiAuthGrant { role, scopes },
        matched_key_index,
    } = grant;
    assert!(matched_key_index.is_some());
    let scopes = scopes.expect("scopes");
    assert_eq!(role, ApiRole::Admin);
    assert!(key_scopes_allow(&scopes, ApiScope::Read));
    assert!(!key_scopes_allow(&scopes, ApiScope::Write));
    assert!(!key_scopes_allow(&scopes, ApiScope::Admin));
    let _ = fs::remove_file(&state.store_path);
}

fn parse_and_tune(argv: &[&str]) -> (Args, AppliedPerformanceTuning) {
    let argv: Vec<String> = argv.iter().map(|arg| (*arg).to_string()).collect();
    let (mut args, matches) = parse_runtime_args_and_matches(&argv).expect("valid args");
    let tuning = apply_performance_profile(&mut args, &matches);
    (args, tuning)
}

fn onnx_session_config_env_names() -> [&'static str; 6] {
    [
        ORT_MEMORY_PATTERN_ENV,
        ORT_DISABLE_CPU_MEM_ARENA_ENV,
        ORT_SESSION_BUCKETS_ENV,
        ORT_BUCKET_DIM_GRANULARITY_ENV,
        ORT_BUCKET_MAX_DIMS_ENV,
        MODEL_PEAK_CONCURRENCY_ENV,
    ]
}

fn env_test_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

fn lock_env_tests() -> std::sync::MutexGuard<'static, ()> {
    env_test_lock()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn save_env(names: &[&'static str]) -> Vec<(&'static str, Option<std::ffi::OsString>)> {
    names
        .iter()
        .map(|name| (*name, std::env::var_os(*name)))
        .collect()
}

fn restore_env(saved: Vec<(&'static str, Option<std::ffi::OsString>)>) {
    for (name, value) in saved {
        if let Some(value) = value {
            std::env::set_var(name, value);
        } else {
            std::env::remove_var(name);
        }
    }
}

fn clear_env(names: &[&str]) {
    for name in names {
        std::env::remove_var(name);
    }
}

#[test]
fn test_throughput_profile_tunes_defaults() {
    let (args, tuning) = parse_and_tune(&["kapsl", "--performance-profile", "throughput"]);
    assert_eq!(args.batch_size, 16);
    assert_eq!(args.transport, "hybrid");
    assert_eq!(args.scheduler_queue_size, 2048);
    assert_eq!(args.scheduler_max_micro_batch, 16);
    assert_eq!(args.scheduler_queue_delay_ms, 6);
    assert_eq!(tuning.batch_size, Some(16));
    assert_eq!(tuning.transport.as_deref(), Some("hybrid"));
    assert_eq!(tuning.scheduler_queue_size, Some(2048));
    assert_eq!(tuning.scheduler_max_micro_batch, Some(16));
    assert_eq!(tuning.scheduler_queue_delay_ms, Some(6));
    assert_eq!(tuning.media_preprocess, None);
}

#[test]
fn test_profile_does_not_override_explicit_batch_or_transport() {
    let (args, tuning) = parse_and_tune(&[
        "kapsl",
        "--performance-profile",
        "throughput",
        "--batch-size",
        "2",
        "--transport",
        "tcp",
    ]);
    assert_eq!(args.batch_size, 2);
    assert_eq!(args.transport, "tcp");
    assert_eq!(tuning.batch_size, None);
    assert_eq!(tuning.transport, None);
}

#[test]
fn test_standard_profile_keeps_existing_defaults() {
    // Explicitly pass --performance-profile standard to verify Standard is a no-op.
    let (args, tuning) = parse_and_tune(&["kapsl", "--performance-profile", "standard"]);
    assert_eq!(args.batch_size, 4);
    assert_eq!(args.transport, "socket");
    assert_eq!(args.scheduler_queue_size, 256);
    assert_eq!(args.scheduler_max_micro_batch, 4);
    assert_eq!(args.scheduler_queue_delay_ms, 2);
    assert_eq!(args.performance_profile, PerformanceProfile::Standard);
    assert_eq!(tuning.batch_size, None);
    assert_eq!(tuning.transport, None);
    assert_eq!(tuning.scheduler_queue_size, None);
    assert_eq!(tuning.scheduler_max_micro_batch, None);
    assert_eq!(tuning.scheduler_queue_delay_ms, None);
}

#[test]
fn test_auto_profile_is_default_and_uses_conservative_defaults_with_no_model() {
    // No --model → model_size_mb=0 → conservative defaults (same values as Standard).
    // tuning fields are Some because Auto applied them.
    let (args, tuning) = parse_and_tune(&["kapsl"]);
    assert_eq!(args.performance_profile, PerformanceProfile::Auto);
    assert_eq!(args.batch_size, 4);
    assert_eq!(args.scheduler_queue_size, 256);
    assert_eq!(args.scheduler_max_micro_batch, 4);
    assert_eq!(args.scheduler_queue_delay_ms, 2);
    assert!(tuning.batch_size.is_some());
    assert!(tuning.auto_tune_rationale.is_some());
    let rationale = tuning.auto_tune_rationale.unwrap();
    assert!(
        rationale.contains("unknown"),
        "rationale should say unknown: {}",
        rationale
    );
}

#[test]
fn test_auto_profile_respects_explicit_batch_size() {
    let (args, tuning) = parse_and_tune(&["kapsl", "--batch-size", "1"]);
    assert_eq!(args.performance_profile, PerformanceProfile::Auto);
    assert_eq!(args.batch_size, 1); // user explicit value preserved
    assert_eq!(tuning.batch_size, None); // not overridden by auto-tune
}

#[test]
fn test_auto_tuned_gguf_prefill_chunk_uses_memory_headroom() {
    assert_eq!(
        auto_tuned_gguf_prefill_chunk_size(9_000, 5 * 1024, 1),
        Some(32)
    );
    assert_eq!(
        auto_tuned_gguf_prefill_chunk_size(3_000, 16 * 1024, 4),
        Some(128)
    );
    assert_eq!(
        auto_tuned_gguf_prefill_chunk_size(500, 64 * 1024, 1),
        Some(512)
    );
    assert_eq!(auto_tuned_gguf_prefill_chunk_size(0, 16 * 1024, 4), None);
}

#[test]
fn test_auto_profile_does_not_export_gguf_prefill_chunk_before_model_resolution() {
    static ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    let _guard = ENV_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();

    let old_prefill = std::env::var_os(GGUF_PREFILL_CHUNK_SIZE_ENV);
    std::env::remove_var(GGUF_PREFILL_CHUNK_SIZE_ENV);

    let model_path = std::env::temp_dir().join(format!(
        "kapsl-gguf-prefill-autotune-{}-{}.gguf",
        std::process::id(),
        now_unix_seconds()
    ));
    let file = File::create(&model_path).expect("create sparse test model");
    file.set_len(9 * 1024 * 1024 * 1024)
        .expect("size sparse test model");
    drop(file);

    let (_args, _tuning) = parse_and_tune(&[
        "kapsl",
        "--model",
        model_path.to_str().expect("utf8 temp path"),
    ]);

    assert!(std::env::var_os(GGUF_PREFILL_CHUNK_SIZE_ENV).is_none());

    let _ = fs::remove_file(&model_path);
    if let Some(value) = old_prefill {
        std::env::set_var(GGUF_PREFILL_CHUNK_SIZE_ENV, value);
    } else {
        std::env::remove_var(GGUF_PREFILL_CHUNK_SIZE_ENV);
    }
}

#[test]
fn test_onnx_session_config_resolves_global_and_per_model_overrides() {
    let _guard = lock_env_tests();
    let env_names = onnx_session_config_env_names();
    let saved_env = save_env(&env_names);
    clear_env(&env_names);

    let (args, _) = parse_and_tune(&[
        "kapsl",
        "--onnx-memory-pattern",
        "false",
        "--onnx-model-tuning",
        "*:session_buckets=2",
        "--onnx-model-tuning",
        "7:disable_cpu_mem_arena=true,peak_concurrency=8",
    ]);

    let profile =
        build_onnx_session_config_profile(&args).expect("valid ONNX session configuration");
    let model_7 = profile.resolve(7);
    assert_eq!(model_7.memory_pattern, Some(false));
    assert_eq!(model_7.session_buckets, Some(2));
    assert_eq!(model_7.disable_cpu_mem_arena, Some(true));
    assert_eq!(model_7.peak_concurrency_hint, Some(8));

    let model_9 = profile.resolve(9);
    assert_eq!(model_9.memory_pattern, Some(false));
    assert_eq!(model_9.session_buckets, Some(2));
    assert_eq!(model_9.disable_cpu_mem_arena, Some(false));
    assert_eq!(
        model_9.peak_concurrency_hint,
        auto_onnx_runtime_tuning(&args).peak_concurrency_hint
    );

    restore_env(saved_env);
}

#[test]
fn test_onnx_session_config_uses_env_as_override_below_cli() {
    let _guard = lock_env_tests();
    let env_names = onnx_session_config_env_names();
    let saved_env = save_env(&env_names);
    clear_env(&env_names);
    std::env::set_var(ORT_MEMORY_PATTERN_ENV, "false");
    std::env::set_var(ORT_SESSION_BUCKETS_ENV, "6");
    std::env::set_var(MODEL_PEAK_CONCURRENCY_ENV, "3");

    let (args, _) = parse_and_tune(&[
        "kapsl",
        "--onnx-session-buckets",
        "2",
        "--onnx-model-tuning",
        "7:peak_concurrency=8",
    ]);

    let profile =
        build_onnx_session_config_profile(&args).expect("valid ONNX session configuration");
    let model_9 = profile.resolve(9);
    assert_eq!(model_9.memory_pattern, Some(false));
    assert_eq!(model_9.session_buckets, Some(2));
    assert_eq!(model_9.peak_concurrency_hint, Some(3));

    let model_7 = profile.resolve(7);
    assert_eq!(model_7.peak_concurrency_hint, Some(8));

    restore_env(saved_env);
}

#[test]
fn test_onnx_session_config_rejects_unknown_keys() {
    let _guard = lock_env_tests();
    let env_names = onnx_session_config_env_names();
    let saved_env = save_env(&env_names);
    clear_env(&env_names);

    let (args, _) = parse_and_tune(&["kapsl", "--onnx-model-tuning", "3:not_a_real_key=1"]);
    let err = build_onnx_session_config_profile(&args).expect_err("unknown key should fail");
    assert!(err.contains("unknown ONNX tuning key"));

    restore_env(saved_env);
}

#[test]
fn test_media_validation_rejects_shape_mismatch() {
    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 3, 128, 128],
        dtype: TensorDtype::Float32,
        data: vec![0; 3 * 128 * 128 * 4],
    });
    let model_info = EngineModelInfo {
        input_names: vec!["input".to_string()],
        output_names: vec!["output".to_string()],
        input_shapes: vec![vec![1, 3, 224, 224]],
        output_shapes: vec![vec![]],
        input_dtypes: vec!["float32".to_string()],
        output_dtypes: vec![],
        framework: Some("onnx".to_string()),
        model_version: None,
        peak_concurrency: None,
    };
    let result = validate_inference_request_against_model_info(&request, &model_info);
    assert!(result.is_err());
    assert!(result
        .expect_err("shape mismatch should fail")
        .contains("shape mismatch"));
}

#[test]
fn test_media_validation_accepts_dynamic_dims_and_dtype_match() {
    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 3, 320, 320],
        dtype: TensorDtype::Float32,
        data: vec![0; 3 * 320 * 320 * 4],
    });
    let model_info = EngineModelInfo {
        input_names: vec!["input".to_string()],
        output_names: vec!["output".to_string()],
        input_shapes: vec![vec![1, 3, -1, -1]],
        output_shapes: vec![vec![]],
        input_dtypes: vec!["float32".to_string()],
        output_dtypes: vec![],
        framework: Some("onnx".to_string()),
        model_version: None,
        peak_concurrency: None,
    };
    let result = validate_inference_request_against_model_info(&request, &model_info);
    assert!(result.is_ok());
}

#[test]
fn test_status_code_for_engine_error_overloaded_and_timeout() {
    let overloaded = EngineError::overloaded("queue full");
    assert_eq!(
        status_code_for_engine_error(&overloaded),
        warp::http::StatusCode::TOO_MANY_REQUESTS
    );

    let timeout = EngineError::timeout("deadline exceeded");
    assert_eq!(
        status_code_for_engine_error(&timeout),
        warp::http::StatusCode::GATEWAY_TIMEOUT
    );
}

#[test]
fn test_status_code_for_engine_error_backend_and_input() {
    let backend = EngineError::backend("runtime panic");
    assert_eq!(
        status_code_for_engine_error(&backend),
        warp::http::StatusCode::INTERNAL_SERVER_ERROR
    );

    let invalid = EngineError::invalid_input("bad tensor shape");
    assert_eq!(
        status_code_for_engine_error(&invalid),
        warp::http::StatusCode::BAD_REQUEST
    );
}

#[test]
fn test_parse_queue_overflow_policy_literal() {
    assert_eq!(
        parse_queue_overflow_policy_literal("block"),
        Some(kapsl_scheduler::QueueOverflowPolicy::Block)
    );
    assert_eq!(
        parse_queue_overflow_policy_literal("latest_only"),
        Some(kapsl_scheduler::QueueOverflowPolicy::DropNewest)
    );
    assert_eq!(
        parse_queue_overflow_policy_literal("drop_oldest"),
        Some(kapsl_scheduler::QueueOverflowPolicy::DropOldest)
    );
    assert_eq!(parse_queue_overflow_policy_literal("unknown"), None);
}

#[test]
fn test_manifest_queue_overflow_policy_prefers_runtime_server_path() {
    let metadata: serde_yaml::Value = serde_yaml::from_str(
        r#"
runtime:
  server:
queue_overflow_policy: drop_oldest
"#,
    )
    .expect("parse yaml");
    let manifest = Manifest {
        project_name: "demo".to_string(),
        framework: "onnx".to_string(),
        version: "1.0.0".to_string(),
        created_at: "2026-01-01T00:00:00Z".to_string(),
        model_file: "model.onnx".to_string(),
        format: None,
        model_type: None,
        task: None,
        metadata: Some(metadata),
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    };

    let policy = manifest_queue_overflow_policy(&manifest);
    assert_eq!(
        policy,
        Some(kapsl_scheduler::QueueOverflowPolicy::DropOldest)
    );
}

#[test]
fn test_effective_topology_choice_falls_back_tensor_parallel_to_data_parallel() {
    let manifest = Manifest {
        project_name: "demo".to_string(),
        framework: "onnx".to_string(),
        version: "1.0.0".to_string(),
        created_at: "2026-01-01T00:00:00Z".to_string(),
        model_file: "model.onnx".to_string(),
        format: None,
        model_type: None,
        task: None,
        metadata: None,
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    };

    let choice = resolve_effective_topology_choice(&manifest, "tensor-parallel", 4, None);
    assert!(!choice.use_pipeline_backend);
    assert_eq!(choice.worker_topology, "data-parallel");
    assert_eq!(choice.worker_tp_degree, 1);
    assert!(matches!(
        choice.mesh_topology,
        kapsl_hal::device_mesh::MeshTopology::DataParallel
    ));
}

#[test]
fn test_effective_topology_choice_uses_pipeline_metadata_stage_count() {
    let metadata: serde_yaml::Value = serde_yaml::from_str(
        r#"
llm:
  pipeline:
    stages:
      - stage0.onnx
      - stage1.onnx
"#,
    )
    .expect("parse yaml");
    let manifest = Manifest {
        project_name: "demo".to_string(),
        framework: "llm".to_string(),
        version: "1.0.0".to_string(),
        created_at: "2026-01-01T00:00:00Z".to_string(),
        model_file: "model.onnx".to_string(),
        format: None,
        model_type: None,
        task: None,
        metadata: Some(metadata),
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    };
    let stages = manifest_llm_pipeline_stages(&manifest);
    assert_eq!(
        stages.as_deref(),
        Some(&["stage0.onnx".to_string(), "stage1.onnx".to_string()][..])
    );

    let choice =
        resolve_effective_topology_choice(&manifest, "pipeline-parallel", 8, stages.as_deref());
    assert!(choice.use_pipeline_backend);
    assert_eq!(choice.worker_topology, "pipeline-parallel");
    assert_eq!(choice.worker_tp_degree, 2);
    assert!(matches!(
        choice.mesh_topology,
        kapsl_hal::device_mesh::MeshTopology::PipelineParallel { stages: 2 }
    ));
}

#[test]
fn test_effective_topology_choice_falls_back_without_pipeline_metadata() {
    let manifest = Manifest {
        project_name: "demo".to_string(),
        framework: "llm".to_string(),
        version: "1.0.0".to_string(),
        created_at: "2026-01-01T00:00:00Z".to_string(),
        model_file: "model.onnx".to_string(),
        format: None,
        model_type: None,
        task: None,
        metadata: None,
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    };

    let choice = resolve_effective_topology_choice(&manifest, "pipeline-parallel", 4, None);
    assert!(!choice.use_pipeline_backend);
    assert_eq!(choice.worker_topology, "data-parallel");
    assert_eq!(choice.worker_tp_degree, 1);
    assert!(matches!(
        choice.mesh_topology,
        kapsl_hal::device_mesh::MeshTopology::DataParallel
    ));
}

fn test_device(id: usize, backend: kapsl_hal::device::DeviceBackend) -> kapsl_hal::device::Device {
    kapsl_hal::device::Device {
        id,
        name: format!("test-{backend}"),
        backend,
        memory_mb: 16 * 1024,
        compute_units: 1,
        pci_bus_id: None,
        partition_id: None,
        driver_version: None,
        cuda_version: Some("12.6".to_string()),
        compute_capability: Some("8.6".to_string()),
        utilization_gpu_pct: None,
        temperature_c: None,
        supports_fp16: true,
        supports_int8: true,
    }
}

#[test]
fn test_mesh_selection_preserves_tensorrt_on_cuda_device() {
    let requirements = kapsl_core::HardwareRequirements {
        preferred_provider: Some("tensorrt".to_string()),
        ..kapsl_core::HardwareRequirements::default()
    };
    let device_info = DeviceInfo {
        cpu_cores: 8,
        total_memory: 32 * 1024 * 1024 * 1024,
        os_type: "linux".to_string(),
        os_release: "test".to_string(),
        has_cuda: true,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: vec![test_device(0, kapsl_hal::device::DeviceBackend::Cuda)],
    };

    let selection = select_mesh_devices(&requirements, &device_info).expect("select CUDA GPU");

    assert_eq!(selection.logical_provider, "tensorrt");
    assert_eq!(selection.devices.len(), 1);
    assert_eq!(selection.devices[0].backend.to_string(), "cuda");
}

#[test]
fn test_mesh_selection_preserves_coreml_on_metal_device() {
    let requirements = kapsl_core::HardwareRequirements {
        preferred_provider: Some("coreml".to_string()),
        ..kapsl_core::HardwareRequirements::default()
    };
    let device_info = DeviceInfo {
        cpu_cores: 8,
        total_memory: 32 * 1024 * 1024 * 1024,
        os_type: "macos".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: true,
        has_rocm: false,
        has_directml: false,
        devices: vec![test_device(0, kapsl_hal::device::DeviceBackend::Metal)],
    };

    let selection = select_mesh_devices(&requirements, &device_info).expect("select Metal GPU");

    assert_eq!(selection.logical_provider, "coreml");
    assert_eq!(selection.devices.len(), 1);
    assert_eq!(selection.devices[0].backend.to_string(), "metal");
}

#[test]
fn test_evaluate_authority_pressure_state_transitions() {
    let config = RuntimePressureConfig {
        memory_conserve_ratio: 0.7,
        memory_emergency_ratio: 0.9,
        gpu_util_conserve_ratio: 0.8,
        gpu_util_emergency_ratio: 0.95,
        gpu_mem_conserve_ratio: 0.8,
        gpu_mem_emergency_ratio: 0.95,
        conserve_max_new_tokens: Some(256),
        emergency_max_new_tokens: Some(128),
    };

    let snapshot = |host_observed, cuda_observed| MemorySnapshot {
        rows: Vec::new(),
        domains: vec![
            MemoryDomainSnapshot {
                domain: MemoryDomain::Host,
                budget_bytes: 10 * 1024,
                planned_bytes: 0,
                reserved_bytes: 0,
                committed_bytes: 0,
                observed_bytes: host_observed,
                available_bytes: (10 * 1024usize).saturating_sub(host_observed),
            },
            MemoryDomainSnapshot {
                domain: MemoryDomain::Cuda { device_id: 0 },
                budget_bytes: 1000,
                planned_bytes: 0,
                reserved_bytes: 0,
                committed_bytes: 0,
                observed_bytes: cuda_observed,
                available_bytes: 1000usize.saturating_sub(cuda_observed),
            },
        ],
        foreign_pressure_active: false,
    };
    let normal = snapshot(2 * 1024, 100);
    assert_eq!(
        evaluate_authority_pressure_state(&normal, 0.2, &config),
        RuntimePressureState::Normal
    );

    let conserve = snapshot(8 * 1024, 100);
    assert_eq!(
        evaluate_authority_pressure_state(&conserve, 0.2, &config),
        RuntimePressureState::Conserve
    );

    assert_eq!(
        evaluate_authority_pressure_state(&normal, 0.97, &config),
        RuntimePressureState::Emergency
    );
}
