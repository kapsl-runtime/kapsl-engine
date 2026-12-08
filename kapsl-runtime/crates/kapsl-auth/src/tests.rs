//! Tests of the auth rules that need no transport: credentials and session
//! scoping, roles and scopes, role tokens, API keys, and the authorization
//! policy every protocol shares.

use crate::state::ApiAuthState;
use crate::store::ApiAuthStoreFile;
use crate::{
    format_authorization_header, generate_random_id, key_scopes_allow, now_unix_seconds,
    parse_authorization_token, scopes_grant_latency_priority, validate_native_tcp_exposure,
    ApiAuthGrant, ApiAuthGrantMatch, ApiAuthUser, ApiAuthorizationError, ApiCaller, ApiPrincipal,
    ApiRole, ApiRoleTokenConfig, ApiScope, ApiUserStatus, AuthService, CreateApiKeyRequest,
    NativeAccess, NativePeer, LATENCY_PRIORITY_SCOPE, TCP_AUTH_TOKEN_ENV,
};
use std::collections::HashMap;
use std::fs;
use std::net::IpAddr;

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

/// The session key an adapter gets for a client session id and the
/// `Authorization` value its principal came from.
fn scope_session_id_for_authorization(
    session_id: Option<&str>,
    authorization: Option<&str>,
) -> Option<String> {
    ApiPrincipal::from_authorization(authorization).scope_session_id(session_id)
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
fn test_a_client_presents_the_least_privileged_role_token_that_is_enough() {
    let all = ApiRoleTokenConfig {
        reader_token: Some("reader-token".to_string()),
        writer_token: Some("writer-token".to_string()),
        admin_token: Some("admin-token".to_string()),
    };
    assert_eq!(all.token_for(ApiRole::Reader), Some("reader-token"));
    assert_eq!(all.token_for(ApiRole::Writer), Some("writer-token"));
    assert_eq!(all.token_for(ApiRole::Admin), Some("admin-token"));

    let admin_only = ApiRoleTokenConfig {
        admin_token: Some("admin-token".to_string()),
        ..ApiRoleTokenConfig::default()
    };
    assert_eq!(admin_only.token_for(ApiRole::Reader), Some("admin-token"));

    let reader_only = ApiRoleTokenConfig {
        reader_token: Some("reader-token".to_string()),
        ..ApiRoleTokenConfig::default()
    };
    assert_eq!(reader_only.token_for(ApiRole::Writer), None);
    assert_eq!(reader_only.token_for(ApiRole::Admin), None);
    assert_eq!(
        ApiRoleTokenConfig::default().token_for(ApiRole::Reader),
        None
    );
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

fn native_tcp_peer(address: &str) -> NativePeer {
    NativePeer::Tcp(address.parse().unwrap())
}

/// The principal a native request is served as when it presented `credential`.
fn native_caller(credential: Option<&str>) -> Result<ApiPrincipal, ApiAuthorizationError> {
    Ok(ApiPrincipal::from_authorization(credential))
}

/// The principal of an authorization's caller, to compare with
/// [`native_caller`].
trait ServedAs {
    fn served_as(self) -> Result<ApiPrincipal, ApiAuthorizationError>;
}

impl ServedAs for Result<ApiCaller, ApiAuthorizationError> {
    fn served_as(self) -> Result<ApiPrincipal, ApiAuthorizationError> {
        self.map(|caller| caller.principal().clone())
    }
}

/// A service with one reader role token, so API authentication is enabled.
fn auth_with_reader_token() -> AuthService {
    let auth = AuthService::from_state(make_test_auth_state());
    auth.state().write().role_tokens = ApiRoleTokenConfig {
        reader_token: Some("reader-token".to_string()),
        writer_token: None,
        admin_token: None,
    };
    auth
}

#[test]
fn test_native_local_peers_are_admitted_and_served_as_their_credential() {
    // The operating system decides who can open a socket, pipe or mapping,
    // whether or not API authentication is enabled.
    for auth in [
        AuthService::from_state(make_test_auth_state()),
        auth_with_reader_token(),
    ] {
        let access = NativeAccess::new(auth, Some("native-secret"));
        assert_eq!(
            access.authorize(None, NativePeer::Local).served_as(),
            native_caller(None)
        );
        for credential in ["reader-token", "native-secret", "not-a-credential"] {
            assert_eq!(
                access
                    .authorize(Some(credential), NativePeer::Local)
                    .served_as(),
                native_caller(Some(credential)),
                "{credential}"
            );
        }
    }
}

/// An API key that is valid but lacks the read scope inference needs.
fn metrics_only_key(auth: &AuthService) -> String {
    auth.create_api_key(
        "user-admin",
        CreateApiKeyRequest {
            name: "metrics-only".to_string(),
            scopes: Some(vec!["metrics:read".to_string()]),
            expires_in_days: None,
        },
    )
    .expect("create key")
    .raw_key
}

#[test]
fn test_native_tcp_without_a_token_follows_the_api_policy() {
    let loopback = native_tcp_peer("127.0.0.1");
    let remote = native_tcp_peer("10.0.0.1");

    // API authentication disabled: loopback peers only, as for HTTP. A blank
    // token is no token, as for the exposure check.
    for token in [None, Some("  ")] {
        let access = NativeAccess::new(AuthService::from_state(make_test_auth_state()), token);
        assert_eq!(
            access.authorize(None, loopback).served_as(),
            native_caller(None)
        );
        assert_eq!(
            access.authorize(None, native_tcp_peer("::1")).served_as(),
            native_caller(None)
        );
        assert_eq!(
            access.authorize(Some("anything"), loopback).served_as(),
            native_caller(Some("anything"))
        );
        for credential in [None, Some("anything")] {
            assert_eq!(
                access.authorize(credential, remote).served_as(),
                Err(ApiAuthorizationError::LocalOnly),
                "{credential:?}"
            );
        }
    }

    // API authentication enabled: an API credential with reader access, from
    // loopback as from anywhere else.
    let auth = auth_with_reader_token();
    let store_path = auth.state().read().store_path.clone();
    let metrics_only = metrics_only_key(&auth);
    let access = NativeAccess::new(auth, None);
    for peer in [loopback, remote] {
        assert_eq!(
            access.authorize(Some("reader-token"), peer).served_as(),
            native_caller(Some("Bearer reader-token")),
            "the principal the other protocols derive for the same token"
        );
        assert_eq!(
            access.authorize(None, peer).served_as(),
            Err(ApiAuthorizationError::Unauthorized),
            "a local process gets no pass once API authentication is enabled"
        );
        assert_eq!(
            access.authorize(Some("unknown"), peer).served_as(),
            Err(ApiAuthorizationError::Unauthorized)
        );
        assert_eq!(
            access.authorize(Some(&metrics_only), peer).served_as(),
            Err(ApiAuthorizationError::Forbidden)
        );
    }
    let _ = fs::remove_file(store_path);
}

#[test]
fn test_native_tcp_with_a_token_requires_it_or_an_api_credential() {
    let unauthorized = Err(ApiAuthorizationError::Unauthorized);

    // API authentication disabled: only the dedicated token, from loopback
    // as from anywhere else.
    let access = NativeAccess::new(
        AuthService::from_state(make_test_auth_state()),
        Some("native-secret"),
    );
    for peer in ["127.0.0.1", "10.0.0.1"] {
        let peer = native_tcp_peer(peer);
        assert_eq!(
            access.authorize(Some("native-secret"), peer).served_as(),
            native_caller(Some("native-secret"))
        );
        for wrong in [
            None,
            Some("native-secre"),
            Some("native-secret "),
            Some("reader-token"),
        ] {
            assert_eq!(
                access.authorize(wrong, peer).served_as(),
                unauthorized,
                "{wrong:?}"
            );
        }
    }

    // API authentication enabled: the dedicated token, or an API credential
    // with reader access.
    let auth = auth_with_reader_token();
    let store_path = auth.state().read().store_path.clone();
    let metrics_only = metrics_only_key(&auth);
    let access = NativeAccess::new(auth, Some("native-secret"));
    for peer in ["127.0.0.1", "10.0.0.1"] {
        let peer = native_tcp_peer(peer);
        assert_eq!(
            access.authorize(Some("native-secret"), peer).served_as(),
            native_caller(Some("native-secret"))
        );
        assert_eq!(
            access.authorize(Some("reader-token"), peer).served_as(),
            native_caller(Some("Bearer reader-token"))
        );
        assert_eq!(
            access.authorize(Some(&metrics_only), peer).served_as(),
            Err(ApiAuthorizationError::Forbidden)
        );
        assert_eq!(
            access.authorize(Some("unknown"), peer).served_as(),
            unauthorized
        );
        assert_eq!(access.authorize(None, peer).served_as(), unauthorized);
    }
    let _ = fs::remove_file(store_path);
}

fn grant(role: ApiRole, scopes: Option<&[&str]>) -> ApiAuthGrant {
    ApiAuthGrant {
        role,
        scopes: scopes.map(|scopes| scopes.iter().map(|scope| scope.to_string()).collect()),
    }
}

#[test]
fn test_only_admin_access_or_the_priority_scope_may_raise_priority() {
    use ApiRole::{Admin, Reader, Writer};
    let cases: &[(ApiAuthGrant, bool, &str)] = &[
        // Role tokens carry no scopes: only the admin token may raise.
        (grant(Admin, None), true, "admin role token"),
        (grant(Writer, None), false, "writer role token"),
        (grant(Reader, None), false, "reader role token"),
        // An unscoped key keeps exactly what its role allows.
        (grant(Admin, Some(&[])), true, "unscoped admin key"),
        (grant(Writer, Some(&[])), false, "unscoped writer key"),
        (grant(Reader, Some(&[])), false, "unscoped reader key"),
        // A scope list that narrows an admin below admin narrows this too.
        (
            grant(Admin, Some(&["read"])),
            false,
            "admin key scoped to read",
        ),
        (
            grant(Admin, Some(&["api:admin"])),
            true,
            "admin key scoped to admin",
        ),
        // The scope itself, and the all-scopes wildcards, for any role.
        (
            grant(Reader, Some(&["read", LATENCY_PRIORITY_SCOPE])),
            true,
            "reader key with the scope",
        ),
        (
            grant(Reader, Some(&[" Priority:Latency "])),
            true,
            "scope matched like the others",
        ),
        (grant(Reader, Some(&["*"])), true, "reader key scoped *"),
        (grant(Writer, Some(&["*:*"])), true, "writer key scoped *:*"),
        // `api:*` covers the API scopes only.
        (
            grant(Reader, Some(&["api:*"])),
            false,
            "reader key scoped api:*",
        ),
        (
            grant(Reader, Some(&["priority:*"])),
            false,
            "no other priority wildcard",
        ),
    ];
    for (grant, expected, case) in cases {
        assert_eq!(grant.may_raise_priority(), *expected, "{case}");
    }
    assert!(!scopes_grant_latency_priority(&[]));
}

#[test]
fn test_the_priority_scope_alone_grants_no_api_access() {
    let auth = AuthService::from_state(make_test_auth_state());
    let store_path = auth.state().read().store_path.clone();
    let key = auth
        .create_api_key(
            "user-admin",
            CreateApiKeyRequest {
                name: "priority-only".to_string(),
                scopes: Some(vec![LATENCY_PRIORITY_SCOPE.to_string()]),
                expires_in_days: None,
            },
        )
        .expect("create key")
        .raw_key;
    assert!(matches!(
        auth.authorize(
            ApiRole::Reader,
            ApiScope::Read,
            Some(&format!("Bearer {key}")),
            None
        ),
        Err(ApiAuthorizationError::Forbidden)
    ));
    let _ = fs::remove_file(store_path);
}

/// A reader's API key with `read` and the latency-priority scope. The
/// store's first key must be an admin's, so one is created first.
fn entitled_reader_key(auth: &AuthService) -> String {
    auth.create_api_key(
        "user-admin",
        CreateApiKeyRequest {
            name: "first-admin".to_string(),
            scopes: None,
            expires_in_days: None,
        },
    )
    .expect("create admin key");
    auth.create_api_key(
        "user-reader",
        CreateApiKeyRequest {
            name: "interactive".to_string(),
            scopes: Some(vec!["read".to_string(), LATENCY_PRIORITY_SCOPE.to_string()]),
            expires_in_days: None,
        },
    )
    .expect("create reader key")
    .raw_key
}

/// `(identified, may raise priority)` of an authorization's caller.
fn caller_facts(caller: &ApiCaller) -> (bool, bool) {
    (caller.is_identified(), caller.may_raise_priority())
}

#[test]
fn test_authorized_callers_are_identified_by_their_own_credential() {
    let loopback: IpAddr = "127.0.0.1".parse().unwrap();

    // API authentication disabled: a loopback client is the one local
    // identity, trusted to raise its priority.
    let auth = AuthService::from_state(make_test_auth_state());
    let access = auth
        .authorize(ApiRole::Reader, ApiScope::Read, None, Some(loopback))
        .expect("loopback access");
    let caller = access.caller();
    assert_eq!(caller_facts(&caller), (false, true));
    assert_eq!(caller.principal(), &ApiPrincipal::from_authorization(None));

    // API authentication enabled: role tokens and keys identify their caller.
    let auth = auth_with_reader_token();
    let store_path = auth.state().read().store_path.clone();
    let entitled = entitled_reader_key(&auth);
    for (credential, expected) in [
        ("Bearer reader-token".to_string(), (true, false)),
        (format!("Bearer {entitled}"), (true, true)),
    ] {
        let access = auth
            .authorize(ApiRole::Reader, ApiScope::Read, Some(&credential), None)
            .expect("authorized");
        let caller = access.caller();
        assert_eq!(caller_facts(&caller), expected, "{credential}");
        assert_eq!(
            caller.principal(),
            &ApiPrincipal::from_authorization(Some(&credential))
        );
    }
    let _ = fs::remove_file(store_path);
}

#[test]
fn test_native_callers_follow_their_api_credential() {
    let loopback = native_tcp_peer("127.0.0.1");
    let facts =
        |result: Result<ApiCaller, ApiAuthorizationError>| caller_facts(&result.expect("admitted"));

    // API authentication disabled: local peers and loopback TCP are the one
    // local identity and may raise; the dedicated TCP token may not.
    let access = NativeAccess::new(
        AuthService::from_state(make_test_auth_state()),
        Some("native-secret"),
    );
    assert_eq!(
        facts(access.authorize(None, NativePeer::Local)),
        (false, true)
    );
    assert_eq!(
        facts(access.authorize(Some("anything"), NativePeer::Local)),
        (false, true)
    );
    assert_eq!(
        facts(access.authorize(Some("native-secret"), loopback)),
        (false, false)
    );
    let open_tcp = NativeAccess::new(AuthService::from_state(make_test_auth_state()), None);
    assert_eq!(facts(open_tcp.authorize(None, loopback)), (false, true));

    // API authentication enabled: an accepted API credential is that
    // credential's caller on every native transport; anything else a local
    // peer presents leaves it unverified.
    let auth = auth_with_reader_token();
    let store_path = auth.state().read().store_path.clone();
    let entitled = entitled_reader_key(&auth);
    let access = NativeAccess::new(auth, Some("native-secret"));
    for peer in [NativePeer::Local, loopback] {
        assert_eq!(
            facts(access.authorize(Some("reader-token"), peer)),
            (true, false)
        );
        assert_eq!(facts(access.authorize(Some(&entitled), peer)), (true, true));
        assert_eq!(
            facts(access.authorize(Some("native-secret"), peer)),
            (false, false)
        );
    }
    for credential in [None, Some("unknown")] {
        assert_eq!(
            facts(access.authorize(credential, NativePeer::Local)),
            (false, false),
            "{credential:?}"
        );
    }
    let _ = fs::remove_file(store_path);
}
