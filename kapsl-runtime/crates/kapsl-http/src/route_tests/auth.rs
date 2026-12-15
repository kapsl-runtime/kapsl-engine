//! Login, the metrics route beside it, role tokens and the access
//! routes for users and keys.

use crate::auth::{api_auth_filter, build_auth_routes, map_api_auth_rejection};
use crate::metrics::build_metrics_route;
use crate::route_tests::{local_request, test_device_info, unique_temp_path};
use kapsl_auth::{
    now_unix_seconds, sha256_hex, ApiAuthKey, ApiAuthState, ApiAuthStoreFile, ApiAuthUser, ApiRole,
    ApiRoleTokenConfig, ApiScope, ApiUserStatus, AuthService,
};
use kapsl_engine_core::runtime::model::NoBackendPacks;
use kapsl_engine_core::runtime::resources::RuntimeResources;
use prometheus::Registry;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use warp::http::StatusCode;
use warp::{Filter, Reply};

#[tokio::test]
async fn test_auth_login_route_allows_local_loopback_when_auth_disabled() {
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig::default(),
        store_path: unique_temp_path("auth-store").join("auth-store.json"),
        store: ApiAuthStoreFile::default(),
        key_hash_index: HashMap::new(),
    });
    let routes = build_auth_routes(auth).login;

    let response = local_request()
        .method("POST")
        .path("/api/auth/login")
        .remote_addr(SocketAddr::from(([127, 0, 0, 1], 45_001)))
        .header("content-type", "application/json")
        .body("{}")
        .reply(&routes)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(response.body()).expect("login json");
    assert_eq!(body["authenticated"], true);
    assert_eq!(body["mode"], "local-loopback");
    assert_eq!(body["access"]["admin"], true);
}

#[tokio::test]
async fn test_metrics_auth_does_not_intercept_login_or_role_routes() {
    let now = now_unix_seconds();
    let credentials = [
        ("reader-user", "reader-api-key", ApiRole::Reader),
        ("writer-user", "writer-api-key", ApiRole::Writer),
        ("admin-user", "admin-api-key", ApiRole::Admin),
    ];
    let store = ApiAuthStoreFile {
        users: credentials
            .iter()
            .map(|(user_id, _, role)| ApiAuthUser {
                id: (*user_id).to_string(),
                username: (*user_id).to_string(),
                display_name: None,
                role: *role,
                status: ApiUserStatus::Active,
                created_at: now,
                updated_at: now,
            })
            .collect(),
        api_keys: credentials
            .iter()
            .enumerate()
            .map(|(index, (user_id, token, _))| ApiAuthKey {
                id: format!("key-{index}"),
                user_id: (*user_id).to_string(),
                name: format!("key-{index}"),
                key_prefix: token.chars().take(8).collect(),
                key_hash: sha256_hex(token),
                scopes: Vec::new(),
                created_at: now,
                created_by: None,
                last_used_at: None,
                expires_at: None,
                revoked_at: None,
            })
            .collect(),
    };
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig::default(),
        store_path: unique_temp_path("role-route-auth-store").join("auth-store.json"),
        key_hash_index: ApiAuthState::build_key_hash_index(&store),
        store,
    });
    let resources = RuntimeResources::new(test_device_info().as_ref(), NoBackendPacks::shared())
        .expect("runtime resources");
    let metrics_route = build_metrics_route(Arc::new(Registry::new()), auth.clone(), resources);
    let login_route = build_auth_routes(auth.clone()).login;

    let reader_route = warp::path!("api" / "reader-probe")
        .and(warp::get())
        .map(|| warp::reply::json(&serde_json::json!({ "role": "reader" })).into_response());
    let reader_route = api_auth_filter(ApiRole::Reader, ApiScope::Read, auth.clone())
        .and(reader_route)
        .map(|response: warp::reply::Response| response);
    let writer_route = warp::path!("api" / "writer-probe")
        .and(warp::post())
        .map(|| warp::reply::json(&serde_json::json!({ "role": "writer" })).into_response());
    let writer_route = api_auth_filter(ApiRole::Writer, ApiScope::Write, auth)
        .and(writer_route)
        .map(|response: warp::reply::Response| response);
    let api_routes = reader_route
        .or(writer_route)
        .unify()
        .or_else(map_api_auth_rejection);
    let routes = metrics_route.or(login_route).or(api_routes);

    let login = local_request()
        .method("POST")
        .path("/api/auth/login")
        .remote_addr(SocketAddr::from(([127, 0, 0, 1], 45_002)))
        .header("content-type", "application/json")
        .body(r#"{"token":"reader-api-key"}"#)
        .reply(&routes)
        .await;
    assert_eq!(login.status(), StatusCode::OK);
    let login_body: serde_json::Value =
        serde_json::from_slice(login.body()).expect("login response json");
    assert_eq!(login_body["role"], "reader");
    assert_eq!(login_body["mode"], "api-key");

    let reader = local_request()
        .path("/api/reader-probe")
        .header("authorization", "Bearer reader-api-key")
        .reply(&routes)
        .await;
    assert_eq!(reader.status(), StatusCode::OK);

    let writer_read = local_request()
        .path("/api/reader-probe")
        .header("authorization", "Bearer writer-api-key")
        .reply(&routes)
        .await;
    assert_eq!(writer_read.status(), StatusCode::OK);

    let writer = local_request()
        .method("POST")
        .path("/api/writer-probe")
        .header("authorization", "Bearer writer-api-key")
        .reply(&routes)
        .await;
    assert_eq!(writer.status(), StatusCode::OK);

    let reader_write = local_request()
        .method("POST")
        .path("/api/writer-probe")
        .header("authorization", "Bearer reader-api-key")
        .reply(&routes)
        .await;
    assert_eq!(reader_write.status(), StatusCode::FORBIDDEN);

    let reader_metrics = local_request()
        .path("/metrics")
        .header("authorization", "Bearer reader-api-key")
        .reply(&routes)
        .await;
    assert_eq!(reader_metrics.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn test_role_token_routes_never_return_token_values() {
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig {
            reader_token: Some("reader-secret-value".into()),
            writer_token: None,
            admin_token: Some("admin-secret-value".into()),
        },
        store_path: unique_temp_path("role-token-redaction").join("auth-store.json"),
        store: ApiAuthStoreFile::default(),
        key_hash_index: HashMap::new(),
    });
    let routes = build_auth_routes(auth).admin;

    let read = local_request()
        .method("GET")
        .path("/api/auth/roles")
        .reply(&routes)
        .await;
    assert_eq!(read.status(), StatusCode::OK);
    let body = String::from_utf8_lossy(read.body()).to_string();
    for secret in ["reader-secret-value", "admin-secret-value"] {
        assert!(!body.contains(secret), "GET leaked a token: {body}");
    }
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["reader"]["configured"], true);
    assert_eq!(json["writer"]["configured"], false);
    assert_eq!(json["admin"]["configured"], true);

    let update = local_request()
        .method("POST")
        .path("/api/auth/roles")
        .json(&serde_json::json!({
            "reader_token": "rotated-reader-value",
            "writer_token": "rotated-writer-value",
            "admin_token": "rotated-admin-value",
        }))
        .reply(&routes)
        .await;
    assert_eq!(update.status(), StatusCode::OK);
    let body = String::from_utf8_lossy(update.body()).to_string();
    assert!(!body.contains("rotated-"), "POST leaked a token: {body}");
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["writer"]["configured"], true);
}

/// A refused update of the role tokens changes none of them: the admin token
/// that was in force keeps working, and the refused token grants nothing.
#[tokio::test]
async fn test_refused_role_token_update_keeps_the_tokens_in_force() {
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig {
            reader_token: Some("reader-token".into()),
            writer_token: None,
            admin_token: Some("admin-token".into()),
        },
        store_path: unique_temp_path("role-token-refused").join("auth-store.json"),
        store: ApiAuthStoreFile::default(),
        key_hash_index: HashMap::new(),
    });
    let routes = build_auth_routes(auth.clone()).admin;

    let refused = local_request()
        .method("POST")
        .path("/api/auth/roles")
        .json(&serde_json::json!({ "reader_token": "new-reader" }))
        .reply(&routes)
        .await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);

    let peer = Some(std::net::IpAddr::from([10, 0, 0, 1]));
    assert!(auth
        .authorize(
            ApiRole::Admin,
            ApiScope::Admin,
            Some("Bearer admin-token"),
            peer
        )
        .is_ok());
    assert!(auth
        .authorize(
            ApiRole::Reader,
            ApiScope::Read,
            Some("Bearer reader-token"),
            peer
        )
        .is_ok());
    assert!(auth
        .authorize(
            ApiRole::Reader,
            ApiScope::Read,
            Some("Bearer new-reader"),
            peer
        )
        .is_err());
}

/// The access-management routes answer 404 when the user or key named in the
/// path does not exist, and 400 when the request itself is refused.
#[tokio::test]
async fn test_access_routes_tell_a_missing_user_or_key_from_a_refused_request() {
    let dir = tempfile::tempdir().unwrap();
    let now = now_unix_seconds();
    let auth = AuthService::from_state(ApiAuthState {
        role_tokens: ApiRoleTokenConfig::default(),
        store_path: dir.path().join("auth-store.json"),
        store: ApiAuthStoreFile {
            users: vec![ApiAuthUser {
                id: "user-reader".into(),
                username: "reader".into(),
                display_name: None,
                role: ApiRole::Reader,
                status: ApiUserStatus::Active,
                created_at: now,
                updated_at: now,
            }],
            api_keys: Vec::new(),
        },
        key_hash_index: HashMap::new(),
    });
    let routes = build_auth_routes(auth).admin;

    let cases = [
        (
            "PATCH",
            "/api/auth/access/users/missing",
            Some(serde_json::json!({ "role": "writer" })),
            StatusCode::NOT_FOUND,
            "user `missing` not found",
        ),
        (
            "POST",
            "/api/auth/access/users/missing/keys",
            Some(serde_json::json!({ "name": "key" })),
            StatusCode::NOT_FOUND,
            "user `missing` not found",
        ),
        (
            "POST",
            "/api/auth/access/keys/missing/revoke",
            None,
            StatusCode::NOT_FOUND,
            "api key `missing` not found",
        ),
        (
            "POST",
            "/api/auth/access/users",
            Some(serde_json::json!({ "username": "Reader", "role": "reader" })),
            StatusCode::BAD_REQUEST,
            "user `reader` already exists",
        ),
        (
            "POST",
            "/api/auth/access/users",
            Some(serde_json::json!({ "username": "  ", "role": "reader" })),
            StatusCode::BAD_REQUEST,
            "username is required",
        ),
        (
            "POST",
            "/api/auth/access/users/user-reader/keys",
            Some(serde_json::json!({ "name": "key" })),
            StatusCode::BAD_REQUEST,
            "first API key must belong to an admin user",
        ),
        (
            "POST",
            "/api/auth/roles",
            Some(serde_json::json!({ "reader_token": "reader-only" })),
            StatusCode::BAD_REQUEST,
            "admin_token is required when role auth is enabled",
        ),
    ];
    for (method, path, body, status, error) in cases {
        let request = local_request().method(method).path(path);
        let request = match &body {
            Some(body) => request.json(body),
            None => request,
        };
        let response = request.reply(&routes).await;
        assert_eq!(response.status(), status, "{method} {path}");
        let json: serde_json::Value = serde_json::from_slice(response.body()).unwrap();
        assert_eq!(
            json,
            serde_json::json!({ "error": error }),
            "{method} {path}"
        );
    }
}
