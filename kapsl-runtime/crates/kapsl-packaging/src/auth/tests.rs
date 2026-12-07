use super::{
    auth_base_url_from_remote_url, is_likely_headless_session, perform_device_code_login_flow,
    resolved_login_remote_url, resolved_remote_token, store_remote_token_for_remote, OAuthProvider,
    DEFAULT_REMOTE_URL, REMOTE_URL_ENV,
};
use std::fs;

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
