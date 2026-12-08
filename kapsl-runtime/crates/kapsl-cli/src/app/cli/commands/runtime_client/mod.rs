//! What every command that calls a running runtime's HTTP API shares: the
//! flags that locate it, the base URL they name, the `Authorization` header,
//! (in `client`) the [`RuntimeClient`] that makes the calls, and (in `error`)
//! the runtime's errors in terms of what the person can do about them.

mod client;
mod error;

pub(crate) use client::RuntimeClient;
pub(crate) use error::{api_error, retry_after_seconds, Access, ApiError};

use crate::app::config::role_tokens_from_env;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_auth::{format_authorization_header, ApiRole, ApiRoleTokenConfig};

// The flags that locate a running runtime and authenticate to it, flattened
// into each client command. Each command keeps its own `--timeout-ms`, since
// the right wait differs per call. No doc comment on purpose: on a flattened
// struct clap would make it the command's description.
#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub(crate) struct RuntimeConnectionArgs {
    /// HTTP port of the running runtime's API server
    #[arg(long, default_value_t = 9095, value_name = "PORT")]
    pub(crate) http_port: u16,

    /// Hostname or IP of the running runtime's API server
    #[arg(long, default_value = "127.0.0.1", value_name = "HOST")]
    pub(crate) http_host: String,

    /// Full base URL of the running runtime (overrides --http-host / --http-port)
    #[arg(long, value_name = "URL")]
    pub(crate) http_url: Option<String>,

    /// Bearer token if the runtime has API authentication enabled (default: the matching
    /// KAPSL_API_TOKEN_* variable)
    #[arg(long, value_name = "TOKEN")]
    pub(crate) auth_token: Option<String>,
}

impl RuntimeConnectionArgs {
    /// The runtime's base URL without a trailing slash: `--http-url` when it
    /// is given, `http://HOST:PORT` otherwise.
    fn base_url(&self) -> Result<String, DynError> {
        if let Some(url) = &self.http_url {
            let url = url.trim().trim_end_matches('/');
            if url.is_empty() {
                return Err(dyn_error_from_message("--http-url cannot be empty."));
            }
            return Ok(url.to_string());
        }
        let host = self.http_host.trim();
        if host.is_empty() {
            return Err(dyn_error_from_message("--http-host cannot be empty."));
        }
        Ok(format!("http://{}:{}", host, self.http_port))
    }

    /// The `Authorization` header value for a command whose endpoints need
    /// `required`: the token from `--auth-token`, or else the runtime's own
    /// role token that is enough for it (`KAPSL_API_TOKEN_READER`, `_WRITER`,
    /// `_ADMIN`, least privileged first). `None` without a token or with a
    /// blank one, and no second `Bearer` when the token starts with it.
    fn authorization(&self, required: ApiRole) -> Option<String> {
        self.authorization_with(required, &role_tokens_from_env())
    }

    /// [`Self::authorization`] with the role tokens passed in. A given flag
    /// wins even when blank, so `--auth-token ""` sends no token whatever the
    /// environment holds.
    fn authorization_with(
        &self,
        required: ApiRole,
        role_tokens: &ApiRoleTokenConfig,
    ) -> Option<String> {
        match &self.auth_token {
            Some(token) => format_authorization_header(Some(token)),
            None => format_authorization_header(role_tokens.token_for(required)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RuntimeConnectionArgs;
    use kapsl_auth::{ApiRole, ApiRoleTokenConfig};

    fn connection(
        http_url: Option<&str>,
        http_host: &str,
        http_port: u16,
    ) -> RuntimeConnectionArgs {
        RuntimeConnectionArgs {
            http_port,
            http_host: http_host.to_string(),
            http_url: http_url.map(str::to_string),
            auth_token: None,
        }
    }

    #[test]
    fn runtime_base_url_prefers_and_normalizes_full_url() {
        assert_eq!(
            connection(Some("  http://engine.example:9195///  "), "ignored", 1)
                .base_url()
                .expect("valid URL"),
            "http://engine.example:9195"
        );
        assert_eq!(
            connection(None, "engine.local", 9195)
                .base_url()
                .expect("valid host"),
            "http://engine.local:9195"
        );
    }

    #[test]
    fn an_empty_url_or_host_is_an_error() {
        assert!(connection(Some("  "), "127.0.0.1", 9095)
            .base_url()
            .is_err());
        assert!(connection(None, " ", 9095).base_url().is_err());
    }

    fn with_token(token: Option<&str>) -> RuntimeConnectionArgs {
        RuntimeConnectionArgs {
            auth_token: token.map(str::to_string),
            ..connection(None, "127.0.0.1", 9095)
        }
    }

    #[test]
    fn the_token_becomes_one_bearer_header() {
        let none = ApiRoleTokenConfig::default();
        let header = |token| with_token(token).authorization_with(ApiRole::Reader, &none);
        assert_eq!(header(Some(" secret ")).as_deref(), Some("Bearer secret"));
        assert_eq!(
            header(Some("Bearer secret")).as_deref(),
            Some("Bearer secret")
        );
        assert_eq!(header(Some("  ")), None);
        assert_eq!(header(None), None);
    }

    #[test]
    fn without_the_flag_the_runtime_role_token_for_the_command_is_sent() {
        let role_tokens = ApiRoleTokenConfig {
            reader_token: Some("reader-token".to_string()),
            writer_token: None,
            admin_token: Some("admin-token".to_string()),
        };
        let header = |token, required| with_token(token).authorization_with(required, &role_tokens);
        assert_eq!(
            header(None, ApiRole::Reader).as_deref(),
            Some("Bearer reader-token")
        );
        assert_eq!(
            header(None, ApiRole::Writer).as_deref(),
            Some("Bearer admin-token")
        );
        assert_eq!(
            header(Some("from-flag"), ApiRole::Admin).as_deref(),
            Some("Bearer from-flag")
        );
        assert_eq!(
            header(Some(""), ApiRole::Reader),
            None,
            "an explicit empty flag sends no token"
        );
    }
}
