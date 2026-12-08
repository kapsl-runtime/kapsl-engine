//! What every command that calls a running runtime's HTTP API shares: the
//! flags that locate it, the base URL they name, the `Authorization` header,
//! and the agents for request/response calls and for streamed replies.

use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_auth::format_authorization_header;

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

    /// Bearer token if the runtime has API authentication enabled
    #[arg(long, value_name = "TOKEN")]
    pub(crate) auth_token: Option<String>,
}

impl RuntimeConnectionArgs {
    /// The runtime's base URL without a trailing slash: `--http-url` when it
    /// is given, `http://HOST:PORT` otherwise.
    pub(crate) fn base_url(&self) -> Result<String, DynError> {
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

    /// The `Authorization` header value for `--auth-token`: `None` without a
    /// token or with a blank one, and no second `Bearer` when the token
    /// already starts with it.
    pub(crate) fn authorization(&self) -> Option<String> {
        format_authorization_header(self.auth_token.as_deref())
    }
}

/// An agent for one request/response call: `timeout_ms` bounds the whole
/// call, the response body included.
pub(super) fn runtime_http_agent(timeout_ms: u64) -> ureq::Agent {
    let timeout = std::time::Duration::from_millis(timeout_ms.max(1));
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .timeout_per_call(Some(timeout))
        .build()
        .into()
}

/// An agent for a streamed reply. `response_timeout` bounds the wait for the
/// response headers; the body then streams for as long as it takes, so the
/// caller must give the person a way to stop it. Error statuses come back as
/// responses, so their bodies, which carry the runtime's message, can be read.
pub(super) fn runtime_stream_agent(response_timeout: std::time::Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(std::time::Duration::from_secs(10)))
        .timeout_recv_response(Some(response_timeout))
        .build()
        .into()
}

/// `request` with the `Authorization` header when there is one.
pub(super) fn with_authorization<B>(
    request: ureq::RequestBuilder<B>,
    authorization: Option<&str>,
) -> ureq::RequestBuilder<B> {
    match authorization {
        Some(value) => request.header("Authorization", value),
        None => request,
    }
}

#[cfg(test)]
mod tests {
    use super::RuntimeConnectionArgs;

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

    #[test]
    fn the_token_becomes_one_bearer_header() {
        let with_token = |token: Option<&str>| RuntimeConnectionArgs {
            auth_token: token.map(str::to_string),
            ..connection(None, "127.0.0.1", 9095)
        };
        assert_eq!(
            with_token(Some(" secret ")).authorization().as_deref(),
            Some("Bearer secret")
        );
        assert_eq!(
            with_token(Some("Bearer secret")).authorization().as_deref(),
            Some("Bearer secret")
        );
        assert_eq!(with_token(Some("  ")).authorization(), None);
        assert_eq!(with_token(None).authorization(), None);
    }
}
