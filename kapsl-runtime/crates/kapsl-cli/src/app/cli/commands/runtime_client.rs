//! What every command that calls a running runtime's HTTP API shares: the
//! flags that locate it, the base URL they name, the `Authorization` header,
//! the agents for request/response calls and for streamed replies, and the
//! runtime's errors in terms of what the person can do about them.

use crate::app::config::role_tokens_from_env;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_auth::{format_authorization_header, ApiRole, ApiRoleTokenConfig};
use std::time::Duration;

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

    /// The `Authorization` header value for a command whose endpoints need
    /// `required`: the token from `--auth-token`, or else the runtime's own
    /// role token that is enough for it (`KAPSL_API_TOKEN_READER`, `_WRITER`,
    /// `_ADMIN`, least privileged first). `None` without a token or with a
    /// blank one, and no second `Bearer` when the token starts with it.
    pub(crate) fn authorization(&self, required: ApiRole) -> Option<String> {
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

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ApiError {
    /// No HTTP response at all.
    Unreachable { base_url: String, detail: String },
    /// Connected, but the response did not start within the response
    /// timeout.
    NoAnswer { after: Duration },
    /// 401: a token is required, or the one given is wrong.
    Unauthorized,
    /// 403: the token may not run inference, or a remote client met a
    /// runtime without authentication.
    Forbidden { detail: Option<String> },
    /// 429 or 503: busy, or the model is loading or waiting for memory.
    Unavailable {
        message: String,
        retry_after_seconds: Option<u64>,
    },
    /// Any other refusal, with the runtime's own message (for 404 it names
    /// the models that are loaded).
    Refused { status: u16, message: String },
    /// A 2xx response whose body was not what the endpoint returns.
    InvalidResponse(String),
}

impl ApiError {
    /// A request to `base_url` that got no HTTP response; a timeout waiting
    /// for the response is told apart from a runtime that cannot be reached.
    pub(crate) fn from_request(
        error: ureq::Error,
        base_url: &str,
        response_timeout: Duration,
    ) -> Self {
        match error {
            ureq::Error::Timeout(ureq::Timeout::RecvResponse) => Self::NoAnswer {
                after: response_timeout,
            },
            error => Self::Unreachable {
                base_url: base_url.to_string(),
                detail: error.to_string(),
            },
        }
    }

    /// Whether the runtime refused the request as longer than the model's
    /// context. The whole history is resent every turn, so a long session
    /// ends up there; starting over is the way out.
    pub(crate) fn is_context_overflow(&self) -> bool {
        matches!(self, Self::Refused { status: 400, message }
            if message.to_ascii_lowercase().contains("context"))
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreachable { base_url, detail } => write!(
                f,
                "cannot reach a Kapsl runtime at {base_url} ({detail}). Start one with \
                 `kapsl run <model>`, or point at it with --http-url or --http-port."
            ),
            Self::NoAnswer { after } => write!(
                f,
                "the runtime did not answer within {} s; it may still be loading the model \
                 or waiting for memory. Wait longer with --timeout-ms.",
                after.as_secs_f64()
            ),
            Self::Unauthorized => write!(
                f,
                "the runtime requires an API token: pass one with --auth-token or set \
                 KAPSL_API_TOKEN_READER."
            ),
            Self::Forbidden {
                detail: Some(detail),
            } => write!(f, "access denied: {detail}"),
            Self::Forbidden { detail: None } => write!(
                f,
                "access denied: the API token does not allow inference (a reader token is enough)."
            ),
            Self::Unavailable {
                message,
                retry_after_seconds: Some(seconds),
            } => write!(f, "{message} Try again in {seconds} s."),
            Self::Unavailable { message, .. } => write!(f, "{message}"),
            Self::Refused { message, .. } => write!(f, "{message}"),
            Self::InvalidResponse(detail) => {
                write!(f, "the runtime sent an unexpected response: {detail}")
            }
        }
    }
}

/// An [`ApiError`] as the command's error.
pub(crate) fn api_error(error: ApiError) -> DynError {
    dyn_error_from_message(error.to_string())
}

/// Passes a 2xx response through and turns anything else into an
/// [`ApiError`] carrying the runtime's own message.
pub(crate) fn check_status(
    mut response: ureq::http::Response<ureq::Body>,
) -> Result<ureq::http::Response<ureq::Body>, ApiError> {
    let status = response.status().as_u16();
    if (200..300).contains(&status) {
        return Ok(response);
    }
    let retry_after = response
        .headers()
        .get("retry-after")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok());
    let body = response.body_mut().read_to_string().unwrap_or_default();
    Err(status_error(status, &body, retry_after))
}

fn status_error(status: u16, body: &str, retry_after_seconds: Option<u64>) -> ApiError {
    let message = error_message(body);
    match status {
        401 => ApiError::Unauthorized,
        403 => ApiError::Forbidden {
            detail: error_detail(body),
        },
        429 | 503 => ApiError::Unavailable {
            message: message.unwrap_or_else(|| format!("the runtime is busy (HTTP {status}).")),
            retry_after_seconds,
        },
        _ => ApiError::Refused {
            status,
            message: message.unwrap_or_else(|| format!("the runtime returned HTTP {status}.")),
        },
    }
}

/// The message in an error body: OpenAI's `{"error": {"message": ...}}`,
/// the auth layer's `{"error": "..."}`, or plain text.
fn error_message(body: &str) -> Option<String> {
    let body = body.trim();
    if body.is_empty() {
        return None;
    }
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
        return Some(body.to_string());
    };
    let error = value.get("error")?;
    error
        .get("message")
        .and_then(|message| message.as_str())
        .or_else(|| error.as_str())
        .map(str::to_string)
}

/// The auth layer's `detail`, when it explains a refusal.
fn error_detail(body: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(body.trim())
        .ok()?
        .get("detail")?
        .as_str()
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::{error_message, status_error, ApiError, RuntimeConnectionArgs};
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

    #[test]
    fn error_messages_come_from_every_body_shape_the_runtime_sends() {
        assert_eq!(
            error_message(r#"{"error":{"message":"The model 'x' does not exist. Available models: a, b","type":"invalid_request_error"}}"#)
                .as_deref(),
            Some("The model 'x' does not exist. Available models: a, b")
        );
        assert_eq!(
            error_message(r#"{"error":"Unauthorized"}"#).as_deref(),
            Some("Unauthorized")
        );
        assert_eq!(
            error_message("upstream down").as_deref(),
            Some("upstream down")
        );
        assert_eq!(error_message("  "), None);
        assert_eq!(error_message(r#"{"ok":false}"#), None);
    }

    #[test]
    fn statuses_map_to_what_the_person_can_do_about_them() {
        assert_eq!(
            status_error(401, r#"{"error":"Unauthorized"}"#, None),
            ApiError::Unauthorized
        );
        assert_eq!(
            status_error(403, r#"{"error":"Forbidden"}"#, None),
            ApiError::Forbidden { detail: None }
        );
        let local_only = r#"{"error":"Unauthorized","detail":"Authentication is disabled; this endpoint is restricted to loopback clients only."}"#;
        assert!(status_error(403, local_only, None)
            .to_string()
            .contains("restricted to loopback clients"));
        let busy = status_error(
            503,
            r#"{"error":{"message":"The model 'qwen' is not ready: memory is in use."}}"#,
            Some(30),
        );
        assert_eq!(
            busy.to_string(),
            "The model 'qwen' is not ready: memory is in use. Try again in 30 s."
        );
        let missing = status_error(
            404,
            r#"{"error":{"message":"The model 'x' does not exist. Available models: a, b"}}"#,
            None,
        );
        assert_eq!(
            missing.to_string(),
            "The model 'x' does not exist. Available models: a, b"
        );
        assert_eq!(
            status_error(500, "", None).to_string(),
            "the runtime returned HTTP 500."
        );
    }

    #[test]
    fn a_bad_request_about_the_context_is_recognised() {
        let overflow = status_error(
            400,
            r#"{"error":{"message":"This model's maximum context length is 2048 tokens. However, you requested 2300 tokens."}}"#,
            None,
        );
        assert!(overflow.is_context_overflow());
        assert!(
            !status_error(400, r#"{"error":{"message":"messages is required"}}"#, None)
                .is_context_overflow()
        );
        assert!(!status_error(500, "context", None).is_context_overflow());
    }

    #[test]
    fn a_runtime_that_does_not_answer_in_time_is_not_called_unreachable() {
        let after = std::time::Duration::from_secs(600);
        let late = ApiError::from_request(
            ureq::Error::Timeout(ureq::Timeout::RecvResponse),
            "http://127.0.0.1:9095",
            after,
        );
        assert_eq!(
            late,
            ApiError::NoAnswer {
                after: std::time::Duration::from_secs(600)
            }
        );
        assert!(late.to_string().contains("within 600 s"));
        assert!(matches!(
            ApiError::from_request(
                ureq::Error::Timeout(ureq::Timeout::Connect),
                "http://127.0.0.1:9095",
                after
            ),
            ApiError::Unreachable { .. }
        ));
    }
}
