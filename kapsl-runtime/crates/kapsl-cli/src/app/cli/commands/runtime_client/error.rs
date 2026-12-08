//! A running runtime's errors in terms of what the person can do about
//! them: it cannot be reached or did not answer in time, it wants a
//! token or refuses this one, it is busy, or it refused the request with
//! its own message.

use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_auth::ApiRole;
use std::time::Duration;

/// A response from the runtime, whatever its status.
pub(crate) type Response = ureq::http::Response<ureq::Body>;

/// The token side of a call: the role its endpoint needs, and whether a
/// token went with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Access {
    pub(crate) required: ApiRole,
    pub(crate) token_sent: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ApiError {
    /// No HTTP response at all.
    Unreachable { base_url: String, detail: String },
    /// Connected, but the response did not come within the timeout.
    NoAnswer { after: Duration },
    /// 401: no token was sent, or the runtime refused the one sent.
    Unauthorized(Access),
    /// 403: the token does not grant the `required` role, or (with a
    /// `detail`) a remote client met a runtime without authentication.
    Forbidden {
        required: ApiRole,
        detail: Option<String>,
    },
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
    /// The agents bound the connection to less than the whole call, so a
    /// whole-call timeout (`Global`, `PerCall`) means it connected and the
    /// answer was late.
    pub(crate) fn from_request(
        error: ureq::Error,
        base_url: &str,
        response_timeout: Duration,
    ) -> Self {
        match error {
            ureq::Error::Timeout(
                ureq::Timeout::RecvResponse | ureq::Timeout::Global | ureq::Timeout::PerCall,
            ) => Self::NoAnswer {
                after: response_timeout,
            },
            error => Self::Unreachable {
                base_url: base_url.to_string(),
                detail: error.to_string(),
            },
        }
    }

    /// A refusal with `status`, its `body` and its Retry-After seconds, for
    /// a call with `access`. The runtime's own message is kept; a missing,
    /// refused or too weak token is explained in terms of the role needed.
    pub(crate) fn from_status(
        status: u16,
        body: &str,
        retry_after_seconds: Option<u64>,
        access: Access,
    ) -> Self {
        let message = error_message(body);
        match status {
            401 => Self::Unauthorized(access),
            403 => Self::Forbidden {
                required: access.required,
                detail: error_detail(body),
            },
            429 | 503 => Self::Unavailable {
                message: message.unwrap_or_else(|| format!("the runtime is busy (HTTP {status}).")),
                retry_after_seconds,
            },
            _ => Self::Refused {
                status,
                message: message.unwrap_or_else(|| format!("the runtime returned HTTP {status}.")),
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
            Self::Unauthorized(Access {
                required,
                token_sent: false,
            }) => write!(
                f,
                "the runtime requires an API token: pass {} with --auth-token or set {}.",
                role_token(*required),
                required.token_env()
            ),
            Self::Unauthorized(Access {
                required,
                token_sent: true,
            }) => write!(
                f,
                "the runtime refused the API token: check --auth-token or {}; {} is needed.",
                required.token_env(),
                role_token(*required)
            ),
            Self::Forbidden {
                detail: Some(detail),
                ..
            } => write!(f, "access denied: {detail}"),
            Self::Forbidden {
                required,
                detail: None,
            } => write!(
                f,
                "access denied: the API token does not grant {} access; pass {} with \
                 --auth-token or set {}.",
                role_name(*required),
                role_token(*required),
                required.token_env()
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

/// `reader`, `writer` or `admin`.
fn role_name(role: ApiRole) -> &'static str {
    match role {
        ApiRole::Reader => "reader",
        ApiRole::Writer => "writer",
        ApiRole::Admin => "admin",
    }
}

/// The role's token as a hint names it: `a reader token`.
fn role_token(role: ApiRole) -> &'static str {
    match role {
        ApiRole::Reader => "a reader token",
        ApiRole::Writer => "a writer token",
        ApiRole::Admin => "an admin token",
    }
}

/// An [`ApiError`] as the command's error.
pub(crate) fn api_error(error: ApiError) -> DynError {
    dyn_error_from_message(error.to_string())
}

/// The outcome of a call to the runtime at `base_url` made with `access`:
/// the 2xx response, or the [`ApiError`] for no response within `timeout`
/// or for a refusal. The agent must return error statuses as responses, so
/// the runtime's message can be read.
pub(crate) fn runtime_response(
    sent: Result<Response, ureq::Error>,
    base_url: &str,
    timeout: Duration,
    access: Access,
) -> Result<Response, ApiError> {
    let mut response = sent.map_err(|error| ApiError::from_request(error, base_url, timeout))?;
    let status = response.status().as_u16();
    if (200..300).contains(&status) {
        return Ok(response);
    }
    let retry_after = retry_after_seconds(&response);
    let body = response.body_mut().read_to_string().unwrap_or_default();
    Err(ApiError::from_status(status, &body, retry_after, access))
}

/// The response's Retry-After, when it gives a number of seconds.
pub(crate) fn retry_after_seconds(response: &Response) -> Option<u64> {
    response
        .headers()
        .get("retry-after")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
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
    use super::{error_message, Access, ApiError};
    use kapsl_auth::ApiRole;

    /// A reader call that sent no token.
    const READER: Access = Access {
        required: ApiRole::Reader,
        token_sent: false,
    };

    /// [`ApiError::from_status`] for a reader call that sent no token.
    fn refusal(status: u16, body: &str, retry_after_seconds: Option<u64>) -> ApiError {
        ApiError::from_status(status, body, retry_after_seconds, READER)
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
            refusal(401, r#"{"error":"Unauthorized"}"#, None),
            ApiError::Unauthorized(READER)
        );
        assert_eq!(
            refusal(403, r#"{"error":"Forbidden"}"#, None),
            ApiError::Forbidden {
                required: ApiRole::Reader,
                detail: None
            }
        );
        let local_only = r#"{"error":"Unauthorized","detail":"Authentication is disabled; this endpoint is restricted to loopback clients only."}"#;
        assert!(refusal(403, local_only, None)
            .to_string()
            .contains("restricted to loopback clients"));
        let busy = refusal(
            503,
            r#"{"error":{"message":"The model 'qwen' is not ready: memory is in use."}}"#,
            Some(30),
        );
        assert_eq!(
            busy.to_string(),
            "The model 'qwen' is not ready: memory is in use. Try again in 30 s."
        );
        let missing = refusal(
            404,
            r#"{"error":{"message":"The model 'x' does not exist. Available models: a, b"}}"#,
            None,
        );
        assert_eq!(
            missing.to_string(),
            "The model 'x' does not exist. Available models: a, b"
        );
        // The remove route's own shape.
        assert_eq!(
            refusal(404, r#"{"error":"Model ID 42 not found"}"#, None).to_string(),
            "Model ID 42 not found"
        );
        assert_eq!(
            refusal(500, "", None).to_string(),
            "the runtime returned HTTP 500."
        );
    }

    #[test]
    fn a_missing_or_refused_token_names_the_role_the_command_needs() {
        let unauthorized = |required, token_sent| {
            ApiError::from_status(
                401,
                r#"{"error":"Unauthorized"}"#,
                None,
                Access {
                    required,
                    token_sent,
                },
            )
            .to_string()
        };
        assert_eq!(
            unauthorized(ApiRole::Reader, false),
            "the runtime requires an API token: pass a reader token with --auth-token or set \
             KAPSL_API_TOKEN_READER."
        );
        assert_eq!(
            unauthorized(ApiRole::Admin, false),
            "the runtime requires an API token: pass an admin token with --auth-token or set \
             KAPSL_API_TOKEN_ADMIN."
        );
        assert_eq!(
            unauthorized(ApiRole::Admin, true),
            "the runtime refused the API token: check --auth-token or KAPSL_API_TOKEN_ADMIN; \
             an admin token is needed."
        );
        let forbidden = |required| {
            ApiError::from_status(
                403,
                r#"{"error":"Forbidden"}"#,
                None,
                Access {
                    required,
                    token_sent: true,
                },
            )
            .to_string()
        };
        assert_eq!(
            forbidden(ApiRole::Writer),
            "access denied: the API token does not grant writer access; pass a writer token \
             with --auth-token or set KAPSL_API_TOKEN_WRITER."
        );
        assert!(forbidden(ApiRole::Reader).contains("does not grant reader access"));
    }

    #[test]
    fn a_bad_request_about_the_context_is_recognised() {
        let overflow = refusal(
            400,
            r#"{"error":{"message":"This model's maximum context length is 2048 tokens. However, you requested 2300 tokens."}}"#,
            None,
        );
        assert!(overflow.is_context_overflow());
        assert!(
            !refusal(400, r#"{"error":{"message":"messages is required"}}"#, None)
                .is_context_overflow()
        );
        assert!(!refusal(500, "context", None).is_context_overflow());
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
        // A whole-call timeout: the connection has a shorter bound of its own.
        for timeout in [ureq::Timeout::Global, ureq::Timeout::PerCall] {
            assert_eq!(
                ApiError::from_request(
                    ureq::Error::Timeout(timeout),
                    "http://127.0.0.1:9095",
                    after
                ),
                ApiError::NoAnswer { after }
            );
        }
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
