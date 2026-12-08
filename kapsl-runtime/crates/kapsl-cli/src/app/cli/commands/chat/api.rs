//! The two runtime endpoints a chat session uses: `GET /v1/models` and a
//! streamed `POST /v1/chat/completions`.

use super::conversation::Message;
use super::sse::EventReader;
use crate::app::cli::commands::runtime_client::{
    runtime_stream_agent, with_authorization, RuntimeConnectionArgs,
};
use crate::DynError;
use kapsl_auth::ApiRole;
use serde::{Deserialize, Serialize};
use std::io::BufReader;
use std::time::Duration;

/// A streamed reply, read one event at a time.
pub(super) type ReplyStream = EventReader<BufReader<ureq::BodyReader<'static>>>;

/// Sampling options the person set on the command line.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Sampling {
    pub(super) max_tokens: Option<u32>,
    pub(super) temperature: Option<f32>,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    stream: bool,
    stream_options: StreamOptions,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Deserialize)]
struct ModelList {
    data: Vec<ModelEntry>,
}

#[derive(Deserialize)]
struct ModelEntry {
    id: String,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum ApiError {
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
    /// Whether the runtime refused the request as longer than the model's
    /// context. The whole history is resent every turn, so a long session
    /// ends up there; starting over is the way out.
    pub(super) fn is_context_overflow(&self) -> bool {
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

pub(super) struct ChatClient {
    base_url: String,
    authorization: Option<String>,
    agent: ureq::Agent,
    response_timeout: Duration,
}

impl ChatClient {
    /// `response_timeout` bounds the wait for the response headers, which
    /// covers a model being reloaded or waiting for memory. A reply then
    /// streams for as long as it takes; Ctrl+C stops it.
    pub(super) fn new(
        connection: &RuntimeConnectionArgs,
        response_timeout: Duration,
    ) -> Result<Self, DynError> {
        Ok(Self {
            base_url: connection.base_url()?,
            authorization: connection.authorization(ApiRole::Reader),
            agent: runtime_stream_agent(response_timeout),
            response_timeout,
        })
    }

    pub(super) fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The names of the models the runtime serves, sorted.
    pub(super) fn list_models(&self) -> Result<Vec<String>, ApiError> {
        let request = self
            .agent
            .get(format!("{}/v1/models", self.base_url))
            .header("Accept", "application/json");
        let response = with_authorization(request, self.authorization.as_deref())
            .call()
            .map_err(|error| self.request_error(error))?;
        let mut response = check_status(response)?;
        let body = response
            .body_mut()
            .read_to_string()
            .map_err(|error| ApiError::InvalidResponse(error.to_string()))?;
        parse_model_list(&body)
    }

    /// Starts a streamed reply to `messages`.
    pub(super) fn start_reply(
        &self,
        model: &str,
        messages: &[Message],
        sampling: Sampling,
    ) -> Result<ReplyStream, ApiError> {
        let body = ChatRequest {
            model,
            messages,
            stream: true,
            stream_options: StreamOptions {
                include_usage: true,
            },
            max_tokens: sampling.max_tokens,
            temperature: sampling.temperature,
        };
        // Strings, numbers and a fixed shape: serializing cannot fail.
        let payload = serde_json::to_string(&body).expect("a chat request serializes");
        let request = self
            .agent
            .post(format!("{}/v1/chat/completions", self.base_url))
            .header("Accept", "text/event-stream")
            .header("Content-Type", "application/json");
        let response = with_authorization(request, self.authorization.as_deref())
            .send(payload.as_str())
            .map_err(|error| self.request_error(error))?;
        let response = check_status(response)?;
        let reader = response.into_body().into_reader();
        Ok(EventReader::new(BufReader::new(reader)))
    }

    /// A request that got no HTTP response.
    fn request_error(&self, error: ureq::Error) -> ApiError {
        match error {
            ureq::Error::Timeout(ureq::Timeout::RecvResponse) => ApiError::NoAnswer {
                after: self.response_timeout,
            },
            error => ApiError::Unreachable {
                base_url: self.base_url.clone(),
                detail: error.to_string(),
            },
        }
    }
}

fn parse_model_list(body: &str) -> Result<Vec<String>, ApiError> {
    let list: ModelList = serde_json::from_str(body)
        .map_err(|error| ApiError::InvalidResponse(format!("model list: {error}")))?;
    let mut names: Vec<String> = list.data.into_iter().map(|model| model.id).collect();
    names.sort();
    names.dedup();
    Ok(names)
}

/// Passes a 2xx response through and turns anything else into an
/// [`ApiError`] carrying the runtime's own message.
fn check_status(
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
    use super::{error_message, parse_model_list, status_error, ApiError, ChatClient, Sampling};
    use crate::app::cli::commands::chat::conversation::{Message, Role};

    #[test]
    fn the_model_list_is_sorted_names() {
        let body = r#"{"object":"list","data":[
            {"id":"qwen","object":"model","created":1,"owned_by":"kapsl"},
            {"id":"coder","object":"model","created":2,"owned_by":"kapsl"}]}"#;
        assert_eq!(parse_model_list(body).unwrap(), vec!["coder", "qwen"]);
        assert!(matches!(
            parse_model_list("[]"),
            Err(ApiError::InvalidResponse(_))
        ));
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
        let client = ChatClient {
            base_url: "http://127.0.0.1:9095".to_string(),
            authorization: None,
            agent: ureq::Agent::new_with_defaults(),
            response_timeout: std::time::Duration::from_secs(600),
        };
        let late = client.request_error(ureq::Error::Timeout(ureq::Timeout::RecvResponse));
        assert_eq!(
            late,
            ApiError::NoAnswer {
                after: std::time::Duration::from_secs(600)
            }
        );
        assert!(late.to_string().contains("within 600 s"));
        assert!(matches!(
            client.request_error(ureq::Error::Timeout(ureq::Timeout::Connect)),
            ApiError::Unreachable { .. }
        ));
    }

    #[test]
    fn the_request_streams_with_usage_and_omits_unset_sampling() {
        let messages = [Message {
            role: Role::User,
            content: "hi".to_string(),
        }];
        let request = super::ChatRequest {
            model: "qwen",
            messages: &messages,
            stream: true,
            stream_options: super::StreamOptions {
                include_usage: true,
            },
            max_tokens: Sampling::default().max_tokens,
            temperature: Some(0.5),
        };
        let json = serde_json::to_value(&request).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "model": "qwen",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
                "stream_options": {"include_usage": true},
                "temperature": 0.5
            })
        );
    }
}
