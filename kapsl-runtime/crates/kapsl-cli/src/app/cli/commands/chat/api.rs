//! The two runtime endpoints a chat session uses: `GET /v1/models` and a
//! streamed `POST /v1/chat/completions`. Their errors map to
//! [`ApiError`], shared with the other client commands.

use super::conversation::Message;
use super::sse::EventReader;
use crate::app::cli::commands::runtime_client::{
    runtime_response, runtime_stream_agent, with_authorization, Access, ApiError, Response,
    RuntimeConnectionArgs,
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
        let sent = with_authorization(request, self.authorization.as_deref()).call();
        let mut response = self.response(sent)?;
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
        let sent =
            with_authorization(request, self.authorization.as_deref()).send(payload.as_str());
        let reader = self.response(sent)?.into_body().into_reader();
        Ok(EventReader::new(BufReader::new(reader)))
    }

    /// The 2xx response to a call, or its [`ApiError`]; chat needs a reader
    /// token.
    fn response(&self, sent: Result<Response, ureq::Error>) -> Result<Response, ApiError> {
        let access = Access {
            required: ApiRole::Reader,
            token_sent: self.authorization.is_some(),
        };
        runtime_response(sent, &self.base_url, self.response_timeout, access)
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

#[cfg(test)]
mod tests {
    use super::{parse_model_list, ApiError, Sampling};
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
