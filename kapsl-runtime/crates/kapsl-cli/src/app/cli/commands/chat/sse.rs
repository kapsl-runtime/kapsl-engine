//! The server-sent events of a streamed `/v1/chat/completions` reply.
//!
//! Only the `data:` field matters to the chat client. Each event is one JSON
//! `chat.completion.chunk`, an in-band `{"error": {...}}` for a failure that
//! happened after the 200 status line, or the literal `[DONE]`.

use serde::Deserialize;
use std::io::{BufRead, Read};

/// Longest `data:` line accepted. The runtime sends one token delta per
/// event, so anything this large is not a chat stream.
const MAX_LINE_BYTES: u64 = 1024 * 1024;

/// Token counts from the usage chunk (`stream_options.include_usage`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Usage {
    pub(super) prompt_tokens: u64,
    pub(super) completion_tokens: u64,
}

/// What one event says.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct Chunk {
    /// Assistant text in this delta; never empty.
    pub(super) content: Option<String>,
    pub(super) finish_reason: Option<String>,
    pub(super) usage: Option<Usage>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Event {
    Chunk(Chunk),
    Done,
}

#[derive(Debug)]
pub(super) enum StreamError {
    /// Reading the connection failed.
    Io(std::io::Error),
    /// The runtime reported a failure inside the stream.
    Server(String),
    /// An event was not a chat chunk.
    Malformed(String),
    /// The stream ended before `[DONE]`: the reply is incomplete.
    CutOff,
}

impl std::fmt::Display for StreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "the connection to the runtime failed: {error}"),
            Self::Server(message) => write!(f, "{message}"),
            Self::Malformed(detail) => {
                write!(f, "the runtime sent an unexpected stream event: {detail}")
            }
            Self::CutOff => write!(
                f,
                "the reply was cut off: the runtime closed the stream before the end"
            ),
        }
    }
}

#[derive(Deserialize)]
struct WireChunk {
    #[serde(default)]
    choices: Vec<WireChoice>,
    usage: Option<WireUsage>,
    error: Option<WireError>,
}

#[derive(Deserialize)]
struct WireChoice {
    #[serde(default)]
    delta: WireDelta,
    finish_reason: Option<String>,
}

#[derive(Deserialize, Default)]
struct WireDelta {
    content: Option<String>,
}

#[derive(Deserialize)]
struct WireUsage {
    prompt_tokens: u64,
    completion_tokens: u64,
}

#[derive(Deserialize)]
struct WireError {
    message: String,
}

/// One event's `data:` payload.
pub(super) fn parse_data(data: &str) -> Result<Event, StreamError> {
    let data = data.trim();
    if data == "[DONE]" {
        return Ok(Event::Done);
    }
    let wire: WireChunk = serde_json::from_str(data)
        .map_err(|error| StreamError::Malformed(format!("{error} in {data:?}")))?;
    if let Some(error) = wire.error {
        return Err(StreamError::Server(error.message));
    }
    let choice = wire.choices.into_iter().next();
    let (content, finish_reason) = match choice {
        Some(choice) => (
            choice.delta.content.filter(|text| !text.is_empty()),
            choice.finish_reason,
        ),
        None => (None, None),
    };
    Ok(Event::Chunk(Chunk {
        content,
        finish_reason,
        usage: wire.usage.map(|usage| Usage {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
        }),
    }))
}

/// Reads events from a response body, one at a time.
pub(super) struct EventReader<R> {
    reader: R,
    line: String,
}

impl<R: BufRead> EventReader<R> {
    pub(super) fn new(reader: R) -> Self {
        Self {
            reader,
            line: String::new(),
        }
    }

    /// The next event, or `None` when the stream ends without `[DONE]`.
    /// Fields other than `data:` and comment lines are skipped; the `data:`
    /// lines of one event are joined with newlines, as the SSE format says.
    pub(super) fn next_event(&mut self) -> Result<Option<Event>, StreamError> {
        let mut data: Option<String> = None;
        loop {
            self.line.clear();
            // Through `&mut R`, so the cap applies to this line only and the
            // reader stays ours.
            let read = Read::take(&mut self.reader, MAX_LINE_BYTES)
                .read_line(&mut self.line)
                .map_err(StreamError::Io)?;
            if read == 0 {
                return match data {
                    Some(data) => parse_data(&data).map(Some),
                    None => Ok(None),
                };
            }
            if read as u64 == MAX_LINE_BYTES && !self.line.ends_with('\n') {
                return Err(StreamError::Malformed(format!(
                    "a line longer than {MAX_LINE_BYTES} bytes"
                )));
            }
            let line = self.line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                if let Some(data) = data.take() {
                    return parse_data(&data).map(Some);
                }
                continue;
            }
            if let Some(value) = line.strip_prefix("data:") {
                let value = value.strip_prefix(' ').unwrap_or(value);
                match data.as_mut() {
                    Some(data) => {
                        data.push('\n');
                        data.push_str(value);
                    }
                    None => data = Some(value.to_string()),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_data, Chunk, Event, EventReader, StreamError, Usage};

    /// The frames kapsl-http's `chat_completion_chunk`,
    /// `chat_completion_usage_chunk` and `finish` write for a two-token
    /// reply with `include_usage`, ending with `[DONE]`.
    const STREAM: &str = concat!(
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"qwen\",",
        "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"qwen\",",
        "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"qwen\",",
        "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"qwen\",",
        "\"choices\":[{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"qwen\",",
        "\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2,\"total_tokens\":11}}\n\n",
        "data: [DONE]\n\n",
    );

    fn events(stream: &str) -> Vec<Event> {
        let mut reader = EventReader::new(stream.as_bytes());
        let mut out = Vec::new();
        while let Some(event) = reader.next_event().expect("stream should parse") {
            out.push(event);
        }
        out
    }

    fn content(text: &str) -> Event {
        Event::Chunk(Chunk {
            content: Some(text.to_string()),
            ..Chunk::default()
        })
    }

    #[test]
    fn a_runtime_stream_yields_text_finish_usage_and_done() {
        assert_eq!(
            events(STREAM),
            vec![
                Event::Chunk(Chunk::default()),
                content("Hel"),
                content("lo"),
                Event::Chunk(Chunk {
                    finish_reason: Some("stop".to_string()),
                    ..Chunk::default()
                }),
                Event::Chunk(Chunk {
                    usage: Some(Usage {
                        prompt_tokens: 9,
                        completion_tokens: 2
                    }),
                    ..Chunk::default()
                }),
                Event::Done,
            ]
        );
    }

    #[test]
    fn crlf_comments_and_other_fields_are_skipped() {
        let stream = ": keep-alive\r\nevent: message\r\nid: 7\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\r\n\r\ndata: [DONE]\r\n\r\n";
        assert_eq!(events(stream), vec![content("hi"), Event::Done]);
    }

    #[test]
    fn several_events_in_one_read_come_out_one_by_one() {
        let stream = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}

data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}

data: [DONE]

";
        assert_eq!(
            events(stream),
            vec![content("a"), content("b"), Event::Done]
        );
    }

    #[test]
    fn data_lines_of_one_event_are_joined() {
        let stream = "data: {\"choices\":\ndata: [{\"delta\":{\"content\":\"x\"}}]}\n\n";
        assert_eq!(events(stream), vec![content("x")]);
    }

    #[test]
    fn a_stream_cut_after_the_last_event_still_returns_it() {
        let stream = "data: {\"choices\":[{\"delta\":{\"content\":\"tail\"}}]}";
        assert_eq!(events(stream), vec![content("tail")]);
        assert!(events("").is_empty());
    }

    #[test]
    fn an_in_band_error_carries_the_server_message() {
        let data = r#"{"error":{"message":"model unloaded","type":"server_error","param":null,"code":null}}"#;
        match parse_data(data) {
            Err(StreamError::Server(message)) => assert_eq!(message, "model unloaded"),
            other => panic!("expected a server error, got {other:?}"),
        }
    }

    #[test]
    fn a_non_json_event_is_malformed() {
        assert!(matches!(
            parse_data("not json"),
            Err(StreamError::Malformed(_))
        ));
    }
}
