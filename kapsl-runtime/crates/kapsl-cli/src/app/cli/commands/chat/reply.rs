//! Printing a streamed reply as it arrives.
//!
//! A blocking read of the response body cannot be interrupted, so the body
//! is read on a thread of its own and each event is handed over a channel.
//! The printing side waits on the channel in short steps and checks the stop
//! flag in between, so Ctrl+C returns to the prompt at once.

use super::sse::{Event, EventReader, StreamError, Usage};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long the printing side waits for an event before looking at the stop
/// flag again.
const STOP_POLL: Duration = Duration::from_millis(50);

/// One read from the stream: an event, the end of the stream (`None`), or
/// the error that ended it.
pub(super) type Delivery = Result<Option<Event>, StreamError>;

/// Reads `events` on a new thread and hands each one over. The thread ends
/// after the end of the stream or an error, or after an event once `stop` is
/// set; dropping the reader then closes the connection, and the runtime
/// cancels the generation. Until the first event arrives the thread can only
/// wait, so the runtime keeps working until then.
pub(super) fn spawn_reader<R>(
    mut events: EventReader<R>,
    stop: Arc<AtomicBool>,
) -> std::io::Result<Receiver<Delivery>>
where
    R: BufRead + Send + 'static,
{
    let (sender, receiver) = mpsc::channel();
    std::thread::Builder::new()
        .name("kapsl-chat-reader".to_string())
        .spawn(move || loop {
            let delivery = events.next_event();
            let last = !matches!(delivery, Ok(Some(Event::Chunk(_))));
            if sender.send(delivery).is_err() || last || stop.load(Ordering::SeqCst) {
                return;
            }
        })?;
    Ok(receiver)
}

/// How a reply ended.
#[derive(Debug, Default)]
pub(super) enum Ending {
    /// The runtime finished it with `[DONE]`.
    #[default]
    Done,
    /// The person stopped it with Ctrl+C.
    Stopped,
    /// The stream failed, or ended before `[DONE]`
    /// ([`StreamError::CutOff`]).
    Failed(StreamError),
}

/// A reply as far as it was printed.
#[derive(Debug, Default)]
pub(super) struct Reply {
    /// The text printed, also when the reply was stopped or failed.
    pub(super) text: String,
    pub(super) usage: Option<Usage>,
    pub(super) finish_reason: Option<String>,
    pub(super) ending: Ending,
    /// From sending the request to the first text.
    pub(super) first_text_after: Option<Duration>,
    /// From the first text to the end.
    pub(super) generating_for: Duration,
}

/// Writes each text delta to `out` as it arrives, until `[DONE]`, until
/// `stop` is set, or until the stream fails. A stream that ends before
/// `[DONE]` is [`StreamError::CutOff`], not a complete reply. Whatever the
/// ending, the text printed so far stays on the screen and in the reply.
pub(super) fn stream_reply<W: Write>(
    deliveries: &Receiver<Delivery>,
    out: &mut W,
    stop: &AtomicBool,
    sent_at: Instant,
) -> Reply {
    let mut reply = Reply::default();
    let mut first_text_at: Option<Instant> = None;
    reply.ending = loop {
        if stop.load(Ordering::SeqCst) {
            break Ending::Stopped;
        }
        let chunk = match deliveries.recv_timeout(STOP_POLL) {
            Err(RecvTimeoutError::Timeout) => continue,
            Ok(Ok(Some(Event::Chunk(chunk)))) => chunk,
            Ok(Ok(Some(Event::Done))) => break Ending::Done,
            Ok(Ok(None)) | Err(RecvTimeoutError::Disconnected) => {
                break Ending::Failed(StreamError::CutOff)
            }
            Ok(Err(error)) => break Ending::Failed(error),
        };
        if let Some(text) = chunk.content {
            let now = Instant::now();
            first_text_at.get_or_insert(now);
            reply.first_text_after.get_or_insert(now - sent_at);
            if let Err(error) = out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
                break Ending::Failed(StreamError::Io(error));
            }
            reply.text.push_str(&text);
        }
        if chunk.finish_reason.is_some() {
            reply.finish_reason = chunk.finish_reason;
        }
        if chunk.usage.is_some() {
            reply.usage = chunk.usage;
        }
    };
    if let Some(started) = first_text_at {
        reply.generating_for = started.elapsed();
    }
    reply
}

/// The line shown after a reply on a terminal: tokens and speed when the
/// runtime reported usage, why it ended when that was not a normal stop.
pub(super) fn summary_line(reply: &Reply) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(usage) = reply.usage {
        parts.push(format!("{} tokens", usage.completion_tokens));
        let seconds = reply.generating_for.as_secs_f64();
        // A rate over one token or a few milliseconds says nothing.
        if usage.completion_tokens > 1 && seconds >= 0.05 {
            let per_second = (usage.completion_tokens - 1) as f64 / seconds;
            parts.push(format!("{per_second:.1} tok/s"));
        }
    }
    if let Some(after) = reply.first_text_after {
        parts.push(format!("first token {:.2} s", after.as_secs_f64()));
    }
    match reply.ending {
        Ending::Stopped => parts.push("stopped".to_string()),
        Ending::Done if reply.finish_reason.as_deref() == Some("length") => {
            parts.push("cut off at the token limit".to_string())
        }
        _ => {}
    }
    (!parts.is_empty()).then(|| parts.join(" · "))
}

#[cfg(test)]
mod tests {
    use super::{spawn_reader, stream_reply, summary_line, Delivery, Ending, Reply};
    use crate::app::cli::commands::chat::sse::{EventReader, StreamError, Usage};
    use std::io::Cursor;
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    fn delta(text: &str) -> String {
        format!("data: {{\"choices\":[{{\"delta\":{{\"content\":{text:?}}}}}]}}\n\n")
    }

    /// Streams `body` through the reader thread and prints it into a buffer.
    fn print(body: String) -> (Reply, String) {
        let stop = Arc::new(AtomicBool::new(false));
        let deliveries = spawn_reader(
            EventReader::new(Cursor::new(body.into_bytes())),
            stop.clone(),
        )
        .expect("reader thread starts");
        let mut out = Vec::new();
        let reply = stream_reply(&deliveries, &mut out, &stop, Instant::now());
        (reply, String::from_utf8(out).expect("utf-8 output"))
    }

    #[test]
    fn text_is_printed_as_it_arrives_and_usage_is_kept() {
        let body = format!(
            "{}{}data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
             data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":5,\"completion_tokens\":2}}}}\n\n\
             data: [DONE]\n\n",
            delta("Hel"),
            delta("lo")
        );
        let (reply, printed) = print(body);
        assert!(matches!(reply.ending, Ending::Done));
        assert_eq!(printed, "Hello");
        assert_eq!(reply.text, "Hello");
        assert_eq!(reply.finish_reason.as_deref(), Some("stop"));
        assert_eq!(
            reply.usage,
            Some(Usage {
                prompt_tokens: 5,
                completion_tokens: 2
            })
        );
        assert!(reply.first_text_after.is_some());
    }

    #[test]
    fn a_stop_returns_at_once_even_while_the_stream_is_silent() {
        // The sender stays alive and never sends: a runtime still working on
        // its first token.
        let (_sender, deliveries) = mpsc::channel::<Delivery>();
        let started = Instant::now();
        let reply = stream_reply(
            &deliveries,
            &mut Vec::new(),
            &AtomicBool::new(true),
            Instant::now(),
        );
        assert!(matches!(reply.ending, Ending::Stopped));
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn the_reader_thread_stops_after_the_event_it_was_reading() {
        let body = format!("{}{}{}", delta("one"), delta("two"), delta("three"));
        let deliveries = spawn_reader(
            EventReader::new(Cursor::new(body.into_bytes())),
            Arc::new(AtomicBool::new(true)),
        )
        .expect("reader thread starts");
        assert_eq!(deliveries.iter().count(), 1);
    }

    #[test]
    fn a_stream_that_ends_before_done_is_cut_off_with_its_text_kept() {
        let (reply, printed) = print(delta("partial"));
        assert!(matches!(reply.ending, Ending::Failed(StreamError::CutOff)));
        assert_eq!(printed, "partial");
        assert_eq!(reply.text, "partial");
    }

    #[test]
    fn an_error_part_way_keeps_the_printed_text_and_reports_the_message() {
        let body = format!(
            "{}data: {{\"error\":{{\"message\":\"model unloaded\"}}}}\n\n",
            delta("partial")
        );
        let (reply, printed) = print(body);
        assert!(
            matches!(reply.ending, Ending::Failed(StreamError::Server(ref m)) if m == "model unloaded")
        );
        assert_eq!(printed, "partial");
    }

    #[test]
    fn the_summary_names_tokens_speed_latency_and_how_it_ended() {
        let reply = Reply {
            usage: Some(Usage {
                prompt_tokens: 9,
                completion_tokens: 41,
            }),
            first_text_after: Some(Duration::from_millis(250)),
            generating_for: Duration::from_secs(2),
            finish_reason: Some("length".to_string()),
            ..Reply::default()
        };
        assert_eq!(
            summary_line(&reply).as_deref(),
            Some("41 tokens · 20.0 tok/s · first token 0.25 s · cut off at the token limit")
        );
        let stopped = Reply {
            ending: Ending::Stopped,
            ..Reply::default()
        };
        assert_eq!(summary_line(&stopped).as_deref(), Some("stopped"));
        assert_eq!(summary_line(&Reply::default()), None);
    }
}
