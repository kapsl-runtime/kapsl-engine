//! Bounded decoding of a server-sent event stream from the upstream
//! body.

use crate::runtime::managed::bridge::{
    check_stream_control, next_body_chunk, spawn_terminal_body_drain, ManagedVllmBridgeError,
    ManagedVllmSseStream,
};
use hyper::body::Bytes;
use hyper::Body;
use kapsl_engine_api::CancellationToken;
use std::time::Duration;
use tokio::time::Instant;

struct SseDecodeState {
    body: Body,
    buffer: Vec<u8>,
    pending_chunk: Option<Bytes>,
    limit: usize,
    total_deadline: Instant,
    idle_body: Duration,
    cancellation: Option<CancellationToken>,
    eof: bool,
}

pub(super) fn decode_sse_body(
    body: Body,
    limit: usize,
    total_deadline: Instant,
    idle_body: Duration,
    cancellation: Option<CancellationToken>,
) -> ManagedVllmSseStream {
    let state = SseDecodeState {
        body,
        buffer: Vec::new(),
        pending_chunk: None,
        limit,
        total_deadline,
        idle_body,
        cancellation,
        eof: false,
    };
    Box::pin(futures::stream::try_unfold(state, |mut state| async move {
        loop {
            // A single Hyper chunk may already contain many complete events.
            // Re-check request control before touching that buffered data so a
            // cancelled or expired stream cannot continue yielding solely
            // because it does not need another upstream body poll yet.
            check_stream_control(state.total_deadline, state.cancellation.as_ref())?;

            if let Some(raw_event) = take_complete_event(&mut state.buffer) {
                if let Some(data) = event_data(&raw_event) {
                    if data == b"[DONE]" {
                        // The translated compatibility stream completes as
                        // soon as vLLM emits its terminal event. Keep draining
                        // the already-bounded Hyper body in a lightweight
                        // Tokio task so an HTTP/1 connection is returned to
                        // the shared pool even when EOF is a later poll. The
                        // task owns no handoff buffer and remains subject to
                        // the body deadlines. Once the terminal event has
                        // been delivered, normal downstream stream teardown
                        // cancels the request token too; that cancellation
                        // must not abort the connection-reuse drain.
                        let body = std::mem::replace(&mut state.body, Body::empty());
                        spawn_terminal_body_drain(body, state.total_deadline, state.idle_body);
                        state.buffer.clear();
                        state.pending_chunk = None;
                        state.eof = true;
                    }
                    return Ok(Some((data, state)));
                }
                continue;
            }

            if state.eof {
                if state.buffer.is_empty() {
                    return Ok(None);
                }
                let final_event = std::mem::take(&mut state.buffer);
                return Ok(event_data(&final_event).map(|data| (data, state)));
            }

            // A transport chunk can contain any number of SSE events. Feed it
            // into the bounded pending-event buffer incrementally so a large
            // chunk of individually small events is not mistaken for one
            // oversized event. `Bytes::split_to` retains the unconsumed tail
            // without copying it into the decoder buffer.
            if let Some(mut chunk) = state.pending_chunk.take() {
                let remaining = state.limit.saturating_sub(state.buffer.len());
                if remaining == 0 {
                    return Err(ManagedVllmBridgeError::SseBufferExceeded { limit: state.limit });
                }
                let take = remaining.min(chunk.len());
                let prefix = chunk.split_to(take);
                state.buffer.extend_from_slice(&prefix);
                if !chunk.is_empty() {
                    state.pending_chunk = Some(chunk);
                }
                continue;
            }

            match next_body_chunk(
                &mut state.body,
                state.total_deadline,
                state.idle_body,
                state.cancellation.as_ref(),
            )
            .await?
            {
                Some(chunk) => state.pending_chunk = Some(chunk),
                None => state.eof = true,
            }
        }
    }))
}

/// Remove one complete SSE event. Both LF and CRLF line endings are accepted,
/// including a mixed `\n\r\n` event boundary.
fn take_complete_event(buffer: &mut Vec<u8>) -> Option<Vec<u8>> {
    let (event_end, consumed) = (0..buffer.len()).find_map(|index| {
        if buffer[index] != b'\n' {
            return None;
        }
        if buffer.get(index + 1) == Some(&b'\n') {
            return Some((index, index + 2));
        }
        if buffer.get(index + 1) == Some(&b'\r') && buffer.get(index + 2) == Some(&b'\n') {
            return Some((index, index + 3));
        }
        None
    })?;
    let mut event = buffer.drain(..consumed).collect::<Vec<_>>();
    event.truncate(event_end);
    Some(event)
}

/// Extract and join the data fields from an SSE event. Per the SSE format, one
/// optional ASCII space after `data:` is removed and multiple fields are joined
/// with a newline.
fn event_data(event: &[u8]) -> Option<Vec<u8>> {
    let mut data = Vec::new();
    let mut saw_data = false;
    for raw_line in event.split(|byte| *byte == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.first() == Some(&b':') {
            continue;
        }
        let (field, value) = match line.iter().position(|byte| *byte == b':') {
            Some(colon) => (&line[..colon], &line[colon + 1..]),
            None => (line, &[][..]),
        };
        if field != b"data" {
            continue;
        }
        if saw_data {
            data.push(b'\n');
        }
        let value = value.strip_prefix(b" ").unwrap_or(value);
        data.extend_from_slice(value);
        saw_data = true;
    }
    saw_data.then_some(data)
}
