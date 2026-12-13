//! One `kapsl-managed-v1` connection, seen from the engine.
//!
//! Commands go to the adapter on its standard input and answers come back on
//! its standard output, one JSON frame per line. Many commands can be pending
//! at once: an answer repeats the id of its command, and a reader thread
//! hands each answer to the caller that waits for it.
//!
//! The channel trusts nothing it reads. An answer for another owner, for a
//! command that is not pending or of the wrong kind, and a stream that skips
//! a sequence number, all close the channel: every pending and every later
//! command fails. Whoever supervises the adapter process then replaces it.

use kapsl_managed_abi::{
    read_frame, write_frame, AdapterMessage, Command, Envelope, Failure, InstanceIdentity, Method,
    Output, Response, StreamProgress,
};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::fmt;
use std::io::{self, BufReader, Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, RecvTimeoutError, SyncSender};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

/// Why a command did not get its answer.
#[derive(Clone, Debug)]
pub(crate) enum ChannelError {
    /// The command was not sent: the protocol does not allow it.
    Invalid(String),
    /// The adapter answered with a failure.
    Failed(Failure),
    /// No answer came within the deadline. The adapter may still be working
    /// on the command.
    TimedOut { method: Method, deadline: Duration },
    /// The adapter exited or broke the protocol. Nothing more can be sent.
    Closed(String),
}

impl fmt::Display for ChannelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(formatter, "invalid adapter command: {reason}"),
            Self::Failed(failure) => write!(
                formatter,
                "the adapter answered {}: {}",
                wire_name(&failure.code),
                failure.message
            ),
            Self::TimedOut { method, deadline } => write!(
                formatter,
                "the adapter did not answer {} within {deadline:?}",
                wire_name(method)
            ),
            Self::Closed(reason) => write!(formatter, "the adapter connection is closed: {reason}"),
        }
    }
}

/// The name a protocol value has on the wire, for messages.
fn wire_name(value: &impl serde::Serialize) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(name)) => name,
        _ => "?".to_string(),
    }
}

/// One event of a stream, in the order the adapter sent them.
#[derive(Debug)]
pub(crate) enum StreamEvent {
    Chunk(Output),
    /// The last event of a stream. `Some` when the stream failed.
    End(Option<ChannelError>),
}

/// A command the adapter has not answered completely.
enum Pending {
    Call {
        command: Command,
        reply: SyncSender<Result<Response, ChannelError>>,
    },
    Stream {
        command: Command,
        progress: StreamProgress,
        events: UnboundedSender<StreamEvent>,
    },
    /// The caller stopped waiting. The answer is read and dropped.
    Abandoned,
}

#[derive(Default)]
struct State {
    pending: HashMap<u64, Pending>,
    /// Why the channel closed. Set once.
    closed: Option<String>,
}

struct Shared {
    owner: InstanceIdentity,
    state: Mutex<State>,
}

impl Shared {
    /// Hand one answer to the caller that waits for it. An error is a
    /// protocol violation, which closes the channel.
    fn deliver(&self, message: AdapterMessage) -> Result<(), String> {
        if message.owner != self.owner {
            return Err("the adapter answered for another process, model or replica".to_string());
        }
        let id = message.id;
        let mut state = self.state.lock();
        match state.pending.get_mut(&id) {
            None => Err(format!(
                "the adapter answered command {id}, which is not pending"
            )),
            Some(Pending::Abandoned) => {
                state.pending.remove(&id);
                Ok(())
            }
            Some(Pending::Call { command, .. }) => {
                message.body.validate_for(command).map_err(|reason| {
                    format!(
                        "the adapter's answer to {} is not valid: {reason}",
                        wire_name(&command.method())
                    )
                })?;
                if let Some(Pending::Call { reply, .. }) = state.pending.remove(&id) {
                    let answer = match message.body {
                        Response::Error { error } => Err(ChannelError::Failed(error)),
                        response => Ok(response),
                    };
                    // The caller holds the only receiver and takes one value.
                    let _ = reply.try_send(answer);
                }
                Ok(())
            }
            Some(Pending::Stream {
                command,
                progress,
                events,
            }) => {
                progress
                    .accept(command, &message.body)
                    .map_err(|reason| format!("the adapter's stream is not valid: {reason}"))?;
                let event = match message.body {
                    Response::StreamChunk { output, .. } => StreamEvent::Chunk(output),
                    Response::StreamEnd { error, .. } => {
                        StreamEvent::End(error.map(ChannelError::Failed))
                    }
                    Response::Error { error } => {
                        StreamEvent::End(Some(ChannelError::Failed(error)))
                    }
                    _ => return Err("the adapter's stream changed its kind".to_string()),
                };
                // A consumer that went away still has its stream checked to
                // the end; its events are dropped.
                let _ = events.send(event);
                if progress.finished() {
                    state.pending.remove(&id);
                }
                Ok(())
            }
        }
    }

    /// Close the channel and fail every pending command. The first reason
    /// stays.
    fn close(&self, reason: String) {
        let (reason, pending) = {
            let mut state = self.state.lock();
            let reason = state.closed.get_or_insert(reason).clone();
            (reason, std::mem::take(&mut state.pending))
        };
        for entry in pending.into_values() {
            let closed = ChannelError::Closed(reason.clone());
            match entry {
                Pending::Call { reply, .. } => {
                    let _ = reply.try_send(Err(closed));
                }
                Pending::Stream { events, .. } => {
                    let _ = events.send(StreamEvent::End(Some(closed)));
                }
                Pending::Abandoned => {}
            }
        }
    }
}

fn read_answers(shared: &Shared, reader: impl Read) {
    let mut reader = BufReader::new(reader);
    let reason = loop {
        match read_frame::<Response>(&mut reader) {
            Ok(Some(message)) => {
                if let Err(violation) = shared.deliver(message) {
                    break violation;
                }
            }
            Ok(None) => break "the adapter closed its output".to_string(),
            Err(error) => break format!("the adapter sent a frame that cannot be read: {error}"),
        }
    };
    shared.close(reason);
    // Returning drops the reader: an adapter that keeps writing gets a
    // broken pipe instead of filling a pipe nobody reads.
}

/// The connection to one adapter process.
pub(crate) struct ManagedChannel {
    shared: Arc<Shared>,
    writer: Mutex<Box<dyn Write + Send>>,
    next_id: AtomicU64,
}

impl ManagedChannel {
    /// Connect to an adapter: `answers` is its standard output and `commands`
    /// its standard input. Every message carries `owner`.
    pub(crate) fn start(
        owner: InstanceIdentity,
        answers: impl Read + Send + 'static,
        commands: impl Write + Send + 'static,
    ) -> io::Result<Self> {
        owner
            .validate()
            .map_err(|reason| io::Error::new(io::ErrorKind::InvalidInput, reason))?;
        let name = format!("kapsl-adapter-{}-{}", owner.model_id, owner.replica_id);
        let shared = Arc::new(Shared {
            owner,
            state: Mutex::new(State::default()),
        });
        let reader_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name(name)
            .spawn(move || read_answers(&reader_shared, answers))?;
        Ok(Self {
            shared,
            writer: Mutex::new(Box::new(commands)),
            next_id: AtomicU64::new(1),
        })
    }

    pub(crate) fn owner(&self) -> &InstanceIdentity {
        &self.shared.owner
    }

    /// Why the channel is closed, if it is.
    pub(crate) fn closed_reason(&self) -> Option<String> {
        self.shared.state.lock().closed.clone()
    }

    /// Send a command and wait for its one answer.
    ///
    /// After [`ChannelError::TimedOut`] the adapter may still run the
    /// command; its late answer is read and dropped.
    pub(crate) fn call(
        &self,
        command: Command,
        deadline: Duration,
    ) -> Result<Response, ChannelError> {
        if matches!(command, Command::InferStream { .. }) {
            return Err(ChannelError::Invalid(
                "a stream has many answers; open it with `stream`".to_string(),
            ));
        }
        let method = command.method();
        let (reply, answer) = sync_channel(1);
        let id = self.send(command, |command| Pending::Call { command, reply })?;
        match answer.recv_timeout(deadline) {
            Ok(answer) => answer,
            Err(RecvTimeoutError::Timeout) => {
                let mut state = self.shared.state.lock();
                if let Some(entry) = state.pending.get_mut(&id) {
                    *entry = Pending::Abandoned;
                    return Err(ChannelError::TimedOut { method, deadline });
                }
                drop(state);
                // The answer arrived between the deadline and the lock.
                answer
                    .try_recv()
                    .unwrap_or(Err(ChannelError::TimedOut { method, deadline }))
            }
            Err(RecvTimeoutError::Disconnected) => Err(self.closed()),
        }
    }

    /// Send an `infer_stream` command. Its events arrive in order and end
    /// with one [`StreamEvent::End`].
    ///
    /// The events are not bounded: a consumer that reads slowly must not
    /// hold up the answers to the other commands on this connection.
    pub(crate) fn stream(
        &self,
        command: Command,
    ) -> Result<UnboundedReceiver<StreamEvent>, ChannelError> {
        if !matches!(command, Command::InferStream { .. }) {
            return Err(ChannelError::Invalid(
                "only `infer_stream` opens a stream".to_string(),
            ));
        }
        let (events, receiver) = unbounded_channel();
        self.send(command, |command| Pending::Stream {
            command,
            progress: StreamProgress::default(),
            events,
        })?;
        Ok(receiver)
    }

    fn closed(&self) -> ChannelError {
        ChannelError::Closed(
            self.closed_reason()
                .unwrap_or_else(|| "the connection was dropped".to_string()),
        )
    }

    /// Write one command. It is registered as pending before its bytes go
    /// out, because the answer can come at once.
    fn send(
        &self,
        command: Command,
        pending: impl FnOnce(Command) -> Pending,
    ) -> Result<u64, ChannelError> {
        command.validate().map_err(ChannelError::Invalid)?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let message = Envelope::new(self.shared.owner.clone(), id, command);
        let mut frame = Vec::new();
        write_frame(&mut frame, &message)
            .map_err(|error| ChannelError::Invalid(error.to_string()))?;
        {
            let mut state = self.shared.state.lock();
            if let Some(reason) = &state.closed {
                return Err(ChannelError::Closed(reason.clone()));
            }
            state.pending.insert(id, pending(message.body));
        }
        let mut writer = self.writer.lock();
        let written = writer.write_all(&frame).and_then(|()| writer.flush());
        drop(writer);
        if let Err(error) = written {
            self.shared
                .close(format!("writing to the adapter failed: {error}"));
            return Err(self.closed());
        }
        Ok(id)
    }
}

#[cfg(test)]
mod tests;
