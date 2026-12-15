//! One `kapsl-managed-v1` connection, seen from the engine.
//!
//! Commands go to the adapter on its standard input and answers come back on
//! its standard output, one JSON frame per line. Many commands can be pending
//! at once: an answer repeats the id of its command, and a reader thread
//! hands each answer to the caller that waits for it. A writer thread sends
//! the commands, so no caller ever waits on the adapter's pipe.
//!
//! The channel trusts nothing it reads. An answer for another owner, for a
//! command that is not pending or of the wrong kind, and a stream that skips
//! a sequence number, all close the channel: every pending and every later
//! command fails. Whoever supervises the adapter process then replaces it.
//!
//! A command can carry a [`Hold`]: what the engine keeps for the request
//! while the adapter works on it, such as its admitted memory. The channel
//! drops the hold when the adapter has answered the command completely, or
//! when the channel closes, and not when the caller stops waiting.

use super::device_numbers::DeviceNumbers;
use kapsl_managed_abi::{
    read_frame, write_frame, AdapterMessage, Command, Envelope, Failure, InstanceIdentity, Method,
    Output, Response, StreamProgress,
};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::fmt;
use std::io::{self, BufReader, Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;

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

type Answer = Result<Response, ChannelError>;

/// What a command keeps until the adapter has answered it completely.
pub(crate) type Hold = Box<dyn Send>;

/// Where the answer to a command goes.
enum Reply {
    Blocking(SyncSender<Answer>),
    Async(oneshot::Sender<Answer>),
}

impl Reply {
    /// A caller that stopped waiting has dropped its end: the answer is
    /// dropped with it.
    fn send(self, answer: Answer) {
        match self {
            Self::Blocking(reply) => {
                let _ = reply.try_send(answer);
            }
            Self::Async(reply) => {
                let _ = reply.send(answer);
            }
        }
    }
}

/// A command the adapter has not answered completely.
enum Pending {
    Call {
        command: Command,
        reply: Reply,
        hold: Option<Hold>,
    },
    Stream {
        command: Command,
        progress: StreamProgress,
        events: UnboundedSender<StreamEvent>,
        hold: Option<Hold>,
    },
}

#[derive(Default)]
struct State {
    pending: HashMap<u64, Pending>,
    /// Why the channel closed. Set once.
    closed: Option<String>,
}

struct Shared {
    owner: InstanceIdentity,
    /// Every message is converted, so both sides only see their own ids.
    devices: DeviceNumbers,
    state: Mutex<State>,
}

impl Shared {
    /// Hand one answer to the caller that waits for it. An error is a
    /// protocol violation, which closes the channel.
    fn deliver(&self, mut message: AdapterMessage) -> Result<(), String> {
        if message.owner != self.owner {
            return Err("the adapter answered for another process, model or replica".to_string());
        }
        self.devices.to_engine(&mut message.body)?;
        let id = message.id;
        let mut state = self.state.lock();
        // A command that is answered completely leaves the table here. Its
        // hold is dropped after the lock is released.
        let answered = match state.pending.get_mut(&id) {
            None => {
                return Err(format!(
                    "the adapter answered command {id}, which is not pending"
                ))
            }
            Some(Pending::Call { command, .. }) => {
                message.body.validate_for(command).map_err(|reason| {
                    format!(
                        "the adapter's answer to {} is not valid: {reason}",
                        wire_name(&command.method())
                    )
                })?;
                state.pending.remove(&id)
            }
            Some(Pending::Stream {
                command,
                progress,
                events,
                ..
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
                if !progress.finished() {
                    let _ = events.send(event);
                    return Ok(());
                }
                let ended = state.pending.remove(&id);
                drop(state);
                if let Some(Pending::Stream { events, hold, .. }) = ended {
                    drop(hold);
                    let _ = events.send(event);
                }
                return Ok(());
            }
        };
        drop(state);
        // The hold goes first: a caller that has its answer finds what the
        // request held already released.
        if let Some(Pending::Call { reply, hold, .. }) = answered {
            drop(hold);
            reply.send(match message.body {
                Response::Error { error } => Err(ChannelError::Failed(error)),
                response => Ok(response),
            });
        }
        Ok(())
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
                Pending::Call { reply, hold, .. } => {
                    drop(hold);
                    reply.send(Err(closed));
                }
                Pending::Stream { events, hold, .. } => {
                    drop(hold);
                    let _ = events.send(StreamEvent::End(Some(closed)));
                }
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

fn write_commands(shared: &Shared, frames: Receiver<Vec<u8>>, mut writer: impl Write) {
    for frame in frames {
        if let Err(error) = writer.write_all(&frame).and_then(|()| writer.flush()) {
            shared.close(format!("writing to the adapter failed: {error}"));
            return;
        }
    }
    // The channel was dropped. Returning drops the writer, which closes the
    // adapter's input: the adapter's signal that the engine is done with it.
}

/// A command that was sent and whose one answer a thread can wait for.
pub(crate) struct Call<'a> {
    channel: &'a ManagedChannel,
    method: Method,
    answer: Receiver<Answer>,
}

impl Call<'_> {
    /// Wait up to `timeout` for the answer. `None` means it has not come
    /// yet; the caller may wait again.
    pub(crate) fn wait(&self, timeout: Duration) -> Option<Answer> {
        match self.answer.recv_timeout(timeout) {
            Ok(answer) => Some(answer),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => Some(Err(self.channel.closed())),
        }
    }

    /// The error of a caller that stops waiting after `deadline`. The
    /// adapter may still work on the command; its late answer is read and
    /// dropped.
    pub(crate) fn timed_out(&self, deadline: Duration) -> ChannelError {
        ChannelError::TimedOut {
            method: self.method,
            deadline,
        }
    }
}

/// The connection to one adapter process.
pub(crate) struct ManagedChannel {
    shared: Arc<Shared>,
    frames: Sender<Vec<u8>>,
    next_id: AtomicU64,
}

impl ManagedChannel {
    /// Connect to an adapter: `answers` is its standard output and `commands`
    /// its standard input. Every message carries `owner`. `devices` says how
    /// the adapter numbers its devices.
    pub(crate) fn start(
        owner: InstanceIdentity,
        answers: impl Read + Send + 'static,
        commands: impl Write + Send + 'static,
        devices: DeviceNumbers,
    ) -> io::Result<Self> {
        owner
            .validate()
            .map_err(|reason| io::Error::new(io::ErrorKind::InvalidInput, reason))?;
        let name = format!("kapsl-adapter-{}-{}", owner.model_id, owner.replica_id);
        let shared = Arc::new(Shared {
            owner,
            devices,
            state: Mutex::new(State::default()),
        });
        let reader_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name(format!("{name}-out"))
            .spawn(move || read_answers(&reader_shared, answers))?;
        let (frames, queued) = channel();
        let writer_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name(format!("{name}-in"))
            .spawn(move || write_commands(&writer_shared, queued, commands))?;
        Ok(Self {
            shared,
            frames,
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

    /// Send a command that has one answer and return without waiting for it.
    pub(crate) fn begin(
        &self,
        command: Command,
        hold: Option<Hold>,
    ) -> Result<Call<'_>, ChannelError> {
        let method = single_answer(&command)?;
        let (reply, answer) = sync_channel(1);
        self.send(command, |command| Pending::Call {
            command,
            reply: Reply::Blocking(reply),
            hold,
        })?;
        Ok(Call {
            channel: self,
            method,
            answer,
        })
    }

    /// Send a command and wait for its one answer. Blocks the thread.
    ///
    /// After [`ChannelError::TimedOut`] the adapter may still run the
    /// command; its late answer is read and dropped.
    pub(crate) fn call(
        &self,
        command: Command,
        deadline: Duration,
    ) -> Result<Response, ChannelError> {
        let call = self.begin(command, None)?;
        call.wait(deadline)
            .unwrap_or_else(|| Err(call.timed_out(deadline)))
    }

    /// Send a command and wait for its one answer without blocking the
    /// thread. Dropping the future stops the wait, not the command.
    pub(crate) async fn call_async(
        &self,
        command: Command,
        deadline: Duration,
        hold: Option<Hold>,
    ) -> Result<Response, ChannelError> {
        let method = single_answer(&command)?;
        let (reply, answer) = oneshot::channel();
        self.send(command, |command| Pending::Call {
            command,
            reply: Reply::Async(reply),
            hold,
        })?;
        match tokio::time::timeout(deadline, answer).await {
            Ok(Ok(answer)) => answer,
            Ok(Err(_)) => Err(self.closed()),
            Err(_) => Err(ChannelError::TimedOut { method, deadline }),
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
        hold: Option<Hold>,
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
            hold,
        })?;
        Ok(receiver)
    }

    fn closed(&self) -> ChannelError {
        ChannelError::Closed(
            self.closed_reason()
                .unwrap_or_else(|| "the connection was dropped".to_string()),
        )
    }

    /// Queue one command for the writer. It is registered as pending first,
    /// because the answer can come at once.
    fn send(
        &self,
        mut command: Command,
        pending: impl FnOnce(Command) -> Pending,
    ) -> Result<u64, ChannelError> {
        self.shared
            .devices
            .to_adapter(&mut command)
            .map_err(ChannelError::Invalid)?;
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
        if self.frames.send(frame).is_err() {
            // The writer stops only after a write failed, and it closed the
            // channel then.
            self.shared
                .close("the adapter's input is closed".to_string());
            return Err(self.closed());
        }
        Ok(id)
    }
}

/// The method of a command with one answer. A stream has many.
fn single_answer(command: &Command) -> Result<Method, ChannelError> {
    if matches!(command, Command::InferStream { .. }) {
        return Err(ChannelError::Invalid(
            "a stream has many answers; open it with `stream`".to_string(),
        ));
    }
    Ok(command.method())
}

#[cfg(test)]
mod tests;
