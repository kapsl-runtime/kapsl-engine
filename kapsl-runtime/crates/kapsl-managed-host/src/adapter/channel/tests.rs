//! The channel against a scripted adapter at the other end of two pipes.

use super::*;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineMetrics, InferenceRequest, MemoryAllocationClass, MemoryDomain,
    MemoryReport, TensorDtype,
};
use kapsl_managed_abi::{Admission, ErrorCode, HostMessage, Input, Request};
use std::io::{PipeReader, PipeWriter};
use std::sync::atomic::AtomicBool;

const WAIT: Duration = Duration::from_secs(10);
const SHORT: Duration = Duration::from_millis(50);

/// The adapter's end of the connection, driven by the test.
struct Adapter {
    commands: BufReader<PipeReader>,
    answers: PipeWriter,
    owner: InstanceIdentity,
}

impl Adapter {
    /// The next command the engine sent.
    fn next(&mut self) -> HostMessage {
        read_frame::<Command>(&mut self.commands)
            .unwrap()
            .expect("the engine closed the connection")
    }

    fn answer(&mut self, id: u64, body: Response) {
        self.answer_as(self.owner.clone(), id, body);
    }

    fn answer_as(&mut self, owner: InstanceIdentity, id: u64, body: Response) {
        write_frame(&mut self.answers, &Envelope::new(owner, id, body)).unwrap();
    }
}

fn owner() -> InstanceIdentity {
    InstanceIdentity {
        instance_id: "instance-1".to_string(),
        model_id: 7,
        replica_id: 2,
    }
}

fn connected() -> (ManagedChannel, Adapter) {
    connected_with(DeviceNumbers::Engine)
}

fn connected_with(devices: DeviceNumbers) -> (ManagedChannel, Adapter) {
    let (answers_out, answers_in) = std::io::pipe().unwrap();
    let (commands_out, commands_in) = std::io::pipe().unwrap();
    let channel = ManagedChannel::start(owner(), answers_out, commands_in, devices).unwrap();
    let adapter = Adapter {
        commands: BufReader::new(commands_out),
        answers: answers_in,
        owner: owner(),
    };
    (channel, adapter)
}

fn device_memory(device_id: usize) -> MemoryReport {
    MemoryReport::single(
        "weights",
        MemoryDomain::Cuda { device_id },
        MemoryAllocationClass::PersistentWeights,
        64,
    )
}

#[test]
fn device_ids_are_converted_in_both_directions() {
    let (channel, mut adapter) = connected_with(DeviceNumbers::FromZero(vec![3]));
    std::thread::scope(|scope| {
        let load = scope.spawn(|| {
            channel.call(
                Command::Load {
                    model_path: "/model".to_string(),
                    admission: Admission {
                        grant_id: "grant".to_string(),
                        request_ids: Vec::new(),
                        limits: device_memory(3),
                    },
                },
                WAIT,
            )
        });
        let command = adapter.next();
        assert!(matches!(
            &command.body,
            Command::Load { admission, .. } if admission.limits == device_memory(0)
        ));
        adapter.answer(command.id, Response::Ack);
        load.join().unwrap().unwrap();

        let report = scope.spawn(|| channel.call(Command::ActualMemory, WAIT));
        let command = adapter.next();
        adapter.answer(
            command.id,
            Response::Memory {
                report: device_memory(0),
            },
        );
        assert!(matches!(
            report.join().unwrap().unwrap(),
            Response::Memory { report } if report == device_memory(3)
        ));
    });
}

#[test]
fn memory_on_a_device_the_adapter_does_not_have_closes_the_connection() {
    let (channel, mut adapter) = connected_with(DeviceNumbers::FromZero(vec![3]));
    std::thread::scope(|scope| {
        let report = scope.spawn(|| channel.call(Command::ActualMemory, WAIT));
        let command = adapter.next();
        adapter.answer(
            command.id,
            Response::Memory {
                report: device_memory(1),
            },
        );
        assert!(matches!(
            report.join().unwrap(),
            Err(ChannelError::Closed(_))
        ));
    });
    let reason = channel.closed_reason().unwrap();
    assert!(reason.contains("memory on CUDA device 1"), "{reason}");
}

fn healthy() -> Response {
    Response::Health {
        healthy: true,
        details: "ready".to_string(),
    }
}

fn tensor(value: u8) -> BinaryTensorPacket {
    BinaryTensorPacket::new(vec![1], TensorDtype::Uint8, vec![value]).unwrap()
}

fn stream_command(request_id: u64) -> Command {
    Command::InferStream {
        request: Request {
            request_id,
            input: Input::Tensors(InferenceRequest::new(tensor(1))),
        },
        admission: Admission {
            grant_id: "grant-1".to_string(),
            request_ids: vec![request_id],
            limits: MemoryReport::default(),
        },
    }
}

fn chunk(request_id: u64, sequence: u64) -> Response {
    Response::StreamChunk {
        request_id,
        sequence,
        output: Output::Tensor(tensor(sequence as u8)),
    }
}

/// A hold that says when the channel dropped it.
fn hold() -> (Option<Hold>, Arc<AtomicBool>) {
    struct Flag(Arc<AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let released = Arc::new(AtomicBool::new(false));
    (Some(Box::new(Flag(Arc::clone(&released)))), released)
}

fn closed_reason(result: Result<Response, ChannelError>) -> String {
    match result {
        Err(ChannelError::Closed(reason)) => reason,
        other => panic!("expected a closed channel, got {other:?}"),
    }
}

#[test]
fn each_caller_gets_the_answer_to_its_own_command() {
    let (channel, mut adapter) = connected();
    std::thread::scope(|scope| {
        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        let first = adapter.next();
        let metrics = scope.spawn(|| channel.call(Command::Metrics, WAIT));
        let second = adapter.next();
        assert!(matches!(first.body, Command::Health));
        assert!(matches!(second.body, Command::Metrics));
        assert_eq!(first.owner, owner());
        assert_ne!(first.id, second.id);

        // Answered in the other order.
        adapter.answer(
            second.id,
            Response::Metrics {
                metrics: EngineMetrics::default(),
            },
        );
        adapter.answer(first.id, healthy());
        assert!(matches!(
            health.join().unwrap(),
            Ok(Response::Health { healthy: true, .. })
        ));
        assert!(matches!(
            metrics.join().unwrap(),
            Ok(Response::Metrics { .. })
        ));
    });
    assert_eq!(channel.closed_reason(), None);
}

#[test]
fn a_failure_the_adapter_reports_fails_only_its_command() {
    let (channel, mut adapter) = connected();
    std::thread::scope(|scope| {
        let unload = scope.spawn(|| channel.call(Command::Unload, WAIT));
        let command = adapter.next();
        adapter.answer(
            command.id,
            Response::Error {
                error: Failure {
                    code: ErrorCode::NotReady,
                    message: "no model is loaded".to_string(),
                },
            },
        );
        let error = unload.join().unwrap().unwrap_err();
        assert!(
            matches!(&error, ChannelError::Failed(failure) if failure.code == ErrorCode::NotReady)
        );
        assert_eq!(
            error.to_string(),
            "the adapter answered not_ready: no model is loaded"
        );

        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        let command = adapter.next();
        adapter.answer(command.id, healthy());
        assert!(health.join().unwrap().is_ok());
    });
}

#[test]
fn a_command_the_protocol_does_not_allow_is_not_sent() {
    let (channel, _adapter) = connected();
    let no_ids = Command::Cancel {
        request_ids: Vec::new(),
    };
    assert!(matches!(
        channel.call(no_ids, WAIT),
        Err(ChannelError::Invalid(_))
    ));
    assert!(matches!(
        channel.call(stream_command(5), WAIT),
        Err(ChannelError::Invalid(_))
    ));
    assert!(matches!(
        channel.stream(Command::Health, None),
        Err(ChannelError::Invalid(_))
    ));
    assert_eq!(channel.closed_reason(), None);
}

#[test]
fn an_answer_after_the_deadline_is_dropped_and_the_channel_stays_open() {
    let (channel, mut adapter) = connected();
    let error = channel.call(Command::Health, SHORT).unwrap_err();
    assert!(matches!(
        error,
        ChannelError::TimedOut {
            method: Method::Health,
            ..
        }
    ));
    assert_eq!(
        error.to_string(),
        "the adapter did not answer health within 50ms"
    );
    let late = adapter.next();

    std::thread::scope(|scope| {
        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        let command = adapter.next();
        adapter.answer(late.id, healthy());
        adapter.answer(command.id, healthy());
        assert!(health.join().unwrap().is_ok());
    });
    assert_eq!(channel.closed_reason(), None);
}

#[test]
fn an_answer_that_breaks_the_protocol_closes_the_channel() {
    // For another owner.
    let (channel, mut adapter) = connected();
    std::thread::scope(|scope| {
        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        let command = adapter.next();
        let mut other = owner();
        other.instance_id = "instance-0".to_string();
        adapter.answer_as(other, command.id, healthy());
        assert_eq!(
            closed_reason(health.join().unwrap()),
            "the adapter answered for another process, model or replica"
        );
    });
    // Nothing more is sent.
    assert_eq!(
        closed_reason(channel.call(Command::Health, WAIT)),
        "the adapter answered for another process, model or replica"
    );

    // For a command that is not pending.
    let (channel, mut adapter) = connected();
    std::thread::scope(|scope| {
        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        let command = adapter.next();
        adapter.answer(command.id + 1, healthy());
        assert_eq!(
            closed_reason(health.join().unwrap()),
            format!(
                "the adapter answered command {}, which is not pending",
                command.id + 1
            )
        );
    });

    // Of another kind than its command.
    let (channel, mut adapter) = connected();
    std::thread::scope(|scope| {
        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        let command = adapter.next();
        adapter.answer(command.id, Response::Ack);
        assert_eq!(
            closed_reason(health.join().unwrap()),
            "the adapter's answer to health is not valid: managed response kind does not match \
             the dispatched method"
        );
    });

    // Not a frame.
    let (channel, mut adapter) = connected();
    std::thread::scope(|scope| {
        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        adapter.next();
        adapter.answers.write_all(b"ready\n").unwrap();
        let reason = closed_reason(health.join().unwrap());
        assert!(
            reason.starts_with("the adapter sent a frame that cannot be read: "),
            "{reason}"
        );
    });
}

#[test]
fn every_pending_command_fails_when_the_adapter_goes_away() {
    let (channel, mut adapter) = connected();
    std::thread::scope(|scope| {
        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        adapter.next();
        let mut events = channel.stream(stream_command(5), None).unwrap();
        adapter.next();
        drop(adapter);

        assert_eq!(
            closed_reason(health.join().unwrap()),
            "the adapter closed its output"
        );
        assert!(matches!(
            events.blocking_recv(),
            Some(StreamEvent::End(Some(ChannelError::Closed(_))))
        ));
        assert!(events.blocking_recv().is_none());
    });
    assert_eq!(
        channel.closed_reason().as_deref(),
        Some("the adapter closed its output")
    );
    assert!(matches!(
        channel.stream(stream_command(6), None),
        Err(ChannelError::Closed(_))
    ));
}

#[test]
fn a_stream_delivers_its_chunks_in_order_while_other_commands_are_answered() {
    let (channel, mut adapter) = connected();
    let mut events = channel.stream(stream_command(5), None).unwrap();
    let stream = adapter.next();
    assert!(matches!(stream.body, Command::InferStream { .. }));
    adapter.answer(stream.id, chunk(5, 0));

    std::thread::scope(|scope| {
        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        let command = adapter.next();
        adapter.answer(command.id, healthy());
        assert!(health.join().unwrap().is_ok());
    });

    adapter.answer(stream.id, chunk(5, 1));
    adapter.answer(
        stream.id,
        Response::StreamEnd {
            request_id: 5,
            next_sequence: 2,
            error: None,
        },
    );
    for expected in [0_u8, 1] {
        match events.blocking_recv() {
            Some(StreamEvent::Chunk(Output::Tensor(packet))) => {
                assert_eq!(packet.data, [expected]);
            }
            other => panic!("expected chunk {expected}, got {other:?}"),
        }
    }
    assert!(matches!(
        events.blocking_recv(),
        Some(StreamEvent::End(None))
    ));
    assert!(events.blocking_recv().is_none());
    assert_eq!(channel.closed_reason(), None);
}

#[test]
fn a_stream_ends_with_the_failure_the_adapter_reports() {
    let (channel, mut adapter) = connected();
    let failure = |message: &str| Failure {
        code: ErrorCode::BackendError,
        message: message.to_string(),
    };

    // After a chunk the failure comes in the terminal event.
    let mut events = channel.stream(stream_command(5), None).unwrap();
    let stream = adapter.next();
    adapter.answer(stream.id, chunk(5, 0));
    adapter.answer(
        stream.id,
        Response::StreamEnd {
            request_id: 5,
            next_sequence: 1,
            error: Some(failure("the backend stopped")),
        },
    );
    assert!(matches!(
        events.blocking_recv(),
        Some(StreamEvent::Chunk(_))
    ));
    assert!(matches!(
        events.blocking_recv(),
        Some(StreamEvent::End(Some(ChannelError::Failed(failure)))) if failure.message == "the backend stopped"
    ));

    // Before any chunk it may be a plain error.
    let mut events = channel.stream(stream_command(6), None).unwrap();
    let stream = adapter.next();
    adapter.answer(
        stream.id,
        Response::Error {
            error: failure("not accepted"),
        },
    );
    assert!(matches!(
        events.blocking_recv(),
        Some(StreamEvent::End(Some(ChannelError::Failed(failure)))) if failure.message == "not accepted"
    ));
    assert_eq!(channel.closed_reason(), None);
}

#[test]
fn a_stream_that_skips_a_chunk_closes_the_channel() {
    let (channel, mut adapter) = connected();
    let mut events = channel.stream(stream_command(5), None).unwrap();
    let stream = adapter.next();
    adapter.answer(stream.id, chunk(5, 0));
    adapter.answer(stream.id, chunk(5, 2));
    assert!(matches!(
        events.blocking_recv(),
        Some(StreamEvent::Chunk(_))
    ));
    match events.blocking_recv() {
        Some(StreamEvent::End(Some(ChannelError::Closed(reason)))) => assert_eq!(
            reason,
            "the adapter's stream is not valid: managed stream sequence is missing, duplicated \
             or out of order"
        ),
        other => panic!("expected the stream to end with the channel, got {other:?}"),
    }
}

#[test]
fn a_stream_nobody_reads_is_still_followed_to_its_end() {
    let (channel, mut adapter) = connected();
    drop(channel.stream(stream_command(5), None).unwrap());
    let stream = adapter.next();
    adapter.answer(stream.id, chunk(5, 0));
    adapter.answer(
        stream.id,
        Response::StreamEnd {
            request_id: 5,
            next_sequence: 1,
            error: None,
        },
    );
    std::thread::scope(|scope| {
        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        let command = adapter.next();
        adapter.answer(command.id, healthy());
        assert!(health.join().unwrap().is_ok());
    });
    assert_eq!(channel.closed_reason(), None);
}

#[test]
fn a_request_keeps_its_hold_until_the_adapter_has_answered_it() {
    let (channel, mut adapter) = connected();

    // A caller that stops waiting does not release it.
    let (kept, released) = hold();
    let call = channel.begin(Command::Health, kept).unwrap();
    assert!(call.wait(SHORT).is_none());
    drop(call);
    let late = adapter.next();
    assert!(!released.load(Ordering::SeqCst));
    adapter.answer(late.id, healthy());
    // A second command is answered after the first, so the first is done.
    std::thread::scope(|scope| {
        let health = scope.spawn(|| channel.call(Command::Health, WAIT));
        let command = adapter.next();
        adapter.answer(command.id, healthy());
        assert!(health.join().unwrap().is_ok());
    });
    assert!(released.load(Ordering::SeqCst));

    // A stream holds it to its end event, whoever reads the stream.
    let (kept, released) = hold();
    drop(channel.stream(stream_command(5), kept).unwrap());
    let stream = adapter.next();
    adapter.answer(stream.id, chunk(5, 0));
    let mut events = channel.stream(stream_command(6), None).unwrap();
    let other = adapter.next();
    adapter.answer(other.id, chunk(6, 0));
    assert!(matches!(
        events.blocking_recv(),
        Some(StreamEvent::Chunk(_))
    ));
    assert!(!released.load(Ordering::SeqCst));
    adapter.answer(
        stream.id,
        Response::StreamEnd {
            request_id: 5,
            next_sequence: 1,
            error: None,
        },
    );
    adapter.answer(other.id, chunk(6, 1));
    assert!(matches!(
        events.blocking_recv(),
        Some(StreamEvent::Chunk(_))
    ));
    assert!(released.load(Ordering::SeqCst));

    // A closed channel releases what is left.
    let (kept, released) = hold();
    let call = channel.begin(Command::Health, kept).unwrap();
    adapter.next();
    assert!(!released.load(Ordering::SeqCst));
    drop(adapter);
    assert_eq!(
        closed_reason(call.wait(WAIT).unwrap()),
        "the adapter closed its output"
    );
    assert!(released.load(Ordering::SeqCst));
    assert!(matches!(
        events.blocking_recv(),
        Some(StreamEvent::End(Some(ChannelError::Closed(_))))
    ));
}

#[tokio::test]
async fn a_command_can_be_awaited() {
    let (channel, mut adapter) = connected();
    // Answers the first command, never the second, and refuses the third.
    let peer = std::thread::spawn(move || {
        let first = adapter.next();
        adapter.answer(first.id, healthy());
        let _unanswered = adapter.next();
        let third = adapter.next();
        adapter.answer(
            third.id,
            Response::Error {
                error: Failure {
                    code: ErrorCode::NotReady,
                    message: "no model is loaded".to_string(),
                },
            },
        );
        adapter
    });

    assert!(matches!(
        channel.call_async(Command::Health, WAIT, None).await,
        Ok(Response::Health { healthy: true, .. })
    ));
    assert!(matches!(
        channel.call_async(Command::Metrics, SHORT, None).await,
        Err(ChannelError::TimedOut {
            method: Method::Metrics,
            ..
        })
    ));
    assert!(matches!(
        channel.call_async(Command::Unload, WAIT, None).await,
        Err(ChannelError::Failed(failure)) if failure.code == ErrorCode::NotReady
    ));
    assert!(matches!(
        channel.call_async(stream_command(5), WAIT, None).await,
        Err(ChannelError::Invalid(_))
    ));
    let _adapter = peer.join().unwrap();
    assert_eq!(channel.closed_reason(), None);
}
