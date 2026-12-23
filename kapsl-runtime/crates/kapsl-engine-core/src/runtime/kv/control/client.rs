//! A participant's end of the KV control socket.
//!
//! A backend that runs in a process of its own and takes its KV memory
//! from the engine reaches the engine's KV control plane here. The server
//! reads one request per connection, so every call connects anew. An answer
//! that names CUDA VMM segments brings their descriptors in the same
//! message.

use kapsl_kv_abi::{
    KvContractError, KvControlRequest, KvControlRequestEnvelope, KvControlResponse,
    KvControlResponseEnvelope, KvLease, KvMemoryDomain, KvParticipantRegistration,
    KvPoolResizeStage, KvProvisionalGrant, KvProvisionalGrantRequest, KvRegistrationReceipt,
    KvReleaseCompletion, KvReserveRequest, KvResizeAckRequest, KvResizePollRequest,
    KvResizePollResult, KvSharedPoolAttachment, KvSharedPoolDetachRequest, KvVmmSegmentDescriptor,
    KAPSL_KV_ABI_VERSION, KV_MAX_POOL_STRIPES,
};
use std::collections::BTreeSet;
use std::io::{self, Write};
use std::mem;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use super::DEFAULT_MAX_FRAME_BYTES;

const ENDPOINT_SCHEME: &str = "unix://";

/// The server sends every descriptor of an answer in one message, and one
/// message carries at most this many.
const MAX_DESCRIPTORS: usize = KV_MAX_POOL_STRIPES as usize;

/// Descriptors arrive closed on exec where the system can do that in the
/// same step. Elsewhere they are marked right after.
#[cfg(any(target_os = "linux", target_os = "android"))]
const RECEIVE_FLAGS: libc::c_int = libc::MSG_CMSG_CLOEXEC;
#[cfg(not(any(target_os = "linux", target_os = "android")))]
const RECEIVE_FLAGS: libc::c_int = 0;

fn transport(message: impl Into<String>) -> KvContractError {
    KvContractError::Transport {
        message: message.into(),
    }
}

/// Calls the KV control plane of the engine that started this process.
pub struct KvControlClient {
    socket: PathBuf,
    timeout: Duration,
    next_request: AtomicU64,
}

impl KvControlClient {
    /// `endpoint` is the control endpoint of the participant configuration:
    /// `unix://<absolute path>`. `timeout` bounds each write and each read
    /// of one call.
    pub fn new(endpoint: &str, timeout: Duration) -> Result<Self, String> {
        let path = endpoint
            .strip_prefix(ENDPOINT_SCHEME)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .ok_or_else(|| {
                format!("KV control endpoint '{endpoint}' is not unix://<absolute path>")
            })?;
        if timeout.is_zero() {
            return Err("the KV control timeout must not be zero".to_string());
        }
        Ok(Self {
            socket: path,
            timeout,
            next_request: AtomicU64::new(1),
        })
    }

    /// Send one request and wait for its answer. The descriptors are the
    /// exported segments the answer names, in the order of their
    /// `handle_index`. An answer that is a contract error is the error.
    pub fn call(
        &self,
        request: KvControlRequest,
    ) -> Result<(KvControlResponse, Vec<OwnedFd>), KvContractError> {
        let envelope = KvControlRequestEnvelope {
            abi_version: KAPSL_KV_ABI_VERSION,
            request_id: format!(
                "{}-{}",
                std::process::id(),
                self.next_request.fetch_add(1, Ordering::Relaxed)
            ),
            request,
        };
        let mut frame = serde_json::to_vec(&envelope)
            .map_err(|error| transport(format!("encode KV control request: {error}")))?;
        frame.push(b'\n');
        let (answer, handles) = self.exchange(&frame).map_err(|error| {
            transport(format!(
                "KV control socket {}: {error}",
                self.socket.display()
            ))
        })?;
        let answer: KvControlResponseEnvelope = serde_json::from_slice(&answer)
            .map_err(|error| transport(format!("decode KV control answer: {error}")))?;
        if answer.request_id != envelope.request_id {
            return Err(transport(format!(
                "the KV control plane answered request '{}', not '{}'",
                answer.request_id, envelope.request_id
            )));
        }
        match answer.response {
            KvControlResponse::Error { error } => Err(error),
            response => Ok((response, handles)),
        }
    }

    fn exchange(&self, frame: &[u8]) -> io::Result<(Vec<u8>, Vec<OwnedFd>)> {
        let mut stream = UnixStream::connect(&self.socket)?;
        stream.set_write_timeout(Some(self.timeout))?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.write_all(frame)?;
        read_answer(&stream, DEFAULT_MAX_FRAME_BYTES)
    }

    /// Register this participant. With a shared pool the answer names the
    /// segments the engine mapped for it, and their descriptors come along.
    pub fn register(
        &self,
        registration: KvParticipantRegistration,
    ) -> Result<(KvRegistrationReceipt, Vec<OwnedFd>), KvContractError> {
        match self.call(KvControlRequest::Register { registration })? {
            (KvControlResponse::Registered { receipt }, handles) => {
                let segments = receipt
                    .shared_pools
                    .iter()
                    .filter_map(|binding| binding.elastic.as_ref())
                    .flat_map(|elastic| elastic.segments.iter());
                check_handles(segments, &handles)?;
                Ok((receipt, handles))
            }
            _ => Err(unexpected("register")),
        }
    }

    pub fn attach(
        &self,
        participant_id: &str,
        attachment: KvSharedPoolAttachment,
    ) -> Result<(), KvContractError> {
        self.acknowledged(
            "attach",
            KvControlRequest::Attach {
                participant_id: participant_id.to_string(),
                attachment,
            },
        )
    }

    pub fn activate(
        &self,
        participant_id: &str,
        participant_epoch: u64,
    ) -> Result<(), KvContractError> {
        self.acknowledged(
            "activate",
            KvControlRequest::Activate {
                participant_id: participant_id.to_string(),
                participant_epoch,
            },
        )
    }

    pub fn reserve(
        &self,
        participant_id: &str,
        request: KvReserveRequest,
    ) -> Result<KvLease, KvContractError> {
        let request = KvControlRequest::Reserve {
            participant_id: participant_id.to_string(),
            request,
        };
        match self.call(request)? {
            (KvControlResponse::Lease { lease }, _) => Ok(lease),
            _ => Err(unexpected("reserve")),
        }
    }

    /// Renew every lease of the participant.
    pub fn heartbeat(&self, participant_id: &str) -> Result<(), KvContractError> {
        self.acknowledged(
            "heartbeat",
            KvControlRequest::Heartbeat {
                participant_id: participant_id.to_string(),
            },
        )
    }

    pub fn release(
        &self,
        participant_id: &str,
        lease_id: &str,
        completion: Option<KvReleaseCompletion>,
    ) -> Result<(), KvContractError> {
        self.acknowledged(
            "release",
            KvControlRequest::Release {
                participant_id: participant_id.to_string(),
                lease_id: lease_id.to_string(),
                completion,
            },
        )
    }

    pub fn detach(
        &self,
        participant_id: &str,
        request: KvSharedPoolDetachRequest,
    ) -> Result<(), KvContractError> {
        self.acknowledged(
            "detach",
            KvControlRequest::Detach {
                participant_id: participant_id.to_string(),
                request,
            },
        )
    }

    /// Ask for the resize the engine has pending for this participant. A
    /// stage that maps segments brings their descriptors.
    pub fn poll_resize(
        &self,
        participant_id: &str,
        request: KvResizePollRequest,
    ) -> Result<(KvResizePollResult, Vec<OwnedFd>), KvContractError> {
        let request = KvControlRequest::ResizePoll {
            participant_id: participant_id.to_string(),
            request,
        };
        match self.call(request)? {
            (
                KvControlResponse::Resize {
                    pending,
                    operations,
                },
                handles,
            ) => {
                let segments = operations
                    .iter()
                    .filter(|operation| operation.stage == KvPoolResizeStage::MapWorkers)
                    .flat_map(|operation| operation.segments.iter());
                check_handles(segments, &handles)?;
                Ok((
                    KvResizePollResult {
                        pending,
                        operations,
                    },
                    handles,
                ))
            }
            _ => Err(unexpected("poll_resize")),
        }
    }

    pub fn ack_resize(
        &self,
        participant_id: &str,
        request: KvResizeAckRequest,
    ) -> Result<(), KvContractError> {
        self.acknowledged(
            "ack_resize",
            KvControlRequest::ResizeAck {
                participant_id: participant_id.to_string(),
                request,
            },
        )
    }

    /// Ask the engine to set memory aside for a pool before its participant
    /// registers. The proof in the answer goes into the registration.
    pub fn reserve_provisional(
        &self,
        request: KvProvisionalGrantRequest,
    ) -> Result<KvProvisionalGrant, KvContractError> {
        match self.call(KvControlRequest::ReserveProvisional { request })? {
            (KvControlResponse::ProvisionalGrant { grant }, _) => Ok(grant),
            _ => Err(unexpected("reserve_provisional")),
        }
    }

    pub fn cancel_provisional(&self, participant_base: &str) -> Result<(), KvContractError> {
        self.acknowledged(
            "cancel_provisional",
            KvControlRequest::CancelProvisional {
                participant_base: participant_base.to_string(),
            },
        )
    }

    /// How many blocks the sizes of a pool that resizes live must be a
    /// multiple of.
    pub fn live_resize_alignment(
        &self,
        memory_domains: BTreeSet<KvMemoryDomain>,
        bytes_per_block: u64,
    ) -> Result<u64, KvContractError> {
        let request = KvControlRequest::LiveResizeAlignment {
            memory_domains,
            bytes_per_block,
        };
        match self.call(request)? {
            (KvControlResponse::LiveResizeAlignment { block_count }, _) => Ok(block_count),
            _ => Err(unexpected("live_resize_alignment")),
        }
    }

    fn acknowledged(
        &self,
        operation: &str,
        request: KvControlRequest,
    ) -> Result<(), KvContractError> {
        match self.call(request)? {
            (KvControlResponse::Ack, _) => Ok(()),
            _ => Err(unexpected(operation)),
        }
    }
}

fn unexpected(operation: &str) -> KvContractError {
    transport(format!(
        "the KV control plane answered {operation} with another kind of response"
    ))
}

/// Every segment names one of the descriptors that came, and none came
/// without a segment.
fn check_handles<'a>(
    segments: impl Iterator<Item = &'a KvVmmSegmentDescriptor>,
    handles: &[OwnedFd],
) -> Result<(), KvContractError> {
    let mut named = BTreeSet::new();
    for segment in segments {
        if segment.handle_index as usize >= handles.len() {
            return Err(transport(format!(
                "segment {} names descriptor {}, and {} came with the answer",
                segment.segment_id,
                segment.handle_index,
                handles.len()
            )));
        }
        named.insert(segment.handle_index);
    }
    if named.len() != handles.len() {
        return Err(transport(format!(
            "{} descriptors came with an answer whose segments name {}",
            handles.len(),
            named.len()
        )));
    }
    Ok(())
}

/// Read one newline-delimited answer and the descriptors sent with it.
/// Every descriptor that arrived is owned here, so an error closes them.
fn read_answer(stream: &UnixStream, max_frame_bytes: usize) -> io::Result<(Vec<u8>, Vec<OwnedFd>)> {
    let mut frame = Vec::new();
    let mut handles = Vec::new();
    let mut buffer = [0u8; 8192];
    let descriptor_bytes = MAX_DESCRIPTORS * mem::size_of::<RawFd>();
    // SAFETY: `CMSG_SPACE` only computes a size.
    let control_bytes = unsafe { libc::CMSG_SPACE(descriptor_bytes as _) as usize };
    // Words, so the control messages are aligned.
    let mut control = vec![0usize; control_bytes.div_ceil(mem::size_of::<usize>())];
    loop {
        let mut iovec = libc::iovec {
            iov_base: buffer.as_mut_ptr().cast(),
            iov_len: buffer.len(),
        };
        // SAFETY: an all-zero `msghdr` is a valid empty one.
        let mut message = unsafe { mem::zeroed::<libc::msghdr>() };
        message.msg_iov = &mut iovec;
        message.msg_iovlen = 1;
        message.msg_control = control.as_mut_ptr().cast();
        message.msg_controllen = control_bytes as _;
        // SAFETY: `message` points at `buffer` and `control`, which live
        // through the call and are as long as it says.
        let read = unsafe { libc::recvmsg(stream.as_raw_fd(), &mut message, RECEIVE_FLAGS) };
        if read < 0 {
            let error = io::Error::last_os_error();
            match error.kind() {
                io::ErrorKind::Interrupted => continue,
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "the KV control plane did not answer in time",
                    ));
                }
                _ => return Err(error),
            }
        }
        // SAFETY: the kernel filled `message` and its control buffer.
        unsafe { take_descriptors(&message, &mut handles) };
        if message.msg_flags & libc::MSG_CTRUNC != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the KV control answer carries more descriptors than one message may",
            ));
        }
        let read = read as usize;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the KV control plane closed the connection before it answered",
            ));
        }
        let newline = buffer[..read].iter().position(|byte| *byte == b'\n');
        frame.extend_from_slice(&buffer[..newline.unwrap_or(read)]);
        if frame.len() > max_frame_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the KV control answer exceeds the maximum frame size",
            ));
        }
        if newline.is_some() {
            return Ok((frame, handles));
        }
    }
}

/// Take ownership of the descriptors a received message carries.
///
/// # Safety
/// `message` is a `msghdr` that `recvmsg` filled, with its control buffer
/// still alive.
unsafe fn take_descriptors(message: &libc::msghdr, handles: &mut Vec<OwnedFd>) {
    let mut header = libc::CMSG_FIRSTHDR(message);
    while !header.is_null() {
        if (*header).cmsg_level == libc::SOL_SOCKET && (*header).cmsg_type == libc::SCM_RIGHTS {
            let payload = ((*header).cmsg_len as usize).saturating_sub(libc::CMSG_LEN(0) as usize);
            let descriptors = libc::CMSG_DATA(header).cast::<RawFd>();
            for index in 0..payload / mem::size_of::<RawFd>() {
                let descriptor = std::ptr::read_unaligned(descriptors.add(index));
                let descriptor = OwnedFd::from_raw_fd(descriptor);
                close_on_exec(&descriptor);
                handles.push(descriptor);
            }
        }
        header = libc::CMSG_NXTHDR(message, header);
    }
}

/// A program this process starts must not inherit another model's memory.
fn close_on_exec(descriptor: &OwnedFd) {
    if RECEIVE_FLAGS != 0 {
        return;
    }
    // SAFETY: `descriptor` is open and owned by this process.
    unsafe {
        let flags = libc::fcntl(descriptor.as_raw_fd(), libc::F_GETFD);
        if flags >= 0 {
            libc::fcntl(
                descriptor.as_raw_fd(),
                libc::F_SETFD,
                flags | libc::FD_CLOEXEC,
            );
        }
    }
}
