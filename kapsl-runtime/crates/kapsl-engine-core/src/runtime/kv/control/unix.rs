use crate::runtime::kv::control::{
    ExternalKvCoordinator, DEFAULT_MAX_FRAME_BYTES, MAX_CONNECTIONS,
};
use kapsl_kv_abi::{
    dispatch_control_request, KvContractError, KvControlRequestEnvelope, KvControlResponse,
    KvControlResponseEnvelope, KAPSL_KV_ABI_VERSION,
};
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::time::Duration;

use std::io;
use std::mem;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::Semaphore;

#[derive(Clone, Copy)]
struct SocketIdentity {
    device: u64,
    inode: u64,
}

pub(crate) struct KvControlServer {
    listener: UnixListener,
    path: PathBuf,
    identity: SocketIdentity,
    coordinator: Arc<ExternalKvCoordinator>,
    permits: Arc<Semaphore>,
    max_frame_bytes: usize,
}

impl KvControlServer {
    pub(crate) async fn bind(
        path: impl AsRef<Path>,
        coordinator: Arc<ExternalKvCoordinator>,
    ) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        if !path.is_absolute() {
            return Err("KV control socket path must be absolute".to_string());
        }
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .ok_or_else(|| "KV control socket path has no parent directory".to_string())?;
        if !parent.is_dir() {
            return Err(format!(
                "KV control socket parent directory {} does not exist",
                parent.display()
            ));
        }

        remove_stale_socket(&path).await?;
        let listener = UnixListener::bind(&path).map_err(|error| {
            format!(
                "failed to bind KV control socket {}: {error}",
                path.display()
            )
        })?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).map_err(
            |error| {
                format!(
                    "failed to secure KV control socket {}: {error}",
                    path.display()
                )
            },
        )?;
        let metadata = std::fs::metadata(&path).map_err(|error| {
            format!(
                "failed to inspect KV control socket {}: {error}",
                path.display()
            )
        })?;
        let identity = SocketIdentity {
            device: metadata.dev(),
            inode: metadata.ino(),
        };
        Ok(Self {
            listener,
            path,
            identity,
            coordinator,
            permits: Arc::new(Semaphore::new(MAX_CONNECTIONS)),
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
        })
    }

    pub(crate) async fn run(self) -> io::Result<()> {
        let sweep_period = (self.coordinator.maximum_lease_ttl / 2)
            .max(Duration::from_millis(250))
            .min(Duration::from_secs(5));
        let mut sweep = tokio::time::interval(sweep_period);
        loop {
            tokio::select! {
                accepted = self.listener.accept() => {
                    let (stream, _) = accepted?;
                    let permit = Arc::clone(&self.permits)
                        .acquire_owned()
                        .await
                        .map_err(|_| io::Error::other("KV control connection limiter closed"))?;
                    let coordinator = Arc::clone(&self.coordinator);
                    let max_frame_bytes = self.max_frame_bytes;
                    tokio::spawn(async move {
                        let _permit = permit;
                        if let Err(error) = handle_connection(stream, coordinator, max_frame_bytes).await {
                            log::warn!("[kv-control] connection failed: {error}");
                        }
                    });
                }
                _ = sweep.tick() => {
                    self.coordinator.expire_stale();
                }
            }
        }
    }
}

impl Drop for KvControlServer {
    fn drop(&mut self) {
        let same_socket = std::fs::metadata(&self.path).is_ok_and(|metadata| {
            metadata.file_type().is_socket()
                && metadata.dev() == self.identity.device
                && metadata.ino() == self.identity.inode
        });
        if same_socket {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

async fn remove_stale_socket(path: &Path) -> Result<(), String> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(format!(
                "failed to inspect KV control socket {}: {error}",
                path.display()
            ));
        }
    };
    if !metadata.file_type().is_socket() {
        return Err(format!(
            "refusing to replace non-socket path {}",
            path.display()
        ));
    }
    if UnixStream::connect(path).await.is_ok() {
        return Err(format!(
            "KV control socket {} is already served by another process",
            path.display()
        ));
    }
    std::fs::remove_file(path).map_err(|error| {
        format!(
            "failed to remove stale KV control socket {}: {error}",
            path.display()
        )
    })
}

async fn handle_connection(
    mut stream: UnixStream,
    coordinator: Arc<ExternalKvCoordinator>,
    max_frame_bytes: usize,
) -> io::Result<()> {
    let (response, handles) = match tokio::time::timeout(
        Duration::from_secs(5),
        read_frame(&mut stream, max_frame_bytes),
    )
    .await
    {
        Ok(Ok(frame)) => match serde_json::from_slice::<KvControlRequestEnvelope>(&frame) {
            Ok(envelope) => {
                let response = dispatch_control_request(coordinator.as_ref(), envelope.clone());
                match coordinator.response_vmm_handles(&envelope.request, &response.response) {
                    Ok(handles) => (response, handles),
                    Err(error) => (error_response(envelope.request_id, error), Vec::new()),
                }
            }
            Err(error) => (
                error_response(
                    request_id_from_invalid_frame(&frame),
                    KvContractError::invalid_request(format!(
                        "invalid KV control envelope: {error}"
                    )),
                ),
                Vec::new(),
            ),
        },
        Ok(Err(error)) => (
            error_response(
                String::new(),
                KvContractError::Transport {
                    message: error.to_string(),
                },
            ),
            Vec::new(),
        ),
        Err(_) => (
            error_response(
                String::new(),
                KvContractError::Transport {
                    message: "timed out reading KV control frame".to_string(),
                },
            ),
            Vec::new(),
        ),
    };
    let mut encoded = serde_json::to_vec(&response).map_err(io::Error::other)?;
    encoded.push(b'\n');
    write_response_with_handles(&mut stream, &encoded, &handles).await?;
    match stream.shutdown().await {
        Err(error) if error.kind() == io::ErrorKind::NotConnected => Ok(()),
        result => result,
    }
}

async fn write_response_with_handles(
    stream: &mut UnixStream,
    encoded: &[u8],
    handles: &[OwnedFd],
) -> io::Result<()> {
    if handles.is_empty() {
        return stream.write_all(encoded).await;
    }
    let descriptors = handles.iter().map(AsRawFd::as_raw_fd).collect::<Vec<_>>();
    let descriptor_bytes = descriptors
        .len()
        .checked_mul(mem::size_of::<RawFd>())
        .ok_or_else(|| io::Error::other("CUDA VMM descriptor array overflowed"))?;
    let control_bytes = unsafe { libc::CMSG_SPACE(descriptor_bytes as _) as usize };
    let control_words = control_bytes.div_ceil(mem::size_of::<usize>());
    let mut control = vec![0usize; control_words];

    let sent = loop {
        stream.writable().await?;
        let mut iovec = libc::iovec {
            iov_base: encoded.as_ptr().cast_mut().cast(),
            iov_len: encoded.len(),
        };
        let mut message = unsafe { mem::zeroed::<libc::msghdr>() };
        message.msg_iov = &mut iovec;
        message.msg_iovlen = 1;
        message.msg_control = control.as_mut_ptr().cast();
        message.msg_controllen = control_bytes as _;
        unsafe {
            let header = libc::CMSG_FIRSTHDR(&message);
            if header.is_null() {
                return Err(io::Error::other(
                    "failed to construct CUDA VMM descriptor control message",
                ));
            }
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            (*header).cmsg_len = libc::CMSG_LEN(descriptor_bytes as _) as _;
            std::ptr::copy_nonoverlapping(
                descriptors.as_ptr().cast::<u8>(),
                libc::CMSG_DATA(header),
                descriptor_bytes,
            );
        }
        let sent = unsafe { libc::sendmsg(stream.as_raw_fd(), &message, libc::MSG_NOSIGNAL) };
        if sent >= 0 {
            break sent as usize;
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::WouldBlock {
            return Err(error);
        }
    };
    if sent == 0 || sent > encoded.len() {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            "failed to write CUDA VMM descriptor response",
        ));
    }
    if sent < encoded.len() {
        stream.write_all(&encoded[sent..]).await?;
    }
    Ok(())
}

async fn read_frame(stream: &mut UnixStream, max_frame_bytes: usize) -> io::Result<Vec<u8>> {
    let mut frame = Vec::new();
    let mut buffer = [0u8; 8192];
    loop {
        let read = stream.read(&mut buffer).await?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "peer closed before a newline-delimited KV control frame",
            ));
        }
        if let Some(newline) = buffer[..read].iter().position(|byte| *byte == b'\n') {
            frame.extend_from_slice(&buffer[..newline]);
            if frame.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "KV control frame is empty",
                ));
            }
            if frame.len() > max_frame_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "KV control frame exceeds maximum size",
                ));
            }
            return Ok(frame);
        }
        frame.extend_from_slice(&buffer[..read]);
        if frame.len() > max_frame_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "KV control frame exceeds maximum size",
            ));
        }
    }
}

fn request_id_from_invalid_frame(frame: &[u8]) -> String {
    serde_json::from_slice::<serde_json::Value>(frame)
        .ok()
        .and_then(|value| value.get("request_id")?.as_str().map(str::to_string))
        .unwrap_or_default()
}

fn error_response(request_id: String, error: KvContractError) -> KvControlResponseEnvelope {
    KvControlResponseEnvelope {
        abi_version: KAPSL_KV_ABI_VERSION,
        request_id,
        response: KvControlResponse::Error { error },
    }
}

pub(crate) use KvControlServer as Server;

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::FromRawFd;

    #[tokio::test]
    async fn response_writer_transfers_every_descriptor_with_scm_rights() {
        let (mut sender, receiver) = UnixStream::pair().unwrap();
        let handles = vec![
            OwnedFd::from(std::fs::File::open("/dev/null").unwrap()),
            OwnedFd::from(std::fs::File::open("/dev/null").unwrap()),
        ];
        let encoded = b"{\"result\":\"registered\"}\n".to_vec();
        let expected = encoded.clone();
        let writer = tokio::spawn(async move {
            write_response_with_handles(&mut sender, &encoded, &handles).await
        });

        receiver.readable().await.unwrap();
        let mut payload = [0u8; 128];
        let mut iovec = libc::iovec {
            iov_base: payload.as_mut_ptr().cast(),
            iov_len: payload.len(),
        };
        let descriptor_bytes = 2 * mem::size_of::<RawFd>();
        let control_bytes = unsafe { libc::CMSG_SPACE(descriptor_bytes as _) as usize };
        let mut control = vec![0usize; control_bytes.div_ceil(mem::size_of::<usize>())];
        let mut message = unsafe { mem::zeroed::<libc::msghdr>() };
        message.msg_iov = &mut iovec;
        message.msg_iovlen = 1;
        message.msg_control = control.as_mut_ptr().cast();
        message.msg_controllen = control_bytes as _;
        let received = unsafe { libc::recvmsg(receiver.as_raw_fd(), &mut message, 0) };
        assert!(
            received > 0,
            "recvmsg failed: {}",
            io::Error::last_os_error()
        );
        assert_eq!(&payload[..received as usize], expected.as_slice());

        let header = unsafe { libc::CMSG_FIRSTHDR(&message) };
        assert!(!header.is_null());
        assert_eq!(unsafe { (*header).cmsg_level }, libc::SOL_SOCKET);
        assert_eq!(unsafe { (*header).cmsg_type }, libc::SCM_RIGHTS);
        let actual_descriptor_bytes =
            unsafe { (*header).cmsg_len as usize - libc::CMSG_LEN(0) as usize };
        assert_eq!(actual_descriptor_bytes, descriptor_bytes);
        let descriptors = unsafe {
            std::slice::from_raw_parts(
                libc::CMSG_DATA(header).cast::<RawFd>(),
                actual_descriptor_bytes / mem::size_of::<RawFd>(),
            )
        };
        assert_eq!(descriptors.len(), 2);
        for descriptor in descriptors {
            let owned = unsafe { OwnedFd::from_raw_fd(*descriptor) };
            assert!(unsafe { libc::fcntl(owned.as_raw_fd(), libc::F_GETFD) } >= 0);
        }
        writer.await.unwrap().unwrap();
    }
}
