//! Output of a managed backend process: archived to the process's log file
//! and offered to the central log sink.

use std::io;

/// Copy one output pipe of a child to `archive` until the pipe closes.
pub(crate) fn drain_child_output(
    mut reader: impl io::Read,
    archive: std::sync::Arc<std::sync::Mutex<std::fs::File>>,
    backend: &str,
    stream: &str,
) {
    use io::Write;
    let mut buffer = [0_u8; 8192];
    let mut archive_failed = false;
    loop {
        let count = match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => {
                tracing::warn!(target: "kapsl::backend_output", backend, stream, %error, "failed to read backend output");
                break;
            }
        };
        if !archive_failed {
            if let Err(error) = archive
                .lock()
                .expect("backend log lock poisoned")
                .write_all(&buffer[..count])
            {
                archive_failed = true;
                tracing::warn!(target: "kapsl::backend_output", backend, stream, %error, "failed to archive backend output");
            }
        }
        // Raw backend diagnostics are opt-in: they can contain model inputs.
        tracing::debug!(
            target: "kapsl::backend_output",
            backend,
            stream,
            output = %String::from_utf8_lossy(&buffer[..count]),
            "backend output"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_output_archives_long_unterminated_and_binary_data() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let archive = std::sync::Arc::new(std::sync::Mutex::new(file.reopen().unwrap()));
        let mut input = vec![b'x'; 100_000];
        input.extend_from_slice(&[0, 255, b'\n']);
        drain_child_output(input.as_slice(), archive, "test", "stdout");
        assert_eq!(std::fs::read(file.path()).unwrap(), input);
    }
}
