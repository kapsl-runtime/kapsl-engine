//! One adapter process: a managed pack's entrypoint, started in a process
//! group of its own.
//!
//! The adapter may start processes of its own, such as the backend's server.
//! They stay in the adapter's group, so stopping the group stops them all,
//! and the group is the unit whose exit the engine proves before it frees
//! the memory the replica held.

use super::device_numbers::DeviceNumbers;
use super::launcher::{AdapterLauncher, LaunchedAdapter, RunningAdapter};
use crate::child_output::drain_child_output;
use kapsl_engine_core::runtime::resources::RunningBackend;
use parking_lot::Mutex;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::Arc;
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

/// The argument that tells a pack's entrypoint to speak `kapsl-managed-v1`.
pub(super) const PROTOCOL_ARGUMENT: &str = "--kapsl-managed-protocol=1";

/// How long a process group gets to exit after it is asked to.
pub(crate) const STOP_GRACE: Duration = Duration::from_secs(5);

/// How long a killed process group gets to disappear.
#[cfg(unix)]
const KILL_WAIT: Duration = Duration::from_secs(2);

/// How one adapter process is started.
#[derive(Clone, Debug)]
pub(crate) struct AdapterProcessSpec {
    /// The program to start: the pack's executable, or the engine's own
    /// for a pack that brings a library.
    pub(crate) entrypoint: PathBuf,
    /// What the program is given before the argument that names the
    /// protocol. A pack's own executable gets nothing.
    pub(crate) arguments: Vec<OsString>,
    /// The directory the adapter starts in, private to its replica.
    pub(crate) working_dir: PathBuf,
    /// Where the adapter's standard error is archived.
    pub(crate) log_path: PathBuf,
    /// Variables added to the engine's own environment.
    pub(crate) environment: Vec<(OsString, OsString)>,
    /// Names the adapter in log lines, for example `vllm/cu130 model 3
    /// replica 0`.
    pub(crate) label: String,
    /// How long the group gets to exit after the stop signal, before it is
    /// killed.
    pub(crate) stop_grace: Duration,
}

/// A child process whose standard streams are the connection to an adapter.
pub(super) struct Connected {
    pub(super) child: Child,
    pub(super) answers: ChildStdout,
    pub(super) commands: ChildStdin,
    pub(super) diagnostics: ChildStderr,
}

/// Start `command`, in a process group of its own where the system has them.
pub(super) fn spawn_connected(command: &mut Command) -> io::Result<Connected> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.spawn()?;
    Ok(Connected {
        commands: child.stdin.take().expect("stdin was piped"),
        answers: child.stdout.take().expect("stdout was piped"),
        diagnostics: child.stderr.take().expect("stderr was piped"),
        child,
    })
}

/// The adapter's log, which only the engine's user can read.
pub(super) fn open_log(path: &Path) -> io::Result<File> {
    let mut log = OpenOptions::new();
    log.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        log.mode(0o600);
    }
    log.open(path)
}

/// Copy the adapter's standard error to its log until it ends.
pub(super) fn archive_diagnostics(
    diagnostics: ChildStderr,
    log: File,
    label: &str,
) -> io::Result<()> {
    let log = Arc::new(std::sync::Mutex::new(log));
    let label = label.to_string();
    std::thread::Builder::new()
        .name("kapsl-adapter-stderr".to_string())
        .spawn(move || drain_child_output(diagnostics, log, &label, "stderr"))?;
    Ok(())
}

/// Starts adapters as processes of this system.
pub(crate) struct ProcessLauncher;

impl AdapterLauncher for ProcessLauncher {
    fn launch(&self, spec: &AdapterProcessSpec) -> io::Result<LaunchedAdapter> {
        let (process, answers, commands) = AdapterProcess::spawn(spec)?;
        Ok(LaunchedAdapter {
            adapter: Box::new(process),
            answers: Box::new(answers),
            commands: Box::new(commands),
            devices: DeviceNumbers::Engine,
        })
    }
}

/// A running adapter and the processes it started.
pub(crate) struct AdapterProcess {
    child: Mutex<Child>,
    id: u32,
    label: String,
    stop_grace: Duration,
}

impl AdapterProcess {
    /// Start the adapter. Returns it with its standard output, where its
    /// answers arrive, and its standard input, where commands go.
    pub(crate) fn spawn(spec: &AdapterProcessSpec) -> io::Result<(Self, ChildStdout, ChildStdin)> {
        let log = open_log(&spec.log_path)?;
        let mut command = Command::new(&spec.entrypoint);
        command
            .args(&spec.arguments)
            .arg(PROTOCOL_ARGUMENT)
            .current_dir(&spec.working_dir)
            .envs(spec.environment.iter().cloned());
        let Connected {
            child,
            answers,
            commands,
            diagnostics,
        } = spawn_connected(&mut command)?;
        let id = child.id();
        let process = Self {
            child: Mutex::new(child),
            id,
            label: spec.label.clone(),
            stop_grace: spec.stop_grace,
        };

        // On failure `process` is dropped, which stops the adapter.
        archive_diagnostics(diagnostics, log, &spec.label)?;
        log::info!(
            "Started adapter {} as process {id}, log {}",
            spec.label,
            spec.log_path.display()
        );
        Ok((process, answers, commands))
    }
}

impl RunningAdapter for AdapterProcess {
    fn try_wait(&self) -> io::Result<Option<ExitStatus>> {
        self.child.lock().try_wait()
    }

    /// Stop every process in the adapter's group, and prove that the group
    /// is gone.
    fn stop(&self) -> bool {
        let mut child = self.child.lock();
        #[cfg(unix)]
        {
            stop_process_group(&mut child, self.stop_grace, &self.label)
        }
        #[cfg(not(unix))]
        {
            // Without process groups only the adapter itself can be stopped.
            let _ = (self.stop_grace, &self.label);
            if child.try_wait().ok().flatten().is_none() {
                let _ = child.kill();
                let _ = child.wait();
            }
            true
        }
    }

    /// The adapter's process, whose ID is also the ID of its process group.
    fn running(&self) -> Option<RunningBackend> {
        Some(RunningBackend::Process { pid: self.id })
    }
}

impl Drop for AdapterProcess {
    fn drop(&mut self) {
        if !self.stop() {
            log::error!(
                "adapter {} was dropped while its process group {} is still alive",
                self.label,
                self.id
            );
        }
    }
}

/// Ask the group of `child` to stop, kill it after `grace`, and report
/// whether no live process of the group is left.
#[cfg(unix)]
fn stop_process_group(child: &mut Child, grace: Duration, label: &str) -> bool {
    use crate::process_group_alive;

    let group = child.id() as i32;
    let gone_within = |child: &mut Child, wait: Duration| {
        let deadline = Instant::now() + wait;
        loop {
            // Reaps the adapter once it has exited, so it does not count as
            // a live member of its group.
            let _ = child.try_wait();
            if !process_group_alive(group) {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    };

    if gone_within(child, Duration::ZERO) {
        return true;
    }
    // SAFETY: `kill` with a negative id signals a process group and touches
    // no memory of this process.
    unsafe {
        let _ = libc::kill(-group, libc::SIGTERM);
    }
    if gone_within(child, grace) {
        return true;
    }
    // SAFETY: as above.
    unsafe {
        let _ = libc::kill(-group, libc::SIGKILL);
    }
    let _ = child.kill();
    let _ = child.wait();
    if gone_within(child, KILL_WAIT) {
        return true;
    }
    log::error!("process group {group} of adapter {label} still exists after it was killed");
    false
}

#[cfg(all(test, unix))]
mod tests;
