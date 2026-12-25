//! Adapter processes that are shell scripts: what matters here is the
//! process group, not the protocol.

use super::*;
use crate::process_group_alive;
use std::io::{BufRead, BufReader};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

/// An adapter whose entrypoint is `script`, in a directory of its own.
fn adapter(directory: &Path, script: &str, stop_grace: Duration) -> AdapterProcessSpec {
    let entrypoint = directory.join("adapter");
    std::fs::write(&entrypoint, format!("#!/bin/sh\n{script}\n")).unwrap();
    std::fs::set_permissions(&entrypoint, std::fs::Permissions::from_mode(0o755)).unwrap();
    AdapterProcessSpec {
        entrypoint,
        arguments: Vec::new(),
        working_dir: directory.to_path_buf(),
        log_path: directory.join("adapter.log"),
        environment: vec![("KAPSL_TEST_VALUE".into(), "from the engine".into())],
        label: "test/cpu model 7 replica 0".to_string(),
        stop_grace,
    }
}

/// Start the adapter. Its script was just written, and a process that
/// another test forks at that moment holds the script open for writing for
/// an instant, which makes the system refuse to run it.
fn spawn(spec: &AdapterProcessSpec) -> (AdapterProcess, ChildStdout, ChildStdin) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match AdapterProcess::spawn(spec) {
            Err(error)
                if error.kind() == io::ErrorKind::ExecutableFileBusy
                    && Instant::now() < deadline =>
            {
                std::thread::sleep(Duration::from_millis(10));
            }
            outcome => return outcome.unwrap(),
        }
    }
}

/// The adapter's process group, which has the ID of its process.
fn group_of(process: &AdapterProcess) -> i32 {
    match process.running() {
        Some(RunningBackend::Process { pid }) => pid as i32,
        other => panic!("the adapter runs in no process: {other:?}"),
    }
}

fn wait_for_exit(process: &AdapterProcess) -> ExitStatus {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = process.try_wait().unwrap() {
            return status;
        }
        assert!(Instant::now() < deadline, "the adapter did not exit");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn the_adapter_starts_with_the_protocol_argument_in_its_own_directory() {
    let directory = tempfile::tempdir().unwrap();
    let spec = adapter(
        directory.path(),
        r#"echo "argument=$1 value=$KAPSL_TEST_VALUE" >&2; pwd; read line; echo "got $line"; exit 3"#,
        STOP_GRACE,
    );
    let (process, answers, mut commands) = spawn(&spec);
    let mut answers = BufReader::new(answers).lines();
    let working_dir = answers.next().unwrap().unwrap();
    assert_eq!(
        Path::new(&working_dir).canonicalize().unwrap(),
        directory.path().canonicalize().unwrap()
    );

    use std::io::Write;
    commands.write_all(b"hello\n").unwrap();
    assert_eq!(answers.next().unwrap().unwrap(), "got hello");
    assert_eq!(wait_for_exit(&process).code(), Some(3));
    assert!(process.stop());

    // The pipe is drained by a thread; it is done when the adapter is gone.
    let deadline = Instant::now() + Duration::from_secs(10);
    let expected = "argument=--kapsl-managed-protocol=1 value=from the engine\n";
    while std::fs::read_to_string(&spec.log_path).unwrap() != expected {
        assert!(Instant::now() < deadline, "the log was not written");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn stopping_the_adapter_stops_the_processes_it_started() {
    let directory = tempfile::tempdir().unwrap();
    let spec = adapter(
        directory.path(),
        "sleep 600 &\necho started\nwait",
        STOP_GRACE,
    );
    let (process, answers, _commands) = spawn(&spec);
    let mut answers = BufReader::new(answers).lines();
    assert_eq!(answers.next().unwrap().unwrap(), "started");
    let group = group_of(&process);
    assert!(process_group_alive(group));

    let started = Instant::now();
    assert!(process.stop());
    assert!(!process_group_alive(group));
    assert!(
        started.elapsed() < STOP_GRACE,
        "the group was not asked to stop"
    );
    // Stopping again finds nothing to stop.
    assert!(process.stop());
}

#[test]
fn an_adapter_that_ignores_the_stop_signal_is_killed() {
    let directory = tempfile::tempdir().unwrap();
    let spec = adapter(
        directory.path(),
        "trap '' TERM\necho started\nwhile :; do sleep 1; done",
        Duration::from_millis(200),
    );
    let (process, answers, _commands) = spawn(&spec);
    let mut answers = BufReader::new(answers).lines();
    assert_eq!(answers.next().unwrap().unwrap(), "started");
    let group = group_of(&process);

    assert!(process.stop());
    assert!(!process_group_alive(group));
    assert!(process.try_wait().unwrap().is_some());
}

#[test]
fn dropping_the_adapter_stops_its_group() {
    let directory = tempfile::tempdir().unwrap();
    let spec = adapter(directory.path(), "echo started\nsleep 600", STOP_GRACE);
    let (process, answers, _commands) = spawn(&spec);
    let mut answers = BufReader::new(answers).lines();
    assert_eq!(answers.next().unwrap().unwrap(), "started");
    let group = group_of(&process);
    drop(process);
    assert!(!process_group_alive(group));
}

#[test]
fn an_entrypoint_that_cannot_start_is_an_error() {
    let directory = tempfile::tempdir().unwrap();
    let mut spec = adapter(directory.path(), "exit 0", STOP_GRACE);
    spec.entrypoint = directory.path().join("missing");
    assert!(AdapterProcess::spawn(&spec).is_err());
}
