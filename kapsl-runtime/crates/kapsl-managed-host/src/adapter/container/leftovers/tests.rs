//! The search for leftover containers against the stand-in for `docker` of
//! the launcher's tests.

use super::super::tests::FakeDocker;
use super::*;
use std::process::{Child, Command};
use std::time::Instant;

const GRACE: Duration = Duration::from_millis(200);

/// A machine with the stand-in for `docker` and one directory of notes.
struct Machine {
    docker: FakeDocker,
    notes: tempfile::TempDir,
}

impl Machine {
    fn new() -> Self {
        Self {
            docker: FakeDocker::new(),
            notes: tempfile::tempdir().unwrap(),
        }
    }

    /// A container as an engine creates it. `engine` is what its label says.
    fn container(&self, name: &str, engine: &str, state: &str) {
        self.docker.add(
            name,
            &[
                (ENGINE_PID_LABEL, "1"),
                (ENGINE_LABEL, engine),
                (CONTAINER_LABEL, name),
            ],
            state,
        );
    }

    fn note(&self, name: &str, engine: &str) {
        std::fs::write(self.notes.path().join(name), engine).unwrap();
    }

    fn has_note(&self, name: &str) -> bool {
        self.notes.path().join(name).exists()
    }

    fn start_engine(&self, expected: bool) -> Leftovers {
        let directories = [self.notes.path().to_path_buf()];
        remove_leftovers_within(&self.docker.docker(), &directories, expected, GRACE)
    }
}

fn here() -> EngineIdentity {
    EngineIdentity::current().unwrap()
}

fn sleeper() -> (Child, EngineIdentity) {
    let child = Command::new("sleep").arg("600").spawn().unwrap();
    let identity = EngineIdentity::of(child.id() as i32).unwrap();
    (child, identity)
}

/// The identity of a process that ran and was killed.
fn killed_engine() -> String {
    let (mut child, identity) = sleeper();
    child.kill().unwrap();
    child.wait().unwrap();
    identity.to_string()
}

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| name.to_string()).collect()
}

#[test]
fn the_containers_of_a_killed_engine_are_removed_and_those_of_a_live_one_are_not() {
    let machine = Machine::new();
    let (mut other, live) = sleeper();
    let killed = killed_engine();
    machine.container("kapsl-dead-1", &killed, "running");
    machine.container("kapsl-dead-2", &killed, "created");
    machine.container("kapsl-live", &live.to_string(), "running");
    machine.container("kapsl-own", &here().to_string(), "running");
    machine.note("kapsl-dead-1", &killed);
    machine.note("kapsl-live", &live.to_string());

    let mut outcome = machine.start_engine(false);
    outcome.removed.sort();
    assert_eq!(outcome.removed, names(&["kapsl-dead-1", "kapsl-dead-2"]));
    assert!(outcome.stuck.is_empty() && outcome.unclear.is_empty());
    assert_eq!(machine.docker.names(), ["kapsl-live", "kapsl-own"]);
    assert!(!machine.has_note("kapsl-dead-1"));
    assert!(machine.has_note("kapsl-live"));

    other.kill().unwrap();
    other.wait().unwrap();
}

#[test]
fn a_container_whose_engine_is_in_doubt_is_kept() {
    let machine = Machine::new();
    let killed = killed_engine();
    let mut elsewhere = EngineIdentity::parse(&killed).unwrap();
    elsewhere.pid_namespace = "pid:[1]".to_string();
    let mut other_boot = EngineIdentity::parse(&killed).unwrap();
    other_boot.boot = "another-boot".to_string();

    machine.container("kapsl-elsewhere", &elsewhere.to_string(), "running");
    machine.container("kapsl-other-boot", &other_boot.to_string(), "running");
    machine.container("kapsl-nonsense", "1", "running");
    machine
        .docker
        .add("kapsl-no-engine", &[(ENGINE_PID_LABEL, "1")], "running");
    // Started by a person from an image made of a pack's container.
    machine.docker.add(
        "mine",
        &[
            (ENGINE_PID_LABEL, "1"),
            (ENGINE_LABEL, killed.as_str()),
            (CONTAINER_LABEL, "kapsl-1"),
        ],
        "running",
    );
    machine.note("kapsl-elsewhere", &elsewhere.to_string());

    let mut outcome = machine.start_engine(false);
    outcome.unclear.sort();
    let all = names(&[
        "kapsl-elsewhere",
        "kapsl-no-engine",
        "kapsl-nonsense",
        "kapsl-other-boot",
        "mine",
    ]);
    assert_eq!(outcome.unclear, all);
    assert!(outcome.removed.is_empty() && outcome.stuck.is_empty());
    assert_eq!(machine.docker.names(), all);
    let commands = machine.docker.commands();
    assert!(!commands
        .iter()
        .any(|command| command == "stop" || command == "rm"));
    // The next start asks again.
    assert!(machine.has_note("kapsl-elsewhere"));
}

#[test]
fn a_container_that_ended_before_a_restart_of_the_machine_is_removed() {
    let machine = Machine::new();
    let mut before = here();
    before.boot = "another-boot".to_string();
    machine.container("kapsl-before", &before.to_string(), "exited");
    machine.note("kapsl-before", &before.to_string());
    let outcome = machine.start_engine(false);
    assert_eq!(outcome.removed, names(&["kapsl-before"]));
    assert_eq!(machine.docker.containers(), 0);
}

#[test]
fn a_container_that_kapsl_did_not_create_is_neither_touched_nor_named() {
    let machine = Machine::new();
    machine.docker.add("kapsl-lookalike", &[], "running");
    machine
        .docker
        .add("database", &[("com.example.engine", "1")], "running");
    assert_eq!(machine.start_engine(true), Leftovers::default());
    assert_eq!(machine.docker.names(), ["database", "kapsl-lookalike"]);
}

#[test]
fn a_container_that_cannot_be_removed_does_not_stop_the_engine() {
    let machine = Machine::new();
    let killed = killed_engine();
    machine.container("kapsl-dead", &killed, "running");
    machine.note("kapsl-dead", &killed);
    machine.docker.set("keeps", true);
    let outcome = machine.start_engine(false);
    assert_eq!(outcome.stuck, names(&["kapsl-dead"]));
    assert!(outcome.removed.is_empty());

    // The note is still there, so the next start tries again.
    machine.docker.set("keeps", false);
    let outcome = machine.start_engine(false);
    assert_eq!(outcome.removed, names(&["kapsl-dead"]));
    assert!(!machine.has_note("kapsl-dead"));
}

#[test]
fn docker_is_asked_only_when_something_suggests_it() {
    let machine = Machine::new();
    // The stand-in was called once, to see that it can be run.
    let calls = machine.docker.commands().len();
    machine.note("kapsl-own", &here().to_string());
    machine.note(".kapsl-unfinished", "");
    assert_eq!(machine.start_engine(false), Leftovers::default());
    assert_eq!(machine.docker.commands().len(), calls);

    assert_eq!(machine.start_engine(true), Leftovers::default());
    assert_eq!(machine.docker.commands().len(), calls + 1);

    // A note whose container is gone is asked about once.
    machine.note("kapsl-dead", &killed_engine());
    assert_eq!(machine.start_engine(false), Leftovers::default());
    assert_eq!(machine.start_engine(false), Leftovers::default());
    assert_eq!(machine.docker.commands().len(), calls + 2);
    assert!(machine.has_note("kapsl-own"));
}

#[test]
fn an_engine_starts_without_docker_or_with_one_that_does_not_answer() {
    let machine = Machine::new();
    let directories = [machine.notes.path().to_path_buf()];
    let missing = Docker::at(machine.notes.path().join("no-docker"));
    machine.note("kapsl-dead", &killed_engine());
    for expected in [false, true] {
        assert_eq!(
            remove_leftovers_within(&missing, &directories, expected, GRACE),
            Leftovers::default()
        );
    }
    machine.docker.set("unreachable", true);
    assert_eq!(machine.start_engine(true), Leftovers::default());
    // Nothing was learned about the container.
    assert!(machine.has_note("kapsl-dead"));
}

#[test]
fn an_engine_is_gone_only_when_its_own_process_is() {
    let here = here();
    assert_eq!(here.state(&here), EngineState::Running);
    assert_eq!(EngineIdentity::parse(&here.to_string()), Some(here.clone()));

    // The same process ID, given to a later process.
    let mut earlier = here.clone();
    earlier.started += 1;
    assert_eq!(earlier.state(&here), EngineState::Gone);

    let (mut child, identity) = sleeper();
    assert_eq!(identity.state(&here), EngineState::Running);
    child.kill().unwrap();
    // It has ended before its parent waits for it.
    let deadline = Instant::now() + Duration::from_secs(10);
    while identity.state(&here) != EngineState::Gone {
        assert!(Instant::now() < deadline, "a killed process counts as live");
        std::thread::sleep(Duration::from_millis(10));
    }
    child.wait().unwrap();
    assert_eq!(identity.state(&here), EngineState::Gone);

    for nonsense in ["", "7", "boot/pid:[1]/0/5", "boot/pid:[1]/7/5/6", "//7/5"] {
        assert_eq!(EngineIdentity::parse(nonsense), None, "{nonsense}");
    }
}

#[test]
fn the_start_time_is_read_behind_any_command_name() {
    let stat = "101 (a (b) c) S 10 77 77 0 -1 4194560 1 0 0 0 5 6 0 0 20 0 1 0 98765 1000 10";
    assert_eq!(parse_stat(stat), Some(('S', 98765)));
    assert_eq!(parse_stat("101 (a) S 10"), None);
}

#[test]
fn only_real_directories_with_the_prefix_are_searched() {
    let parent = tempfile::tempdir().unwrap();
    let path = |name: &str| parent.path().join(name);
    std::fs::create_dir(path("engine-1")).unwrap();
    std::fs::create_dir(path("other")).unwrap();
    std::fs::write(path("engine-file"), "").unwrap();
    std::os::unix::fs::symlink(path("other"), path("engine-link")).unwrap();
    assert_eq!(
        engine_directories(parent.path(), "engine-", true),
        [path("engine-1")]
    );
    assert!(engine_directories(&path("missing"), "", false).is_empty());
}
