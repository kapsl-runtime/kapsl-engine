//! The launcher against a stand-in for `docker`: a script that runs the
//! entrypoint as a process of this system, keeps the state of its containers
//! in a directory, and can be told to misbehave.

use super::super::launcher::AdapterLauncher;
use super::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const WAIT: Duration = Duration::from_secs(10);

const IMAGE: &str = "registry.example.com/server@sha256:\
                     4444444444444444444444444444444444444444444444444444444444444444";

/// Every call appends its arguments to `calls`, one line each. A container is
/// the directory `containers/<id>`.
///
/// A container added by `FakeDocker::add` has its `state` in a file.
///
/// - `no-image`: `create` fails.
/// - `unreachable`: every question fails, as without a Docker daemon.
/// - `keeps`: `stop` and `rm` fail, as for a process that cannot be killed.
/// - `hangs`: no call goes on until it is taken back.
const SCRIPT: &str = r##"#!/bin/sh
state='@STATE@'
printf '%s\n' "$*" >> "$state/calls"
while [ -e "$state/hangs" ]; do sleep 0.05; done
command=$1; shift
for last; do :; done
container="$state/containers/$last"
case $command in
create)
  if [ -e "$state/no-image" ]; then echo "No such image" >&2; exit 1; fi
  printf '%s\n' "$@" > "$state/create"
  : > "$state/labels"
  while [ $# -gt 2 ]; do
    case $1 in
    --name) name=$2 ;;
    --label) printf '%s\n' "$2" >> "$state/labels" ;;
    --workdir) workdir=$2 ;;
    --entrypoint) entrypoint=$2 ;;
    esac
    shift
  done
  count=$(ls "$state/containers" | wc -l)
  id=$(printf '%064x' $((count + 1)))
  mkdir "$state/containers/$id"
  mv "$state/labels" "$state/containers/$id/labels"
  echo "$name" > "$state/containers/$id/name"
  echo "$workdir" > "$state/containers/$id/workdir"
  echo "$entrypoint" > "$state/containers/$id/entrypoint"
  echo "$last" > "$state/containers/$id/argument"
  echo "WARNING: something about the kernel" >&2
  echo "$id"
  ;;
start)
  cd "$(cat "$container/workdir")" || exit 1
  exec 3<&0
  setsid "$(cat "$container/entrypoint")" "$(cat "$container/argument")" <&3 3<&- &
  pid=$!
  exec 3<&-
  echo $pid > "$container/pid"
  wait $pid
  code=$?
  echo $code 2> /dev/null > "$container/exit"
  exit $code
  ;;
stop | rm)
  [ -e "$state/keeps" ] && { echo "cannot kill container" >&2; exit 1; }
  if [ -e "$container/pid" ]; then
    signal=TERM; [ $command = rm ] && signal=KILL
    # `dash` takes a `--` only after `-s`.
    kill -s $signal -- "-$(cat "$container/pid")" 2> /dev/null
  fi
  [ $command = rm ] && [ -d "$container" ] && mv "$container" "$state/gone-$$"
  exit 0
  ;;
ps)
  [ -e "$state/unreachable" ] && { echo "Cannot connect to the Docker daemon" >&2; exit 1; }
  case "$*" in
  *--format*)
    label() { sed -n "s|^$1=||p" "$container/labels"; }
    for container in "$state"/containers/*; do
      [ -d "$container" ] || continue
      [ -n "$(label ai.kapsl.engine-pid)" ] || continue
      if [ -e "$container/state" ]; then status=$(cat "$container/state")
      elif [ -e "$container/exit" ]; then status=exited
      elif [ -e "$container/pid" ]; then status=running
      else status=created; fi
      printf '%s\t%s\t%s\t%s\t%s\n' "${container##*/}" "$(cat "$container/name")" \
        "$status" "$(label ai.kapsl.engine)" "$(label ai.kapsl.container)"
    done
    ;;
  *) ls "$state/containers" ;;
  esac
  ;;
inspect)
  [ -e "$state/unreachable" ] && { echo "Cannot connect to the Docker daemon" >&2; exit 1; }
  [ -d "$container" ] || { echo "No such container" >&2; exit 1; }
  if [ -e "$container/exit" ]; then echo "exited $(cat "$container/exit")"
  elif [ -e "$container/pid" ]; then echo "running 0"
  else echo "created 0"; fi
  ;;
esac
"##;

/// The stand-in, with its state in a directory of its own.
pub(in super::super) struct FakeDocker {
    directory: tempfile::TempDir,
}

impl FakeDocker {
    pub(in super::super) fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("containers")).unwrap();
        let script = SCRIPT.replace("@STATE@", directory.path().to_str().unwrap());
        write_script(&directory.path().join("docker"), &script);
        Self { directory }
    }

    pub(in super::super) fn docker(&self) -> Docker {
        Docker::at(self.directory.path().join("docker"))
    }

    /// Make the stand-in misbehave, or stop it from doing so.
    pub(in super::super) fn set(&self, what: &str, on: bool) {
        let path = self.directory.path().join(what);
        if on {
            std::fs::write(path, "").unwrap();
        } else {
            std::fs::remove_file(path).unwrap();
        }
    }

    /// How many containers there are.
    pub(in super::super) fn containers(&self) -> usize {
        let containers = self.directory.path().join("containers");
        std::fs::read_dir(containers).unwrap().count()
    }

    /// Add a container that nobody here created, in this state.
    pub(in super::super) fn add(&self, name: &str, labels: &[(&str, &str)], state: &str) {
        let id = format!("{:064x}", self.containers() + 1);
        let container = self.directory.path().join("containers").join(id);
        std::fs::create_dir(&container).unwrap();
        let labels: String = labels
            .iter()
            .map(|(key, value)| format!("{key}={value}\n"))
            .collect();
        for (file, text) in [
            ("name", name),
            ("labels", labels.as_str()),
            ("state", state),
        ] {
            std::fs::write(container.join(file), text).unwrap();
        }
    }

    /// The names of the containers, sorted.
    pub(in super::super) fn names(&self) -> Vec<String> {
        let containers = std::fs::read_dir(self.directory.path().join("containers")).unwrap();
        let mut names: Vec<String> = containers
            .map(|container| std::fs::read_to_string(container.unwrap().path().join("name")))
            .map(|name| name.unwrap().trim().to_string())
            .collect();
        names.sort();
        names
    }

    /// The arguments of the last `docker create`.
    pub(in super::super) fn created_with(&self) -> Vec<String> {
        let arguments = std::fs::read_to_string(self.directory.path().join("create")).unwrap();
        arguments.lines().map(str::to_string).collect()
    }

    /// The first words of the calls so far.
    pub(in super::super) fn commands(&self) -> Vec<String> {
        let calls = std::fs::read_to_string(self.directory.path().join("calls")).unwrap();
        calls
            .lines()
            .filter_map(|call| call.split(' ').next())
            .map(str::to_string)
            .collect()
    }
}

/// Write a script and wait until it can be run: a process that another test
/// forks at that moment holds it open for an instant.
fn write_script(path: &Path, script: &str) {
    std::fs::write(path, script).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let deadline = Instant::now() + WAIT;
    while let Err(error) = Command::new(path).arg("version").output() {
        assert!(
            error.kind() == io::ErrorKind::ExecutableFileBusy && Instant::now() < deadline,
            "{error}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// An adapter that is a shell script, in a pack of its own.
struct Pack {
    directory: tempfile::TempDir,
    docker: FakeDocker,
    ids: ContainerIds,
}

impl Pack {
    fn new(script: &str) -> Self {
        let directory = tempfile::tempdir().unwrap();
        for name in ["pack", "model", "replica"] {
            std::fs::create_dir(directory.path().join(name)).unwrap();
        }
        // It runs its part only when it is asked to speak the protocol, and
        // not when `write_script` tries it.
        let script = format!("#!/bin/sh\n[ \"$1\" = {PROTOCOL_ARGUMENT} ] || exit 0\n{script}\n");
        write_script(&directory.path().join("pack/adapter"), &script);
        Self {
            directory,
            docker: FakeDocker::new(),
            ids: ContainerIds::default(),
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    fn launcher(&self) -> ContainerLauncher {
        ContainerLauncher {
            docker: self.docker.docker(),
            image: IMAGE.to_string(),
            shm_bytes: None,
            pack_root: self.path("pack"),
            model: vec![Mount::same_path(&self.path("model"))],
            gpus: None,
            kv_control_socket: None,
            labels: vec![("ai.kapsl.model", "7".to_string())],
            notes: self.path("notes"),
            ids: Arc::clone(&self.ids),
        }
    }

    fn spec(&self) -> AdapterProcessSpec {
        AdapterProcessSpec {
            entrypoint: self.path("pack/adapter"),
            arguments: Vec::new(),
            working_dir: self.path("replica"),
            log_path: self.path("replica/adapter.log"),
            environment: vec![("KAPSL_TEST_VALUE".into(), "a secret".into())],
            label: "test/cpu model 7 replica 0".to_string(),
            stop_grace: Duration::from_millis(200),
        }
    }

    fn launch(&self) -> LaunchedAdapter {
        self.launcher().launch(&self.spec()).unwrap()
    }

    /// The containers the engine counts as its own, by number.
    fn listed(&self) -> Vec<u64> {
        let number = |id: &String| u64::from_str_radix(id, 16).unwrap();
        self.ids.lock().iter().map(number).collect()
    }

    /// Wait until the adapter's script has written `text` to its log.
    fn wait_for_log(&self, text: &str) {
        wait_until(&format!("the adapter logged {text}"), || {
            std::fs::read_to_string(self.path("replica/adapter.log"))
                .unwrap()
                .contains(text)
        });
    }
}

fn wait_until(what: &str, mut holds: impl FnMut() -> bool) {
    let deadline = Instant::now() + WAIT;
    while !holds() {
        assert!(Instant::now() < deadline, "waited in vain until {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn wait_for_exit(adapter: &dyn RunningAdapter) -> ExitStatus {
    let deadline = Instant::now() + WAIT;
    loop {
        if let Some(status) = adapter.try_wait().unwrap() {
            return status;
        }
        assert!(Instant::now() < deadline, "the adapter did not exit");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn launch_error(pack: &Pack, launcher: &ContainerLauncher) -> String {
    match launcher.launch(&pack.spec()) {
        Ok(_) => panic!("the adapter started"),
        Err(error) => error.to_string(),
    }
}

/// `flag` and `value` next to each other among the arguments.
fn has(arguments: &[String], flag: &str, value: &str) -> bool {
    arguments
        .windows(2)
        .any(|pair| pair[0] == flag && pair[1] == value)
}

#[test]
fn the_adapter_talks_through_the_container_and_its_exit_is_the_containers() {
    let pack = Pack::new(r#"echo "in $(pwd)" >&2; read line; echo "got $line"; exit 3"#);
    let LaunchedAdapter {
        adapter,
        answers,
        mut commands,
        ..
    } = pack.launch();
    commands.write_all(b"hello\n").unwrap();
    let mut answer = String::new();
    BufReader::new(answers).read_line(&mut answer).unwrap();
    assert_eq!(answer, "got hello\n");
    // A person finds the adapter by its container's name or ID, and sees
    // the image as the pack pins it.
    match adapter.running() {
        Some(RunningBackend::Container { name, id, image }) => {
            assert!(has(&pack.docker.created_with(), "--name", &name), "{name}");
            assert_eq!(id, format!("{:064x}", 1));
            assert_eq!(image, IMAGE);
        }
        other => panic!("the adapter runs in no container: {other:?}"),
    }
    assert_eq!(wait_for_exit(&*adapter).code(), Some(3));
    pack.wait_for_log(&format!("in {}", pack.path("replica").display()));

    // An exited container still exists until it is removed.
    assert_eq!(pack.docker.containers(), 1);
    assert!(adapter.stop());
    assert_eq!(pack.docker.containers(), 0);
    assert_eq!(adapter.try_wait().unwrap().unwrap().code(), Some(3));
}

#[test]
fn the_container_is_locked_down_and_sees_only_its_own_files() {
    let pack = Pack::new("exit 0");
    let mut launcher = pack.launcher();
    launcher.shm_bytes = Some(1 << 30);
    assert!(launcher.launch(&pack.spec()).unwrap().adapter.stop());

    let arguments = pack.docker.created_with();
    let path = |name: &str| pack.path(name).display().to_string();
    for (flag, value) in [
        ("--pull", "never"),
        ("--log-driver", "none"),
        ("--network", "none"),
        ("--cap-drop", "ALL"),
        ("--security-opt", "no-new-privileges"),
        ("--shm-size", "1073741824"),
        ("--label", "ai.kapsl.model=7"),
        ("--env", "NVIDIA_VISIBLE_DEVICES=void"),
        ("--workdir", &path("replica")),
        ("--entrypoint", &path("pack/adapter")),
        ("--env", &format!("HOME={}", path("replica"))),
    ] {
        assert!(
            has(&arguments, flag, value),
            "{flag} {value}: {arguments:?}"
        );
    }
    for (name, read_only) in [("pack", true), ("model", true), ("replica", false)] {
        let mount = Mount::same_path(&pack.path(name));
        assert!(has(
            &arguments,
            "--mount",
            &mount.argument(read_only).unwrap()
        ));
    }
    let mounts = arguments.iter().filter(|flag| *flag == "--mount").count();
    assert_eq!(mounts, 3);
    assert!(!arguments.iter().any(|argument| argument == "--gpus"));
    // The image is the last argument but one, and only its digest names it.
    assert_eq!(arguments[arguments.len() - 2..], [IMAGE, PROTOCOL_ARGUMENT]);

    // A value the engine passes on is not in anybody's process list.
    assert!(has(&arguments, "--env", "KAPSL_TEST_VALUE"));
    assert!(!arguments
        .iter()
        .any(|argument| argument.contains("a secret")));
}

#[test]
fn a_backend_that_takes_its_kv_memory_from_the_engine_reaches_the_control_socket() {
    let pack = Pack::new("exit 0");
    let socket = pack.path("kv-control.sock");
    let mut launcher = pack.launcher();
    launcher.kv_control_socket = Some(socket.clone());
    assert!(launcher.launch(&pack.spec()).unwrap().adapter.stop());

    // At the path the engine names in `kv_connection`, and not to write to.
    let arguments = pack.docker.created_with();
    let mount = Mount::same_path(&socket).argument(true).unwrap();
    assert!(has(&arguments, "--mount", &mount), "{arguments:?}");
    let mounts = arguments.iter().filter(|flag| *flag == "--mount").count();
    assert_eq!(mounts, 4);
}

#[test]
fn the_adapter_numbers_the_replicas_gpus_from_zero() {
    let pack = Pack::new("exit 0");
    let machine = [(1, "c1"), (3, "02")].map(|(id, bus)| cuda_device(id, bus));
    let mut launcher = pack.launcher();
    launcher.gpus = Some(ContainerGpus::find(&[1, 3], &machine).unwrap());
    let launched = launcher.launch(&pack.spec()).unwrap();
    assert!(matches!(&launched.devices, DeviceNumbers::FromZero(ids) if ids == &[1, 3]));
    assert!(launched.adapter.stop());

    let arguments = pack.docker.created_with();
    assert!(has(&arguments, "--gpus", "\"device=GPU-1,GPU-3\""));
    assert!(has(&arguments, "--env", "CUDA_VISIBLE_DEVICES=1,0"));
    assert!(has(&arguments, "--env", "CUDA_DEVICE_ORDER=PCI_BUS_ID"));
}

#[test]
fn an_adapter_that_ignores_the_stop_signal_is_removed_anyway() {
    let pack = Pack::new("trap '' TERM\necho up >&2\nwhile :; do sleep 1; done");
    let launched = pack.launch();
    pack.wait_for_log("up");
    assert!(launched.adapter.stop());
    assert_eq!(pack.docker.containers(), 0);
    // The connection ends with the container.
    let mut rest = Vec::new();
    BufReader::new(launched.answers)
        .read_to_end(&mut rest)
        .unwrap();
    // Stopping again has nothing left to ask Docker.
    let calls = pack.docker.commands().len();
    assert!(launched.adapter.stop());
    assert_eq!(pack.docker.commands().len(), calls);
}

#[test]
fn a_client_that_is_gone_does_not_mean_that_the_adapter_is() {
    let pack = Pack::new("trap '' HUP\necho up >&2\nwhile :; do sleep 1; done");
    let launcher = pack.launcher();
    let spec = pack.spec();
    let name = container_name();
    let create = launcher.create_command(&spec, &name).unwrap();
    let id = launcher.docker.create(create, CREATE_DEADLINE).unwrap();
    let mut start = launcher.docker.command();
    start.args(["start", "--attach", "--interactive", &id]);
    let mut connected = spawn_connected(&mut start).unwrap();
    let mut line = String::new();
    BufReader::new(connected.diagnostics)
        .read_line(&mut line)
        .unwrap();
    assert_eq!(line, "up\n");

    // The client dies alone, as after a crash of it.
    connected.child.kill().unwrap();
    connected.child.wait().unwrap();
    let adapter = ContainerAdapter {
        docker: launcher.docker.clone(),
        id,
        name,
        image: launcher.image.clone(),
        note: None,
        ids: Arc::clone(&launcher.ids),
        label: spec.label.clone(),
        stop_grace: spec.stop_grace,
        state: Mutex::new(AdapterState {
            client: connected.child,
            exited: None,
            gone: false,
        }),
    };
    assert!(adapter.try_wait().unwrap().is_none());
    assert!(adapter.stop());
    assert_eq!(pack.docker.containers(), 0);
}

#[test]
fn nothing_is_proven_while_the_container_is_listed_or_docker_is_silent() {
    for trouble in ["keeps", "unreachable"] {
        let pack = Pack::new("echo up >&2\nsleep 600");
        let launched = pack.launch();
        pack.wait_for_log("up");
        pack.docker.set(trouble, true);
        assert!(!launched.adapter.stop(), "{trouble}");
        // A later stop tries again.
        pack.docker.set(trouble, false);
        assert!(launched.adapter.stop(), "{trouble}");
        assert_eq!(pack.docker.containers(), 0, "{trouble}");
    }
}

/// The processes of a container may hold GPU memory for as long as Docker
/// lists it, so for that long the engine has to know them as its own.
#[test]
fn a_container_is_the_engines_own_until_docker_no_longer_lists_it() {
    let pack = Pack::new("echo up >&2\nread line\nexit 3");
    let mut launched = pack.launch();
    pack.wait_for_log("up");
    assert_eq!(pack.listed(), [1]);

    // Also when its adapter has exited, and when it could not be removed.
    launched.commands.write_all(b"exit\n").unwrap();
    wait_for_exit(&*launched.adapter);
    assert_eq!(pack.listed(), [1]);
    pack.docker.set("keeps", true);
    assert!(!launched.adapter.stop());
    assert_eq!(pack.listed(), [1]);
    let other = pack.launch();
    assert_eq!(pack.listed(), [1, 2]);

    pack.docker.set("keeps", false);
    assert!(launched.adapter.stop());
    assert_eq!(pack.listed(), [2]);
    drop(other);
    assert!(pack.listed().is_empty());

    // Nothing is listed for a container that was never created.
    pack.docker.set("no-image", true);
    launch_error(&pack, &pack.launcher());
    assert!(pack.listed().is_empty());
}

#[test]
fn dropping_the_adapter_removes_its_container() {
    let pack = Pack::new("echo up >&2\nsleep 600");
    let launched = pack.launch();
    pack.wait_for_log("up");
    drop(launched);
    assert_eq!(pack.docker.containers(), 0);
}

#[test]
fn a_container_is_noted_until_it_is_gone() {
    let pack = Pack::new("echo up >&2\nsleep 600");
    let notes = || -> Vec<String> {
        std::fs::read_dir(pack.path("notes"))
            .unwrap()
            .map(|note| note.unwrap().file_name().into_string().unwrap())
            .collect()
    };
    let launched = pack.launch();
    pack.wait_for_log("up");
    assert_eq!(notes(), pack.docker.names());

    // An engine that starts now sees that this one runs.
    let found = remove_leftovers(&pack.docker.docker(), &[pack.path("notes")], true);
    assert!(found.removed.is_empty() && found.unclear.is_empty());
    assert_eq!(pack.docker.containers(), 1);

    pack.docker.set("keeps", true);
    assert!(!launched.adapter.stop());
    assert_eq!(notes().len(), 1);
    pack.docker.set("keeps", false);
    assert!(launched.adapter.stop());
    assert!(notes().is_empty());

    // Nor does a container that was never created leave a note.
    pack.docker.set("no-image", true);
    launch_error(&pack, &pack.launcher());
    let mut launcher = pack.launcher();
    launcher.docker = Docker::at(pack.path("no-docker"));
    launch_error(&pack, &launcher);
    assert!(notes().is_empty());
}

/// Do `work` on the only worker of the runtime while Docker does not answer
/// its `command`, and check that the runtime runs another task meanwhile.
async fn while_docker_hangs<T: Send + 'static>(
    pack: &Arc<Pack>,
    command: &str,
    work: impl FnOnce(&Pack) -> T + Send + 'static,
) -> T {
    pack.docker.set("hangs", true);
    let its_pack = Arc::clone(pack);
    let work = tokio::spawn(async move { work(&its_pack) });
    wait_until(&format!("docker was asked to {command}"), || {
        pack.docker.commands().iter().any(|call| call == command)
    });
    let other = tokio::spawn(async {});
    wait_until("another task ran", || other.is_finished());
    pack.docker.set("hangs", false);
    work.await.unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_docker_that_takes_its_time_does_not_hold_up_the_runtime() {
    let pack = Arc::new(Pack::new("echo up >&2\nsleep 600"));
    let launched = while_docker_hangs(&pack, "create", Pack::launch).await;
    pack.wait_for_log("up");
    assert!(while_docker_hangs(&pack, "stop", move |_| launched.adapter.stop()).await);
    assert_eq!(pack.docker.containers(), 0);
}

#[test]
fn a_container_that_cannot_be_created_is_an_error_and_leaves_nothing() {
    let pack = Pack::new("exit 0");
    pack.docker.set("no-image", true);
    let error = launch_error(&pack, &pack.launcher());
    assert!(
        error.starts_with("`docker create` failed (exit status: 1): No such image"),
        "{error}"
    );
    assert_eq!(pack.docker.containers(), 0);
    let commands = pack.docker.commands();
    assert!(!commands.iter().any(|command| command == "start"));
    assert_eq!(commands.last().unwrap(), "rm");

    let mut launcher = pack.launcher();
    launcher.docker = Docker::at(pack.path("no-docker"));
    let error = launch_error(&pack, &launcher);
    assert!(error.contains("`docker` was not found"), "{error}");
}
