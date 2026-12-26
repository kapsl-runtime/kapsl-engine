//! The `docker` command line as kapsl-engine uses it: kapsl-managed-host
//! runs the containers of container packs in it, and kapsl-backend-host pulls
//! their images when it installs the packs. Every call has a deadline: a
//! Docker that does not answer must not hold up the engine.
#![cfg(unix)]

use std::ffi::OsString;
use std::io::{self, Read};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc::{sync_channel, Receiver};
use std::time::{Duration, Instant};

/// How long a question about a container may take.
const QUERY_DEADLINE: Duration = Duration::from_secs(10);

/// How long Docker gets to kill and remove a container.
const REMOVE_DEADLINE: Duration = Duration::from_secs(15);

/// What Docker gets on top of the time the container has to stop by itself.
const STOP_MARGIN: Duration = Duration::from_secs(10);

/// How long a removed container gets to disappear from Docker's list.
const GONE_WAIT: Duration = Duration::from_secs(5);

/// How long the output of a command that ended may take to arrive.
const OUTPUT_WAIT: Duration = Duration::from_secs(1);

/// What Docker says about a container that it lists.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContainerState {
    /// It was never started.
    Created,
    /// Its processes may exist.
    Running,
    Exited(i32),
}

/// A container as Docker lists it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ListedContainer {
    pub id: String,
    pub name: String,
    /// Docker's word for its state, such as `running` or `exited`.
    pub state: String,
    /// The values of the labels that were asked for, in that order. A label
    /// the container does not have is empty.
    pub labels: Vec<String>,
}

/// What a call says when there is no `docker` to run.
const NOT_FOUND: &str = "the pack runs in a container, and `docker` was not found on the PATH";

/// Runs `docker` commands.
#[derive(Clone, Debug)]
pub struct Docker {
    program: OsString,
}

impl Default for Docker {
    /// The `docker` on the engine's `PATH`.
    fn default() -> Self {
        Self::at("docker")
    }
}

impl Docker {
    pub fn at(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
        }
    }

    pub fn command(&self) -> Command {
        Command::new(&self.program)
    }

    /// Run a `docker create` and return the id of the container.
    pub fn create(&self, create: Command, deadline: Duration) -> Result<String, String> {
        let output = run(create, deadline)?;
        // Warnings go to the other stream; the id is the last line here.
        let id = output.lines().last().unwrap_or_default().trim();
        if id.len() == 64 && id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            Ok(id.to_string())
        } else {
            Err(format!("`docker create` did not return an id: {output}"))
        }
    }

    pub fn state(&self, id: &str) -> Result<ContainerState, String> {
        let output = self.query(&[
            "inspect",
            "--type",
            "container",
            "--format",
            "{{.State.Status}} {{.State.ExitCode}}",
            id,
        ])?;
        let mut fields = output.split_whitespace();
        match (
            fields.next(),
            fields.next().and_then(|code| code.parse().ok()),
        ) {
            (Some("created"), _) => Ok(ContainerState::Created),
            (Some("exited" | "dead"), Some(code)) => Ok(ContainerState::Exited(code)),
            // Also one that is paused, restarting or being removed.
            (Some(_), Some(_)) => Ok(ContainerState::Running),
            _ => Err(format!("`docker inspect` answered {output:?}")),
        }
    }

    /// Stop the container, kill it after `grace`, and remove it. Returns
    /// whether Docker no longer lists it. A Docker that does not answer
    /// proves nothing.
    pub fn remove(&self, id: &str, grace: Duration, label: &str) -> bool {
        let seconds = grace.as_secs_f64().ceil().to_string();
        let mut stop = self.command();
        stop.args(["stop", "-t", &seconds, id]);
        let mut remove = self.command();
        remove.args(["rm", "--force", "--volumes", id]);
        for (command, deadline) in [(stop, grace + STOP_MARGIN), (remove, REMOVE_DEADLINE)] {
            if let Err(error) = run(command, deadline) {
                log::debug!("stopping the container of adapter {label}: {error}");
            }
        }

        let deadline = Instant::now() + GONE_WAIT;
        loop {
            let listed = self.lists(id);
            if listed == Ok(false) {
                return true;
            }
            if Instant::now() >= deadline {
                let reason = listed.err().unwrap_or_else(|| {
                    "Docker still lists it after it was killed and removed".to_string()
                });
                log::error!("container {id} of adapter {label} is not proven gone: {reason}");
                return false;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// Remove a container that was never started, as far as possible.
    /// Returns whether Docker has no such container now.
    pub fn discard(&self, container: &str) -> bool {
        match self.query(&["rm", "--force", "--volumes", container]) {
            Ok(_) => true,
            Err(error) => {
                log::debug!("removing the unused container {container}: {error}");
                error == NOT_FOUND || error.to_ascii_lowercase().contains("no such container")
            }
        }
    }

    /// The containers, in whatever state, that have the label `label`, with
    /// the values of `labels`.
    pub fn labelled(&self, label: &str, labels: &[&str]) -> Result<Vec<ListedContainer>, String> {
        let filter = format!("label={label}");
        let mut format = "{{.ID}}\t{{.Names}}\t{{.State}}".to_string();
        for label in labels {
            format.push_str(&format!("\t{{{{.Label \"{label}\"}}}}"));
        }
        let output = self.query(&[
            "ps",
            "--all",
            "--no-trunc",
            "--filter",
            &filter,
            "--format",
            &format,
        ])?;
        output
            .lines()
            .map(|line| {
                let mut fields = line.split('\t').map(str::to_string);
                match (fields.next(), fields.next(), fields.next()) {
                    (Some(id), Some(name), Some(state)) if !id.is_empty() => Ok(ListedContainer {
                        id,
                        name,
                        state,
                        labels: fields.collect(),
                    }),
                    _ => Err(format!("`docker ps` answered {line:?}")),
                }
            })
            .collect()
    }

    /// Whether Docker has the image. `docker image inspect` fails alike for
    /// an image Docker does not have and for a Docker that cannot be reached,
    /// so what it says tells the two apart.
    pub fn has_image(&self, image: &str) -> Result<bool, String> {
        match self.query(&["image", "inspect", "--format", "{{.Id}}", image]) {
            Ok(_) => Ok(true),
            Err(error) if error.to_ascii_lowercase().contains("no such image") => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Pull the image, by the digest it names.
    pub fn pull(&self, image: &str, deadline: Duration) -> Result<(), String> {
        let mut pull = self.command();
        pull.args(["pull", "--quiet", image]);
        run(pull, deadline).map(drop)
    }

    /// The folder Docker keeps its images in.
    pub fn root_dir(&self) -> Result<PathBuf, String> {
        let output = self.query(&["info", "--format", "{{.DockerRootDir}}"])?;
        match output.trim() {
            "" => Err("`docker info` named no root folder".to_string()),
            root => Ok(PathBuf::from(root)),
        }
    }

    /// Whether Docker knows the container, in whatever state. An empty list
    /// is an answer; `docker inspect` fails alike for a container that is
    /// gone and for a Docker that cannot be reached.
    fn lists(&self, id: &str) -> Result<bool, String> {
        let filter = format!("id={id}");
        let output = self.query(&["ps", "--all", "--no-trunc", "--quiet", "--filter", &filter])?;
        Ok(output.lines().any(|line| line.trim() == id))
    }

    fn query(&self, arguments: &[&str]) -> Result<String, String> {
        let mut command = self.command();
        command.args(arguments);
        run(command, QUERY_DEADLINE)
    }
}

/// Run a command to its end and return what it printed. After `deadline` it
/// is killed, and Docker may still do what it was asked.
fn run(mut command: Command, deadline: Duration) -> Result<String, String> {
    let action = format!(
        "`docker {}`",
        command
            .get_args()
            .next()
            .unwrap_or_default()
            .to_string_lossy()
    );
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // A Ctrl-C in the engine's terminal must not cut it short.
        .process_group(0)
        .spawn()
        .map_err(|error| match error.kind() {
            io::ErrorKind::NotFound => NOT_FOUND.to_string(),
            _ => format!("cannot run {action}: {error}"),
        })?;
    let output = read_in_background(child.stdout.take().expect("stdout was piped"));
    let errors = read_in_background(child.stderr.take().expect("stderr was piped"));

    let ends = Instant::now() + deadline;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < ends => std::thread::sleep(Duration::from_millis(10)),
            outcome => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(match outcome {
                    Err(error) => format!("cannot wait for {action}: {error}"),
                    Ok(_) => format!("{action} did not finish within {deadline:?}"),
                });
            }
        }
    };
    if status.success() {
        output
            .recv_timeout(OUTPUT_WAIT)
            .map_err(|_| format!("the output of {action} did not arrive"))
    } else {
        let errors = errors.recv_timeout(OUTPUT_WAIT).unwrap_or_default();
        Err(format!("{action} failed ({status}): {}", errors.trim()))
    }
}

/// Read a pipe to its end in a thread. A process the command left behind can
/// keep the pipe open, so nobody joins that thread.
fn read_in_background(mut pipe: impl Read + Send + 'static) -> Receiver<String> {
    let (sender, text) = sync_channel(1);
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = pipe.read_to_end(&mut bytes);
        let _ = sender.send(String::from_utf8_lossy(&bytes).into_owned());
    });
    text
}
