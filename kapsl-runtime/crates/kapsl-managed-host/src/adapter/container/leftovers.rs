//! Containers that an engine left behind when it was killed.
//!
//! A container is not tied to the process that created it, so it can outlive
//! its engine and keep its GPU memory. An engine that starts looks for such
//! containers and removes them before it reads how much GPU memory is free.
//!
//! Several engines can share a machine. Each container therefore says in its
//! labels which engine created it, and only a container whose engine is
//! proven gone is removed. One whose engine is in doubt is left alone, with a
//! warning.
//!
//! An engine also notes each container in a file before it creates it, and
//! deletes the note when the container is gone. Notes of an engine that no
//! longer runs are the sign that Docker has to be asked at all.

use super::super::process::STOP_GRACE;
use kapsl_docker::{Docker, ListedContainer};
use std::collections::HashSet;
use std::fmt;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The engine's process ID, for people. Every container of a pack has it.
const ENGINE_PID_LABEL: &str = "ai.kapsl.engine-pid";

/// The engine's [`EngineIdentity`].
const ENGINE_LABEL: &str = "ai.kapsl.engine";

/// The container's own name. An image made from a container keeps the
/// container's labels, and so does whatever a person starts from that image,
/// but under another name.
const CONTAINER_LABEL: &str = "ai.kapsl.container";

/// What the name of every container of a pack starts with.
pub(super) const NAME_PREFIX: &str = "kapsl-";

/// One run of an engine. A process ID alone is used again, and means another
/// process in another PID namespace.
#[derive(Clone, Debug, Eq, PartialEq)]
struct EngineIdentity {
    /// The kernel's ID of this boot of the machine.
    boot: String,
    pid_namespace: String,
    pid: i32,
    /// When the process started, in the kernel's clock ticks since the boot.
    started: u64,
}

/// What this process can tell about the engine of a container.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EngineState {
    Running,
    Gone,
    /// The machine was started again since, or it is another machine.
    OtherBoot,
    /// Its process cannot be seen from here.
    Unknown,
}

impl EngineIdentity {
    /// This process, if `/proc` shows it as it sees itself.
    fn current() -> Option<Self> {
        let pid = i32::try_from(std::process::id()).ok()?;
        // A `/proc` of another PID namespace shows other processes under
        // the same numbers.
        let own = std::fs::read_link("/proc/self").ok()?;
        if own.to_str()?.parse::<i32>().ok()? != pid {
            return None;
        }
        Self::of(pid)
    }

    /// A process in the PID namespace of this one.
    fn of(pid: i32) -> Option<Self> {
        let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
        let namespace = std::fs::read_link("/proc/self/ns/pid").ok()?;
        Some(Self {
            boot: boot.trim().to_string(),
            pid_namespace: namespace.to_str()?.to_string(),
            pid,
            started: process_stat(pid)?.1,
        })
    }

    fn parse(text: &str) -> Option<Self> {
        let mut fields = text.trim().split('/');
        let identity = Self {
            boot: fields.next()?.to_string(),
            pid_namespace: fields.next()?.to_string(),
            pid: fields.next()?.parse().ok()?,
            started: fields.next()?.parse().ok()?,
        };
        let whole = fields.next().is_none()
            && identity.pid > 0
            && !identity.boot.is_empty()
            && !identity.pid_namespace.is_empty();
        whole.then_some(identity)
    }

    /// What `here`, the engine that asks, can tell about this one.
    fn state(&self, here: &Self) -> EngineState {
        if self.boot != here.boot {
            return EngineState::OtherBoot;
        }
        if self.pid_namespace != here.pid_namespace {
            return EngineState::Unknown;
        }
        // Asked by signal first: `/proc` can be mounted so that it hides the
        // processes of other users.
        // SAFETY: signal 0 is not delivered; it only checks the process.
        if unsafe { libc::kill(self.pid, 0) } != 0 {
            match io::Error::last_os_error().raw_os_error() {
                Some(libc::ESRCH) => return EngineState::Gone,
                Some(libc::EPERM) => {}
                _ => return EngineState::Unknown,
            }
        }
        match process_stat(self.pid) {
            None => EngineState::Unknown,
            // The process ID was given to another process.
            Some((_, started)) if started != self.started => EngineState::Gone,
            // It ended, and its parent has not taken note of it.
            Some(('Z' | 'X' | 'x', _)) => EngineState::Gone,
            Some(_) => EngineState::Running,
        }
    }
}

impl fmt::Display for EngineIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            boot,
            pid_namespace,
            pid,
            started,
        } = self;
        write!(formatter, "{boot}/{pid_namespace}/{pid}/{started}")
    }
}

/// The state of a process and when it started, from `/proc/<pid>/stat`.
fn process_stat(pid: i32) -> Option<(char, u64)> {
    parse_stat(&std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?)
}

fn parse_stat(stat: &str) -> Option<(char, u64)> {
    // The second field is the command in parentheses. It may hold spaces
    // and parentheses itself.
    let (_, after_command) = stat.rsplit_once(')')?;
    let mut fields = after_command.split_whitespace();
    let state = fields.next()?.chars().next()?;
    // The state is field 3, and the start time is field 22.
    let started = fields.nth(18)?.parse().ok()?;
    Some((state, started))
}

/// The labels that say who created the container `name`.
pub(super) fn owner_labels(name: &str) -> Vec<(&'static str, String)> {
    let mut labels = vec![
        (ENGINE_PID_LABEL, std::process::id().to_string()),
        (CONTAINER_LABEL, name.to_string()),
    ];
    // Without it a later engine leaves the container alone, and warns.
    if let Some(engine) = EngineIdentity::current() {
        labels.push((ENGINE_LABEL, engine.to_string()));
    }
    labels
}

/// The file that says that this engine may have a container of this name.
pub(super) struct ContainerNote {
    path: PathBuf,
}

impl ContainerNote {
    /// Note a container that is about to be created. An engine that cannot
    /// write the note starts the container all the same.
    pub(super) fn write(directory: &Path, name: &str) -> Option<Self> {
        let engine = EngineIdentity::current()
            .map(|engine| engine.to_string())
            .unwrap_or_default();
        let path = directory.join(name);
        // Another engine must not read half a note.
        let unfinished = directory.join(format!(".{name}"));
        let written = std::fs::create_dir_all(directory)
            .and_then(|()| std::fs::write(&unfinished, engine))
            .and_then(|()| std::fs::rename(&unfinished, &path));
        match written {
            Ok(()) => Some(Self { path }),
            Err(error) => {
                log::warn!(
                    "cannot note container {name} in {}: {error}; if this engine is killed, \
                     the next one may not look for the container",
                    directory.display()
                );
                None
            }
        }
    }

    /// The container is gone.
    pub(super) fn delete(&self) {
        delete_note(&self.path);
    }
}

fn delete_note(path: &Path) {
    match std::fs::remove_file(path) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => log::debug!("deleting {}: {error}", path.display()),
    }
}

/// The directories below `parent` whose name starts with `prefix`. With
/// `own_only`, those that belong to this process's user: anybody can make one
/// in the system's temporary directory.
pub(crate) fn engine_directories(parent: &Path, prefix: &str, own_only: bool) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return Vec::new();
    };
    // SAFETY: only reads this process's credentials.
    let user = unsafe { libc::geteuid() };
    entries
        .flatten()
        .filter(|entry| entry.file_name().to_string_lossy().starts_with(prefix))
        // This does not follow a symbolic link.
        .filter(|entry| {
            entry
                .metadata()
                .is_ok_and(|found| found.is_dir() && (!own_only || found.uid() == user))
        })
        .map(|entry| entry.path())
        .collect()
}

/// The notes in `directories` whose engine is not known to run.
fn abandoned_notes(directories: &[PathBuf], here: Option<&EngineIdentity>) -> Vec<PathBuf> {
    directories
        .iter()
        .filter_map(|directory| std::fs::read_dir(directory).ok())
        .flat_map(|entries| entries.flatten())
        .filter(|entry| entry.file_name().to_string_lossy().starts_with(NAME_PREFIX))
        .map(|entry| entry.path())
        .filter(|path| {
            let engine = std::fs::read_to_string(path)
                .ok()
                .and_then(|text| EngineIdentity::parse(&text));
            match (engine, here) {
                (Some(engine), Some(here)) => engine.state(here) != EngineState::Running,
                _ => true,
            }
        })
        .collect()
}

/// What is done about a container that Docker lists.
#[derive(Debug, Eq, PartialEq)]
enum Decision {
    /// Its engine runs.
    Keep,
    /// Its engine is gone.
    Remove,
    /// Kept, because of this doubt about its engine.
    Unclear(&'static str),
}

fn decide(container: &ListedContainer, here: Option<&EngineIdentity>) -> Decision {
    let [engine, name] = container.labels.as_slice() else {
        return Decision::Unclear("its labels could not be read");
    };
    let Some(engine) = EngineIdentity::parse(engine) else {
        return Decision::Unclear("it does not say which run of an engine created it");
    };
    if *name != container.name {
        return Decision::Unclear("it does not have the name Kapsl gave it");
    }
    let Some(here) = here else {
        return Decision::Unclear("this engine cannot see which processes run");
    };
    match engine.state(here) {
        EngineState::Running => Decision::Keep,
        EngineState::Gone => Decision::Remove,
        // No container of a pack runs again by itself after a restart of
        // the machine, so one that runs belongs to another machine.
        EngineState::OtherBoot if matches!(container.state.as_str(), "exited" | "dead") => {
            Decision::Remove
        }
        EngineState::OtherBoot => {
            Decision::Unclear("its engine ran on another machine or before a restart of this one")
        }
        EngineState::Unknown => Decision::Unclear(
            "its engine cannot be seen from here, for example because one of the two engines \
             runs in a container itself",
        ),
    }
}

/// What became of the containers that no running engine is known to own, by
/// their names.
#[derive(Debug, Default, Eq, PartialEq)]
pub(crate) struct Leftovers {
    /// Docker no longer lists them.
    pub(crate) removed: Vec<String>,
    /// Their engine is gone, and Docker still lists them.
    pub(crate) stuck: Vec<String>,
    /// Left alone.
    pub(crate) unclear: Vec<String>,
}

/// Remove the containers of engines that are gone, and say so in the log.
///
/// `note_directories` hold the notes of the engines that Docker is asked
/// about. Without a note of an engine that is not known to run, Docker is
/// asked only when it is `expected` to be needed anyway. Nothing here is an
/// error: an engine starts also when Docker does not answer.
pub(crate) fn remove_leftovers(
    docker: &Docker,
    note_directories: &[PathBuf],
    expected: bool,
) -> Leftovers {
    remove_leftovers_within(docker, note_directories, expected, STOP_GRACE)
}

fn remove_leftovers_within(
    docker: &Docker,
    note_directories: &[PathBuf],
    expected: bool,
    grace: Duration,
) -> Leftovers {
    let mut outcome = Leftovers::default();
    let here = EngineIdentity::current();
    let notes = abandoned_notes(note_directories, here.as_ref());
    if notes.is_empty() && !expected {
        return outcome;
    }
    let listed = match docker.labelled(ENGINE_PID_LABEL, &[ENGINE_LABEL, CONTAINER_LABEL]) {
        Ok(listed) => listed,
        Err(error) if notes.is_empty() => {
            // Whoever needs Docker will say what is wrong with it.
            log::debug!("cannot look for containers of earlier engines: {error}");
            return outcome;
        }
        Err(error) => {
            log::warn!(
                "an earlier engine may have left backend containers behind, and Docker could not \
                 be asked: {error}. They may still hold GPU memory"
            );
            return outcome;
        }
    };

    let mut leftovers = Vec::new();
    for container in &listed {
        match decide(container, here.as_ref()) {
            Decision::Keep => {}
            Decision::Remove => leftovers.push(container),
            Decision::Unclear(doubt) => {
                let name = &container.name;
                log::warn!(
                    "backend container {name} ({}) may be left over from an earlier engine and \
                     may hold GPU memory. Kapsl leaves it alone: {doubt}. If its engine no \
                     longer runs, remove it with `docker rm --force {name}`",
                    container.state
                );
                outcome.unclear.push(name.clone());
            }
        }
    }

    // At the same time, so that many of them take no longer than one.
    let gone: Vec<bool> = std::thread::scope(|scope| {
        let removals: Vec<_> = leftovers
            .iter()
            .map(|container| {
                log::info!(
                    "Removing backend container {} ({}), whose engine is gone",
                    container.name,
                    container.state
                );
                scope.spawn(move || docker.remove(&container.id, grace, &container.name))
            })
            .collect();
        removals
            .into_iter()
            .map(|removal| removal.join().unwrap_or(false))
            .collect()
    });
    for (container, gone) in leftovers.iter().zip(gone) {
        let name = container.name.clone();
        if gone {
            log::info!("Removed backend container {name}, whose engine is gone");
            outcome.removed.push(name);
        } else {
            log::warn!(
                "backend container {name} is left over from an engine that is gone and could not \
                 be removed. It may still hold GPU memory. Remove it with \
                 `docker rm --force {name}`"
            );
            outcome.stuck.push(name);
        }
    }

    let kept: HashSet<&str> = listed
        .iter()
        .map(|container| container.name.as_str())
        .filter(|name| !outcome.removed.iter().any(|removed| removed == name))
        .collect();
    for note in &notes {
        let name = note.file_name().unwrap_or_default().to_string_lossy();
        if !kept.contains(&*name) {
            delete_note(note);
        }
    }
    outcome
}

#[cfg(test)]
mod tests;
