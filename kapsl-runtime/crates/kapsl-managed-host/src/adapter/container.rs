//! An adapter in a container of its own: the pack's entrypoint, run inside
//! the image that the pack's signed manifest pins.
//!
//! Docker owns the processes of the container. The engine only runs the
//! `docker` client that is attached to it, and a client that is gone says
//! nothing about the container. So a stop is proven only when Docker no
//! longer lists the container.
//!
//! The container is created first and started second. A created container has
//! an id and runs nothing, and removing that id is final: a start that is
//! still on its way then finds nothing to start.

mod gpus;
mod leftovers;
mod model_files;

#[cfg(test)]
pub(super) use gpus::cuda_device;
pub(crate) use gpus::ContainerGpus;
pub(crate) use kapsl_docker::Docker;
pub(crate) use leftovers::{engine_directories, remove_leftovers};
pub(crate) use model_files::{model_mounts, Mount};

use super::device_numbers::DeviceNumbers;
use super::launcher::{AdapterLauncher, LaunchedAdapter, RunningAdapter};
use super::process::{
    archive_diagnostics, open_log, spawn_connected, AdapterProcessSpec, PROTOCOL_ARGUMENT,
};
use super::session::blocking;
use kapsl_docker::ContainerState;
use kapsl_engine_core::runtime::resources::{Placement, RunningBackend};
use leftovers::{owner_labels, ContainerNote, NAME_PREFIX};
use parking_lot::Mutex;
use std::collections::BTreeSet;
use std::io;
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How long Docker gets to create a container from an image it has.
const CREATE_DEADLINE: Duration = Duration::from_secs(60);

/// The full IDs of the containers this engine created, each from its creation
/// until Docker no longer lists it.
pub(crate) type ContainerIds = Arc<Mutex<BTreeSet<String>>>;

/// Starts the adapters of one replica in containers.
pub(crate) struct ContainerLauncher {
    pub(crate) docker: Docker,
    /// The image, pinned by digest. It is never pulled here.
    pub(crate) image: String,
    /// Size of the container's `/dev/shm`, or Docker's default.
    pub(crate) shm_bytes: Option<u64>,
    /// The installed pack.
    pub(crate) pack_root: PathBuf,
    /// The files of the model package.
    pub(crate) model: Vec<Mount>,
    /// The replica's GPUs. `None` runs without one.
    pub(crate) gpus: Option<ContainerGpus>,
    /// The socket of the engine's KV control plane, for a pack whose
    /// backend takes its KV memory from the engine.
    pub(crate) kv_control_socket: Option<PathBuf>,
    /// What a person finds the container by, next to the labels that say
    /// which engine created it.
    pub(crate) labels: Vec<(&'static str, String)>,
    /// Where the engine notes its containers, for an engine after it.
    pub(crate) notes: PathBuf,
    /// Where the launcher lists its containers while they may exist.
    pub(crate) ids: ContainerIds,
}

impl AdapterLauncher for ContainerLauncher {
    fn launch(&self, spec: &AdapterProcessSpec) -> io::Result<LaunchedAdapter> {
        blocking(|| self.create_and_start(spec))
    }

    fn placement(&self) -> Placement {
        Placement::Container
    }
}

impl ContainerLauncher {
    fn create_and_start(&self, spec: &AdapterProcessSpec) -> io::Result<LaunchedAdapter> {
        let log = open_log(&spec.log_path)?;
        let name = container_name();
        let note = ContainerNote::write(&self.notes, &name);
        let discard = |container: &str| {
            if self.docker.discard(container) {
                if let Some(note) = &note {
                    note.delete();
                }
                self.ids.lock().remove(container);
            }
        };
        let id = self
            .create_command(spec, &name)
            .and_then(|create| self.docker.create(create, CREATE_DEADLINE))
            .map_err(|error| {
                // Docker may have created it and not said so in time.
                discard(&name);
                io::Error::other(error)
            })?;
        self.ids.lock().insert(id.clone());

        let mut start = self.docker.command();
        start.args(["start", "--attach", "--interactive", &id]);
        let connected = match spawn_connected(&mut start) {
            Ok(connected) => connected,
            Err(error) => {
                discard(&id);
                return Err(error);
            }
        };
        log::info!(
            "Started adapter {} in container {name}, log {}",
            spec.label,
            spec.log_path.display()
        );
        let adapter = ContainerAdapter {
            docker: self.docker.clone(),
            id,
            name,
            image: self.image.clone(),
            note,
            ids: Arc::clone(&self.ids),
            label: spec.label.clone(),
            stop_grace: spec.stop_grace,
            state: Mutex::new(AdapterState {
                client: connected.child,
                exited: None,
                gone: false,
            }),
        };
        // On failure `adapter` is dropped, which removes the container.
        archive_diagnostics(connected.diagnostics, log, &spec.label)?;
        Ok(LaunchedAdapter {
            adapter: Box::new(adapter),
            answers: Box::new(connected.answers),
            commands: Box::new(connected.commands),
            devices: match &self.gpus {
                Some(gpus) => DeviceNumbers::FromZero(gpus.device_ids().to_vec()),
                None => DeviceNumbers::Engine,
            },
        })
    }

    fn create_command(&self, spec: &AdapterProcessSpec, name: &str) -> Result<Command, String> {
        // SAFETY: both only read this process's credentials.
        let (user, group) = unsafe { (libc::geteuid(), libc::getegid()) };
        let mut create = self.docker.command();
        create
            .args(["create", "--interactive", "--name", name])
            // Starting a pack never downloads.
            .args(["--pull", "never"])
            // What the adapter sends is model output. Docker would keep it
            // in a file of its own.
            .args(["--log-driver", "none"])
            // PID 1 passes the stop signal on and reaps what the backend
            // leaves behind. When it ends, the kernel ends all of the
            // container's processes.
            .arg("--init")
            .arg("--no-healthcheck")
            .args(["--network", "none"])
            .args(["--cap-drop", "ALL"])
            .args(["--security-opt", "no-new-privileges"])
            .args(["--user", &format!("{user}:{group}")])
            .arg("--workdir")
            .arg(&spec.working_dir)
            .arg("--entrypoint")
            .arg(&spec.entrypoint);
        for (key, value) in owner_labels(name).iter().chain(&self.labels) {
            create.args(["--label", &format!("{key}={value}")]);
        }
        let pack = Mount::same_path(&self.pack_root);
        let working_dir = Mount::same_path(&spec.working_dir);
        for mount in self.model.iter().chain([&pack]) {
            create.args(["--mount", &mount.argument(true)?]);
        }
        create.args(["--mount", &working_dir.argument(false)?]);
        // The backend asks for its KV memory here, and gets it as file
        // descriptors that come over this socket. Connecting needs no write
        // to the file system, and a container that could write might change
        // who else may connect.
        if let Some(socket) = &self.kv_control_socket {
            create.args(["--mount", &Mount::same_path(socket).argument(true)?]);
        }
        if let Some(bytes) = self.shm_bytes {
            create.args(["--shm-size", &bytes.to_string()]);
        }

        // The user has no entry in the image's `/etc/passwd`, so its home
        // would be `/`, where it cannot write.
        let mut home = std::ffi::OsString::from("HOME=");
        home.push(&spec.working_dir);
        create.arg("--env").arg(home);
        match &self.gpus {
            Some(gpus) => {
                create.args(["--gpus", &gpus.device_request()]);
                for (key, value) in gpus.environment() {
                    create.args(["--env", &format!("{key}={value}")]);
                }
            }
            // An image may ask for every GPU by itself.
            None => {
                create.args(["--env", "NVIDIA_VISIBLE_DEVICES=void"]);
            }
        }
        // By name, so that the values are not in the process list.
        for (key, value) in &spec.environment {
            create.arg("--env").arg(key).env(key, value);
        }
        create
            .arg(&self.image)
            .args(&spec.arguments)
            .arg(PROTOCOL_ARGUMENT);
        Ok(create)
    }
}

/// A name no other container has, also not one of an engine before this one.
fn container_name() -> String {
    static STARTS: AtomicU64 = AtomicU64::new(0);
    let since_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!(
        "{NAME_PREFIX}{}-{:x}-{}",
        std::process::id(),
        since_epoch.as_nanos(),
        STARTS.fetch_add(1, Ordering::Relaxed)
    )
}

/// An adapter in a container, and the client that is attached to it.
struct ContainerAdapter {
    docker: Docker,
    id: String,
    name: String,
    /// The image, as the pack's manifest names it.
    image: String,
    /// What an engine after this one reads if this one is killed.
    note: Option<ContainerNote>,
    /// Lists `id` until Docker no longer does.
    ids: ContainerIds,
    label: String,
    stop_grace: Duration,
    state: Mutex<AdapterState>,
}

struct AdapterState {
    client: Child,
    /// How the adapter exited, once that is known.
    exited: Option<ExitStatus>,
    /// Docker no longer lists the container.
    gone: bool,
}

impl RunningAdapter for ContainerAdapter {
    fn try_wait(&self) -> io::Result<Option<ExitStatus>> {
        let mut state = self.state.lock();
        if state.exited.is_some() {
            return Ok(state.exited);
        }
        // The client ends with the container. It also ends when it loses
        // the connection to one that goes on, so Docker has to say which.
        let Some(client) = state.client.try_wait()? else {
            return Ok(None);
        };
        let container = blocking(|| self.docker.state(&self.id)).map_err(io::Error::other)?;
        state.exited = match container {
            ContainerState::Running => None,
            ContainerState::Exited(code) => Some(ExitStatus::from_raw((code & 0xff) << 8)),
            // Docker could not start it. The client says so in the log.
            ContainerState::Created => Some(client),
        };
        Ok(state.exited)
    }

    fn stop(&self) -> bool {
        blocking(|| self.stop_and_remove())
    }

    fn running(&self) -> Option<RunningBackend> {
        Some(RunningBackend::Container {
            name: self.name.clone(),
            id: self.id.clone(),
            image: self.image.clone(),
        })
    }
}

impl ContainerAdapter {
    /// Stop and remove the container, and prove that Docker no longer lists
    /// it.
    fn stop_and_remove(&self) -> bool {
        let mut state = self.state.lock();
        if !state.gone {
            state.gone = self.docker.remove(&self.id, self.stop_grace, &self.label);
            if state.gone {
                self.ids.lock().remove(&self.id);
                if let Some(note) = &self.note {
                    note.delete();
                }
            }
        }
        // A client whose container is gone ends by itself, and one that
        // lost it may not.
        let _ = state.client.kill();
        if let Ok(status) = state.client.wait() {
            if state.gone {
                state.exited.get_or_insert(status);
            }
        }
        state.gone
    }
}

impl Drop for ContainerAdapter {
    fn drop(&mut self) {
        if !self.stop() {
            log::error!(
                "adapter {} was dropped while its container {} may still run",
                self.label,
                self.id
            );
        }
    }
}

#[cfg(test)]
pub(super) mod tests;
