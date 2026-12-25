//! The life of one replica of a model, wherever its backend runs.
//!
//! A replica's backend runs in one of three places: a library inside the
//! engine process, a process the engine starts, or a container the engine
//! starts. Its life has the same steps in each:
//!
//! 1. [`PackHost::spin_up`](super::PackHost::spin_up) starts it. The model
//!    runtime then loads the model through the engine it got.
//! 2. While its model serves nothing, [`ReplicaLifecycle::idle`] gives its
//!    memory back.
//! 3. [`ReplicaLifecycle::tear_down`] ends it.
//!
//! The model runtime stops and idles replicas through [`ReplicaLifecycle`]
//! and never asks what a replica runs in. A pack host keeps the lifecycle of
//! each replica it spun up, see
//! [`PackHost::replica_lifecycles`](super::PackHost::replica_lifecycles).

use kapsl_pack_manifest::{AdapterAbi, ExecutionMode, KvMode, PackManifest};
use serde::{Deserialize, Serialize};

/// Where the backend of a replica runs.
///
/// A pack runs where it is made to run unless a load asks otherwise, with
/// `--placement` or the package's `metadata.serving.placement`: a pack that
/// brings a library runs inside the engine, a pack that brings a program in
/// a process.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Placement {
    /// A library loaded into the engine process.
    Native,
    /// A process the engine starts and supervises.
    Process,
    /// A container the engine starts and supervises.
    Container,
}

impl Placement {
    /// Every placement, in the order a person is told of them.
    pub const ALL: [Self; 3] = [Self::Native, Self::Process, Self::Container];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Process => "process",
            Self::Container => "container",
        }
    }

    /// Read a placement as a person or a package writes it.
    pub fn parse(value: &str) -> Result<Self, String> {
        let name = value.trim().to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|placement| placement.as_str() == name)
            .ok_or_else(|| {
                format!("`{value}` is not a placement: expected `native`, `process` or `container`")
            })
    }

    /// Where a pack of `mode` runs when its load does not ask: a library
    /// inside the engine, a program in a process.
    pub fn of_pack(mode: ExecutionMode) -> Self {
        match mode {
            ExecutionMode::Native => Self::Native,
            ExecutionMode::Managed => Self::Process,
        }
    }

    /// Where `pack` runs when its load does not ask: in the container image
    /// its manifest names, else where a pack of its mode runs.
    pub fn of_manifest(pack: &PackManifest) -> Self {
        if pack.container.is_some() {
            Self::Container
        } else {
            Self::of_pack(pack.execution_mode)
        }
    }

    /// Where a backend in this placement runs, as the end of a sentence.
    pub fn described(self) -> &'static str {
        match self {
            Self::Native => "inside the engine",
            Self::Process => "in a process of its own",
            Self::Container => "in a container",
        }
    }

    /// Whether `pack` can run in this placement, and why not: a pack that
    /// brings a program of its own does not run inside the engine, a pack
    /// whose manifest names a container image runs in that image, and a pack
    /// that names none does not run in a container.
    pub fn check_pack(self, pack: &PackManifest) -> Result<(), String> {
        let name = || format!("{}/{}", pack.backend, pack.profile);
        match self {
            Self::Native if pack.execution_mode == ExecutionMode::Managed => Err(format!(
                "backend pack {} brings a program of its own, which cannot run inside the \
                 engine; its placement is `process` or `container`",
                name()
            )),
            Self::Process if pack.container.is_some() => Err(format!(
                "backend pack {} runs in the container image its manifest names; its \
                 placement is `container`",
                name()
            )),
            Self::Container if pack.container.is_none() => Err(format!(
                "backend pack {} names no container image, so it does not run in a container",
                name()
            )),
            _ => Ok(()),
        }
    }
}

/// Every placement a load of `pack` can ask for, in the order of
/// [`Placement::ALL`]: the ones [`Placement::check_pack`] lets it run in,
/// where a pack that brings a library gets a process of its own only when the
/// library can run there ([`library_runs_in_a_process`]).
pub fn pack_placements(pack: &PackManifest) -> Vec<Placement> {
    Placement::ALL
        .into_iter()
        .filter(|placement| placement.check_pack(pack).is_ok())
        .filter(|placement| {
            *placement != Placement::Process
                || pack.execution_mode != ExecutionMode::Native
                || library_runs_in_a_process(pack).is_ok()
        })
        .collect()
}

/// Whether a pack can run in a process of its own, started as the engine's
/// pack runner: a pack that brings a library and needs nothing that reaches
/// it only inside the engine process. An error says what keeps the pack
/// inside.
///
/// The engine's KV pools cross the process boundary on Linux, through its
/// KV control plane; the device memory it lends through its allocator does
/// not.
pub fn library_runs_in_a_process(manifest: &PackManifest) -> Result<(), String> {
    if manifest.execution_mode != ExecutionMode::Native
        || manifest.adapter_abi != AdapterAbi::KapslBackendV1
    {
        return Err("it does not bring a library".to_string());
    }
    let signed = &manifest.capabilities;
    let engine_kv = manifest.kv_mode == Some(KvMode::SharedPool);
    if engine_kv != signed.kv_participation {
        return Err(if engine_kv {
            "it takes its KV memory from the engine without taking part in the engine's KV \
             control plane, which hands that memory to another process"
        } else {
            "it takes part in the engine's KV control plane but keeps its own KV memory"
        }
        .to_string());
    }
    if engine_kv && !cfg!(target_os = "linux") {
        return Err(
            "it takes its KV memory from the engine, which hands it to another process only \
             on Linux"
                .to_string(),
        );
    }
    if signed.governed_device_allocator || signed.scoped_device_allocator {
        return Err(
            "it takes its device memory from the engine's allocator, which reaches a pack \
             only inside the engine process"
                .to_string(),
        );
    }
    if signed.openai_wire {
        return Err("it takes OpenAI requests unchanged, which the runner does not pass on".into());
    }
    Ok(())
}

/// Where a replica is in its life.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LifecycleStage {
    /// Spun up, and its model is not loaded yet.
    Starting,
    /// Its model is loaded and it serves requests.
    Ready,
    /// Its backend stopped by itself, for this reason, and is being started
    /// again.
    Restarting(String),
    /// Its memory was given back while its model serves nothing. What its
    /// placement keeps to start sooner is still there.
    Idle,
    /// Asked to end, and not yet proven gone.
    Stopping,
    /// Ended: it holds no memory.
    Gone,
    /// It cannot serve, for this reason, and is not started again.
    Failed(String),
}

impl LifecycleStage {
    /// The stage without its reason, for example `restarting`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Ready => "ready",
            Self::Restarting(_) => "restarting",
            Self::Idle => "idle",
            Self::Stopping => "stopping",
            Self::Gone => "gone",
            Self::Failed(_) => "failed",
        }
    }
}

/// What the backend of a replica runs in outside the engine process, as a
/// person finds it on the machine.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RunningBackend {
    /// A process of this system. Where the system has process groups, the
    /// group of the backend's processes has the same ID.
    Process { pid: u32 },
    /// A container.
    Container {
        /// The name the engine gave the container.
        name: String,
        /// The ID Docker gave the container.
        id: String,
        /// The container's image, as the pack's signed manifest names it: by
        /// digest.
        image: String,
    },
}

/// What the runtime tells of one replica.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReplicaStatus {
    /// Where the replica's backend runs.
    pub placement: Placement,
    /// Where the replica is in its life.
    pub stage: LifecycleStage,
    /// What its backend runs in, see [`ReplicaLifecycle::running`].
    pub running: Option<RunningBackend>,
}

/// What idling a replica or tearing it down came to.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TearDown {
    /// The replica holds no memory the runtime does not know of: the runtime
    /// may release what it charged the replica.
    Proven,
    /// Something of the replica may still run or hold memory, for this
    /// reason. The runtime keeps the replica and what it charged it, and may
    /// try again.
    Unproven(String),
}

/// The life of one replica after its host spun it up.
///
/// One implementation exists per placement. Both calls that end a replica can
/// be made again: a replica that is gone stays gone, and one that could not
/// be proven gone is tried again.
pub trait ReplicaLifecycle: Send + Sync {
    /// The replica's ID within its model.
    fn replica_id(&self) -> u32;

    /// Where the replica's backend runs.
    fn placement(&self) -> Placement;

    /// Where the replica is in its life.
    fn stage(&self) -> LifecycleStage;

    /// The process or the container the replica's backend runs in, while it
    /// runs there. `None` for a backend inside the engine process, which
    /// runs in nothing of its own, and while no backend of the replica runs:
    /// it is restarting, failed or stopped.
    fn running(&self) -> Option<RunningBackend> {
        None
    }

    /// Give back the memory of a replica whose model serves nothing and is
    /// expected to serve again. The placement keeps what makes the next
    /// spin-up sooner and holds no model memory: a loaded library, or a
    /// created container.
    fn idle(&self) -> TearDown;

    /// End the replica and prove that nothing of it is left.
    fn tear_down(&self) -> TearDown;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_placement_is_read_as_it_is_written() {
        for placement in Placement::ALL {
            assert_eq!(Placement::parse(placement.as_str()), Ok(placement));
            assert_eq!(serde_json::to_value(placement).unwrap(), placement.as_str());
        }
        assert_eq!(Placement::parse(" Process "), Ok(Placement::Process));
        assert_eq!(
            Placement::parse("vm").unwrap_err(),
            "`vm` is not a placement: expected `native`, `process` or `container`"
        );
        assert_eq!(
            serde_json::from_str::<Placement>("\"container\"").unwrap(),
            Placement::Container
        );
        assert_eq!(Placement::of_pack(ExecutionMode::Native), Placement::Native);
        assert_eq!(
            Placement::of_pack(ExecutionMode::Managed),
            Placement::Process
        );
    }

    #[test]
    fn placements_and_stages_have_stable_names() {
        let placements = Placement::ALL;
        assert_eq!(
            placements.map(Placement::as_str),
            ["native", "process", "container"]
        );
        let stages = [
            LifecycleStage::Starting,
            LifecycleStage::Ready,
            LifecycleStage::Restarting("its adapter exited".to_string()),
            LifecycleStage::Idle,
            LifecycleStage::Stopping,
            LifecycleStage::Gone,
            LifecycleStage::Failed("its adapter exited twice".to_string()),
        ];
        assert_eq!(
            stages.each_ref().map(LifecycleStage::as_str),
            [
                "starting",
                "ready",
                "restarting",
                "idle",
                "stopping",
                "gone",
                "failed"
            ]
        );
    }
}
