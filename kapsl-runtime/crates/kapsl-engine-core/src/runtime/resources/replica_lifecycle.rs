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

/// Where the backend of a replica runs.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Placement {
    /// A library loaded into the engine process.
    Native,
    /// A process the engine starts and supervises.
    Process,
    /// A container the engine starts and supervises.
    Container,
}

impl Placement {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Process => "process",
            Self::Container => "container",
        }
    }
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
    fn placements_and_stages_have_stable_names() {
        let placements = [Placement::Native, Placement::Process, Placement::Container];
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
