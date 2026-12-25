//! The life of a replica on a managed pack, as the runtime sees it.
//!
//! The replica's backend runs where the host's launcher starts adapters: in
//! a process group, or in a container. Ending the replica stops all of it
//! and proves that it is gone, and only then retires what its backend
//! registered with the engine's KV control plane.

use super::replica::ManagedReplica;
use kapsl_engine_core::runtime::resources::{
    LifecycleStage, Placement, ReplicaLifecycle, RunningBackend, TearDown,
};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::{Arc, Weak};

/// The replicas a managed host runs, by model. A replica leaves when it is
/// proven gone, or when its engine is dropped.
pub(super) type Replicas = Arc<Mutex<HashMap<u32, Vec<Weak<ManagedReplica>>>>>;

/// One replica of a managed host.
pub(super) struct ManagedLifecycle {
    pub(super) replica: Arc<ManagedReplica>,
    /// The replicas of the host that runs this one.
    pub(super) replicas: Replicas,
}

impl ManagedLifecycle {
    fn end(&self, idle: bool) -> TearDown {
        if !self.replica.end(idle) {
            // It stays known to its host, so a later call can try again.
            return TearDown::Unproven(format!(
                "{} could not be stopped completely: a process of its adapter may be alive, or \
                 its KV participants are not retired",
                self.replica.label()
            ));
        }
        let mut replicas = self.replicas.lock();
        let model_id = self.replica.model_id();
        if let Some(of_model) = replicas.get_mut(&model_id) {
            of_model.retain(|candidate| !std::ptr::eq(candidate.as_ptr(), &*self.replica));
            if of_model.is_empty() {
                replicas.remove(&model_id);
            }
        }
        TearDown::Proven
    }
}

impl ReplicaLifecycle for ManagedLifecycle {
    fn replica_id(&self) -> u32 {
        self.replica.replica_id()
    }

    fn placement(&self) -> Placement {
        self.replica.launch().launcher.placement()
    }

    fn stage(&self) -> LifecycleStage {
        self.replica.stage()
    }

    fn running(&self) -> Option<RunningBackend> {
        self.replica.running()
    }

    /// Stop the adapter and everything it started. Nothing of a process is
    /// kept: the next spin-up starts a new one.
    fn idle(&self) -> TearDown {
        self.end(true)
    }

    fn tear_down(&self) -> TearDown {
        self.end(false)
    }
}
