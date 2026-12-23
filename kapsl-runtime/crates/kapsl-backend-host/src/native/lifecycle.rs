//! The life of a replica on a native pack: an engine inside the engine
//! process.
//!
//! The model runtime owns the replica's engine and drops it when the replica
//! goes, which unloads the model. Ending the replica here unloads the model
//! first, so that a model the pack cannot unload is known before the runtime
//! releases what it charged the replica. The pack's library stays loaded
//! either way: the next replica on the pack starts without loading it.

use crate::native::NativePackInstance;
use kapsl_engine_core::runtime::resources::{
    LifecycleStage, Placement, ReplicaLifecycle, TearDown,
};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Weak};

/// The replica was not ended through its lifecycle.
const NOT_ENDED: u8 = 0;
const IDLED: u8 = 1;
const TORN_DOWN: u8 = 2;

/// One replica the native host spun up.
pub(super) struct NativeReplica {
    pub(super) model_id: u32,
    replica_id: u32,
    /// What the replica's engine calls into the pack with. It goes when the
    /// runtime drops the engine.
    instance: Weak<NativePackInstance>,
    ended: AtomicU8,
}

impl NativeReplica {
    pub(super) fn new(model_id: u32, replica_id: u32, instance: &Arc<NativePackInstance>) -> Self {
        Self {
            model_id,
            replica_id,
            instance: Arc::downgrade(instance),
            ended: AtomicU8::new(NOT_ENDED),
        }
    }

    /// Whether the runtime still holds the replica's engine.
    pub(super) fn is_alive(&self) -> bool {
        self.instance.strong_count() > 0
    }

    fn end(&self, ended: u8) -> TearDown {
        let Some(instance) = self.instance.upgrade() else {
            // The runtime dropped the engine, which unloaded the model.
            return TearDown::Proven;
        };
        match instance.unload_if_quiet() {
            Some(Ok(())) => {
                self.ended.store(ended, Ordering::Release);
                TearDown::Proven
            }
            Some(Err(error)) => {
                TearDown::Unproven(format!("its model could not be unloaded: {error}"))
            }
            // A call into the pack is running. The engine holds what the
            // runtime charged the replica until the call has ended, and
            // unloads the model when the runtime drops it.
            None => TearDown::Proven,
        }
    }
}

impl ReplicaLifecycle for NativeReplica {
    fn replica_id(&self) -> u32 {
        self.replica_id
    }

    fn placement(&self) -> Placement {
        Placement::Native
    }

    fn stage(&self) -> LifecycleStage {
        let Some(instance) = self.instance.upgrade() else {
            return LifecycleStage::Gone;
        };
        if instance.cleanup_required.load(Ordering::Acquire) {
            return LifecycleStage::Failed(
                "its model was not unloaded completely, and the pack may still hold memory"
                    .to_string(),
            );
        }
        if instance.loaded.load(Ordering::Acquire) {
            return LifecycleStage::Ready;
        }
        match self.ended.load(Ordering::Acquire) {
            IDLED => LifecycleStage::Idle,
            TORN_DOWN => LifecycleStage::Gone,
            _ => LifecycleStage::Starting,
        }
    }

    /// Unload the model. The pack's library stays loaded.
    fn idle(&self) -> TearDown {
        self.end(IDLED)
    }

    /// Unload the model. The runtime drops the engine after this, which
    /// ends the pack's instance.
    fn tear_down(&self) -> TearDown {
        self.end(TORN_DOWN)
    }
}
