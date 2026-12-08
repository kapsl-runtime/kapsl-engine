//! The activation revision a managed replica shares with the coordinator.

use std::sync::atomic::{AtomicU64, Ordering};

/// Lock-free activation revision shared weakly with the KV coordinator.
///
/// A validated detach or participant retirement advances this value before
/// changing coordinator activation/backing state. Managed health probes bind
/// their Routable publication to the observed revision, and request dispatch
/// verifies that the published revision is still current. Keeping this object
/// atomic-only avoids a coordinator-state -> process-lifecycle lock edge.
pub(crate) struct ManagedKvReadinessFence {
    epoch: AtomicU64,
}

impl ManagedKvReadinessFence {
    pub(crate) fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
        }
    }

    pub(crate) fn snapshot(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    pub(crate) fn advance(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }
}
