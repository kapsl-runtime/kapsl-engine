//! The activation revision a managed replica shares with the coordinator.

use std::sync::atomic::{AtomicU64, Ordering};

/// Lock-free activation revision shared weakly with the KV coordinator.
///
/// A validated detach or participant retirement advances this value before
/// changing coordinator activation/backing state. Managed health probes bind
/// their Routable publication to the observed revision, and request dispatch
/// verifies that the published revision is still current. Keeping this object
/// atomic-only avoids a coordinator-state -> process-lifecycle lock edge.
pub struct ManagedKvReadinessFence {
    epoch: AtomicU64,
}

impl ManagedKvReadinessFence {
    pub fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
        }
    }

    pub fn snapshot(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    pub fn advance(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }
}

/// How far the KV participant of a managed backend is, for the host that
/// decides whether the backend's replica may be given requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManagedParticipantState {
    /// Nothing is registered under the backend's name.
    Absent,
    /// A participant is registered and has no shared pool to activate.
    Connected,
    /// A participant is registered with a shared pool that is not active: it
    /// was not activated yet, or a failed resize fenced it.
    Inactive,
    /// A participant is registered and its shared pool is active.
    Active,
}
