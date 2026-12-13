//! The engine's KV control plane, as the adapters of a host see it.
//!
//! A backend that takes its KV memory from the engine registers a KV
//! participant with the engine's control socket. That goes over the KV ABI
//! and not over the adapter protocol. The host tells each adapter where the
//! socket is and under which name its backend registers, and it retires what
//! a backend registered once the backend's processes are proven gone.

use crate::{absolute_path, sanitize_identifier};
use kapsl_core::loader::Manifest;
use kapsl_engine_core::runtime::kv::{
    ExternalKvCoordinator, ManagedKvReadinessFence, ProvisionalKvLauncher,
    ProvisionalKvLauncherPermit,
};
use kapsl_engine_core::runtime::memory::{KvGrowthDemand, KvLiveResize, MemoryDomain};
use parking_lot::{Mutex, RwLock};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

/// Where the adapters of a host reach the KV control plane, and the
/// coordinator behind it once the runtime has installed one.
pub(crate) struct KvLink {
    /// `unix://<socket>`.
    control_endpoint: String,
    lease_ttl_ms: u64,
    coordinator: RwLock<Option<Arc<ExternalKvCoordinator>>>,
    /// Where a pool that could not grow is reported, once the runtime
    /// listens.
    growth_demand: Mutex<Option<tokio::sync::mpsc::Sender<KvGrowthDemand>>>,
}

impl KvLink {
    pub(crate) fn new(control_socket: &Path, lease_ttl_ms: u64) -> Result<Self, String> {
        Ok(Self {
            control_endpoint: format!("unix://{}", absolute_path(control_socket)?.display()),
            lease_ttl_ms,
            coordinator: RwLock::new(None),
            growth_demand: Mutex::new(None),
        })
    }

    /// What an adapter is told at initialize: the part of a KV participant's
    /// configuration that the engine owns, under the KV ABI's field names.
    /// The backend adds the rest when it registers.
    ///
    /// `live_resize` is there when the package turns elastic KV on. The
    /// backend then registers a pool the engine can resize, with room for
    /// `maximum_concurrency` requests when the package names it. The
    /// thresholds are the engine's to act on.
    pub(crate) fn connection(
        &self,
        participant_base: &str,
        target_concurrency: usize,
        live_resize: Option<&KvLiveResize>,
    ) -> Value {
        let mut connection = json!({
            "kapsl_control_endpoint": self.control_endpoint,
            "kapsl_participant_id": participant_base,
            "lease_ttl_ms": self.lease_ttl_ms,
            "target_concurrency": target_concurrency,
        });
        if let Some(live_resize) = live_resize {
            let mut elastic = json!({
                "grow_utilization_percent": live_resize.grow_utilization_percent,
                "shrink_utilization_percent": live_resize.shrink_utilization_percent,
                "shrink_idle_seconds": live_resize.shrink_idle.as_secs(),
            });
            if let Some(maximum) = live_resize.maximum_concurrency {
                elastic["maximum_concurrency"] = json!(maximum);
            }
            connection["live_resize"] = elastic;
        }
        connection
    }

    /// Every managed backend of an engine shares one coordinator.
    pub(crate) fn install(&self, coordinator: Arc<ExternalKvCoordinator>) -> Result<(), String> {
        let mut installed = self.coordinator.write();
        if let Some(current) = installed.as_ref() {
            if Arc::ptr_eq(current, &coordinator) {
                return Ok(());
            }
            return Err(
                "the managed pack host already has another KV coordinator installed".to_string(),
            );
        }
        *installed = Some(coordinator);
        Ok(())
    }

    pub(crate) fn coordinator(&self) -> Option<Arc<ExternalKvCoordinator>> {
        self.coordinator.read().clone()
    }

    /// Send refused KV growth to the runtime's reclaim task from now on.
    pub(crate) fn install_growth_demand(&self, sender: tokio::sync::mpsc::Sender<KvGrowthDemand>) {
        *self.growth_demand.lock() = Some(sender);
    }

    /// A pool of `model_id` has to grow for a waiting reservation, and its
    /// devices lack `bytes`. Tell the reclaim task. This never blocks: a
    /// full channel drops the report, and the replica's supervisor repeats
    /// it while the demand lasts.
    pub(crate) fn report_growth_refused(&self, model_id: u32, bytes: Vec<(MemoryDomain, usize)>) {
        if let Some(sender) = self.growth_demand.lock().clone() {
            let _ = sender.try_send(KvGrowthDemand { model_id, bytes });
        }
    }

    /// Let the backend of a replica ask the KV control plane for memory
    /// ahead of its registration, until the permit is dropped. Without a
    /// coordinator nothing serves the control plane, and there is nothing to
    /// permit.
    pub(crate) fn announce(
        &self,
        launcher: ProvisionalKvLauncher,
    ) -> Result<Option<ProvisionalKvLauncherPermit>, String> {
        self.coordinator()
            .map(|coordinator| coordinator.allow_provisional_launcher(launcher))
            .transpose()
    }

    /// A fence the coordinator advances before it takes KV memory away from
    /// what registers under `participant_base`: on a detach, a retirement
    /// or a failed resize. The coordinator keeps it for as long as the
    /// caller does. Without a coordinator nothing can be taken away.
    pub(crate) fn fence(
        &self,
        participant_base: &str,
    ) -> Result<Option<Arc<ManagedKvReadinessFence>>, String> {
        let Some(coordinator) = self.coordinator() else {
            return Ok(None);
        };
        let fence = Arc::new(ManagedKvReadinessFence::new());
        coordinator.register_managed_readiness_fence(participant_base, Arc::downgrade(&fence))?;
        Ok(Some(fence))
    }

    /// Retire every KV participant registered under `participant_base`,
    /// with its pools and leases. Only for a backend whose processes are
    /// proven gone: nothing may still import the memory. Returns how many
    /// participants were retired.
    pub(crate) fn retire(&self, participant_base: &str) -> Result<usize, String> {
        match self.coordinator() {
            Some(coordinator) => {
                coordinator.retire_participants_after_backend_exit(participant_base)
            }
            None => Ok(0),
        }
    }
}

/// The name the KV participants of one replica register under. A backend
/// may append its own suffix, so the engine knows the name's base and not
/// the registered name.
pub(crate) fn participant_base(manifest: &Manifest, model_id: u32, replica_id: u32) -> String {
    format!(
        "kapsl-{}-{model_id}-{replica_id}",
        sanitize_identifier(&manifest.project_name)
    )
}
