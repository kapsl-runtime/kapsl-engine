//! How the adapter of one replica is started: the first time, and again
//! after it failed.

use super::elastic_memory::ElasticPolicy;
use super::gauges::ReplicaGauges;
use super::kv::KvLink;
use super::kv_resize::ResizePolicy;
use super::launcher::AdapterLauncher;
use super::process::AdapterProcessSpec;
use super::session::AdapterSession;
use kapsl_engine_core::runtime::kv::{ManagedKvReadinessFence, ProvisionalKvLauncherPermit};
use kapsl_engine_core::runtime::memory::{
    KvGrowthDemand, MemoryAuthority, MemoryDomain, MemoryOwner,
};
use kapsl_managed_abi::{Initialize, InstanceIdentity};
use kapsl_pack_manifest::PackManifest;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Where the replicas of a host report memory that could not grow for lack
/// of room on its devices: the runtime's reclaim task, once it listens.
#[derive(Default)]
pub(crate) struct GrowthReports {
    sender: Mutex<Option<tokio::sync::mpsc::Sender<KvGrowthDemand>>>,
}

impl GrowthReports {
    /// Send refused growth to the runtime's reclaim task from now on.
    pub(crate) fn install(&self, sender: tokio::sync::mpsc::Sender<KvGrowthDemand>) {
        *self.sender.lock() = Some(sender);
    }

    /// Memory of `model_id` has to grow for waiting work, and its devices
    /// lack `bytes`. Tell the reclaim task. This never blocks: a full
    /// channel drops the report, and the replica's supervisor repeats it
    /// while the demand lasts.
    pub(crate) fn refused(&self, model_id: u32, bytes: Vec<(MemoryDomain, usize)>) {
        if let Some(sender) = self.sender.lock().clone() {
            let _ = sender.try_send(KvGrowthDemand { model_id, bytes });
        }
    }
}

/// What the elastic memory of a replica's model is charged to.
pub(crate) struct ElasticLaunch {
    pub(crate) authority: Arc<MemoryAuthority>,
    pub(crate) owner: MemoryOwner,
    /// When the engine resizes it.
    pub(crate) policy: ElasticPolicy,
}

/// Everything a start of a replica's adapter needs. Every start of the
/// replica uses the same pack, devices, model package and settings.
pub(crate) struct Launch {
    /// Starts the adapter where it runs.
    pub(crate) launcher: Arc<dyn AdapterLauncher>,
    pub(crate) spec: AdapterProcessSpec,
    /// The pack's signed manifest, which the adapter has to describe.
    pub(crate) manifest: PackManifest,
    /// What the adapter is bound to: its devices, the model package and the
    /// pack's settings.
    pub(crate) initialize: Initialize,
    pub(crate) model_id: u32,
    pub(crate) replica_id: u32,
    /// Counts the host's adapter starts, so that no two processes share an
    /// instance id.
    pub(crate) starts: Arc<AtomicU64>,
    /// The name the KV participants of the replica's backend register under.
    pub(crate) participant_base: String,
    /// The engine's KV control plane, when the host is connected to one.
    pub(crate) kv: Option<Arc<KvLink>>,
    /// Lets the replica's backend ask the KV control plane for memory ahead
    /// of its registration. It lasts over the replica's restarts and ends
    /// when the replica is stopped or given up.
    pub(crate) kv_launcher: Mutex<Option<ProvisionalKvLauncherPermit>>,
    /// Advanced by the KV control plane before it takes KV memory away from
    /// the replica's backend. It lasts over the replica's restarts.
    pub(crate) kv_fence: Option<Arc<ManagedKvReadinessFence>>,
    /// When the engine resizes the KV pool of the replica's backend: the
    /// package's thresholds, or the defaults. `None` when the package
    /// turned live resize off: the pool keeps the size it registered with.
    pub(super) resize_policy: Option<ResizePolicy>,
    /// Where the replica reports memory that could not grow for lack of
    /// room.
    pub(crate) growth: Arc<GrowthReports>,
    /// What the elastic memory of the replica's model is charged to, for a
    /// pack that has elastic memory.
    pub(crate) elastic: Option<ElasticLaunch>,
    /// The series of the replica, under the backend of its pack.
    pub(crate) gauges: ReplicaGauges,
}

impl Launch {
    /// Names the replica in messages, for example `vllm/cu130 model 3
    /// replica 0`.
    pub(crate) fn label(&self) -> &str {
        &self.spec.label
    }

    /// The replica starts no further adapter, so its backend gets no
    /// further KV memory ahead of a registration.
    pub(crate) fn end_kv_launcher(&self) {
        self.kv_launcher.lock().take();
    }

    /// The memory the engine's KV control plane last refused the replica's
    /// backend for lack of, per memory domain. Handed out once, and gone
    /// with the announcement once the replica is stopped or given up.
    pub(crate) fn take_refused_kv_grant(&self) -> Option<Vec<(MemoryDomain, usize)>> {
        self.kv_launcher.lock().as_ref()?.take_refused_grant()
    }

    /// Retire the KV participants the replica's backend registered. Only
    /// when the processes of that backend are proven gone.
    pub(crate) fn retire_kv(&self) -> Result<(), String> {
        let Some(kv) = &self.kv else {
            return Ok(());
        };
        let retired = kv.retire(&self.participant_base)?;
        if retired > 0 {
            log::info!(
                "retired {retired} KV participant(s) of {} after its adapter was stopped",
                self.label()
            );
        }
        Ok(())
    }

    /// Start the adapter, check it against the signed manifest and
    /// initialize it. An adapter that fails either is stopped.
    pub(crate) fn start(&self) -> Result<AdapterSession, String> {
        let started = std::time::Instant::now();
        let owner = InstanceIdentity {
            instance_id: format!(
                "kapsl-{}-{}-{}-{}",
                std::process::id(),
                self.model_id,
                self.replica_id,
                self.starts.fetch_add(1, Ordering::Relaxed)
            ),
            model_id: self.model_id,
            replica_id: self.replica_id,
        };
        let session = AdapterSession::start(
            &*self.launcher,
            &self.spec,
            owner,
            &self.manifest,
            self.elastic.is_some(),
        )?;
        if let Err(error) = session.initialize(self.initialize.clone()) {
            session.stop();
            return Err(error);
        }
        log::info!(
            "{} started, matched its signed manifest and initialized in {:.1}s",
            self.label(),
            started.elapsed().as_secs_f64()
        );
        Ok(session)
    }
}
