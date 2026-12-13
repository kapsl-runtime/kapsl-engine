//! How the adapter of one replica is started: the first time, and again
//! after it failed.

use super::process::AdapterProcessSpec;
use super::session::AdapterSession;
use kapsl_managed_abi::{Initialize, InstanceIdentity};
use kapsl_pack_manifest::PackManifest;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Everything a start of a replica's adapter needs. Every start of the
/// replica uses the same pack, devices, model package and settings.
pub(crate) struct Launch {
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
}

impl Launch {
    /// Names the replica in messages, for example `vllm/cu130 model 3
    /// replica 0`.
    pub(crate) fn label(&self) -> &str {
        &self.spec.label
    }

    /// Start the adapter, check it against the signed manifest and
    /// initialize it. An adapter that fails either is stopped.
    pub(crate) fn start(&self) -> Result<AdapterSession, String> {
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
        let session = AdapterSession::start(&self.spec, owner, &self.manifest)?;
        if let Err(error) = session.initialize(self.initialize.clone()) {
            session.stop();
            return Err(error);
        }
        Ok(session)
    }
}
