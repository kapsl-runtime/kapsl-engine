//! Backend-neutral launch, readiness, and supervision of a managed server.
//!
//! A managed server is an OpenAI-compatible child process whose KV memory is
//! governed through the KV control socket. Everything that does not depend on
//! which server it is lives here: the deployment, the process lifecycle, the
//! health and KV readiness gate, supervised restart, and the OpenAI bridge. A
//! serving backend adds a [`ManagedServerDriver`].
//!
//! Managed vLLM predates this module and still carries its own lifecycle in
//! the parent module. The HTTP bridge, the readiness fence, and the process
//! helpers are shared with it from there.

use kapsl_engine_api::EngineError;
use kapsl_engine_core::runtime::kv::ExternalKvCoordinator;
use std::process::Command;

mod deployment;
mod engine;
mod process;
mod supervisor;
mod wire;
pub(crate) use deployment::*;
pub(super) use engine::*;
pub(super) use process::*;
use supervisor::*;
use wire::*;

/// KV participant state that decides whether a managed server may take
/// traffic, and that its engine reports as metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ManagedKvStatus {
    /// Identifies one registration. A different value means the participant
    /// registered again.
    pub(super) revision: u64,
    pub(super) capacity_bytes: u64,
    pub(super) leased_bytes: u64,
    pub(super) active_leases: u64,
}

/// What a serving backend supplies for the runtime to launch and supervise it.
pub(super) trait ManagedServerDriver: Send + Sync + 'static {
    /// Name used in log lines and errors, for example `SGLang`.
    fn name(&self) -> &'static str;

    /// Label of the child's archived output, for example `sglang`.
    fn log_label(&self) -> &'static str;

    /// Build the command that starts the server. Called for every start.
    fn command(&self) -> Result<Command, EngineError>;

    /// Path the server answers with HTTP 2xx once it can serve.
    fn health_path(&self) -> &'static str {
        "/health"
    }

    /// State of the KV participant launched under `participant_base`.
    ///
    /// `Ok(None)` means it is not ready yet. An error is a lifecycle violation:
    /// the server must not become routable and is restarted.
    fn kv_status(
        &self,
        coordinator: &ExternalKvCoordinator,
        participant_base: &str,
    ) -> Result<Option<ManagedKvStatus>, String>;

    /// Whether [`Self::supervise_kv`] does anything. A driver that returns
    /// `true` is also woken whenever a KV reservation is turned away.
    fn supervises_kv(&self) -> bool {
        false
    }

    /// Run one pass of the backend's KV capacity policy, such as resizing an
    /// elastic pool. Called after every routable probe and when a
    /// reservation was turned away, off the async workers.
    ///
    /// Returns the blocks a growth needed when the coordinator turned away
    /// every growth target while a reservation was waiting. The runtime asks
    /// reclaim to free that much memory from other models.
    ///
    /// An error is a lifecycle violation, as for [`Self::kv_status`]: the
    /// server is restarted.
    fn supervise_kv(
        &self,
        _coordinator: &ExternalKvCoordinator,
        _participant_base: &str,
    ) -> Result<Option<u64>, String> {
        Ok(None)
    }
}

/// Participant configuration for a server whose ranks run on `device_ids`.
///
/// This is the one place the runtime builds the document, so every managed
/// backend hands its adapter the same fields. Callers set the shared-pool
/// options and validate the result.
pub(super) fn managed_kv_participant_config(
    control_endpoint: &str,
    participant_base: &str,
    model_fingerprint: &str,
    mode: kapsl_kv_abi::KvParticipantMode,
    device_ids: &[usize],
    lease_ttl_ms: u64,
) -> Result<kapsl_kv_abi::KvParticipantConfig, String> {
    let mut memory_domains = Vec::with_capacity(device_ids.len());
    let mut rank_device_map = std::collections::BTreeMap::new();
    for (rank, device_id) in device_ids.iter().enumerate() {
        let device_id = u32::try_from(*device_id)
            .map_err(|_| format!("CUDA device {device_id} does not fit the KV contract"))?;
        memory_domains.push(kapsl_kv_abi::KvMemoryDomain::Cuda { device_id });
        rank_device_map.insert(rank.to_string(), device_id);
    }
    Ok(kapsl_kv_abi::KvParticipantConfig {
        control_endpoint: control_endpoint.to_string(),
        participant_id: participant_base.to_string(),
        model_fingerprint: model_fingerprint.to_string(),
        mode,
        memory_domains,
        rank_device_map,
        lease_ttl_ms,
        timeout_ms: None,
        live_resize: false,
        vmm_conformance: false,
        provisioning_grant: None,
    })
}

#[cfg(test)]
mod tests;
