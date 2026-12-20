//! Provisional grants over the control socket.
//!
//! A backend that runs outside the engine asks for its grant with the KV
//! ABI's `reserve_provisional`. The socket does not say who is asking, so the
//! host that starts such a backend announces it first: the base its
//! participants register under, the backend names they may use and the memory
//! its grants may be charged to. A request no announcement covers is refused.
//! The shared pools of an announced backend need no entry in the operator's
//! profile allowlist, which is for backends that others start.

use crate::runtime::kv::control::{
    runtime_memory_domain, CoordinatorState, ExternalKvCoordinator, ProvisionalKvCandidate,
    ProvisionalKvGrantRequest, ProvisionalKvRefusal,
};
use crate::runtime::memory::MemoryDomain;
use kapsl_kv_abi::{
    KvContractError, KvMemoryDomain, KvParticipantRegistration, KvProvisionalGrant,
    KvProvisionalGrantRequest,
};
use std::collections::BTreeSet;
use std::sync::{Arc, Weak};
use std::time::Duration;

/// A backend that a host starts and that may ask over the control socket for
/// KV memory ahead of its registration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvisionalKvLauncher {
    /// The base the backend's participants register under.
    pub participant_base: String,
    /// The names its participants may register with as their backend.
    pub backends: BTreeSet<String>,
    /// The memory its grants may be charged to.
    pub memory_domains: BTreeSet<KvMemoryDomain>,
}

pub(super) struct AnnouncedLauncher {
    announcement: u64,
    launcher: ProvisionalKvLauncher,
    /// What the backend's last request for a grant was refused for lack of:
    /// the bytes of its smallest candidate, per memory domain. `None` once
    /// a grant was given or the refusal was read.
    refused_grant: Option<Vec<(MemoryDomain, usize)>>,
}

/// Keep how the last request for a grant of the backend that registers
/// under `participant_base` ended: the bytes it was `refused` for lack of,
/// or `None` for a grant. Nothing is kept for a base no host announced.
pub(super) fn note_grant_outcome(
    state: &mut CoordinatorState,
    participant_base: &str,
    refused: Option<Vec<(MemoryDomain, usize)>>,
) {
    if let Some(announced) = state.provisional_launchers.get_mut(participant_base) {
        announced.refused_grant = refused;
    }
}

/// Keeps a [`ProvisionalKvLauncher`] announced. Dropping it ends the
/// announcement: the backend gets no further grant. A grant it already holds
/// stays until it is used or cancelled, or until it expires.
pub struct ProvisionalKvLauncherPermit {
    coordinator: Weak<ExternalKvCoordinator>,
    participant_base: String,
    announcement: u64,
}

impl ProvisionalKvLauncherPermit {
    /// The memory the backend's last request for a grant was refused for
    /// lack of: the bytes of its smallest candidate, per memory domain.
    /// `None` when its last request was granted, or when it made none. The
    /// refusal is handed out once.
    ///
    /// The backend learns of the refusal over the control socket and its
    /// host only sees the load fail. With this the host can say how much
    /// memory the load was short of, so that the runtime can make room.
    pub fn take_refused_grant(&self) -> Option<Vec<(MemoryDomain, usize)>> {
        let coordinator = self.coordinator.upgrade()?;
        let mut state = coordinator.state.lock();
        state
            .provisional_launchers
            .get_mut(&self.participant_base)
            .filter(|announced| announced.announcement == self.announcement)
            .and_then(|announced| announced.refused_grant.take())
    }
}

impl Drop for ProvisionalKvLauncherPermit {
    fn drop(&mut self) {
        let Some(coordinator) = self.coordinator.upgrade() else {
            return;
        };
        let mut state = coordinator.state.lock();
        // A later announcement of the same base belongs to another permit.
        if state
            .provisional_launchers
            .get(&self.participant_base)
            .is_some_and(|announced| announced.announcement == self.announcement)
        {
            state.provisional_launchers.remove(&self.participant_base);
        }
    }
}

fn unannounced(participant_base: &str) -> String {
    format!("no backend that this engine started registers under '{participant_base}'")
}

fn launcher_permits(
    state: &CoordinatorState,
    request: &ProvisionalKvGrantRequest,
) -> Result<(), ProvisionalKvRefusal> {
    let base = &request.participant_base;
    let Some(announced) = state.provisional_launchers.get(base) else {
        return Err(ProvisionalKvRefusal::Unannounced(unannounced(base)));
    };
    let launcher = &announced.launcher;
    if !launcher.backends.contains(&request.backend) {
        return Err(ProvisionalKvRefusal::Invalid(format!(
            "the backend that registers under '{base}' is not '{}'",
            request.backend
        )));
    }
    if !request.memory_domains.is_subset(&launcher.memory_domains) {
        return Err(ProvisionalKvRefusal::Invalid(format!(
            "the backend that registers under '{base}' asks for memory outside its devices"
        )));
    }
    Ok(())
}

/// Whether `registration` is of a backend that a host announced: it uses the
/// announced base and one of its backend names, and keeps its KV on the
/// announced memory.
pub(super) fn launcher_covers(
    state: &CoordinatorState,
    registration: &KvParticipantRegistration,
) -> bool {
    // A base has no ':', and a participant adds its own name after one.
    let base = registration
        .participant_id
        .split_once(':')
        .map_or(registration.participant_id.as_str(), |(base, _)| base);
    state
        .provisional_launchers
        .get(base)
        .is_some_and(|announced| {
            let launcher = &announced.launcher;
            launcher.backends.contains(&registration.backend)
                && registration
                    .capacity_model
                    .groups
                    .iter()
                    .flat_map(|group| &group.memory_domains)
                    .all(|domain| launcher.memory_domains.contains(domain))
        })
}

impl ExternalKvCoordinator {
    /// Let the backend that `launcher` describes ask for provisional grants
    /// over the control socket for as long as the permit lives. A host
    /// announces a backend before it starts it. Announcing a base again
    /// replaces what was announced for it.
    pub fn allow_provisional_launcher(
        self: &Arc<Self>,
        launcher: ProvisionalKvLauncher,
    ) -> Result<ProvisionalKvLauncherPermit, String> {
        let participant_base = launcher.participant_base.clone();
        if participant_base.trim().is_empty() || participant_base.contains(':') {
            return Err(
                "a KV launcher's participant base must be non-empty and cannot contain ':'"
                    .to_string(),
            );
        }
        if launcher.backends.is_empty()
            || launcher
                .backends
                .iter()
                .any(|backend| backend.trim().is_empty())
            || launcher.memory_domains.is_empty()
        {
            return Err(format!(
                "KV launcher '{participant_base}' needs a backend name and a memory domain"
            ));
        }
        for domain in &launcher.memory_domains {
            runtime_memory_domain(domain).map_err(|error| {
                format!("KV launcher '{participant_base}' names an invalid memory domain: {error}")
            })?;
        }

        let mut state = self.state.lock();
        state.launcher_announcements += 1;
        let announcement = state.launcher_announcements;
        state.provisional_launchers.insert(
            participant_base.clone(),
            AnnouncedLauncher {
                announcement,
                launcher,
                refused_grant: None,
            },
        );
        Ok(ProvisionalKvLauncherPermit {
            coordinator: Arc::downgrade(self),
            participant_base,
            announcement,
        })
    }

    /// `reserve_provisional` of the KV ABI: a grant for an announced backend.
    pub(super) fn reserve_announced_provisional_grant(
        &self,
        request: &KvProvisionalGrantRequest,
    ) -> Result<KvProvisionalGrant, KvContractError> {
        request.validate()?;
        let request = ProvisionalKvGrantRequest {
            participant_base: request.participant_base.clone(),
            backend: request.backend.clone(),
            model_fingerprint: request.model_fingerprint.clone(),
            geometry_digest: request.geometry_digest.clone(),
            adapter_profile: request.adapter_profile.clone(),
            capacity_pool_id: request.capacity_pool_id.clone(),
            group_ids: request.group_ids.clone(),
            memory_domains: request.memory_domains.clone(),
            candidates: request
                .candidates
                .iter()
                .map(|candidate| ProvisionalKvCandidate {
                    block_count: candidate.block_count,
                    bytes_per_block: candidate.bytes_per_block,
                    effective_target_concurrency: candidate.effective_target_concurrency,
                })
                .collect(),
            maximum_block_count: request.maximum_block_count,
            stripe_count: request.stripe_count,
            ttl: Duration::from_millis(request.ttl_ms),
        };
        // An unannounced request is refused before it costs anything. The
        // reservation asks again in the step that records the grant, so a
        // backend whose announcement ends in between gets none.
        launcher_permits(&self.state.lock(), &request)?;
        let grant =
            self.reserve_provisional_grant(&request, |state| launcher_permits(state, &request))?;
        let selected_candidate_index =
            u32::try_from(grant.selected_candidate_index).map_err(|_| {
                KvContractError::Internal {
                    message: "the selected KV candidate is beyond what the KV ABI can name"
                        .to_string(),
                }
            })?;
        Ok(KvProvisionalGrant {
            proof: grant.proof,
            selected_candidate_index,
        })
    }

    /// `cancel_provisional` of the KV ABI: give back the unused grants of an
    /// announced backend.
    pub(super) fn cancel_announced_provisional_grants(
        &self,
        participant_base: &str,
    ) -> Result<(), KvContractError> {
        if !self
            .state
            .lock()
            .provisional_launchers
            .contains_key(participant_base)
        {
            return Err(KvContractError::NotFound {
                message: unannounced(participant_base),
            });
        }
        let cancelled = self.cancel_provisional_kv_grants(participant_base);
        if cancelled != 0 {
            log::info!(
                "[kv-control] '{participant_base}' gave back {cancelled} unused KV provisioning grant(s)"
            );
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn provisional_launcher_count(&self) -> usize {
        self.state.lock().provisional_launchers.len()
    }
}
