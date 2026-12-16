//! Managed participants: readiness fences, and retiring a participant
//! after its backend exits.

use crate::runtime::kv::control::{
    managed_bases_overlap, managed_participant_id_locked, participant_matches_managed_base,
    CoordinatorState, ExternalKvCoordinator, ManagedKvReadinessFence, ManagedParticipantState,
};
use crate::runtime::memory::MemoryOwner;
use std::sync::Weak;

impl ExternalKvCoordinator {
    /// Bind the stable participant namespace configured for one managed
    /// backend to its lock-free readiness fence. The coordinator retains only
    /// a weak reference so participant bookkeeping cannot extend the process
    /// lifecycle or form a coordinator/process ownership cycle.
    pub fn register_managed_readiness_fence(
        &self,
        participant_base: &str,
        fence: Weak<ManagedKvReadinessFence>,
    ) -> Result<(), String> {
        if participant_base.is_empty() {
            return Err("managed participant readiness base must not be empty".to_string());
        }
        if fence.upgrade().is_none() {
            return Err(format!(
                "managed participant readiness fence for '{participant_base}' has expired"
            ));
        }

        let mut state = self.state.lock();
        state
            .managed_readiness_fences
            .retain(|_, candidate| candidate.strong_count() > 0);
        if let Some((conflict, _)) = state.managed_readiness_fences.iter().find(|(base, _)| {
            base.as_str() != participant_base
                && managed_bases_overlap(base.as_str(), participant_base)
        }) {
            return Err(format!(
                "managed participant readiness base '{participant_base}' overlaps registered base '{conflict}'"
            ));
        }
        if let Some(current) = state.managed_readiness_fences.get(participant_base) {
            if Weak::ptr_eq(current, &fence) {
                return Ok(());
            }
            return Err(format!(
                "managed participant readiness base '{participant_base}' already has a live owner"
            ));
        }
        state
            .managed_readiness_fences
            .insert(participant_base.to_string(), fence);
        Ok(())
    }

    /// Advance the matching managed process's lock-free activation epoch.
    ///
    /// This is deliberately called while coordinator state is held, at the
    /// linearization point immediately before activation/backing mutation. It
    /// must remain atomic-only: taking a process lifecycle lock here would
    /// introduce a coordinator-state -> process-lifecycle lock edge.
    pub(super) fn fence_managed_readiness_locked(
        state: &mut CoordinatorState,
        participant_id: &str,
    ) {
        let mut matched = 0usize;
        state.managed_readiness_fences.retain(|base, candidate| {
            let Some(fence) = candidate.upgrade() else {
                return false;
            };
            if participant_matches_managed_base(participant_id, base) {
                fence.advance();
                matched += 1;
            }
            true
        });
        debug_assert!(
            matched <= 1,
            "managed readiness base registration must be delimiter-unambiguous"
        );
    }

    /// Retire every control-plane object owned by a participant after its
    /// backend process tree has been reaped.
    ///
    /// This is the runtime-side lifecycle fence for supervised backends. A
    /// worker cannot reliably send the ordinary detach RPC after process exit,
    /// but once the supervisor has proved that no importer survives, retaining
    /// its registration would leak the isolated CUDA IPC backing indefinitely.
    #[cfg(test)]
    pub(crate) fn retire_participant_after_backend_exit(
        &self,
        participant_id: &str,
    ) -> Result<bool, String> {
        self.retire_one_participant_after_backend_exit(participant_id)
    }

    /// Retire every concrete participant identity derived from one supervised
    /// base ID. A backend may append a suffix of its own to the configured
    /// participant ID, such as a generated engine UUID, so the parent knows the stable namespace rather than
    /// the final registration key. The delimiter check prevents one model's
    /// base (for example `model-1`) from matching an unrelated `model-10`.
    pub fn retire_participants_after_backend_exit(
        &self,
        participant_base: &str,
    ) -> Result<usize, String> {
        let cancelled_grants = self.cancel_provisional_kv_grants(participant_base);
        let participant_ids = {
            let mut state = self.state.lock();
            // A registration that the reaped backend started may still be
            // provisioning its pools. Wait for it to settle so the pools it
            // publishes are retired here instead of outliving the backend.
            while state.registering.iter().any(|participant_id| {
                participant_matches_managed_base(participant_id, participant_base)
            }) {
                self.registration_settled.wait(&mut state);
            }
            state
                .participants
                .keys()
                .filter(|participant_id| {
                    participant_matches_managed_base(participant_id, participant_base)
                })
                .cloned()
                .collect::<Vec<_>>()
        };
        let mut retired = 0usize;
        for participant_id in &participant_ids {
            if self.retire_one_participant_after_backend_exit(participant_id)? {
                retired += 1;
            }
        }
        if cancelled_grants != 0 {
            log::info!(
                "[kv-control] cancelled {cancelled_grants} unused KV provisioning grant(s) for managed base '{participant_base}'"
            );
        }
        Ok(retired)
    }

    /// Return whether the one concrete participant derived from a supervised
    /// managed-backend base ID has completed shared-pool activation.
    ///
    /// A missing participant is ordinary while the child starts. More than
    /// one live generation is a lifecycle violation and fails closed rather
    /// than allowing an ambiguous generation to become routable.
    pub fn managed_participant_is_active(&self, participant_base: &str) -> Result<bool, String> {
        let state = self.state.lock();
        let mut matches = state.participants.iter().filter(|(participant_id, _)| {
            participant_matches_managed_base(participant_id, participant_base)
        });
        let Some((_, participant)) = matches.next() else {
            return Ok(false);
        };
        if matches.next().is_some() {
            return Err(format!(
                "multiple live KV participants match managed base '{participant_base}'"
            ));
        }
        let activation = participant.shared_activation.as_ref().ok_or_else(|| {
            format!(
                "managed KV participant base '{participant_base}' registered without shared-pool activation state"
            )
        })?;
        Ok(activation.active)
    }

    /// How far the one participant registered under a managed backend's
    /// base ID is. Unlike [`Self::managed_participant_is_active`] this also
    /// answers for a participant without a shared pool.
    ///
    /// More than one live participant under the base is a lifecycle
    /// violation and an error, as it is there.
    pub fn managed_participant_state(
        &self,
        participant_base: &str,
    ) -> Result<ManagedParticipantState, String> {
        let state = self.state.lock();
        let mut matches = state.participants.iter().filter(|(participant_id, _)| {
            participant_matches_managed_base(participant_id, participant_base)
        });
        let Some((_, participant)) = matches.next() else {
            return Ok(ManagedParticipantState::Absent);
        };
        if matches.next().is_some() {
            return Err(format!(
                "multiple live KV participants match managed base '{participant_base}'"
            ));
        }
        Ok(match &participant.shared_activation {
            None => ManagedParticipantState::Connected,
            Some(activation) if activation.active => ManagedParticipantState::Active,
            Some(_) => ManagedParticipantState::Inactive,
        })
    }

    /// The ledger owner the managed participant's KV is charged to, or
    /// `None` when no participant is registered under `participant_base`.
    pub fn managed_participant_owner(
        &self,
        participant_base: &str,
    ) -> Result<Option<MemoryOwner>, String> {
        let state = self.state.lock();
        let Some(participant_id) = managed_participant_id_locked(&state, participant_base)? else {
            return Ok(None);
        };
        Ok(state
            .participants
            .get(&participant_id)
            .map(|participant| participant.owner))
    }

    fn retire_one_participant_after_backend_exit(
        &self,
        participant_id: &str,
    ) -> Result<bool, String> {
        let (pools, participant_epoch, mut leases) = {
            let mut state = self.state.lock();
            let Some(participant) = state.participants.get(participant_id) else {
                return Ok(false);
            };
            let pools = participant.shared_pools.clone();
            let participant_epoch = participant.receipt.participant_epoch;
            Self::fence_managed_readiness_locked(&mut state, participant_id);
            if let Some(activation) = state
                .participants
                .get_mut(participant_id)
                .and_then(|participant| participant.shared_activation.as_mut())
            {
                activation.active = false;
            }
            let lease_ids = state
                .leases
                .iter()
                .filter(|(_, lease)| lease.participant_id == participant_id)
                .map(|(lease_id, _)| lease_id.clone())
                .collect::<Vec<_>>();
            let leases = lease_ids
                .into_iter()
                .filter_map(|lease_id| state.leases.remove(&lease_id))
                .collect::<Vec<_>>();
            state
                .sequences
                .retain(|(candidate, _), _| candidate != participant_id);
            (pools, participant_epoch, leases)
        };

        for lease in &mut leases {
            if let (Some(pools), Some(allocation)) =
                (lease.shared_pools.as_ref(), lease.shared_allocation.take())
            {
                pools.release(allocation);
            }
        }
        let lease_count = leases.len();
        drop(leases);
        if let Some(pools) = pools {
            pools.release_backing_after_fence().map_err(|error| {
                format!(
                    "participant '{participant_id}' backing release failed; authority charge is quarantined: {error}"
                )
            })?;
        }
        let participant = {
            let mut state = self.state.lock();
            let current_epoch = state
                .participants
                .get(participant_id)
                .map(|participant| participant.receipt.participant_epoch);
            if current_epoch != Some(participant_epoch) {
                return Err(format!(
                    "participant '{participant_id}' generation changed during supervised retirement"
                ));
            }
            state.participants.remove(participant_id)
        };
        drop(participant);
        log::info!(
            "[kv-control] retired participant '{}' after supervised backend exit (released_leases={})",
            participant_id,
            lease_count,
        );
        Ok(true)
    }
}
