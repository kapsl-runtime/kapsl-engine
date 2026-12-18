//! `ExternalKvCoordinator`: its state, construction, expiry of stale
//! participants and the small lookups the other modules share.

use crate::runtime::kv::control::{
    AnnouncedLauncher, ExternalLeaseRecord, ManagedKvReadinessFence, ParticipantRecord,
    ParticipantSnapshot, ProvisionalKvGrantRecord, SharedPoolProvisioner,
};
use crate::runtime::memory::MemoryAuthority;
use kapsl_kv_abi::{KvAdapterProfile, KvContractError, KvSequenceKey};
#[cfg(unix)]
use kapsl_kv_abi::{KvControlRequest, KvControlResponse, KvPoolResizeStage, KV_MAX_POOL_STRIPES};
use parking_lot::{Condvar, Mutex};
use std::collections::{BTreeSet, HashMap};
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct CoordinatorState {
    pub(super) participants: HashMap<String, ParticipantRecord>,
    pub(super) leases: HashMap<String, ExternalLeaseRecord>,
    pub(super) sequences: HashMap<(String, KvSequenceKey), String>,
    pub(super) managed_readiness_fences: HashMap<String, Weak<ManagedKvReadinessFence>>,
    pub(super) provisional_grants: HashMap<String, ProvisionalKvGrantRecord>,
    /// The backends that may ask for a provisional grant over the control
    /// socket, by the base their participants register under.
    pub(super) provisional_launchers: HashMap<String, AnnouncedLauncher>,
    /// Counts the announcements, so that each permit ends only its own.
    pub(super) launcher_announcements: u64,
    /// Participants whose shared pools are being provisioned by a `register`
    /// call that has released the state lock for the physical work. They
    /// occupy their namespace exactly like a registered participant.
    pub(super) registering: BTreeSet<String>,
}

/// Marks one participant as registering for the duration of its physical pool
/// provisioning, and wakes every waiter when that settles either way.
pub(super) struct PendingRegistration<'a> {
    pub(super) coordinator: &'a ExternalKvCoordinator,
    pub(super) participant_id: &'a str,
    pub(super) published: bool,
}

impl Drop for PendingRegistration<'_> {
    fn drop(&mut self) {
        if !self.published {
            self.coordinator
                .state
                .lock()
                .registering
                .remove(self.participant_id);
        }
        self.coordinator.registration_settled.notify_all();
    }
}

/// Runtime implementation of the backend-neutral KV coordinator contract.
///
/// Opaque participants use byte-accounted memory leases. Shared-pool
/// participants are accepted only when a transport-specific provisioner is
/// installed; the ordinary listener therefore remains fail-closed until its
/// physical data plane is configured.
pub struct ExternalKvCoordinator {
    pub(super) memory: Arc<MemoryAuthority>,
    pub(super) state: Mutex<CoordinatorState>,
    /// Signalled whenever an entry leaves `CoordinatorState::registering`.
    pub(super) registration_settled: Condvar,
    /// Serializes physical pool provisioning. Allocating and clearing a pool
    /// takes seconds on a busy device, so it runs without the state lock:
    /// every other participant's lease traffic needs that lock and times out
    /// after two seconds.
    pub(super) provisioning: Mutex<()>,
    /// Wakes live-resize supervisors when a reservation did not fit, so the
    /// pool grows now instead of at the next two-second supervision tick.
    pub(super) unmet_kv_demand: tokio::sync::Notify,
    pub(super) next_participant_slot: AtomicU32,
    pub(super) next_participant_epoch: AtomicU64,
    pub(super) next_provisioning_generation: AtomicU64,
    pub(super) next_resize_generation: AtomicU64,
    pub(super) next_lease_id: AtomicU64,
    pub(super) maximum_lease_ttl: Duration,
    pub(super) shared_pool_provisioner: Option<Arc<dyn SharedPoolProvisioner>>,
    pub(super) allowed_shared_pool_profiles: BTreeSet<KvAdapterProfile>,
}

impl ExternalKvCoordinator {
    // With the device pool the shared-pool constructor below is the one used.
    #[cfg_attr(feature = "gpu-device-pool", allow(dead_code))]
    pub fn new(
        memory: Arc<MemoryAuthority>,
        maximum_lease_ttl: Duration,
    ) -> Result<Arc<Self>, String> {
        Self::new_with_shared_pool_provisioner(memory, maximum_lease_ttl, None, BTreeSet::new())
    }

    pub(crate) fn new_with_shared_pool_provisioner(
        memory: Arc<MemoryAuthority>,
        maximum_lease_ttl: Duration,
        shared_pool_provisioner: Option<Arc<dyn SharedPoolProvisioner>>,
        allowed_shared_pool_profiles: BTreeSet<KvAdapterProfile>,
    ) -> Result<Arc<Self>, String> {
        if maximum_lease_ttl.is_zero() {
            return Err("KV control lease TTL must be non-zero".to_string());
        }
        Ok(Arc::new(Self {
            memory,
            state: Mutex::new(CoordinatorState::default()),
            registration_settled: Condvar::new(),
            provisioning: Mutex::new(()),
            unmet_kv_demand: tokio::sync::Notify::new(),
            next_participant_slot: AtomicU32::new(0),
            next_participant_epoch: AtomicU64::new(1),
            next_provisioning_generation: AtomicU64::new(1),
            next_resize_generation: AtomicU64::new(1),
            next_lease_id: AtomicU64::new(1),
            maximum_lease_ttl,
            shared_pool_provisioner,
            allowed_shared_pool_profiles,
        }))
    }

    pub(crate) fn expire_stale(&self) -> usize {
        self.expire_provisional_grants();
        let now = Instant::now();
        let (mut expired, resize_timeouts) = {
            let mut state = self.state.lock();
            let mut resize_timeouts = state
                .participants
                .iter()
                .filter_map(|(participant_id, participant)| {
                    participant.resize.as_ref().and_then(|resize| {
                        (resize.failure.is_none() && resize.deadline <= now)
                            .then_some(participant_id.clone())
                    })
                })
                .collect::<Vec<_>>();
            // A shrink still draining its tail has changed nothing physical:
            // give the tail back instead of fencing the participant.
            resize_timeouts.retain(|participant_id| {
                match Self::cancel_draining_shrink_locked(
                    &mut state,
                    participant_id,
                    "its tail did not drain before the deadline",
                ) {
                    Ok(Some(_)) => false,
                    Ok(None) => true,
                    Err(error) => {
                        log::error!(
                            "[kv-control] could not cancel the draining KV shrink of participant '{participant_id}': {error}"
                        );
                        true
                    }
                }
            });
            for participant_id in &resize_timeouts {
                Self::fence_managed_readiness_locked(&mut state, participant_id);
                if let Some(participant) = state.participants.get_mut(participant_id) {
                    if let Some(activation) = participant.shared_activation.as_mut() {
                        activation.active = false;
                    }
                    if let Some(resize) = participant.resize.as_mut() {
                        resize.failure =
                            Some("live KV resize acknowledgement deadline expired".to_string());
                    }
                }
            }
            let lease_ids = state
                .leases
                .iter()
                .filter_map(|(lease_id, lease)| {
                    (lease.expires_at <= now).then_some(lease_id.clone())
                })
                .collect::<Vec<_>>();
            let mut expired = Vec::with_capacity(lease_ids.len());
            for lease_id in lease_ids {
                if let Some(lease) = state.leases.remove(&lease_id) {
                    state
                        .sequences
                        .remove(&(lease.participant_id.clone(), lease.request.sequence.clone()));
                    expired.push(lease);
                }
            }
            (expired, resize_timeouts.len())
        };
        let count = expired.len();
        let mut quarantined = 0usize;
        for lease in &mut expired {
            if let (Some(pools), Some(allocation)) =
                (lease.shared_pools.as_ref(), lease.shared_allocation.take())
            {
                pools.quarantine(allocation);
                quarantined += 1;
            }
        }
        drop(expired);
        if count > 0 {
            log::warn!("[kv-control] expired {count} stale capacity lease(s)");
        }
        if quarantined > 0 {
            log::error!(
                "[kv-control] quarantined blocks from {quarantined} expired shared-pool lease(s); unfenced blocks are never recycled"
            );
        }
        if resize_timeouts > 0 {
            log::error!(
                "[kv-control] fenced {resize_timeouts} participant(s) after a live KV resize timeout; mapped capacity is retained until supervised restart"
            );
        }
        count.saturating_add(resize_timeouts)
    }

    #[cfg(test)]
    pub(super) fn participant_count(&self) -> usize {
        self.state.lock().participants.len()
    }

    #[cfg(test)]
    pub(super) fn provisional_grant_count(&self) -> usize {
        self.state.lock().provisional_grants.len()
    }

    #[cfg(test)]
    pub(super) fn lease_count(&self) -> usize {
        self.state.lock().leases.len()
    }

    pub(super) fn participant_registration(
        &self,
        participant_id: &str,
    ) -> Result<ParticipantSnapshot, KvContractError> {
        self.state
            .lock()
            .participants
            .get(participant_id)
            .map(|record| ParticipantSnapshot {
                registration: record.registration.clone(),
                owner: record.owner,
                shared_pools: record.shared_pools.clone(),
                active: record
                    .shared_activation
                    .as_ref()
                    .is_none_or(|activation| activation.active),
            })
            .ok_or_else(|| KvContractError::NotFound {
                message: format!("KV participant '{participant_id}' is not registered"),
            })
    }

    #[cfg(unix)]
    pub(super) fn response_vmm_handles(
        &self,
        request: &KvControlRequest,
        response: &KvControlResponse,
    ) -> Result<Vec<OwnedFd>, KvContractError> {
        let (participant_id, segments) = match (request, response) {
            (
                KvControlRequest::Register { registration },
                KvControlResponse::Registered { receipt },
            ) if registration.participant_id == receipt.participant_id => {
                let segments = receipt
                    .shared_pools
                    .iter()
                    .filter_map(|binding| binding.elastic.as_ref())
                    .flat_map(|elastic| elastic.segments.iter().cloned())
                    .collect::<Vec<_>>();
                (registration.participant_id.as_str(), segments)
            }
            (
                KvControlRequest::ResizePoll { participant_id, .. },
                KvControlResponse::Resize { operations, .. },
            ) => {
                let segments = operations
                    .iter()
                    .filter(|operation| operation.stage == KvPoolResizeStage::MapWorkers)
                    .flat_map(|operation| operation.segments.iter().cloned())
                    .collect::<Vec<_>>();
                (participant_id.as_str(), segments)
            }
            _ => return Ok(Vec::new()),
        };
        if segments.is_empty() {
            return Ok(Vec::new());
        }
        // Every descriptor travels in one SCM_RIGHTS message, which the kernel
        // caps at SCM_MAX_FD. A striped pool sends one per stripe and segment.
        if segments.len() > KV_MAX_POOL_STRIPES as usize {
            return Err(KvContractError::invalid_capabilities(format!(
                "response for '{participant_id}' needs {} CUDA VMM descriptors, more than the {KV_MAX_POOL_STRIPES} one message can carry",
                segments.len()
            )));
        }
        let pools = self
            .state
            .lock()
            .participants
            .get(participant_id)
            .and_then(|participant| participant.shared_pools.clone())
            .ok_or_else(|| KvContractError::Internal {
                message: format!(
                    "successful CUDA VMM response for '{participant_id}' has no live backing"
                ),
            })?;
        pools.backing.export_vmm_segments(&segments)
    }

    pub(super) fn effective_ttl(
        &self,
        requested_ms: Option<u64>,
    ) -> Result<Duration, KvContractError> {
        let requested = requested_ms
            .map(Duration::from_millis)
            .unwrap_or(self.maximum_lease_ttl);
        if requested > self.maximum_lease_ttl {
            return Err(KvContractError::invalid_request(format!(
                "requested lease TTL {}ms exceeds the runtime maximum {}ms",
                requested.as_millis(),
                self.maximum_lease_ttl.as_millis()
            )));
        }
        Ok(requested)
    }
}
