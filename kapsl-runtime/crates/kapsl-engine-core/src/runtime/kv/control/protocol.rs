//! The `kapsl-kv-abi` coordinator contract: register, attach, reserve,
//! commit, release, resize and detach.

use crate::runtime::kv::control::{
    densify_worker_resize_handle_indices, validate_shared_attachment, ExternalKvCoordinator,
    ExternalLeaseRecord, ParticipantRecord, ParticipantSnapshot, PendingRegistration,
    SharedPoolActivation, SharedPoolSet, RESIZE_ACK_TIMEOUT,
};
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryClaim, MemoryDomain, MemoryOwner, MemoryPlan,
};
use kapsl_kv_abi::{
    KvCacheOwnership, KvCommitRequest, KvContractError, KvFeature, KvGroupLease, KvIntegrationTier,
    KvLease, KvMemoryDomain, KvMetadataMode, KvParticipantRegistration, KvPoolResizeStage,
    KvProvisionalGrant, KvProvisionalGrantRequest, KvRegistrationReceipt, KvReleaseCompletion,
    KvReserveRequest, KvResizeAckRequest, KvResizeActor, KvResizePollRequest, KvResizePollResult,
    KvSharedPoolAttachment, KvSharedPoolDetachRequest,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

impl kapsl_kv_abi::KvCoordinator for ExternalKvCoordinator {
    fn register(
        &self,
        registration: &KvParticipantRegistration,
    ) -> Result<KvRegistrationReceipt, KvContractError> {
        registration.validate()?;
        let is_opaque = registration.capabilities.tier == KvIntegrationTier::KvConnected
            && registration.capabilities.metadata_mode == KvMetadataMode::Opaque
            && registration.capabilities.ownership == KvCacheOwnership::Backend;
        let is_shared = registration.capabilities.tier == KvIntegrationTier::SharedPool
            && registration.capabilities.metadata_mode == KvMetadataMode::Structured
            && registration.capabilities.ownership == KvCacheOwnership::KapslRuntime;
        if !is_opaque && !is_shared {
            return Err(KvContractError::invalid_capabilities(
                "external KV participants must be opaque/backend-owned or use a provisioned runtime-owned shared pool",
            ));
        }
        if is_opaque {
            for domain in registration
                .capacity_model
                .groups
                .iter()
                .flat_map(|group| &group.memory_domains)
            {
                let runtime_domain = runtime_memory_domain(domain)?;
                if self.memory.supports_external_leases(&runtime_domain) {
                    continue;
                }
                return Err(KvContractError::invalid_capabilities(format!(
                    "runtime has no bounded external-lease authority for KV domain {runtime_domain}"
                )));
            }
        }
        if is_shared && self.allowed_shared_pool_profiles.is_empty() {
            return Err(KvContractError::invalid_capabilities(
                "shared_pool requires at least one deployment-allowlisted conformance profile",
            ));
        }
        if is_shared {
            if !registration
                .capabilities
                .features
                .contains(&KvFeature::ExternalPoolAttachment)
            {
                return Err(KvContractError::invalid_capabilities(
                    "external shared_pool requires the external_pool_attachment feature",
                ));
            }
            let profile = registration.adapter_profile.as_ref().ok_or_else(|| {
                KvContractError::invalid_capabilities(
                    "external shared_pool requires an adapter profile before provisioning",
                )
            })?;
            if !self.allowed_shared_pool_profiles.contains(profile) {
                return Err(KvContractError::invalid_capabilities(format!(
                    "shared-pool adapter profile '{}:{}:{}:{}' is not allowlisted by this deployment",
                    profile.adapter_id,
                    profile.adapter_version,
                    profile.backend_version,
                    profile.profile_id,
                )));
            }
        }

        self.expire_stale();
        let mut state = self.state.lock();
        // Tensor-parallel ranks register one identity from several
        // connections. Later callers wait for the first one's pools and then
        // receive its receipt below instead of provisioning a second set.
        while state.registering.contains(&registration.participant_id) {
            self.registration_settled.wait(&mut state);
        }
        if let Some(existing) = state.participants.get(&registration.participant_id) {
            if existing.registration == *registration {
                return Ok(existing.receipt.clone());
            }
            if state
                .leases
                .values()
                .any(|lease| lease.participant_id == registration.participant_id)
            {
                return Err(KvContractError::invalid_request(format!(
                    "participant '{}' cannot change registration while leases are active",
                    registration.participant_id
                )));
            }
            if existing.shared_pools.is_some() || is_shared {
                return Err(KvContractError::invalid_request(format!(
                    "shared-pool participant '{}' cannot replace its registration while imported pool mappings may still exist",
                    registration.participant_id
                )));
            }
            let owner = existing.owner;
            let grant = existing.grant.clone();
            let participant_epoch = self.next_participant_epoch.fetch_add(1, Ordering::Relaxed);
            let receipt = KvRegistrationReceipt::opaque(
                registration.participant_id.clone(),
                participant_epoch,
            );
            state.participants.insert(
                registration.participant_id.clone(),
                ParticipantRecord {
                    registration: registration.clone(),
                    owner,
                    receipt: receipt.clone(),
                    shared_pools: None,
                    shared_activation: None,
                    resize: None,
                    grant,
                    unmet_demand: None,
                    last_growth: None,
                },
            );
            return Ok(receipt);
        }

        let (owner, precharged, minimum_block_count, stripe_count, grant) =
            if let Some(proof) = registration.provisioning_grant.as_ref() {
                let record = state.provisional_grants.get(&proof.token).ok_or_else(|| {
                    KvContractError::invalid_request(
                        "provisioning grant is unknown, expired, or already consumed",
                    )
                })?;
                record.validate_registration(registration, proof, Instant::now())?;
                let mut record = state
                    .provisional_grants
                    .remove(&proof.token)
                    .expect("validated provisioning grant remained under coordinator state");
                let lease = record
                    .lease
                    .take()
                    .ok_or_else(|| KvContractError::Internal {
                        message: "validated provisioning grant has no authority lease".to_string(),
                    })?;
                (
                    record.owner,
                    Some(lease),
                    Some(record.minimum_block_count),
                    record.stripe_count,
                    Some(record.snapshot.clone()),
                )
            } else {
                let slot = self.next_participant_slot.fetch_add(1, Ordering::Relaxed);
                let owner =
                    MemoryOwner::external_kv(slot).ok_or_else(|| KvContractError::Internal {
                        message: "external KV participant owner space exhausted".to_string(),
                    })?;
                (owner, None, None, None, None)
            };
        let participant_epoch = self.next_participant_epoch.fetch_add(1, Ordering::Relaxed);
        // Declared before the final state guard so it drops after it.
        let pending_registration;
        let (receipt, shared_pools) = if is_shared {
            let provisioner = self.shared_pool_provisioner.as_ref().ok_or_else(|| {
                KvContractError::invalid_capabilities(
                    "shared_pool was requested but no isolated data-plane provisioner is configured",
                )
            })?;
            // Reserve the identity, then provision without the state lock.
            // Holding it here stalled every other participant's reserve,
            // commit, release and heartbeat for as long as the device took to
            // allocate and clear the pool.
            state
                .registering
                .insert(registration.participant_id.clone());
            drop(state);
            let mut pending = PendingRegistration {
                coordinator: self,
                participant_id: &registration.participant_id,
                published: false,
            };
            let provisioned = {
                let _provisioning = self.provisioning.lock();
                provisioner.provision(
                    registration,
                    owner,
                    participant_epoch,
                    precharged,
                    minimum_block_count,
                    stripe_count,
                )?
            };
            let receipt = KvRegistrationReceipt {
                participant_id: registration.participant_id.clone(),
                participant_epoch,
                shared_pools: provisioned.descriptors.clone(),
            };
            let pools = SharedPoolSet::new(registration, &receipt, owner, provisioned)?;
            state = self.state.lock();
            state.registering.remove(&registration.participant_id);
            pending.published = true;
            // Waiters are woken when `pending` drops, after the participant
            // below has been inserted and the state lock released.
            pending_registration = Some(pending);
            (receipt, Some(pools))
        } else {
            pending_registration = None;
            (
                KvRegistrationReceipt::opaque(
                    registration.participant_id.clone(),
                    participant_epoch,
                ),
                None,
            )
        };
        state.participants.insert(
            registration.participant_id.clone(),
            ParticipantRecord {
                registration: registration.clone(),
                owner,
                receipt: receipt.clone(),
                shared_pools,
                shared_activation: is_shared.then(|| SharedPoolActivation {
                    attachments: BTreeMap::new(),
                    active: false,
                }),
                resize: None,
                grant,
                unmet_demand: None,
                last_growth: None,
            },
        );
        drop(state);
        drop(pending_registration);
        log::info!(
            "[kv-control] registered participant '{}' backend={} model={} tier={:?} metadata={:?} epoch={}",
            registration.participant_id,
            registration.backend,
            registration.model_fingerprint,
            registration.capabilities.tier,
            registration.capabilities.metadata_mode,
            participant_epoch,
        );
        Ok(receipt)
    }

    fn attach(
        &self,
        participant_id: &str,
        attachment: &KvSharedPoolAttachment,
    ) -> Result<(), KvContractError> {
        attachment.validate()?;
        let mut state = self.state.lock();
        let record =
            state
                .participants
                .get(participant_id)
                .ok_or_else(|| KvContractError::NotFound {
                    message: format!("KV participant '{participant_id}' is not registered"),
                })?;
        if !self
            .allowed_shared_pool_profiles
            .contains(&attachment.profile)
        {
            return Err(KvContractError::invalid_capabilities(format!(
                "shared-pool adapter profile '{}:{}:{}:{}' is not allowlisted by this deployment",
                attachment.profile.adapter_id,
                attachment.profile.adapter_version,
                attachment.profile.backend_version,
                attachment.profile.profile_id,
            )));
        }
        validate_shared_attachment(record, attachment)?;
        let activation = record.shared_activation.as_ref().ok_or_else(|| {
            KvContractError::invalid_request(
                "opaque participants cannot attach shared-pool bindings",
            )
        })?;
        if let Some(existing) = activation.attachments.get(&attachment.binding_id) {
            if existing == attachment {
                return Ok(());
            }
            return Err(KvContractError::invalid_request(format!(
                "binding '{}' is already attached with different evidence",
                attachment.binding_id
            )));
        }
        if activation.active {
            return Err(KvContractError::invalid_request(
                "an active participant cannot add or replace attachments",
            ));
        }

        state
            .participants
            .get_mut(participant_id)
            .and_then(|record| record.shared_activation.as_mut())
            .expect("shared activation checked above")
            .attachments
            .insert(attachment.binding_id.clone(), attachment.clone());
        log::info!(
            "[kv-control] attached binding '{}' for participant '{}' rank={}/{} epoch={}",
            attachment.binding_id,
            participant_id,
            attachment.shard.tensor_parallel_rank,
            attachment.shard.tensor_parallel_world_size,
            attachment.participant_epoch,
        );
        Ok(())
    }

    fn activate(
        &self,
        participant_id: &str,
        participant_epoch: u64,
    ) -> Result<(), KvContractError> {
        let mut state = self.state.lock();
        let record = state.participants.get_mut(participant_id).ok_or_else(|| {
            KvContractError::NotFound {
                message: format!("KV participant '{participant_id}' is not registered"),
            }
        })?;
        if record.receipt.participant_epoch != participant_epoch {
            return Err(KvContractError::invalid_request(
                "activation epoch does not match the registration receipt",
            ));
        }
        let activation = record.shared_activation.as_mut().ok_or_else(|| {
            KvContractError::invalid_request(
                "opaque participants do not require shared-pool activation",
            )
        })?;
        if activation.active {
            return Ok(());
        }
        let expected_bindings = record
            .receipt
            .shared_pools
            .iter()
            .map(|binding| binding.binding_id.as_str())
            .collect::<BTreeSet<_>>();
        let attached_bindings = activation
            .attachments
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        if attached_bindings != expected_bindings {
            let missing = expected_bindings
                .difference(&attached_bindings)
                .copied()
                .collect::<Vec<_>>()
                .join(", ");
            return Err(KvContractError::invalid_request(format!(
                "shared-pool participant '{participant_id}' cannot activate before every binding attaches; missing: {missing}"
            )));
        }

        activation.active = true;
        log::info!(
            "[kv-control] activated shared-pool participant '{}' epoch={} bindings={}",
            participant_id,
            participant_epoch,
            activation.attachments.len(),
        );
        Ok(())
    }

    fn reserve(
        &self,
        participant_id: &str,
        request: &KvReserveRequest,
    ) -> Result<KvLease, KvContractError> {
        request.validate()?;
        self.expire_stale();

        let ParticipantSnapshot {
            registration,
            owner,
            shared_pools,
            active,
        } = self.participant_registration(participant_id)?;
        if shared_pools.is_some() && !active {
            return Err(KvContractError::invalid_request(format!(
                "shared-pool participant '{participant_id}' is provisioned but not active"
            )));
        }
        if let Some(prefix) = &request.prefix {
            if prefix.model_fingerprint != registration.model_fingerprint {
                return Err(KvContractError::invalid_request(
                    "prefix model fingerprint does not match the registered participant",
                ));
            }
            return Err(KvContractError::unsupported("reserve_prefix"));
        }

        let sequence_key = (participant_id.to_string(), request.sequence.clone());
        {
            let state = self.state.lock();
            if let Some(existing_id) = state.sequences.get(&sequence_key) {
                let existing = state
                    .leases
                    .get(existing_id)
                    .expect("sequence index must reference a live lease");
                if existing.request == *request {
                    return Ok(existing.public.clone());
                }
                return Err(KvContractError::invalid_request(
                    "sequence already has a lease with a different reservation",
                ));
            }
        }

        let known_groups = registration
            .capacity_model
            .groups
            .iter()
            .map(|group| group.group_id.as_str())
            .collect::<std::collections::HashSet<_>>();
        if request
            .groups
            .iter()
            .any(|group| !known_groups.contains(group.group_id.as_str()))
        {
            return Err(KvContractError::invalid_request(
                "reservation references an unregistered cache group",
            ));
        }
        let ttl = self.effective_ttl(request.ttl_ms)?;
        let numeric_id = self.next_lease_id.fetch_add(1, Ordering::Relaxed);
        let lease_id = format!("kapsl-kv-{numeric_id:016x}");
        let (memory, public_groups, mut shared_allocation) = if let Some(pools) =
            shared_pools.as_ref()
        {
            let (groups, allocation) = match pools.reserve(&request.groups) {
                Ok(reserved) => reserved,
                Err(error) => {
                    if matches!(error, KvContractError::CapacityExhausted { .. }) {
                        self.record_unmet_demand(participant_id, &request.groups);
                    }
                    return Err(error);
                }
            };
            (None, groups, Some(allocation))
        } else {
            let bytes_by_domain = registration
                    .capacity_model
                    .bytes_by_domain_for_reservations(&request.groups)
                    .ok_or_else(|| KvContractError::CapacityExhausted {
                        message: "reservation exceeds the participant capacity model or byte accounting overflowed"
                            .to_string(),
                    })?;
            let mut plan = MemoryPlan::new();
            for (domain, bytes) in bytes_by_domain {
                let bytes =
                    usize::try_from(bytes).map_err(|_| KvContractError::CapacityExhausted {
                        message: "KV reservation does not fit the runtime address space"
                            .to_string(),
                    })?;
                plan.push(MemoryClaim::external(
                    runtime_memory_domain(&domain)?,
                    owner,
                    MemoryAllocationClass::KvCache,
                    format!("kv-participant:{participant_id}:{lease_id}"),
                    bytes,
                ));
            }
            let memory = self
                .memory
                .admit(&plan)
                .map_err(|message| KvContractError::CapacityExhausted { message })?;
            let groups = request
                .groups
                .iter()
                .map(|group| KvGroupLease {
                    group_id: group.group_id.clone(),
                    token_capacity: group.token_capacity,
                    blocks: Vec::new(),
                })
                .collect();
            (Some(memory), groups, None)
        };

        let expires_at = Instant::now() + ttl;
        let public = KvLease {
            lease_id: lease_id.clone(),
            sequence: request.sequence.clone(),
            groups: public_groups,
            expires_at_unix_ms: Some(unix_ms_after(ttl)),
        };
        if let Err(error) = public.validate() {
            if let (Some(pools), Some(allocation)) =
                (shared_pools.as_ref(), shared_allocation.take())
            {
                pools.release(allocation);
            }
            return Err(error);
        }

        let mut state = self.state.lock();
        if state
            .participants
            .get(participant_id)
            .is_none_or(|current| {
                current.registration != registration
                    || (shared_pools.is_some()
                        && current
                            .shared_activation
                            .as_ref()
                            .is_none_or(|activation| !activation.active))
            })
        {
            drop(state);
            if let (Some(pools), Some(allocation)) =
                (shared_pools.as_ref(), shared_allocation.take())
            {
                pools.release(allocation);
            }
            return Err(KvContractError::invalid_request(
                "participant registration changed while the reservation was being admitted; retry",
            ));
        }
        if let Some(existing_id) = state.sequences.get(&sequence_key) {
            let existing = state
                .leases
                .get(existing_id)
                .expect("sequence index must reference a live lease");
            if existing.request == *request {
                let existing = existing.public.clone();
                drop(state);
                if let (Some(pools), Some(allocation)) =
                    (shared_pools.as_ref(), shared_allocation.take())
                {
                    pools.release(allocation);
                }
                return Ok(existing);
            }
            drop(state);
            if let (Some(pools), Some(allocation)) =
                (shared_pools.as_ref(), shared_allocation.take())
            {
                pools.release(allocation);
            }
            return Err(KvContractError::invalid_request(
                "sequence acquired a conflicting lease concurrently",
            ));
        }
        let record = ExternalLeaseRecord {
            public: public.clone(),
            request: request.clone(),
            participant_id: participant_id.to_string(),
            ttl,
            expires_at,
            memory,
            shared_pools,
            shared_allocation,
        };
        state.sequences.insert(sequence_key, lease_id.clone());
        state.leases.insert(lease_id, record);
        Ok(public)
    }

    fn commit(
        &self,
        participant_id: &str,
        request: &KvCommitRequest,
    ) -> Result<(), KvContractError> {
        request.validate()?;
        self.expire_stale();
        if request.prefix.is_some() {
            return Err(KvContractError::unsupported("commit_prefix"));
        }
        let mut state = self.state.lock();
        let lease =
            state
                .leases
                .get_mut(&request.lease_id)
                .ok_or_else(|| KvContractError::NotFound {
                    message: format!("KV lease '{}' does not exist", request.lease_id),
                })?;
        ensure_lease_owner(lease, participant_id)?;
        if lease
            .public
            .groups
            .iter()
            .any(|group| request.computed_tokens > group.token_capacity)
        {
            return Err(KvContractError::invalid_request(
                "computed_tokens exceeds the reserved token capacity",
            ));
        }
        if let Some(memory) = lease.memory.as_mut() {
            memory.commit_capacity();
        }
        Ok(())
    }

    fn touch(&self, participant_id: &str, lease_id: &str) -> Result<(), KvContractError> {
        self.expire_stale();
        let mut state = self.state.lock();
        let lease = state
            .leases
            .get_mut(lease_id)
            .ok_or_else(|| KvContractError::NotFound {
                message: format!("KV lease '{lease_id}' does not exist"),
            })?;
        ensure_lease_owner(lease, participant_id)?;
        lease.expires_at = Instant::now() + lease.ttl;
        lease.public.expires_at_unix_ms = Some(unix_ms_after(lease.ttl));
        Ok(())
    }

    fn heartbeat(&self, participant_id: &str) -> Result<(), KvContractError> {
        self.expire_stale();
        let mut state = self.state.lock();
        if !state.participants.contains_key(participant_id) {
            return Err(KvContractError::NotFound {
                message: format!("KV participant '{participant_id}' is not registered"),
            });
        }
        let now = Instant::now();
        for lease in state
            .leases
            .values_mut()
            .filter(|lease| lease.participant_id == participant_id)
        {
            lease.expires_at = now + lease.ttl;
            lease.public.expires_at_unix_ms = Some(unix_ms_after(lease.ttl));
        }
        Ok(())
    }

    fn release(
        &self,
        participant_id: &str,
        lease_id: &str,
        completion: Option<&KvReleaseCompletion>,
    ) -> Result<(), KvContractError> {
        self.expire_stale();
        if let Some(completion) = completion {
            completion.validate()?;
        }
        let mut released = {
            let mut state = self.state.lock();
            let lease = state
                .leases
                .get(lease_id)
                .ok_or_else(|| KvContractError::NotFound {
                    message: format!("KV lease '{lease_id}' does not exist"),
                })?;
            ensure_lease_owner(lease, participant_id)?;
            if lease
                .shared_allocation
                .as_ref()
                .is_some_and(|allocation| allocation.requires_release_fence)
            {
                match completion {
                    Some(KvReleaseCompletion::BackendSynchronized) => {}
                    Some(KvReleaseCompletion::TransportFence { .. }) => {
                        return Err(KvContractError::unsupported(
                            "shared_pool_release_transport_fence",
                        ));
                    }
                    None => {
                        return Err(KvContractError::invalid_request(
                            "shared-pool release requires backend_synchronized completion or a supported transport fence",
                        ));
                    }
                }
            }
            let released = state.leases.remove(lease_id).expect("lease checked above");
            state.sequences.remove(&(
                released.participant_id.clone(),
                released.request.sequence.clone(),
            ));
            released
        };
        if let (Some(pools), Some(allocation)) = (
            released.shared_pools.as_ref(),
            released.shared_allocation.take(),
        ) {
            pools.release(allocation);
        }
        drop(released);
        Ok(())
    }

    fn poll_resize(
        &self,
        participant_id: &str,
        request: &KvResizePollRequest,
    ) -> Result<KvResizePollResult, KvContractError> {
        request.validate()?;
        let state = self.state.lock();
        let participant =
            state
                .participants
                .get(participant_id)
                .ok_or_else(|| KvContractError::NotFound {
                    message: format!("KV participant '{participant_id}' is not registered"),
                })?;
        if participant.receipt.participant_epoch != request.participant_epoch {
            return Err(KvContractError::invalid_request(
                "resize poll epoch does not match the registration receipt",
            ));
        }
        if !participant
            .registration
            .capabilities
            .features
            .contains(&KvFeature::LivePoolResize)
        {
            return Err(KvContractError::unsupported(
                "poll_fixed_shared_pool_resize",
            ));
        }
        let Some(resize) = participant.resize.as_ref() else {
            return Ok(KvResizePollResult {
                pending: false,
                operations: Vec::new(),
            });
        };
        if let Some(failure) = resize.failure.as_ref() {
            return Err(KvContractError::invalid_request(format!(
                "live KV resize generation {} is fenced: {failure}",
                resize.generation
            )));
        }
        if request.applied_generation >= resize.generation {
            return Ok(KvResizePollResult {
                pending: true,
                operations: Vec::new(),
            });
        }
        let mut operations = match request.actor {
            KvResizeActor::Scheduler
                if matches!(
                    resize.stage,
                    KvPoolResizeStage::ActivateScheduler | KvPoolResizeStage::RetireScheduler
                ) =>
            {
                SharedPoolSet::scheduler_operations(&resize.physical_operations, resize.stage)
                    .into_iter()
                    .filter(|operation| !resize.scheduler_acks.contains(&operation.binding_id))
                    .collect()
            }
            KvResizeActor::Worker { shard }
                if matches!(
                    resize.stage,
                    KvPoolResizeStage::MapWorkers | KvPoolResizeStage::UnmapWorkers
                ) =>
            {
                let activation = participant.shared_activation.as_ref().ok_or_else(|| {
                    KvContractError::Internal {
                        message: "elastic participant has no activation evidence".to_string(),
                    }
                })?;
                let matching = resize
                    .physical_operations
                    .iter()
                    .filter(|operation| {
                        activation
                            .attachments
                            .get(&operation.binding_id)
                            .is_some_and(|attachment| attachment.shard == shard)
                    })
                    .count();
                if matching == 0 {
                    return Err(KvContractError::invalid_request(
                        "resize worker shard has no attached elastic binding",
                    ));
                }
                SharedPoolSet::worker_operations(&resize.physical_operations, resize.stage)
                    .into_iter()
                    .filter(|operation| {
                        activation
                            .attachments
                            .get(&operation.binding_id)
                            .is_some_and(|attachment| attachment.shard == shard)
                            && !resize.worker_acks.contains(&operation.binding_id)
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        if matches!(request.actor, KvResizeActor::Worker { .. }) {
            densify_worker_resize_handle_indices(&mut operations)?;
        }
        let result = KvResizePollResult {
            pending: true,
            operations,
        };
        result.validate()?;
        Ok(result)
    }

    fn reserve_provisional(
        &self,
        request: &KvProvisionalGrantRequest,
    ) -> Result<KvProvisionalGrant, KvContractError> {
        self.reserve_announced_provisional_grant(request)
    }

    fn cancel_provisional(&self, participant_base: &str) -> Result<(), KvContractError> {
        self.cancel_announced_provisional_grants(participant_base)
    }

    fn live_resize_alignment(
        &self,
        memory_domains: &BTreeSet<KvMemoryDomain>,
        bytes_per_block: u64,
    ) -> Result<u64, KvContractError> {
        self.shared_pool_provisioner
            .as_ref()
            .ok_or_else(|| KvContractError::unsupported("live_resize_alignment"))?
            .live_resize_alignment_blocks(memory_domains, bytes_per_block)
    }

    fn ack_resize(
        &self,
        participant_id: &str,
        request: &KvResizeAckRequest,
    ) -> Result<(), KvContractError> {
        request.validate()?;
        let mut state = self.state.lock();
        let commit = {
            let participant = state.participants.get_mut(participant_id).ok_or_else(|| {
                KvContractError::NotFound {
                    message: format!("KV participant '{participant_id}' is not registered"),
                }
            })?;
            if participant.receipt.participant_epoch != request.participant_epoch {
                return Err(KvContractError::invalid_request(
                    "resize acknowledgement epoch does not match the registration receipt",
                ));
            }
            let resize = participant.resize.as_mut().ok_or_else(|| {
                KvContractError::invalid_request(
                    "participant has no pending live KV resize generation",
                )
            })?;
            if let Some(failure) = resize.failure.as_ref() {
                return Err(KvContractError::invalid_request(format!(
                    "live KV resize generation {} is fenced: {failure}",
                    resize.generation
                )));
            }
            if request.resize_generation != resize.generation
                || request.stage != resize.stage
                || request.applied_block_count != resize.target_block_count
                || !resize
                    .physical_operations
                    .iter()
                    .any(|operation| operation.binding_id == request.binding_id)
            {
                return Err(KvContractError::invalid_request(
                    "resize acknowledgement does not exactly match the pending operation",
                ));
            }

            let expected_bindings = resize
                .physical_operations
                .iter()
                .map(|operation| operation.binding_id.clone())
                .collect::<BTreeSet<_>>();
            let stage_complete = match request.actor {
                KvResizeActor::Scheduler
                    if matches!(
                        resize.stage,
                        KvPoolResizeStage::ActivateScheduler | KvPoolResizeStage::RetireScheduler
                    ) =>
                {
                    resize.scheduler_acks.insert(request.binding_id.clone());
                    resize.scheduler_acks == expected_bindings
                }
                KvResizeActor::Worker { shard }
                    if matches!(
                        resize.stage,
                        KvPoolResizeStage::MapWorkers | KvPoolResizeStage::UnmapWorkers
                    ) =>
                {
                    let attachment = participant
                        .shared_activation
                        .as_ref()
                        .and_then(|activation| activation.attachments.get(&request.binding_id))
                        .ok_or_else(|| {
                            KvContractError::invalid_request(
                                "resize acknowledgement binding is not attached",
                            )
                        })?;
                    if attachment.shard != shard {
                        return Err(KvContractError::invalid_request(
                            "resize acknowledgement worker shard does not own the binding",
                        ));
                    }
                    resize.worker_acks.insert(request.binding_id.clone());
                    resize.worker_acks == expected_bindings
                }
                _ => {
                    return Err(KvContractError::invalid_request(
                        "resize actor cannot acknowledge the pending stage",
                    ));
                }
            };
            if !stage_complete {
                return Ok(());
            }

            match resize.stage {
                KvPoolResizeStage::MapWorkers => {
                    resize.stage = KvPoolResizeStage::ActivateScheduler;
                    resize.scheduler_acks.clear();
                    resize.deadline = Instant::now() + RESIZE_ACK_TIMEOUT;
                    log::info!(
                        "[kv-control] live KV resize participant='{}' generation={} advanced to activate_scheduler",
                        participant_id,
                        resize.generation,
                    );
                    return Ok(());
                }
                KvPoolResizeStage::RetireScheduler => {
                    resize.stage = KvPoolResizeStage::UnmapWorkers;
                    resize.worker_acks.clear();
                    resize.deadline = Instant::now() + RESIZE_ACK_TIMEOUT;
                    log::info!(
                        "[kv-control] live KV resize participant='{}' generation={} advanced to unmap_workers",
                        participant_id,
                        resize.generation,
                    );
                    return Ok(());
                }
                KvPoolResizeStage::ActivateScheduler | KvPoolResizeStage::UnmapWorkers => Some((
                    participant
                        .shared_pools
                        .clone()
                        .expect("elastic participant has shared-pool backing"),
                    resize.generation,
                    resize.from_block_count,
                    resize.target_block_count,
                    resize.stage == KvPoolResizeStage::ActivateScheduler,
                )),
            }
        };

        let Some((pools, generation, from, target, growing)) = commit else {
            return Ok(());
        };
        let committed = if growing {
            pools.commit_grow(from, target)
        } else {
            pools.commit_shrink(from, target)
        };
        match committed {
            Ok(()) => {
                state
                    .participants
                    .get_mut(participant_id)
                    .expect("resize participant remained registered under coordinator lock")
                    .resize = None;
                log::info!(
                    "[kv-control] completed live KV resize for participant '{}' generation={} blocks={}->{}",
                    participant_id,
                    generation,
                    from,
                    target,
                );
                Ok(())
            }
            Err(error) => {
                Self::fence_managed_readiness_locked(&mut state, participant_id);
                let participant = state
                    .participants
                    .get_mut(participant_id)
                    .expect("resize participant remained registered under coordinator lock");
                if let Some(activation) = participant.shared_activation.as_mut() {
                    activation.active = false;
                }
                if let Some(resize) = participant.resize.as_mut() {
                    resize.failure = Some(error.to_string());
                }
                Err(KvContractError::Internal {
                    message: format!(
                        "live KV resize commit failed; participant was fenced and capacity retained: {error}"
                    ),
                })
            }
        }
    }

    fn detach(
        &self,
        participant_id: &str,
        request: &KvSharedPoolDetachRequest,
    ) -> Result<(), KvContractError> {
        request.validate()?;
        if !matches!(request.completion, KvReleaseCompletion::BackendSynchronized) {
            return Err(KvContractError::unsupported(
                "shared_pool_detach_transport_fence",
            ));
        }
        let mut state = self.state.lock();
        if state
            .leases
            .values()
            .any(|lease| lease.participant_id == participant_id)
        {
            return Err(KvContractError::invalid_request(format!(
                "shared-pool participant '{participant_id}' cannot detach while leases are active"
            )));
        }
        {
            let record = state.participants.get(participant_id).ok_or_else(|| {
                KvContractError::NotFound {
                    message: format!("KV participant '{participant_id}' is not registered"),
                }
            })?;
            if record.receipt.participant_epoch != request.participant_epoch {
                return Err(KvContractError::invalid_request(
                    "detach epoch does not match the registration receipt",
                ));
            }
            let activation = record.shared_activation.as_ref().ok_or_else(|| {
                KvContractError::invalid_request(
                    "opaque participants cannot detach shared-pool bindings",
                )
            })?;
            for binding_id in &request.binding_ids {
                let attachment = activation.attachments.get(binding_id).ok_or_else(|| {
                    KvContractError::invalid_request(format!(
                        "binding '{binding_id}' is not attached"
                    ))
                })?;
                if attachment.shard != request.shard {
                    return Err(KvContractError::invalid_request(format!(
                        "binding '{binding_id}' was attached by a different shard"
                    )));
                }
            }
        }

        // All caller-controlled detach fields have now been validated. Fence
        // stale managed-process health publications before changing active
        // state, removing attachments, or dropping the participant backing.
        // The fence operation is atomic-only and never enters process
        // lifecycle locking while coordinator state is held.
        Self::fence_managed_readiness_locked(&mut state, participant_id);
        let release = {
            let record = state
                .participants
                .get_mut(participant_id)
                .expect("detach participant was validated while coordinator state was held");
            let activation = record
                .shared_activation
                .as_mut()
                .expect("shared activation was validated while coordinator state was held");
            activation.active = false;
            for binding_id in &request.binding_ids {
                activation.attachments.remove(binding_id);
            }
            activation
                .attachments
                .is_empty()
                .then(|| record.shared_pools.clone())
                .flatten()
        };
        drop(state);
        let should_remove = release.is_some();
        if let Some(pools) = release.as_ref() {
            pools.release_backing_after_fence().map_err(|error| {
                KvContractError::Internal {
                    message: format!(
                        "shared-pool backing release failed; participant remains quarantined: {error}"
                    ),
                }
            })?;
        }
        let removed = if should_remove {
            let mut state = self.state.lock();
            let removable = state
                .participants
                .get(participant_id)
                .is_some_and(|record| {
                    record.receipt.participant_epoch == request.participant_epoch
                        && record
                            .shared_activation
                            .as_ref()
                            .is_some_and(|activation| activation.attachments.is_empty())
                });
            if !removable {
                return Err(KvContractError::invalid_request(
                    "shared-pool participant changed while its backing was released",
                ));
            }
            state.participants.remove(participant_id)
        } else {
            None
        };
        drop(removed);
        log::info!(
            "[kv-control] detached {} shared-pool binding(s) for participant '{}' epoch={}",
            request.binding_ids.len(),
            participant_id,
            request.participant_epoch,
        );
        Ok(())
    }
}

fn ensure_lease_owner(
    lease: &ExternalLeaseRecord,
    participant_id: &str,
) -> Result<(), KvContractError> {
    if lease.participant_id == participant_id {
        Ok(())
    } else {
        Err(KvContractError::NotFound {
            message: "KV lease does not belong to this participant".to_string(),
        })
    }
}

pub(super) fn runtime_memory_domain(
    domain: &KvMemoryDomain,
) -> Result<MemoryDomain, KvContractError> {
    let device_id = |value: u32| {
        usize::try_from(value).map_err(|_| {
            KvContractError::invalid_capabilities(
                "KV memory-domain device ID does not fit the runtime address space",
            )
        })
    };
    Ok(match domain {
        KvMemoryDomain::Host => MemoryDomain::Host,
        KvMemoryDomain::HostPinned {
            provider,
            device_id: id,
        } => MemoryDomain::HostPinned {
            provider: provider.clone(),
            device_id: id.map(device_id).transpose()?,
        },
        KvMemoryDomain::HostMapped {
            provider,
            device_id: id,
        } => MemoryDomain::HostMapped {
            provider: provider.clone(),
            device_id: id.map(device_id).transpose()?,
        },
        KvMemoryDomain::Cuda { device_id: id } => MemoryDomain::Cuda {
            device_id: device_id(*id)?,
        },
        KvMemoryDomain::Provider {
            provider,
            device_id: id,
        } => MemoryDomain::Provider {
            provider: provider.clone(),
            device_id: id.map(device_id).transpose()?,
        },
    })
}

pub(super) fn unix_ms_after(duration: Duration) -> u64 {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let later = now.saturating_add(duration.as_millis());
    u64::try_from(later).unwrap_or(u64::MAX)
}
