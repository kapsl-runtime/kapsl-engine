//! Provisional KV grants: memory set aside for a backend before it
//! registers.

use crate::runtime::kv::control::provisional_launcher::note_grant_outcome;
use crate::runtime::kv::control::{
    managed_bases_overlap, participant_matches_managed_base, runtime_memory_domain, unix_ms_after,
    CoordinatorState, ExternalKvCoordinator,
};
use crate::runtime::memory::{
    add_domain_bytes, MemoryAllocationClass, MemoryClaim, MemoryDomain, MemoryLease, MemoryOwner,
    MemoryPlan, MemorySnapshot,
};
use base64::engine::general_purpose::URL_SAFE_NO_PAD as BASE64_URL_SAFE_NO_PAD;
use base64::Engine as _;
use kapsl_kv_abi::{
    KvAdapterProfile, KvContractError, KvFeature, KvMemoryDomain, KvParticipantRegistration,
    KvProvisioningGrant, KV_MAX_POOL_STRIPES,
};
use rand::rngs::OsRng;
use rand::RngCore;
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// One whole-block exact KV candidate, ordered from preferred to hard minimum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvisionalKvCandidate {
    pub block_count: u64,
    pub bytes_per_block: u64,
    pub effective_target_concurrency: u64,
}

/// Certified scope used to precharge one managed external KV backing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvisionalKvGrantRequest {
    pub participant_base: String,
    /// Backend name the participant must register with (`vllm`, `sglang`).
    pub backend: String,
    pub model_fingerprint: String,
    pub geometry_digest: String,
    pub adapter_profile: KvAdapterProfile,
    pub capacity_pool_id: String,
    pub group_ids: BTreeSet<String>,
    pub memory_domains: BTreeSet<KvMemoryDomain>,
    pub candidates: Vec<ProvisionalKvCandidate>,
    /// Maximum virtual block count for an opt-in live CUDA VMM pool. The
    /// selected candidate remains the initial physical MemoryAuthority charge.
    pub maximum_block_count: Option<u64>,
    /// Stripes of a striped elastic pool (KV ABI 1.6): the participant keeps
    /// one buffer per stripe and each block occupies `bytes_per_block /
    /// stripe_count` bytes in every one of them. `None` is one contiguous
    /// range. Only the runtime chooses this; the registration cannot.
    pub stripe_count: Option<u32>,
    pub ttl: Duration,
}

/// What the engine granted the KV pool of a managed backend, in bytes per
/// memory domain. Each figure is a whole number of blocks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ManagedKvGrantSnapshot {
    /// The preferred candidate: what the backend asked for.
    pub requested_bytes: u64,
    /// The candidate the engine granted.
    pub granted_bytes: u64,
    /// The hard minimum candidate.
    pub minimum_bytes: u64,
    /// Whole maximum-length sequences the granted candidate admits.
    pub effective_target_concurrency: u64,
}

impl ManagedKvGrantSnapshot {
    fn of(request: &ProvisionalKvGrantRequest, granted: &ProvisionalKvCandidate) -> Self {
        let bytes =
            |candidate: &ProvisionalKvCandidate| candidate.block_count * candidate.bytes_per_block;
        // Validated: the candidates are not empty and their sizes overflow
        // nothing.
        Self {
            requested_bytes: request.candidates.first().map_or(0, bytes),
            granted_bytes: bytes(granted),
            minimum_bytes: request.candidates.last().map_or(0, bytes),
            effective_target_concurrency: granted.effective_target_concurrency,
        }
    }
}

/// Result of one atomic exact-KV selection and MemoryAuthority reservation.
pub struct ProvisionalKvGrant {
    pub proof: KvProvisioningGrant,
    pub selected_candidate: ProvisionalKvCandidate,
    pub selected_candidate_index: usize,
    pub authority_snapshot: MemorySnapshot,
}

/// Why a provisional grant was refused. The control socket answers each kind
/// with a contract error of its own.
pub(super) enum ProvisionalKvRefusal {
    /// No host announced the backend that asks.
    Unannounced(String),
    /// The request is wrong, or its participant base is taken.
    Invalid(String),
    /// No candidate fits the memory that is free.
    Capacity(String),
    /// The coordinator can issue no further grant.
    Internal(String),
}

impl ProvisionalKvRefusal {
    fn into_message(self) -> String {
        match self {
            Self::Unannounced(message)
            | Self::Invalid(message)
            | Self::Capacity(message)
            | Self::Internal(message) => message,
        }
    }
}

impl From<ProvisionalKvRefusal> for KvContractError {
    fn from(refusal: ProvisionalKvRefusal) -> Self {
        match refusal {
            ProvisionalKvRefusal::Unannounced(message) => Self::NotFound { message },
            ProvisionalKvRefusal::Invalid(message) => Self::invalid_request(message),
            ProvisionalKvRefusal::Capacity(message) => Self::CapacityExhausted { message },
            ProvisionalKvRefusal::Internal(message) => Self::Internal { message },
        }
    }
}

pub(super) struct ProvisionalKvGrantRecord {
    proof: KvProvisioningGrant,
    participant_base: String,
    backend: String,
    model_fingerprint: String,
    adapter_profile: KvAdapterProfile,
    capacity_pool_id: String,
    group_ids: BTreeSet<String>,
    memory_domains: BTreeSet<KvMemoryDomain>,
    candidate: ProvisionalKvCandidate,
    pub(super) minimum_block_count: u64,
    /// What the grant shows the participant that consumes it.
    pub(super) snapshot: ManagedKvGrantSnapshot,
    maximum_block_count: Option<u64>,
    pub(super) stripe_count: Option<u32>,
    pub(super) owner: MemoryOwner,
    pub(super) lease: Option<MemoryLease>,
    pub(super) expires_at: Instant,
}

impl ProvisionalKvGrantRecord {
    pub(super) fn validate_registration(
        &self,
        registration: &KvParticipantRegistration,
        proof: &KvProvisioningGrant,
        now: Instant,
    ) -> Result<(), KvContractError> {
        if now >= self.expires_at {
            return Err(KvContractError::invalid_request(
                "provisioning grant expired before participant registration",
            ));
        }
        if proof != &self.proof {
            return Err(KvContractError::invalid_request(
                "provisioning grant proof does not match the authority record",
            ));
        }
        let suffix = registration
            .participant_id
            .strip_prefix(&self.participant_base)
            .filter(|suffix| suffix.starts_with(':') && suffix.len() > 1);
        if suffix.is_none() {
            return Err(KvContractError::invalid_request(
                "participant identity is outside the provisioning grant namespace",
            ));
        }
        if registration.backend != self.backend
            || registration.model_fingerprint != self.model_fingerprint
            || registration.adapter_profile.as_ref() != Some(&self.adapter_profile)
        {
            return Err(KvContractError::invalid_request(
                "participant model/backend/profile does not match the provisioning grant",
            ));
        }
        let striped = registration
            .capabilities
            .features
            .contains(&KvFeature::StripedElasticPool);
        if striped != self.stripe_count.is_some() {
            return Err(KvContractError::invalid_capabilities(if striped {
                "striped elastic registration used a provisioning grant planned for one contiguous range"
            } else {
                "provisioning grant was planned for a striped pool, but the participant did not advertise striped_elastic_pool"
            }));
        }

        let capacity_group_ids = registration
            .capacity_model
            .groups
            .iter()
            .map(|group| group.group_id.clone())
            .collect::<BTreeSet<_>>();
        let live_resize = registration
            .capabilities
            .features
            .contains(&KvFeature::LivePoolResize);
        let expected_block_count = if live_resize {
            self.maximum_block_count.ok_or_else(|| {
                KvContractError::invalid_capabilities(
                    "live-resize registration used a fixed provisioning grant",
                )
            })?
        } else {
            if self.maximum_block_count.is_some() {
                return Err(KvContractError::invalid_capabilities(
                    "elastic provisioning grant requires the live_pool_resize feature",
                ));
            }
            self.candidate.block_count
        };
        if capacity_group_ids != self.group_ids
            || registration.capacity_model.groups.iter().any(|group| {
                group.pool_id != self.capacity_pool_id
                    || group.bytes_per_allocation != self.candidate.bytes_per_block
                    || group.max_allocations != Some(expected_block_count)
                    || group
                        .memory_domains
                        .iter()
                        .cloned()
                        .collect::<BTreeSet<_>>()
                        != self.memory_domains
            })
        {
            return Err(KvContractError::invalid_capabilities(
                "participant capacity geometry does not exactly match the provisioning grant",
            ));
        }
        Ok(())
    }
}

pub(super) fn validate_provisional_grant_request(
    request: &ProvisionalKvGrantRequest,
) -> Result<(), String> {
    if request.participant_base.trim().is_empty() || request.participant_base.contains(':') {
        return Err(
            "provisional KV participant base must be non-empty and cannot contain ':'".to_string(),
        );
    }
    if request.backend.trim().is_empty()
        || request.model_fingerprint.trim().is_empty()
        || request.capacity_pool_id.trim().is_empty()
        || request.group_ids.is_empty()
        || request
            .group_ids
            .iter()
            .any(|group| group.trim().is_empty())
        || request.memory_domains.is_empty()
    {
        return Err(
            "provisional KV grant requires backend, model, pool, group, and memory-domain identity"
                .to_string(),
        );
    }
    if let Some(stripes) = request.stripe_count {
        let bytes_per_block = request
            .candidates
            .first()
            .map_or(0, |candidate| candidate.bytes_per_block);
        if !(2..=KV_MAX_POOL_STRIPES).contains(&stripes) {
            return Err(format!(
                "a striped KV grant needs between 2 and {KV_MAX_POOL_STRIPES} stripes, not {stripes}"
            ));
        }
        if request.maximum_block_count.is_none() {
            return Err("a striped KV grant must be an elastic (live-resize) grant".to_string());
        }
        if bytes_per_block % u64::from(stripes) != 0 {
            return Err(format!(
                "striped KV block of {bytes_per_block} bytes does not divide into {stripes} stripes"
            ));
        }
    }
    request
        .adapter_profile
        .validate()
        .map_err(|error| format!("invalid provisional KV adapter profile: {error}"))?;
    KvProvisioningGrant {
        token: "validation".to_string(),
        geometry_digest: request.geometry_digest.clone(),
        authority_generation: 1,
        expires_at_unix_ms: 1,
    }
    .validate()
    .map_err(|error| format!("invalid provisional KV geometry digest: {error}"))?;
    if request.ttl < Duration::from_secs(1) || request.ttl > Duration::from_secs(3600) {
        return Err("provisional KV grant TTL must be between 1 and 3600 seconds".to_string());
    }
    if request.candidates.is_empty() {
        return Err("provisional KV grant requires at least one sizing candidate".to_string());
    }
    let bytes_per_block = request.candidates[0].bytes_per_block;
    if request.maximum_block_count.is_some_and(|maximum| {
        maximum < request.candidates[0].block_count
            || maximum.checked_mul(bytes_per_block).is_none()
    }) {
        return Err(
            "elastic KV maximum must be overflow-safe and no smaller than the preferred initial candidate"
                .to_string(),
        );
    }
    let mut previous: Option<(u64, u64)> = None;
    for candidate in &request.candidates {
        if candidate.block_count == 0
            || candidate.bytes_per_block == 0
            || candidate.effective_target_concurrency == 0
            || candidate.bytes_per_block != bytes_per_block
            || previous.is_some_and(|(blocks, concurrency)| {
                candidate.block_count >= blocks
                    || candidate.effective_target_concurrency > concurrency
            })
            || candidate
                .block_count
                .checked_mul(candidate.bytes_per_block)
                .is_none()
        {
            return Err(
                "provisional KV candidates must be positive, overflow-safe, share one stride, and strictly decrease by whole block count"
                    .to_string(),
            );
        }
        previous = Some((
            candidate.block_count,
            candidate.effective_target_concurrency,
        ));
    }
    for domain in &request.memory_domains {
        runtime_memory_domain(domain)
            .map_err(|error| format!("invalid provisional KV memory domain: {error}"))?;
    }
    Ok(())
}

fn provisional_memory_plan(
    request: &ProvisionalKvGrantRequest,
    candidate: &ProvisionalKvCandidate,
    owner: MemoryOwner,
    token: &str,
) -> Result<MemoryPlan, String> {
    let bytes = candidate
        .block_count
        .checked_mul(candidate.bytes_per_block)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| "provisional KV candidate byte size exceeds this runtime".to_string())?;
    let mut plan = MemoryPlan::new();
    for (index, domain) in request.memory_domains.iter().enumerate() {
        let domain = runtime_memory_domain(domain)
            .map_err(|error| format!("invalid provisional KV memory domain: {error}"))?;
        plan.push(MemoryClaim::external(
            domain,
            owner,
            MemoryAllocationClass::KvCache,
            format!("provisional:{token}:{}:{index}", request.capacity_pool_id),
            bytes,
        ));
    }
    Ok(plan)
}

/// The bytes of the smallest of `candidates`, per memory domain: the least
/// a grant needs. The candidates run from the preferred one to the hard
/// minimum.
fn least_candidate_bytes(candidates: &[MemoryPlan]) -> Vec<(MemoryDomain, usize)> {
    let mut bytes = Vec::new();
    if let Some(least) = candidates.last() {
        for claim in least.claims() {
            add_domain_bytes(&mut bytes, &claim.domain, claim.bytes);
        }
    }
    bytes
}

fn new_provisioning_token() -> String {
    let mut bytes = [0_u8; 32];
    OsRng.fill_bytes(&mut bytes);
    format!("kvg1_{}", BASE64_URL_SAFE_NO_PAD.encode(bytes))
}

impl ExternalKvCoordinator {
    /// Atomically select and reserve one exact external KV candidate before
    /// the managed backend process is allowed to start.
    pub fn reserve_provisional_kv_grant(
        &self,
        request: &ProvisionalKvGrantRequest,
    ) -> Result<ProvisionalKvGrant, String> {
        self.reserve_provisional_grant(request, |_| Ok(()))
            .map_err(ProvisionalKvRefusal::into_message)
    }

    /// The reservation behind [`Self::reserve_provisional_kv_grant`].
    /// `permitted` runs under the coordinator's lock, in the step that
    /// records the grant, so what it reads cannot change before the grant
    /// exists.
    pub(super) fn reserve_provisional_grant(
        &self,
        request: &ProvisionalKvGrantRequest,
        permitted: impl FnOnce(&CoordinatorState) -> Result<(), ProvisionalKvRefusal>,
    ) -> Result<ProvisionalKvGrant, ProvisionalKvRefusal> {
        use ProvisionalKvRefusal::{Capacity, Internal, Invalid};

        validate_provisional_grant_request(request).map_err(Invalid)?;
        self.expire_provisional_grants();

        let slot = self.next_participant_slot.fetch_add(1, Ordering::Relaxed);
        let owner = MemoryOwner::external_kv(slot)
            .ok_or_else(|| Internal("external KV participant owner space exhausted".to_string()))?;
        let generation = self
            .next_provisioning_generation
            .fetch_add(1, Ordering::Relaxed);
        if generation == 0 {
            return Err(Internal(
                "KV provisioning generation space exhausted".to_string(),
            ));
        }
        let proof = KvProvisioningGrant {
            token: new_provisioning_token(),
            geometry_digest: request.geometry_digest.clone(),
            authority_generation: generation,
            expires_at_unix_ms: unix_ms_after(request.ttl),
        };
        proof.validate().map_err(|error| {
            Internal(format!("invalid generated KV provisioning proof: {error}"))
        })?;

        let candidates = request
            .candidates
            .iter()
            .map(|candidate| provisional_memory_plan(request, candidate, owner, &proof.token))
            .collect::<Result<Vec<_>, _>>()
            .map_err(Invalid)?;

        // Coordinator state serializes participant/grant namespaces while
        // MemoryAuthority serializes the snapshot, candidate decision, and
        // physical adapter reservations. No child can register between them.
        let mut state = self.state.lock();
        permitted(&state)?;
        if state
            .participants
            .keys()
            .chain(state.registering.iter())
            .any(|participant_id| {
                participant_matches_managed_base(participant_id, &request.participant_base)
            })
            || state.provisional_grants.values().any(|grant| {
                managed_bases_overlap(&grant.participant_base, &request.participant_base)
            })
        {
            return Err(Invalid(format!(
                "managed participant base '{}' already has a live participant or provisional grant",
                request.participant_base
            )));
        }
        if state.provisional_grants.contains_key(&proof.token) {
            return Err(Internal(
                "cryptographic KV provisioning token collision".to_string(),
            ));
        }
        let admitted = self.memory.admit_first_fitting(&candidates);
        // The host that announced the backend can ask what a refused grant
        // lacked, to have room made for it.
        note_grant_outcome(
            &mut state,
            &request.participant_base,
            admitted
                .is_err()
                .then(|| least_candidate_bytes(&candidates)),
        );
        let (lease, selected_candidate_index, authority_snapshot) = admitted.map_err(Capacity)?;
        let selected_candidate = request.candidates[selected_candidate_index].clone();
        let minimum_block_count = request
            .candidates
            .last()
            .expect("validated provisional candidates are non-empty")
            .block_count;
        state.provisional_grants.insert(
            proof.token.clone(),
            ProvisionalKvGrantRecord {
                proof: proof.clone(),
                participant_base: request.participant_base.clone(),
                backend: request.backend.clone(),
                model_fingerprint: request.model_fingerprint.clone(),
                adapter_profile: request.adapter_profile.clone(),
                capacity_pool_id: request.capacity_pool_id.clone(),
                group_ids: request.group_ids.clone(),
                memory_domains: request.memory_domains.clone(),
                candidate: selected_candidate.clone(),
                minimum_block_count,
                snapshot: ManagedKvGrantSnapshot::of(request, &selected_candidate),
                maximum_block_count: request.maximum_block_count,
                stripe_count: request.stripe_count,
                owner,
                lease: Some(lease),
                expires_at: Instant::now() + request.ttl,
            },
        );
        Ok(ProvisionalKvGrant {
            proof,
            selected_candidate,
            selected_candidate_index,
            authority_snapshot,
        })
    }

    /// Release every unused provisional charge for one supervised namespace.
    pub fn cancel_provisional_kv_grants(&self, participant_base: &str) -> usize {
        let grants = {
            let mut state = self.state.lock();
            let tokens = state
                .provisional_grants
                .iter()
                .filter_map(|(token, grant)| {
                    managed_bases_overlap(&grant.participant_base, participant_base)
                        .then_some(token.clone())
                })
                .collect::<Vec<_>>();
            tokens
                .into_iter()
                .filter_map(|token| state.provisional_grants.remove(&token))
                .collect::<Vec<_>>()
        };
        let count = grants.len();
        drop(grants);
        count
    }

    pub(super) fn expire_provisional_grants(&self) -> usize {
        let now = Instant::now();
        let grants = {
            let mut state = self.state.lock();
            let tokens = state
                .provisional_grants
                .iter()
                .filter_map(|(token, grant)| (grant.expires_at <= now).then_some(token.clone()))
                .collect::<Vec<_>>();
            tokens
                .into_iter()
                .filter_map(|token| state.provisional_grants.remove(&token))
                .collect::<Vec<_>>()
        };
        let count = grants.len();
        if count != 0 {
            log::warn!("[kv-control] expired {count} unused KV provisioning grant(s)");
        }
        drop(grants);
        count
    }
}
