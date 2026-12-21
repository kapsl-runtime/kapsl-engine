//! Provisional grants over the control protocol: only for a backend that a
//! host announced, and refused with the errors the KV ABI names.

use crate::runtime::kv::control::tests::{
    allowed_test_profiles, kv_snapshot_bytes, provisional_request, registration_with_grant,
    shared_attachment, shared_registration, test_memory, TestSharedBacking, TestSharedProvisioner,
};
use crate::runtime::kv::control::{
    ExternalKvCoordinator, ProvisionalKvCandidate, ProvisionalKvLauncher, ProvisionedSharedPools,
    SharedPoolProvisioner,
};
use crate::runtime::memory::{MemoryAuthority, MemoryDomain, MemoryLease, MemoryOwner};
use kapsl_kv_abi::{
    KvAdapterProfile, KvContractError, KvCoordinator as _, KvMemoryDomain,
    KvParticipantRegistration, KvProvisionalCandidate, KvProvisionalGrantRequest,
};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

/// More blocks than the test machine's megabyte holds.
const TOO_MANY_BLOCKS: u64 = 1_000_000_000_000;

fn coordinator() -> (Arc<MemoryAuthority>, Arc<ExternalKvCoordinator>) {
    coordinator_that_allows(allowed_test_profiles())
}

fn coordinator_that_allows(
    profiles: BTreeSet<KvAdapterProfile>,
) -> (Arc<MemoryAuthority>, Arc<ExternalKvCoordinator>) {
    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        memory.clone(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        profiles,
    )
    .unwrap();
    (memory, coordinator)
}

/// The backend that `provisional_request` and the test registrations are of.
fn launcher() -> ProvisionalKvLauncher {
    ProvisionalKvLauncher {
        participant_base: "vllm".to_string(),
        backends: BTreeSet::from(["vllm".to_string()]),
        memory_domains: BTreeSet::from([KvMemoryDomain::Host]),
    }
}

/// What that backend sends to get one of these block counts, the preferred
/// one first.
fn wire_request(block_counts: &[u64]) -> KvProvisionalGrantRequest {
    let request = provisional_request(Vec::new());
    KvProvisionalGrantRequest {
        participant_base: request.participant_base,
        backend: request.backend,
        model_fingerprint: request.model_fingerprint,
        geometry_digest: request.geometry_digest,
        adapter_profile: request.adapter_profile,
        capacity_pool_id: request.capacity_pool_id,
        group_ids: request.group_ids,
        memory_domains: request.memory_domains,
        candidates: block_counts
            .iter()
            .map(|block_count| KvProvisionalCandidate {
                block_count: *block_count,
                bytes_per_block: 4096,
                effective_target_concurrency: *block_count,
            })
            .collect(),
        maximum_block_count: None,
        stripe_count: None,
        ttl_ms: 30_000,
    }
}

#[test]
fn a_backend_gets_a_grant_over_the_control_protocol_once_its_host_announced_it() {
    let (memory, coordinator) = coordinator();
    // The socket does not say who asks, so nobody gets a grant unannounced.
    assert!(matches!(
        coordinator.reserve_provisional(&wire_request(&[4, 2])),
        Err(KvContractError::NotFound { .. })
    ));
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));

    let permit = coordinator.allow_provisional_launcher(launcher()).unwrap();
    let grant = coordinator
        .reserve_provisional(&wire_request(&[4, 2]))
        .unwrap();
    assert_eq!(grant.selected_candidate_index, 0);
    assert_eq!(coordinator.provisional_grant_count(), 1);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 0));

    // The backend registers with the proof, like one whose grant the engine
    // reserved in its own process.
    let receipt = coordinator
        .register(&registration_with_grant(grant.proof))
        .unwrap();
    assert_eq!(receipt.shared_pools[0].block_count, 4);
    assert_eq!(coordinator.provisional_grant_count(), 0);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));

    drop(permit);
    assert_eq!(coordinator.provisional_launcher_count(), 0);
}

#[test]
fn a_backend_the_engine_started_needs_no_allowlisted_profile() {
    let (_memory, coordinator) = coordinator_that_allows(BTreeSet::new());
    let permit = coordinator.allow_provisional_launcher(launcher()).unwrap();
    let grant = coordinator
        .reserve_provisional(&wire_request(&[4]))
        .unwrap();
    let registration = registration_with_grant(grant.proof);
    let receipt = coordinator.register(&registration).unwrap();

    // Its workers attach with the profile it registered, and with no other.
    let attachment = shared_attachment(&receipt);
    let mut other_profile = attachment.clone();
    other_profile.profile.backend_version = "untested-build".to_string();
    assert_eq!(
        coordinator
            .attach("vllm:engine-1", &other_profile)
            .unwrap_err(),
        KvContractError::invalid_request(
            "attachment profile does not match the profile declared before provisioning"
        )
    );
    coordinator.attach("vllm:engine-1", &attachment).unwrap();
    coordinator
        .activate("vllm:engine-1", receipt.participant_epoch)
        .unwrap();

    // Once the host stopped the replica nobody registers in its name.
    drop(permit);
    assert!(matches!(
        coordinator.register(&shared_registration()),
        Err(KvContractError::InvalidCapabilities { .. })
    ));
}

#[test]
fn the_allowlist_holds_for_what_no_announcement_covers() {
    let (_memory, coordinator) = coordinator_that_allows(BTreeSet::new());
    let _permit = coordinator.allow_provisional_launcher(launcher()).unwrap();
    let refused = |change: fn(&mut KvParticipantRegistration)| {
        let mut registration = shared_registration();
        change(&mut registration);
        matches!(
            coordinator.register(&registration),
            Err(KvContractError::InvalidCapabilities { .. })
        )
    };
    assert!(refused(|registration| {
        registration.participant_id = "vllm-2:test:scheduler".to_string();
    }));
    assert!(refused(|registration| {
        registration.backend = "sglang".to_string();
    }));
    assert!(refused(|registration| {
        registration.capacity_model.groups[0].memory_domains =
            vec![KvMemoryDomain::Cuda { device_id: 0 }];
    }));
    assert_eq!(coordinator.participant_count(), 0);
    coordinator.register(&shared_registration()).unwrap();
}

#[test]
fn a_grant_is_refused_outside_what_the_host_announced() {
    let (memory, coordinator) = coordinator();
    let permit = coordinator.allow_provisional_launcher(launcher()).unwrap();

    let mut other_base = wire_request(&[4]);
    other_base.participant_base = "vllm-2".to_string();
    assert_eq!(
        coordinator.reserve_provisional(&other_base).unwrap_err(),
        KvContractError::NotFound {
            message: "no backend that this engine started registers under 'vllm-2'".to_string()
        }
    );

    let mut other_backend = wire_request(&[4]);
    other_backend.backend = "sglang".to_string();
    assert_eq!(
        coordinator.reserve_provisional(&other_backend).unwrap_err(),
        KvContractError::invalid_request("the backend that registers under 'vllm' is not 'sglang'")
    );

    let mut other_memory = wire_request(&[4]);
    other_memory
        .memory_domains
        .insert(KvMemoryDomain::Cuda { device_id: 0 });
    assert_eq!(
        coordinator.reserve_provisional(&other_memory).unwrap_err(),
        KvContractError::invalid_request(
            "the backend that registers under 'vllm' asks for memory outside its devices"
        )
    );
    assert_eq!(coordinator.provisional_grant_count(), 0);
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));

    // A backend whose replica is stopped gets no further grant.
    drop(permit);
    assert!(matches!(
        coordinator.reserve_provisional(&wire_request(&[4])),
        Err(KvContractError::NotFound { .. })
    ));
}

#[test]
fn the_control_protocol_says_why_a_grant_was_refused() {
    let (memory, coordinator) = coordinator();
    let _permit = coordinator.allow_provisional_launcher(launcher()).unwrap();

    assert!(matches!(
        coordinator.reserve_provisional(&wire_request(&[TOO_MANY_BLOCKS, TOO_MANY_BLOCKS - 1])),
        Err(KvContractError::CapacityExhausted { .. })
    ));
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));

    let mut short_lived = wire_request(&[4]);
    short_lived.ttl_ms = 10;
    assert!(matches!(
        coordinator.reserve_provisional(&short_lived),
        Err(KvContractError::InvalidRequest { .. })
    ));

    // The first sizing that fits is charged, and the answer names it.
    let grant = coordinator
        .reserve_provisional(&wire_request(&[TOO_MANY_BLOCKS, 4]))
        .unwrap();
    assert_eq!(grant.selected_candidate_index, 1);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 0));

    // A base holds one grant at a time.
    assert!(matches!(
        coordinator.reserve_provisional(&wire_request(&[2])),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert_eq!(coordinator.provisional_grant_count(), 1);
}

/// The backend hears of a refusal over the socket. Its host reads from the
/// permit how much memory the grant lacked, so that room can be made.
#[test]
fn the_host_of_a_refused_backend_learns_what_its_grant_lacked() {
    let (_memory, coordinator) = coordinator();
    let permit = coordinator.allow_provisional_launcher(launcher()).unwrap();
    assert_eq!(permit.take_refused_grant(), None);

    assert!(matches!(
        coordinator.reserve_provisional(&wire_request(&[TOO_MANY_BLOCKS, TOO_MANY_BLOCKS - 1])),
        Err(KvContractError::CapacityExhausted { .. })
    ));
    // The smallest candidate is the least the backend needs.
    let least = usize::try_from((TOO_MANY_BLOCKS - 1) * 4096).unwrap();
    assert_eq!(
        permit.take_refused_grant(),
        Some(vec![(MemoryDomain::Host, least)])
    );
    // A refusal is handed out once.
    assert_eq!(permit.take_refused_grant(), None);

    // A grant ends a refusal that nobody read.
    assert!(coordinator
        .reserve_provisional(&wire_request(&[TOO_MANY_BLOCKS]))
        .is_err());
    coordinator
        .reserve_provisional(&wire_request(&[4]))
        .unwrap();
    assert_eq!(permit.take_refused_grant(), None);
}

#[test]
fn a_backend_gives_back_the_grant_it_did_not_use() {
    let (memory, coordinator) = coordinator();
    let _permit = coordinator.allow_provisional_launcher(launcher()).unwrap();
    coordinator
        .reserve_provisional(&wire_request(&[4]))
        .unwrap();
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 0));

    coordinator.cancel_provisional("vllm").unwrap();
    assert_eq!(coordinator.provisional_grant_count(), 0);
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));
    // With nothing to give back it is still an answer, not an error.
    coordinator.cancel_provisional("vllm").unwrap();
    coordinator
        .reserve_provisional(&wire_request(&[4]))
        .unwrap();

    // The grant of a backend the engine runs itself is not for the socket
    // to cancel.
    let mut in_process = provisional_request(vec![ProvisionalKvCandidate {
        block_count: 2,
        bytes_per_block: 4096,
        effective_target_concurrency: 1,
    }]);
    in_process.participant_base = "sglang".to_string();
    in_process.backend = "sglang".to_string();
    coordinator
        .reserve_provisional_kv_grant(&in_process)
        .unwrap();
    assert!(matches!(
        coordinator.cancel_provisional("sglang"),
        Err(KvContractError::NotFound { .. })
    ));
    assert_eq!(coordinator.provisional_grant_count(), 2);
}

#[test]
fn a_permit_ends_only_its_own_announcement() {
    let (_memory, coordinator) = coordinator();
    let first = coordinator.allow_provisional_launcher(launcher()).unwrap();
    // The replica is announced again, for example after it was created anew
    // while the engine of the old one is not dropped yet.
    let second = coordinator.allow_provisional_launcher(launcher()).unwrap();
    drop(first);
    assert_eq!(coordinator.provisional_launcher_count(), 1);
    coordinator
        .reserve_provisional(&wire_request(&[4]))
        .unwrap();
    drop(second);
    assert_eq!(coordinator.provisional_launcher_count(), 0);
    // What the backend holds stays until it is used, cancelled or expires.
    assert_eq!(coordinator.provisional_grant_count(), 1);
}

#[test]
fn a_launcher_needs_a_base_a_backend_name_and_valid_memory() {
    let (_memory, coordinator) = coordinator();
    let refused = |change: fn(&mut ProvisionalKvLauncher)| {
        let mut launcher = launcher();
        change(&mut launcher);
        coordinator.allow_provisional_launcher(launcher).is_err()
    };
    assert!(refused(|launcher| launcher.participant_base.clear()));
    assert!(refused(|launcher| {
        launcher.participant_base = "vllm:engine-1".to_string();
    }));
    assert!(refused(|launcher| launcher.backends.clear()));
    assert!(refused(|launcher| {
        launcher.backends.insert(" ".to_string());
    }));
    assert!(refused(|launcher| launcher.memory_domains.clear()));
    assert_eq!(coordinator.provisional_launcher_count(), 0);
}

/// A provisioner whose live pools grow and shrink eight blocks at a time.
struct AlignedProvisioner;

impl SharedPoolProvisioner for AlignedProvisioner {
    fn provision(
        &self,
        _registration: &KvParticipantRegistration,
        _owner: MemoryOwner,
        _participant_epoch: u64,
        _precharged: Option<MemoryLease>,
        _minimum_block_count: Option<u64>,
        _stripe_count: Option<u32>,
    ) -> Result<ProvisionedSharedPools, KvContractError> {
        Err(KvContractError::unsupported("provision"))
    }

    fn live_resize_alignment_blocks(
        &self,
        _memory_domains: &BTreeSet<KvMemoryDomain>,
        bytes_per_block: u64,
    ) -> Result<u64, KvContractError> {
        Ok(32_768 / bytes_per_block)
    }
}

#[test]
fn a_launcher_learns_the_alignment_of_the_engines_elastic_pools() {
    let domains = BTreeSet::from([KvMemoryDomain::Host]);
    let aligned = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(AlignedProvisioner)),
        allowed_test_profiles(),
    )
    .unwrap();
    assert_eq!(aligned.live_resize_alignment(&domains, 4096), Ok(8));

    // An engine without shared pools has no alignment to tell.
    let plain = ExternalKvCoordinator::new(test_memory(), Duration::from_secs(30)).unwrap();
    assert_eq!(
        plain.live_resize_alignment(&domains, 4096),
        Err(KvContractError::unsupported("live_resize_alignment"))
    );
}
