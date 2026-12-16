//! Provisional grants: transfer to the registering participant, candidate
//! fallback, validation, stripes, expiry and cancellation.

use crate::runtime::kv::control::tests::{
    allowed_test_profiles, elastic_registration_with_grant, kv_snapshot_bytes, provisional_request,
    registration_with_grant, test_memory, TestSharedBacking, TestSharedProvisioner,
};
use crate::runtime::kv::control::{
    validate_provisional_grant_request, ExternalKvCoordinator, ProvisionalKvCandidate,
};
use kapsl_kv_abi::{KvContractError, KV_MAX_POOL_STRIPES};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn provisional_grant_transfers_without_release_reacquire_or_double_charge() {
    use kapsl_kv_abi::KvCoordinator as _;

    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        memory.clone(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let grant = coordinator
        .reserve_provisional_kv_grant(&provisional_request(vec![
            ProvisionalKvCandidate {
                block_count: 4,
                bytes_per_block: 4096,
                effective_target_concurrency: 2,
            },
            ProvisionalKvCandidate {
                block_count: 2,
                bytes_per_block: 4096,
                effective_target_concurrency: 1,
            },
        ]))
        .unwrap();
    assert_eq!(grant.selected_candidate_index, 0);
    assert_eq!(grant.selected_candidate.block_count, 4);
    assert_eq!(coordinator.provisional_grant_count(), 1);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 0));

    let registration = registration_with_grant(grant.proof.clone());
    let receipt = coordinator.register(&registration).unwrap();
    assert_eq!(receipt.shared_pools[0].block_count, 4);
    assert_eq!(coordinator.provisional_grant_count(), 0);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));

    // Repeated scheduler/worker registration is idempotent and does not
    // consume or create another authority charge.
    assert_eq!(coordinator.register(&registration).unwrap(), receipt);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));

    let mut replay = registration;
    replay.participant_id = "vllm:engine-2".to_string();
    assert!(matches!(
        coordinator.register(&replay),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
}

#[test]
fn provisional_grant_falls_back_to_the_first_whole_block_candidate_that_fits() {
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let request = provisional_request(vec![
        ProvisionalKvCandidate {
            block_count: 1_000_000_000_000,
            bytes_per_block: 4096,
            effective_target_concurrency: 16,
        },
        ProvisionalKvCandidate {
            block_count: 4,
            bytes_per_block: 4096,
            effective_target_concurrency: 1,
        },
    ]);

    let grant = coordinator.reserve_provisional_kv_grant(&request).unwrap();

    assert_eq!(grant.selected_candidate_index, 1);
    assert_eq!(grant.selected_candidate.block_count, 4);
    assert_eq!(grant.selected_candidate.effective_target_concurrency, 1);
}

#[test]
fn a_participant_shows_the_grant_it_registered_with() {
    use crate::runtime::kv::control::ManagedKvGrantSnapshot;
    use kapsl_kv_abi::KvCoordinator as _;

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let grant = coordinator
        .reserve_provisional_kv_grant(&provisional_request(vec![
            ProvisionalKvCandidate {
                block_count: 1_000_000_000_000,
                bytes_per_block: 4096,
                effective_target_concurrency: 16,
            },
            ProvisionalKvCandidate {
                block_count: 4,
                bytes_per_block: 4096,
                effective_target_concurrency: 2,
            },
            ProvisionalKvCandidate {
                block_count: 2,
                bytes_per_block: 4096,
                effective_target_concurrency: 1,
            },
        ]))
        .unwrap();
    assert_eq!(grant.selected_candidate_index, 1);
    // Nothing registered yet.
    assert_eq!(coordinator.managed_kv_grant_snapshot("vllm").unwrap(), None);

    coordinator
        .register(&registration_with_grant(grant.proof))
        .unwrap();
    assert_eq!(
        coordinator.managed_kv_grant_snapshot("vllm").unwrap(),
        Some(ManagedKvGrantSnapshot {
            requested_bytes: 1_000_000_000_000 * 4096,
            granted_bytes: 4 * 4096,
            minimum_bytes: 2 * 4096,
            effective_target_concurrency: 2,
        })
    );
    // Another namespace has none.
    assert_eq!(
        coordinator.managed_kv_grant_snapshot("sglang").unwrap(),
        None
    );
}

#[test]
fn provisional_candidate_validation_allows_the_full_u64_block_count_shape() {
    let request = provisional_request(vec![ProvisionalKvCandidate {
        block_count: u64::MAX,
        bytes_per_block: 1,
        effective_target_concurrency: 1,
    }]);

    validate_provisional_grant_request(&request).unwrap();
}

#[test]
fn striped_grant_requests_need_an_elastic_grant_and_whole_stripes() {
    let mut request = provisional_request(vec![ProvisionalKvCandidate {
        block_count: 4,
        bytes_per_block: 4096,
        effective_target_concurrency: 1,
    }]);
    request.maximum_block_count = Some(8);
    request.stripe_count = Some(4);
    validate_provisional_grant_request(&request).unwrap();

    for (stripes, maximum, expected) in [
        (1, Some(8), "between 2 and"),
        (KV_MAX_POOL_STRIPES + 1, Some(8), "between 2 and"),
        (4, None, "elastic"),
        (3, Some(8), "does not divide"),
    ] {
        let mut invalid = request.clone();
        invalid.stripe_count = Some(stripes);
        invalid.maximum_block_count = maximum;
        let error = validate_provisional_grant_request(&invalid).unwrap_err();
        assert!(error.contains(expected), "{stripes} stripes: {error}");
    }

    let mut anonymous = request.clone();
    anonymous.backend = " ".to_string();
    assert!(validate_provisional_grant_request(&anonymous)
        .unwrap_err()
        .contains("backend"));
}

#[test]
fn a_grant_binds_its_backend_and_stripe_layout() {
    use kapsl_kv_abi::KvCoordinator as _;

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let candidate = ProvisionalKvCandidate {
        block_count: 4,
        bytes_per_block: 4096,
        effective_target_concurrency: 2,
    };
    let grant = coordinator
        .reserve_provisional_kv_grant(&provisional_request(vec![candidate.clone()]))
        .unwrap();
    let mut other_backend = registration_with_grant(grant.proof.clone());
    other_backend.backend = "sglang".to_string();
    let error = coordinator
        .register(&other_backend)
        .unwrap_err()
        .to_string();
    assert!(error.contains("model/backend/profile"), "{error}");
    assert_eq!(coordinator.provisional_grant_count(), 1);
    coordinator
        .register(&registration_with_grant(grant.proof))
        .expect("the vLLM registration the grant was planned for");

    // A grant planned for stripes refuses a participant that cannot map
    // them, and stays reserved for the one that can.
    let mut striped = provisional_request(vec![candidate]);
    striped.participant_base = "vllm-striped".to_string();
    striped.maximum_block_count = Some(8);
    striped.stripe_count = Some(2);
    let grant = coordinator.reserve_provisional_kv_grant(&striped).unwrap();
    let mut contiguous = elastic_registration_with_grant(grant.proof);
    contiguous.participant_id = "vllm-striped:engine-1".to_string();
    let error = coordinator.register(&contiguous).unwrap_err().to_string();
    assert!(error.contains("striped"), "{error}");
    assert_eq!(coordinator.provisional_grant_count(), 1);
}

#[test]
fn mismatched_registration_does_not_consume_provisional_grant() {
    use kapsl_kv_abi::KvCoordinator as _;

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let grant = coordinator
        .reserve_provisional_kv_grant(&provisional_request(vec![ProvisionalKvCandidate {
            block_count: 4,
            bytes_per_block: 4096,
            effective_target_concurrency: 2,
        }]))
        .unwrap();
    let mut mismatched = registration_with_grant(grant.proof.clone());
    mismatched.capacity_model.groups[0].max_allocations = Some(3);
    assert!(matches!(
        coordinator.register(&mismatched),
        Err(KvContractError::InvalidCapabilities { .. })
    ));
    assert_eq!(coordinator.provisional_grant_count(), 1);

    coordinator
        .register(&registration_with_grant(grant.proof))
        .expect("the intended registration still consumes the grant");
    assert_eq!(coordinator.provisional_grant_count(), 0);
}

#[test]
fn provisional_grant_expiry_and_supervised_cancel_release_authority() {
    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        memory.clone(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let request = provisional_request(vec![ProvisionalKvCandidate {
        block_count: 4,
        bytes_per_block: 4096,
        effective_target_concurrency: 1,
    }]);
    let first = coordinator.reserve_provisional_kv_grant(&request).unwrap();
    {
        let mut state = coordinator.state.lock();
        state
            .provisional_grants
            .get_mut(&first.proof.token)
            .expect("provisional record")
            .expires_at = Instant::now() - Duration::from_millis(1);
    }
    assert_eq!(coordinator.expire_provisional_grants(), 1);
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));

    coordinator.reserve_provisional_kv_grant(&request).unwrap();
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 0));
    assert_eq!(
        coordinator
            .retire_participants_after_backend_exit("vllm")
            .unwrap(),
        0
    );
    assert_eq!(coordinator.provisional_grant_count(), 0);
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));
}
