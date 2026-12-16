//! Managed participants: retirement after the backend exits, readiness
//! fences, and the vLLM snapshot.

use crate::runtime::kv::control::tests::{
    activate_shared, allowed_test_profiles, registration, reservation, shared_attachment,
    shared_registration, test_memory, TestSharedBacking, TestSharedProvisioner,
};
use crate::runtime::kv::control::{
    ExternalKvCoordinator, ManagedKvReadinessFence, ManagedParticipantState,
};
use kapsl_kv_abi::{KvMemoryDomain, KvReleaseCompletion, KvSharedPoolDetachRequest};
use std::sync::Arc;
use std::time::Duration;

#[test]
fn supervised_backend_retirement_releases_participant_pool_and_leases() {
    use kapsl_kv_abi::KvCoordinator as _;

    let backing = Arc::new(TestSharedBacking::default());
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: backing.clone(),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let baseline_refs = Arc::strong_count(&backing);
    let receipt = coordinator.register(&shared_registration()).unwrap();
    activate_shared(&coordinator, &receipt);
    coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    assert_eq!(coordinator.participant_count(), 1);
    assert_eq!(coordinator.lease_count(), 1);
    assert!(Arc::strong_count(&backing) > baseline_refs);

    assert!(coordinator
        .retire_participant_after_backend_exit("vllm:test:scheduler")
        .unwrap());
    assert_eq!(coordinator.participant_count(), 0);
    assert_eq!(coordinator.lease_count(), 0);
    assert_eq!(Arc::strong_count(&backing), baseline_refs);
    assert!(!coordinator
        .retire_participant_after_backend_exit("vllm:test:scheduler")
        .unwrap());
}

#[test]
fn supervised_base_retirement_matches_engine_suffix_but_not_prefix_collision() {
    use kapsl_kv_abi::KvCoordinator as _;

    let backing = Arc::new(TestSharedBacking::default());
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: backing.clone(),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let baseline_refs = Arc::strong_count(&backing);
    let target_fence = Arc::new(ManagedKvReadinessFence::new());
    let collision_fence = Arc::new(ManagedKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("kapsl-model-1", Arc::downgrade(&target_fence))
        .unwrap();
    coordinator
        .register_managed_readiness_fence("kapsl-model-10", Arc::downgrade(&collision_fence))
        .unwrap();

    let mut target = shared_registration();
    target.participant_id = "kapsl-model-1:engine-uuid".to_string();
    coordinator.register(&target).unwrap();
    let mut collision = shared_registration();
    collision.participant_id = "kapsl-model-10:engine-uuid".to_string();
    coordinator.register(&collision).unwrap();
    assert_eq!(coordinator.participant_count(), 2);

    assert_eq!(
        coordinator
            .retire_participants_after_backend_exit("kapsl-model-1")
            .unwrap(),
        1
    );
    assert_eq!(coordinator.participant_count(), 1);
    assert!(coordinator
        .state
        .lock()
        .participants
        .contains_key("kapsl-model-10:engine-uuid"));
    assert_eq!(target_fence.snapshot(), 1);
    assert_eq!(collision_fence.snapshot(), 0);
    assert_eq!(Arc::strong_count(&backing), baseline_refs + 1);
}

#[test]
fn validated_detach_fences_managed_readiness_but_invalid_detach_does_not() {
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
    let fence = Arc::new(ManagedKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("kapsl-model-1", Arc::downgrade(&fence))
        .unwrap();

    let mut registration = shared_registration();
    registration.participant_id = "kapsl-model-1:engine-a".to_string();
    let receipt = coordinator.register(&registration).unwrap();
    let attachment = shared_attachment(&receipt);
    coordinator
        .attach(&registration.participant_id, &attachment)
        .unwrap();
    coordinator
        .activate(&registration.participant_id, receipt.participant_epoch)
        .unwrap();

    let valid = KvSharedPoolDetachRequest {
        participant_epoch: receipt.participant_epoch,
        binding_ids: vec![attachment.binding_id.clone()],
        shard: attachment.shard,
        completion: KvReleaseCompletion::BackendSynchronized,
    };
    let mut stale_epoch = valid.clone();
    stale_epoch.participant_epoch += 1;
    assert!(coordinator
        .detach(&registration.participant_id, &stale_epoch)
        .is_err());
    assert_eq!(fence.snapshot(), 0);
    assert!(coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap());

    let mut unknown_binding = valid.clone();
    unknown_binding.binding_ids = vec!["not-attached".to_string()];
    assert!(coordinator
        .detach(&registration.participant_id, &unknown_binding)
        .is_err());
    assert_eq!(fence.snapshot(), 0);
    assert!(coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap());

    coordinator
        .detach(&registration.participant_id, &valid)
        .unwrap();
    assert_eq!(fence.snapshot(), 1);
    assert_eq!(coordinator.participant_count(), 0);
}

#[test]
fn a_managed_participant_s_state_follows_its_registration_and_its_pool() {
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
    let state = |base: &str| coordinator.managed_participant_state(base).unwrap();
    assert_eq!(state("kapsl-model-1"), ManagedParticipantState::Absent);

    // A shared pool serves no lease until the backend attached it and the
    // coordinator activated it.
    let mut shared = shared_registration();
    shared.participant_id = "kapsl-model-1:engine-a".to_string();
    let receipt = coordinator.register(&shared).unwrap();
    assert_eq!(state("kapsl-model-1"), ManagedParticipantState::Inactive);
    let attachment = shared_attachment(&receipt);
    coordinator
        .attach(&shared.participant_id, &attachment)
        .unwrap();
    coordinator
        .activate(&shared.participant_id, receipt.participant_epoch)
        .unwrap();
    assert_eq!(state("kapsl-model-1"), ManagedParticipantState::Active);
    // Another backend's name that starts the same way is another name.
    assert_eq!(state("kapsl-model-10"), ManagedParticipantState::Absent);

    // A participant that runs its own pool has nothing to activate.
    let mut opaque = registration();
    opaque.participant_id = "kapsl-model-2:scheduler".to_string();
    coordinator.register(&opaque).unwrap();
    assert_eq!(state("kapsl-model-2"), ManagedParticipantState::Connected);

    // Two live participants under one name are refused, not guessed at.
    opaque.participant_id = "kapsl-model-2:other".to_string();
    coordinator.register(&opaque).unwrap();
    assert!(coordinator
        .managed_participant_state("kapsl-model-2")
        .is_err());

    coordinator
        .retire_participants_after_backend_exit("kapsl-model-1")
        .unwrap();
    assert_eq!(state("kapsl-model-1"), ManagedParticipantState::Absent);
}

#[test]
fn managed_readiness_registration_is_weak_and_reuses_an_expired_base() {
    let coordinator = ExternalKvCoordinator::new(test_memory(), Duration::from_secs(30))
        .expect("test coordinator");
    let original = Arc::new(ManagedKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("kapsl-model-1", Arc::downgrade(&original))
        .unwrap();
    assert_eq!(Arc::strong_count(&original), 1);
    drop(original);

    let replacement = Arc::new(ManagedKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("kapsl-model-1", Arc::downgrade(&replacement))
        .unwrap();
    assert_eq!(Arc::strong_count(&replacement), 1);
}

#[test]
fn managed_participant_readiness_requires_one_active_generation() {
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
    assert!(!coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap());

    let mut registration = shared_registration();
    registration.participant_id = "kapsl-model-1:engine-a".to_string();
    let receipt = coordinator.register(&registration).unwrap();
    assert!(!coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap());
    coordinator
        .attach(&registration.participant_id, &shared_attachment(&receipt))
        .unwrap();
    coordinator
        .activate(&registration.participant_id, receipt.participant_epoch)
        .unwrap();
    assert!(coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap());

    let mut second = shared_registration();
    second.participant_id = "kapsl-model-1:engine-b".to_string();
    coordinator.register(&second).unwrap();
    assert!(coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap_err()
        .contains("multiple live"));
}

#[test]
fn managed_vllm_snapshot_distinguishes_backing_active_and_idle_blocks() {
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
    let mut registration = shared_registration();
    registration.participant_id = "kapsl-model-7:engine-a".to_string();
    registration.capacity_model.groups[0].memory_domains =
        vec![KvMemoryDomain::Cuda { device_id: 0 }];
    let receipt = coordinator.register(&registration).unwrap();
    coordinator
        .attach(&registration.participant_id, &shared_attachment(&receipt))
        .unwrap();
    coordinator
        .activate(&registration.participant_id, receipt.participant_epoch)
        .unwrap();
    // A pool registered without a provisional grant shows no grant.
    assert_eq!(
        coordinator
            .managed_kv_grant_snapshot("kapsl-model-7")
            .unwrap(),
        None
    );

    let initial = coordinator
        .managed_vllm_kv_snapshot("kapsl-model-7")
        .unwrap();
    assert_eq!(initial.len(), 1);
    assert_eq!(initial[0].backing_bytes, 4 * 4096);
    assert_eq!(initial[0].total_blocks, 4);
    assert_eq!(initial[0].idle_blocks, 4);
    assert_eq!(initial[0].active_blocks, 0);
    assert!(initial[0].participant_active);

    let lease = coordinator
        .reserve(&registration.participant_id, &reservation(None))
        .unwrap();
    let occupied = coordinator
        .managed_vllm_kv_snapshot("kapsl-model-7")
        .unwrap();
    assert_eq!(occupied[0].active_blocks, 2);
    assert_eq!(occupied[0].idle_blocks, 2);
    assert_eq!(occupied[0].logical_leased_bytes, 2 * 4096);
    assert_eq!(occupied[0].active_sequences, 1);

    coordinator
        .release(
            &registration.participant_id,
            &lease.lease_id,
            Some(&KvReleaseCompletion::BackendSynchronized),
        )
        .unwrap();
    let released = coordinator
        .managed_vllm_kv_snapshot("kapsl-model-7")
        .unwrap();
    assert_eq!(released[0].active_blocks, 0);
    assert_eq!(released[0].idle_blocks, 4);
    assert_eq!(released[0].active_sequences, 0);
}
