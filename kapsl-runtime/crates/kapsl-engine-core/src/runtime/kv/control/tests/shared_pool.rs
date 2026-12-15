//! Shared pools: the profile allowlist, activation of every binding,
//! runtime handles, participant-managed pools and quarantined blocks.

use crate::runtime::kv::control::tests::{
    activate_shared, allowed_test_profiles, reservation, shared_attachment, shared_registration,
    test_memory, TestSharedBacking, TestSharedProvisioner,
};
use crate::runtime::kv::control::{parse_shared_pool_profiles, ExternalKvCoordinator};
use kapsl_kv_abi::{
    KvAdapterProfile, KvBlockHandle, KvContractError, KvReleaseCompletion,
    KvSharedPoolAllocationMode, KvSharedPoolDetachRequest,
};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn shared_pool_profile_allowlist_is_exact_and_validated() {
    use kapsl_kv_abi::KvCoordinator as _;

    let values = vec!["kapsl-vllm-connector,0.4.0,0.10.2,vllm-v1-packed-cuda-ipc".to_string()];
    let profiles = parse_shared_pool_profiles(&values).unwrap();
    assert!(profiles.contains(&KvAdapterProfile {
        adapter_id: "kapsl-vllm-connector".to_string(),
        adapter_version: "0.4.0".to_string(),
        backend_version: "0.10.2".to_string(),
        profile_id: "vllm-v1-packed-cuda-ipc".to_string(),
    }));
    assert!(parse_shared_pool_profiles(&["missing,fields".to_string()]).is_err());
    assert!(parse_shared_pool_profiles(&["adapter,,backend,profile".to_string()]).is_err());

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        BTreeSet::new(),
    )
    .unwrap();
    assert!(matches!(
        coordinator.register(&shared_registration()),
        Err(KvContractError::InvalidCapabilities { .. })
    ));

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        profiles,
    )
    .unwrap();
    assert!(matches!(
        coordinator.register(&shared_registration()),
        Err(KvContractError::InvalidCapabilities { .. })
    ));
    assert_eq!(coordinator.participant_count(), 0);
}

#[test]
fn shared_pool_is_not_reservable_until_every_binding_is_activated() {
    use kapsl_kv_abi::KvCoordinator as _;

    let provisioner = Arc::new(TestSharedProvisioner {
        backing: Arc::new(TestSharedBacking::default()),
    });
    let mut allowed_profiles = allowed_test_profiles();
    allowed_profiles.insert(KvAdapterProfile {
        adapter_id: "kapsl-test-adapter".to_string(),
        adapter_version: "1.0.0".to_string(),
        backend_version: "untested-build".to_string(),
        profile_id: "test-direct-v1".to_string(),
    });
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(provisioner),
        allowed_profiles,
    )
    .unwrap();
    let receipt = coordinator.register(&shared_registration()).unwrap();

    assert!(matches!(
        coordinator.reserve("vllm:test:scheduler", &reservation(None)),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert!(matches!(
        coordinator.activate("vllm:test:scheduler", receipt.participant_epoch),
        Err(KvContractError::InvalidRequest { .. })
    ));

    let attachment = shared_attachment(&receipt);
    let mut untested_attachment = attachment.clone();
    untested_attachment.profile.backend_version = "untested-build".to_string();
    assert!(matches!(
        coordinator.attach("vllm:test:scheduler", &untested_attachment),
        Err(KvContractError::InvalidRequest { .. })
    ));
    coordinator
        .attach("vllm:test:scheduler", &attachment)
        .unwrap();
    coordinator
        .activate("vllm:test:scheduler", receipt.participant_epoch)
        .unwrap();
    let lease = coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    assert!(matches!(
        coordinator.detach(
            "vllm:test:scheduler",
            &KvSharedPoolDetachRequest {
                participant_epoch: receipt.participant_epoch,
                binding_ids: vec![attachment.binding_id.clone()],
                shard: attachment.shard,
                completion: KvReleaseCompletion::BackendSynchronized,
            },
        ),
        Err(KvContractError::InvalidRequest { .. })
    ));
    coordinator
        .release(
            "vllm:test:scheduler",
            &lease.lease_id,
            Some(&KvReleaseCompletion::BackendSynchronized),
        )
        .unwrap();
    coordinator
        .detach(
            "vllm:test:scheduler",
            &KvSharedPoolDetachRequest {
                participant_epoch: receipt.participant_epoch,
                binding_ids: vec![attachment.binding_id],
                shard: attachment.shard,
                completion: KvReleaseCompletion::BackendSynchronized,
            },
        )
        .unwrap();
    assert_eq!(coordinator.participant_count(), 0);
}

#[test]
fn shared_pool_issues_runtime_handles_and_requires_synchronized_release() {
    use kapsl_kv_abi::KvCoordinator as _;

    let backing = Arc::new(TestSharedBacking::default());
    let provisioner = Arc::new(TestSharedProvisioner {
        backing: backing.clone(),
    });
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(provisioner),
        allowed_test_profiles(),
    )
    .unwrap();
    let receipt = coordinator.register(&shared_registration()).unwrap();
    assert_eq!(receipt.shared_pools.len(), 1);
    activate_shared(&coordinator, &receipt);
    let pools = coordinator
        .state
        .lock()
        .participants
        .get("vllm:test:scheduler")
        .unwrap()
        .shared_pools
        .clone()
        .unwrap();

    let lease = coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    assert_eq!(lease.groups[0].blocks.len(), 2);
    assert!(lease.groups[0].blocks.iter().all(|handle| matches!(
        handle,
        KvBlockHandle::RuntimePool {
            pool_id,
            generation: 1,
            ..
        } if pool_id == "test-binding-1"
    )));
    assert_eq!(backing.zeroed_blocks.load(Ordering::Relaxed), 2);
    assert_eq!(pools.available_blocks("vllm.pool.0"), 2);

    assert!(matches!(
        coordinator.release("vllm:test:scheduler", &lease.lease_id, None),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert_eq!(coordinator.lease_count(), 1);
    coordinator
        .release(
            "vllm:test:scheduler",
            &lease.lease_id,
            Some(&KvReleaseCompletion::BackendSynchronized),
        )
        .unwrap();
    assert_eq!(coordinator.lease_count(), 0);
    assert_eq!(pools.available_blocks("vllm.pool.0"), 4);
}

#[test]
fn participant_managed_pool_leases_capacity_without_rewriting_backend_indices() {
    use kapsl_kv_abi::KvCoordinator as _;

    let backing = Arc::new(TestSharedBacking::default());
    let provisioner = Arc::new(TestSharedProvisioner {
        backing: backing.clone(),
    });
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(provisioner),
        allowed_test_profiles(),
    )
    .unwrap();
    let mut registration = shared_registration();
    registration
        .capabilities
        .features
        .insert(kapsl_kv_abi::KvFeature::ParticipantBlockSelection);
    let receipt = coordinator.register(&registration).unwrap();
    assert_eq!(
        receipt.shared_pools[0].allocation_mode,
        KvSharedPoolAllocationMode::ParticipantManaged
    );
    activate_shared(&coordinator, &receipt);
    let pools = coordinator
        .state
        .lock()
        .participants
        .get("vllm:test:scheduler")
        .unwrap()
        .shared_pools
        .clone()
        .unwrap();

    let lease = coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    assert!(lease.groups[0].blocks.is_empty());
    assert_eq!(backing.zeroed_blocks.load(Ordering::Relaxed), 0);
    assert_eq!(pools.available_blocks("vllm.pool.0"), 2);
    coordinator
        .release("vllm:test:scheduler", &lease.lease_id, None)
        .unwrap();
    assert_eq!(pools.available_blocks("vllm.pool.0"), 4);
}

#[test]
fn expired_shared_pool_blocks_are_quarantined_instead_of_reused() {
    use kapsl_kv_abi::KvCoordinator as _;

    let provisioner = Arc::new(TestSharedProvisioner {
        backing: Arc::new(TestSharedBacking::default()),
    });
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_millis(5),
        Some(provisioner),
        allowed_test_profiles(),
    )
    .unwrap();
    let receipt = coordinator.register(&shared_registration()).unwrap();
    activate_shared(&coordinator, &receipt);
    let pools = coordinator
        .state
        .lock()
        .participants
        .get("vllm:test:scheduler")
        .unwrap()
        .shared_pools
        .clone()
        .unwrap();
    coordinator
        .reserve("vllm:test:scheduler", &reservation(Some(5)))
        .unwrap();
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(coordinator.expire_stale(), 1);
    assert_eq!(pools.available_blocks("vllm.pool.0"), 2);
    assert_eq!(pools.quarantined_blocks("vllm.pool.0"), 2);

    let mut too_large = reservation(Some(5));
    too_large.sequence.request_id = "request-2".to_string();
    too_large.sequence.sequence_id = "request-2".to_string();
    too_large.groups[0].token_capacity = 48;
    assert!(matches!(
        coordinator.reserve("vllm:test:scheduler", &too_large),
        Err(KvContractError::CapacityExhausted { .. })
    ));
}
