//! When the backing fails: growth that fails or stays ambiguous, a resize
//! that times out, a release that fails, and cleanup of a rejected pool.

use crate::runtime::kv::control::tests::{
    elastic_coordinator, kv_snapshot_bytes, test_memory, TestElasticBacking,
};
use crate::runtime::kv::control::ProvisionedSharedPools;
use crate::runtime::managed::ManagedVllmKvReadinessFence;
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryClaim, MemoryDomain, MemoryOwner, MemoryPlan,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

#[test]
fn failed_physical_growth_rolls_back_the_provisional_authority_charge() {
    let (memory, coordinator, backing, _registration, _receipt) = elastic_coordinator();
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    backing.fail_grow.store(true, Ordering::Release);

    let error = coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .expect_err("injected physical growth must fail");
    assert!(error
        .to_string()
        .contains("injected backing growth failure"));
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    assert_eq!(backing.released_to_blocks.load(Ordering::Acquire), 4);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
    assert!(coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .is_some_and(|snapshot| snapshot.pending_target_block_count.is_none()));
}

#[test]
fn ambiguous_growth_rollback_retains_the_authority_charge_until_retirement() {
    let (memory, coordinator, backing, _registration, _receipt) = elastic_coordinator();
    backing.fail_grow.store(true, Ordering::Release);
    backing.fail_tail_release.store(true, Ordering::Release);

    let error = coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .expect_err("ambiguous physical growth must fail closed");
    assert!(error.contains("rollback retained the charge/backing"));
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    assert_eq!(kv_snapshot_bytes(&memory), (8 * 4096, 4 * 4096));
    assert!(!coordinator.managed_participant_is_active("vllm").unwrap());

    backing.fail_tail_release.store(false, Ordering::Release);
    assert_eq!(
        coordinator
            .retire_participants_after_backend_exit("vllm")
            .unwrap(),
        1
    );
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));
}

#[test]
fn live_resize_timeout_fences_participant_and_retains_ambiguous_capacity() {
    let (memory, coordinator, backing, registration, _receipt) = elastic_coordinator();
    let fence = Arc::new(ManagedVllmKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("vllm", Arc::downgrade(&fence))
        .unwrap();
    coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .unwrap();
    {
        let mut state = coordinator.state.lock();
        state
            .participants
            .get_mut(&registration.participant_id)
            .and_then(|participant| participant.resize.as_mut())
            .expect("pending resize")
            .deadline = Instant::now();
    }

    assert_eq!(coordinator.expire_stale(), 1);
    let failed = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert!(failed
        .failure
        .as_deref()
        .is_some_and(|message| message.contains("deadline")));
    assert!(!coordinator.managed_participant_is_active("vllm").unwrap());
    assert_eq!(fence.snapshot(), 1);
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 8);
    assert_eq!(kv_snapshot_bytes(&memory), (8 * 4096, 4 * 4096));
}

#[test]
fn failed_backing_release_quarantines_authority_charge_until_retry() {
    let (memory, coordinator, backing, _registration, _receipt) = elastic_coordinator();
    backing.fail_release.store(true, Ordering::Release);

    let error = coordinator
        .retire_participants_after_backend_exit("vllm")
        .unwrap_err();
    assert!(error.contains("quarantined"));
    assert_eq!(coordinator.participant_count(), 1);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
    assert_eq!(backing.release_attempts.load(Ordering::Acquire), 1);

    backing.fail_release.store(false, Ordering::Release);
    assert_eq!(
        coordinator
            .retire_participants_after_backend_exit("vllm")
            .unwrap(),
        1
    );
    assert_eq!(coordinator.participant_count(), 0);
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));
    assert_eq!(backing.release_attempts.load(Ordering::Acquire), 2);
}

#[test]
fn coordinator_drop_is_not_an_importer_fence_or_permission_to_release_a_grant() {
    let (memory, coordinator, backing, _registration, _receipt) = elastic_coordinator();
    drop(coordinator);
    assert_eq!(backing.release_attempts.load(Ordering::Acquire), 0);
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
}

#[test]
fn rejected_unpublished_backing_releases_its_grant_only_after_cleanup() {
    for fail in [false, true] {
        let memory = test_memory();
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::external(
            MemoryDomain::Host,
            MemoryOwner::new(99, 1),
            MemoryAllocationClass::KvCache,
            "rejected-setup",
            4096,
        ));
        let lease = memory.admit(&plan).unwrap();
        let backing = Arc::new(TestElasticBacking::default());
        backing.mapped_blocks.store(1, Ordering::Release);
        backing.fail_release.store(fail, Ordering::Release);
        drop(ProvisionedSharedPools {
            descriptors: Vec::new(),
            backing: backing.clone(),
            memory_lease: Some(lease),
        });
        assert_eq!(backing.release_attempts.load(Ordering::Acquire), 1);
        if fail {
            assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 1);
            assert_eq!(kv_snapshot_bytes(&memory), (4096, 4096));
        } else {
            assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 0);
            assert_eq!(kv_snapshot_bytes(&memory), (0, 0));
        }
    }
}
