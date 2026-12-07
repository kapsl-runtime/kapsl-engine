//! The coordinator and the memory authority: what a lease reserves,
//! commits and gives back, a lease that expires, and the registrations
//! and TTLs that are refused.

use crate::runtime::kv::control::tests::{
    registration, reservation, shared_registration, test_memory,
};
use crate::runtime::kv::control::ExternalKvCoordinator;
use kapsl_kv_abi::{KvCommitRequest, KvContractError, KvMemoryDomain};
use std::time::Duration;

#[test]
fn coordinator_lifecycle_is_reflected_in_memory_authority() {
    use kapsl_kv_abi::KvCoordinator as _;

    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new(memory.clone(), Duration::from_secs(30)).unwrap();
    coordinator.register(&registration()).unwrap();
    assert_eq!(coordinator.participant_count(), 1);

    let lease = coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    let duplicate = coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    assert_eq!(lease.lease_id, duplicate.lease_id);
    assert_eq!(coordinator.lease_count(), 1);
    let row = memory
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner.is_external_kv())
        .expect("external KV memory row");
    assert_eq!(row.reserved_bytes, 8192);

    coordinator
        .commit(
            "vllm:test:scheduler",
            &KvCommitRequest {
                lease_id: lease.lease_id.clone(),
                computed_tokens: 17,
                prefix: None,
            },
        )
        .unwrap();
    let committed = memory
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner.is_external_kv())
        .unwrap();
    assert_eq!(committed.committed_bytes, 8192);

    coordinator
        .touch("vllm:test:scheduler", &lease.lease_id)
        .unwrap();
    coordinator.heartbeat("vllm:test:scheduler").unwrap();
    coordinator
        .release("vllm:test:scheduler", &lease.lease_id, None)
        .unwrap();
    assert_eq!(coordinator.lease_count(), 0);
    assert!(memory
        .snapshot()
        .rows
        .iter()
        .all(|row| !row.owner.is_external_kv()));
}

#[test]
fn stale_lease_returns_capacity_to_the_authority() {
    use kapsl_kv_abi::KvCoordinator as _;

    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new(memory.clone(), Duration::from_millis(5)).unwrap();
    coordinator.register(&registration()).unwrap();
    coordinator
        .reserve("vllm:test:scheduler", &reservation(Some(5)))
        .unwrap();
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(coordinator.expire_stale(), 1);
    assert_eq!(coordinator.lease_count(), 0);
    assert!(memory
        .snapshot()
        .rows
        .iter()
        .all(|row| !row.owner.is_external_kv()));
}

#[test]
fn registration_and_ttl_fail_closed_without_bounded_authority() {
    use kapsl_kv_abi::KvCoordinator as _;

    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new(memory.clone(), Duration::from_secs(30)).unwrap();
    let mut cuda_registration = registration();
    cuda_registration.capacity_model.groups[0].memory_domains =
        vec![KvMemoryDomain::Cuda { device_id: 0 }];
    assert!(matches!(
        coordinator.register(&cuda_registration),
        Err(KvContractError::InvalidCapabilities { .. })
    ));
    assert!(matches!(
        coordinator.register(&shared_registration()),
        Err(KvContractError::InvalidCapabilities { .. })
    ));

    coordinator.register(&registration()).unwrap();
    assert!(matches!(
        coordinator.reserve("vllm:test:scheduler", &reservation(Some(30_001))),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert_eq!(coordinator.lease_count(), 0);
    assert!(memory
        .snapshot()
        .rows
        .iter()
        .all(|row| !row.owner.is_external_kv()));
}
