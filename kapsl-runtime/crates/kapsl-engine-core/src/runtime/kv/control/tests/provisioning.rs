//! Provisioning pools at registration: outside the coordinator lock, and
//! what a failure or a concurrent retirement leaves behind.

use crate::runtime::kv::control::tests::{
    gated_coordinator, provisional_request, registration, reservation, shared_registration,
};
use crate::runtime::kv::control::ProvisionalKvCandidate;
use kapsl_kv_abi::KvCommitRequest;
use std::sync::atomic::Ordering;
use std::time::Duration;

#[test]
fn registration_provisions_pools_without_holding_the_coordinator_lock() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (coordinator, provisioner, entered, proceed) = gated_coordinator();
    let mut other = registration();
    other.participant_id = "other:engine".to_string();
    coordinator.register(&other).unwrap();

    let first = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.register(&shared_registration())
    });
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("registration reached provisioning");

    // The pool is still being provisioned. Another participant's lease
    // traffic must not wait for it: connectors give up after two seconds.
    assert!(
        coordinator.state.try_lock().is_some(),
        "registration held the coordinator lock while provisioning"
    );
    let lease = coordinator
        .reserve("other:engine", &reservation(None))
        .unwrap();
    coordinator
        .commit(
            "other:engine",
            &KvCommitRequest {
                lease_id: lease.lease_id.clone(),
                computed_tokens: 16,
                prefix: None,
            },
        )
        .unwrap();
    coordinator.heartbeat("other:engine").unwrap();
    coordinator
        .release("other:engine", &lease.lease_id, None)
        .unwrap();

    // The identity is occupied even though it is not registered yet.
    let Err(error) = coordinator.reserve_provisional_kv_grant(&provisional_request(vec![
        ProvisionalKvCandidate {
            block_count: 4,
            bytes_per_block: 4096,
            effective_target_concurrency: 2,
        },
    ])) else {
        panic!("a registering identity must not receive a second grant");
    };
    assert!(error.contains("already has a live participant"), "{error}");

    // A second rank registering the same identity waits for the first
    // one's pools and receives the same receipt.
    let second = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.register(&shared_registration())
    });
    std::thread::sleep(Duration::from_millis(100));
    assert!(!second.is_finished());

    proceed.send(()).unwrap();
    let first = first.join().unwrap().unwrap();
    let second = second.join().unwrap().unwrap();
    assert_eq!(first, second);
    assert_eq!(provisioner.calls.load(Ordering::Acquire), 1);
    assert_eq!(coordinator.participant_count(), 2);
}

#[test]
fn failed_provisioning_releases_the_registering_identity() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (coordinator, provisioner, entered, proceed) = gated_coordinator();
    provisioner.fail_next.store(true, Ordering::Release);

    let failed = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.register(&shared_registration())
    });
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("registration reached provisioning");
    proceed.send(()).unwrap();
    assert!(failed.join().unwrap().is_err());
    assert!(coordinator.state.lock().registering.is_empty());
    assert_eq!(coordinator.participant_count(), 0);

    // The identity is free again for a registration that can succeed.
    let retry = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.register(&shared_registration())
    });
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("retry reached provisioning");
    proceed.send(()).unwrap();
    retry.join().unwrap().unwrap();
    assert_eq!(provisioner.calls.load(Ordering::Acquire), 2);
    assert_eq!(coordinator.participant_count(), 1);
}

#[test]
fn supervised_retirement_waits_for_a_registration_that_is_still_provisioning() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (coordinator, _provisioner, entered, proceed) = gated_coordinator();
    let register = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.register(&shared_registration())
    });
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("registration reached provisioning");

    // The backend that asked for these pools has been reaped. Retiring
    // "nothing" now would leave the pools behind once they are published.
    let retire = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.retire_participants_after_backend_exit("vllm")
    });
    std::thread::sleep(Duration::from_millis(100));
    assert!(!retire.is_finished());

    proceed.send(()).unwrap();
    register.join().unwrap().unwrap();
    assert_eq!(retire.join().unwrap().unwrap(), 1);
    assert_eq!(coordinator.participant_count(), 0);
}
