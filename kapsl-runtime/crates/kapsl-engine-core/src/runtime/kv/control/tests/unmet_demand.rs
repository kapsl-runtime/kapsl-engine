//! Unmet demand: a reservation an elastic pool cannot fit asks for
//! growth, and wakes the supervisor that waits for it.

use crate::runtime::kv::control::tests::{
    elastic_coordinator, fill_until_exhausted, gated_coordinator, shared_attachment,
    shared_registration,
};
use crate::runtime::kv::control::UNMET_KV_DEMAND_TTL;
use kapsl_kv_abi::KvContractError;
use std::time::Instant;

#[test]
fn reservation_an_elastic_pool_cannot_fit_asks_for_growth() {
    let (_memory, coordinator, _backing, registration, _receipt) = elastic_coordinator();
    let unmet = || {
        coordinator
            .managed_vllm_resize_snapshot("vllm")
            .unwrap()
            .unwrap()
            .unmet_demand_blocks
    };
    assert_eq!(unmet(), 0);

    let (filled, _turned_away) = fill_until_exhausted(&coordinator, &registration.participant_id);
    assert!(filled > 0, "the mapped pool held no sequence at all");
    // 32 tokens at 16 tokens per block.
    assert_eq!(unmet(), 2);

    // Demand nobody repeats is no longer a reason to grow.
    if let Some(stale) = Instant::now().checked_sub(UNMET_KV_DEMAND_TTL * 2) {
        coordinator
            .state
            .lock()
            .participants
            .get_mut(&registration.participant_id)
            .unwrap()
            .unmet_demand = Some((2, stale));
        assert_eq!(unmet(), 0);
        fill_until_exhausted(&coordinator, &registration.participant_id);
        assert_eq!(unmet(), 2);
    }

    // Growth answers the demand recorded so far.
    coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .unwrap();
    assert_eq!(unmet(), 0);

    // The connector keeps repeating its reservation until the new blocks
    // are mapped and activated. Those refusals belong to the growth that
    // is already under way and must not start a second one.
    fill_until_exhausted(&coordinator, &registration.participant_id);
    assert_eq!(unmet(), 0);
}

#[test]
fn fixed_pool_exhaustion_does_not_ask_for_growth() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (coordinator, _provisioner, entered, proceed) = gated_coordinator();
    proceed.send(()).unwrap();
    let registration = shared_registration();
    let receipt = coordinator.register(&registration).unwrap();
    entered.recv().unwrap();
    coordinator
        .attach(&registration.participant_id, &shared_attachment(&receipt))
        .unwrap();
    coordinator
        .activate(&registration.participant_id, receipt.participant_epoch)
        .unwrap();

    let (filled, _turned_away) = fill_until_exhausted(&coordinator, &registration.participant_id);
    assert!(filled > 0);
    assert!(coordinator
        .state
        .lock()
        .participants
        .get(&registration.participant_id)
        .unwrap()
        .unmet_demand
        .is_none());
}

#[tokio::test]
async fn unmet_demand_wakes_a_waiting_supervisor() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (_memory, coordinator, _backing, registration, _receipt) = elastic_coordinator();
    let waiter = tokio::spawn({
        let coordinator = coordinator.clone();
        async move { coordinator.wait_for_unmet_kv_demand().await }
    });
    let (_filled, turned_away) = fill_until_exhausted(&coordinator, &registration.participant_id);

    // A connector repeats the reservation while its request waits; the
    // supervisor is woken by whichever repeat finds it listening.
    for _ in 0..100 {
        tokio::task::yield_now().await;
        if waiter.is_finished() {
            break;
        }
        let error = coordinator
            .reserve(&registration.participant_id, &turned_away)
            .expect_err("the pool is still full");
        assert!(matches!(error, KvContractError::CapacityExhausted { .. }));
    }
    assert!(waiter.is_finished(), "unmet KV demand woke nobody");
    waiter.await.unwrap();
}
