//! A shrink that drains its tail: admitting it while leases still fit,
//! withholding the tail, cancelling, the deadline, and leases the shrink
//! displaced.

use crate::runtime::kv::control::tests::{
    elastic_coordinator, fill_until_exhausted, kv_snapshot_bytes, reservation, resize_ack,
    resize_poll, TestElasticBacking,
};
use crate::runtime::kv::control::{
    ExternalKvCoordinator, ManagedVllmKvResizeSnapshot, PoolBlockUsage, SharedPoolSet,
};
use crate::runtime::managed::ManagedVllmKvReadinessFence;
use crate::runtime::memory::MemoryAuthority;
use kapsl_kv_abi::{
    KvContractError, KvParticipantRegistration, KvPoolResizeOperation, KvPoolResizeStage,
    KvRegistrationReceipt, KvResizeActor, KvShard,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

const ELASTIC_POOL: &str = "vllm.pool.0";

/// Reserve a two-block sequence. A fresh four-block pool hands out its
/// lowest indices first, so the first sequence holds blocks 0 and 1 and
/// the second holds the tail, 2 and 3.
fn reserve_sequence(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
    name: &str,
) -> Result<String, KvContractError> {
    use kapsl_kv_abi::KvCoordinator as _;

    let mut request = reservation(None);
    request.sequence.request_id = name.to_string();
    request.sequence.sequence_id = name.to_string();
    coordinator
        .reserve(participant_id, &request)
        .map(|lease| lease.lease_id)
}

fn release_sequence(coordinator: &ExternalKvCoordinator, participant_id: &str, lease_id: &str) {
    use kapsl_kv_abi::KvCoordinator as _;

    coordinator.release(participant_id, lease_id, None).unwrap();
}

/// A four-block elastic pool whose tail, blocks 2 and 3, is held by a
/// running sequence while blocks 0 and 1 are free.
fn elastic_coordinator_with_busy_tail() -> (
    Arc<MemoryAuthority>,
    Arc<ExternalKvCoordinator>,
    Arc<TestElasticBacking>,
    KvParticipantRegistration,
    KvRegistrationReceipt,
    String,
) {
    let (memory, coordinator, backing, registration, receipt) = elastic_coordinator();
    let participant_id = registration.participant_id.as_str();
    let low = reserve_sequence(&coordinator, participant_id, "low").unwrap();
    let tail = reserve_sequence(&coordinator, participant_id, "tail").unwrap();
    release_sequence(&coordinator, participant_id, &low);
    (memory, coordinator, backing, registration, receipt, tail)
}

fn shared_pools_of(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
) -> Arc<SharedPoolSet> {
    coordinator
        .state
        .lock()
        .participants
        .get(participant_id)
        .and_then(|participant| participant.shared_pools.clone())
        .expect("elastic participant has shared pools")
}

fn usage(mapped: u64, active: u64, idle: u64, quarantined: u64) -> PoolBlockUsage {
    PoolBlockUsage {
        mapped_blocks: mapped,
        active_blocks: active,
        idle_blocks: idle,
        quarantined_blocks: quarantined,
    }
}

fn resize_snapshot(coordinator: &ExternalKvCoordinator) -> ManagedVllmKvResizeSnapshot {
    coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .expect("elastic snapshot")
}

fn expire_pending_resize(coordinator: &ExternalKvCoordinator, participant_id: &str) {
    coordinator
        .state
        .lock()
        .participants
        .get_mut(participant_id)
        .and_then(|participant| participant.resize.as_mut())
        .expect("pending resize")
        .deadline = Instant::now();
}

/// The pending retirement as the scheduler sees it.
fn poll_retirement(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
    receipt: &KvRegistrationReceipt,
) -> KvPoolResizeOperation {
    use kapsl_kv_abi::KvCoordinator as _;

    let poll = coordinator
        .poll_resize(
            participant_id,
            &resize_poll(receipt, KvResizeActor::Scheduler, 0),
        )
        .unwrap();
    assert_eq!(poll.operations.len(), 1);
    assert_eq!(poll.operations[0].stage, KvPoolResizeStage::RetireScheduler);
    poll.operations[0].clone()
}

/// Acknowledge the pending shrink as its scheduler, then as its worker.
fn finish_shrink(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
    receipt: &KvRegistrationReceipt,
) {
    use kapsl_kv_abi::KvCoordinator as _;

    let retirement = poll_retirement(coordinator, participant_id, receipt);
    coordinator
        .ack_resize(
            participant_id,
            &resize_ack(&retirement, KvResizeActor::Scheduler),
        )
        .unwrap();
    let worker = KvResizeActor::Worker {
        shard: KvShard::default(),
    };
    let unmap = coordinator
        .poll_resize(participant_id, &resize_poll(receipt, worker, 0))
        .unwrap();
    assert_eq!(unmap.operations[0].stage, KvPoolResizeStage::UnmapWorkers);
    coordinator
        .ack_resize(participant_id, &resize_ack(&unmap.operations[0], worker))
        .unwrap();
}

/// Acknowledge the pending growth as its worker, then as its scheduler.
fn finish_grow(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
    receipt: &KvRegistrationReceipt,
) {
    use kapsl_kv_abi::KvCoordinator as _;

    let worker = KvResizeActor::Worker {
        shard: KvShard::default(),
    };
    let map = coordinator
        .poll_resize(participant_id, &resize_poll(receipt, worker, 0))
        .unwrap();
    assert_eq!(map.operations[0].stage, KvPoolResizeStage::MapWorkers);
    coordinator
        .ack_resize(participant_id, &resize_ack(&map.operations[0], worker))
        .unwrap();
    let activate = coordinator
        .poll_resize(
            participant_id,
            &resize_poll(receipt, KvResizeActor::Scheduler, 0),
        )
        .unwrap();
    assert_eq!(
        activate.operations[0].stage,
        KvPoolResizeStage::ActivateScheduler
    );
    coordinator
        .ack_resize(
            participant_id,
            &resize_ack(&activate.operations[0], KvResizeActor::Scheduler),
        )
        .unwrap();
}

#[test]
fn draining_shrink_is_admitted_while_its_leases_fit_the_target() {
    let (_memory, coordinator, backing, registration, receipt) = elastic_coordinator();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    let low = reserve_sequence(&coordinator, participant_id, "low").unwrap();
    let tail = reserve_sequence(&coordinator, participant_id, "tail").unwrap();
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 4, 0, 0));

    // Four leased blocks cannot fit in two. The refusal is a deferral:
    // nothing is withheld, fenced or released.
    let error = coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .expect_err("leases that do not fit the target must defer the shrink");
    assert!(error.contains("resize was not admitted"), "{error}");
    assert!(
        error.contains("leaves 0 free blocks for 2 leased"),
        "{error}"
    );
    assert_eq!(resize_snapshot(&coordinator).pending_generation, None);
    assert!(coordinator.managed_participant_is_active("vllm").unwrap());
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 4, 0, 0));

    release_sequence(&coordinator, participant_id, &low);
    // A connector that cannot drain its tail still waits for a moment
    // without leases.
    let error = coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .expect_err("a shrink that cannot drain must wait for the running sequence");
    assert!(error.contains("1 active sequence lease"), "{error}");

    // Two leased blocks fit, although they are the tail itself.
    let generation = coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();
    let pending = resize_snapshot(&coordinator);
    assert_eq!(pending.pending_generation, Some(generation));
    assert_eq!(pending.pending_target_block_count, Some(2));
    assert!(pending.pending_shrink_cancellable);
    // Blocks 0 and 1 stand in for the tail sequence's blocks, so nothing
    // is free: a new sequence must wait, and says how much it needs.
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 0);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 2, 2, 0));
    assert!(matches!(
        reserve_sequence(&coordinator, participant_id, "waiting"),
        Err(KvContractError::CapacityExhausted { .. })
    ));
    assert_eq!(resize_snapshot(&coordinator).unmet_demand_blocks, 2);

    // The shrink commits while the tail sequence still runs. Its blocks
    // count as active beyond the new boundary until it ends.
    finish_shrink(&coordinator, participant_id, &receipt);
    assert_eq!(backing.released_to_blocks.load(Ordering::Acquire), 2);
    assert_eq!(resize_snapshot(&coordinator).current_block_count, 2);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 2, 0, 0));
    release_sequence(&coordinator, participant_id, &tail);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 0, 2, 0));
    assert_eq!(fill_until_exhausted(&coordinator, participant_id).0, 1);
}

#[test]
fn the_resize_snapshot_says_how_long_ago_the_pool_grew() {
    let (_memory, coordinator, _backing, registration, receipt) = elastic_coordinator();
    let participant_id = registration.participant_id.as_str();
    assert_eq!(resize_snapshot(&coordinator).since_last_growth, None);

    // A shrink is not a growth.
    coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .unwrap();
    finish_shrink(&coordinator, participant_id, &receipt);
    assert_eq!(resize_snapshot(&coordinator).since_last_growth, None);

    coordinator
        .request_managed_vllm_resize("vllm", 4, false)
        .unwrap();
    let grown = resize_snapshot(&coordinator)
        .since_last_growth
        .expect("the growth was recorded");
    assert!(grown < Duration::from_secs(60), "{grown:?}");
}

#[test]
fn shrink_withholds_its_free_tail_from_new_sequences() {
    let (_memory, coordinator, _backing, registration, receipt) = elastic_coordinator();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .unwrap();
    assert!(!resize_snapshot(&coordinator).pending_shrink_cancellable);

    // A sequence that starts before the shrink commits gets blocks below
    // the boundary. Blocks 2 and 3 are free but retiring, and must not be
    // handed out: they would be leased beyond the boundary once the
    // shrink commits, and return to the pool as indices it no longer has.
    let low = reserve_sequence(&coordinator, participant_id, "low").unwrap();
    assert!(matches!(
        reserve_sequence(&coordinator, participant_id, "late"),
        Err(KvContractError::CapacityExhausted { .. })
    ));
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 2, 2, 0));

    finish_shrink(&coordinator, participant_id, &receipt);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 2, 0, 0));
    release_sequence(&coordinator, participant_id, &low);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 0, 2, 0));
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 2);
}

#[test]
fn draining_shrink_is_cancelled_at_its_deadline_instead_of_fencing() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (memory, coordinator, backing, registration, receipt, tail) =
        elastic_coordinator_with_busy_tail();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    let fence = Arc::new(ManagedVllmKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("vllm", Arc::downgrade(&fence))
        .unwrap();
    coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();
    let retirement = poll_retirement(&coordinator, participant_id, &receipt);

    // The tail sequence outlives the drain deadline. Nothing has been
    // unmapped, so the shrink is called off and the participant stays in
    // service.
    expire_pending_resize(&coordinator, participant_id);
    assert_eq!(coordinator.expire_stale(), 0);
    let cancelled = resize_snapshot(&coordinator);
    assert_eq!(cancelled.pending_generation, None);
    assert_eq!(cancelled.failure, None);
    assert_eq!(cancelled.current_block_count, 4);
    assert!(coordinator.managed_participant_is_active("vllm").unwrap());
    assert_eq!(fence.snapshot(), 0);
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));

    // A scheduler that finishes draining afterwards is refused, which
    // tells it to give the tail back.
    assert!(matches!(
        coordinator.ack_resize(
            participant_id,
            &resize_ack(&retirement, KvResizeActor::Scheduler),
        ),
        Err(KvContractError::InvalidRequest { .. })
    ));

    // Every block is usable again: the tail sequence keeps its own and
    // the two that stood in for them are free.
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 2, 2, 0));
    release_sequence(&coordinator, participant_id, &tail);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 0, 4, 0));
    assert_eq!(fill_until_exhausted(&coordinator, participant_id).0, 2);
}

#[test]
fn shrink_that_does_not_drain_is_still_fenced_at_its_deadline() {
    let (_memory, coordinator, backing, registration, _receipt) = elastic_coordinator();
    let participant_id = registration.participant_id.as_str();
    coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .unwrap();
    assert_eq!(
        coordinator
            .cancel_managed_vllm_shrink("vllm", "test")
            .unwrap(),
        None
    );

    // Such a scheduler retires its tail at once, so a missing
    // acknowledgement leaves its state unknown.
    expire_pending_resize(&coordinator, participant_id);
    assert_eq!(coordinator.expire_stale(), 1);
    assert!(resize_snapshot(&coordinator)
        .failure
        .is_some_and(|message| message.contains("deadline")));
    assert!(!coordinator.managed_participant_is_active("vllm").unwrap());
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
}

#[test]
fn draining_shrink_can_be_cancelled_until_its_scheduler_acknowledges() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (_memory, coordinator, _backing, registration, receipt, _tail) =
        elastic_coordinator_with_busy_tail();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    let generation = coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();
    assert!(matches!(
        reserve_sequence(&coordinator, participant_id, "waiting"),
        Err(KvContractError::CapacityExhausted { .. })
    ));
    assert_eq!(resize_snapshot(&coordinator).unmet_demand_blocks, 2);

    assert_eq!(
        coordinator
            .cancel_managed_vllm_shrink("vllm", "a reservation needs the capacity")
            .unwrap(),
        Some(generation)
    );
    let cancelled = resize_snapshot(&coordinator);
    assert_eq!(cancelled.pending_generation, None);
    assert!(!cancelled.pending_shrink_cancellable);
    // The tail coming back answers the demand: nothing asks for growth.
    assert_eq!(cancelled.unmet_demand_blocks, 0);
    assert_eq!(
        coordinator
            .cancel_managed_vllm_shrink("vllm", "again")
            .unwrap(),
        None
    );
    let waiting = reserve_sequence(&coordinator, participant_id, "waiting").unwrap();
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 4, 0, 0));

    // Once the scheduler has acknowledged, its tail is gone and workers
    // may be unmapping it: the shrink can no longer be called off.
    release_sequence(&coordinator, participant_id, &waiting);
    coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();
    let retirement = poll_retirement(&coordinator, participant_id, &receipt);
    coordinator
        .ack_resize(
            participant_id,
            &resize_ack(&retirement, KvResizeActor::Scheduler),
        )
        .unwrap();
    assert!(!resize_snapshot(&coordinator).pending_shrink_cancellable);
    assert_eq!(
        coordinator
            .cancel_managed_vllm_shrink("vllm", "too late")
            .unwrap(),
        None
    );
    assert_eq!(
        resize_snapshot(&coordinator).pending_target_block_count,
        Some(2)
    );
}

#[test]
fn tail_returned_while_draining_comes_back_if_the_shrink_is_cancelled() {
    let (_memory, coordinator, _backing, registration, _receipt, tail) =
        elastic_coordinator_with_busy_tail();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    let generation = coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();

    // The tail sequence ends while its blocks drain. They join the
    // retiring tail; the blocks that stood in for them are free again.
    release_sequence(&coordinator, participant_id, &tail);
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 2);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 0, 4, 0));

    assert_eq!(
        coordinator
            .cancel_managed_vllm_shrink("vllm", "test")
            .unwrap(),
        Some(generation)
    );
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 4);
    assert_eq!(fill_until_exhausted(&coordinator, participant_id).0, 2);
}

#[test]
fn tail_lease_that_expires_while_draining_quarantines_blocks_inside_the_target() {
    let (_memory, coordinator, _backing, registration, receipt, tail) =
        elastic_coordinator_with_busy_tail();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();

    coordinator
        .state
        .lock()
        .leases
        .get_mut(&tail)
        .expect("tail lease")
        .expires_at = Instant::now();
    assert_eq!(coordinator.expire_stale(), 1);
    // The quarantine keeps two blocks' worth of capacity, counted on the
    // stand-ins below the boundary; the tail itself is still retiring.
    assert_eq!(pools.quarantined_blocks(ELASTIC_POOL), 2);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 0, 2, 2));

    finish_shrink(&coordinator, participant_id, &receipt);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 0, 0, 2));
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 0);
}

#[test]
fn growth_brings_a_displaced_lease_back_inside_the_pool() {
    let (_memory, coordinator, _backing, registration, receipt, tail) =
        elastic_coordinator_with_busy_tail();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();
    finish_shrink(&coordinator, participant_id, &receipt);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 2, 0, 0));

    // Regrowing maps blocks 2 and 3 again while the tail sequence still
    // holds them. Its stand-ins, blocks 0 and 1, become free.
    coordinator
        .request_managed_vllm_resize("vllm", 4, true)
        .unwrap();
    finish_grow(&coordinator, participant_id, &receipt);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 2, 2, 0));
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 2);

    release_sequence(&coordinator, participant_id, &tail);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 0, 4, 0));
    assert_eq!(fill_until_exhausted(&coordinator, participant_id).0, 2);
}
