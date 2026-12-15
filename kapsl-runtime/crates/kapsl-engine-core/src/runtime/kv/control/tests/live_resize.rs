//! Live resize of an elastic pool: the order of the stages, renumbered
//! worker handles, and when a shrink or a growth is admitted.

use crate::runtime::kv::control::densify_worker_resize_handle_indices;
use crate::runtime::kv::control::tests::{
    elastic_coordinator, kv_snapshot_bytes, reservation, resize_ack, resize_poll,
};
#[cfg(unix)]
use kapsl_kv_abi::{KvControlRequest, KvControlResponse};
use kapsl_kv_abi::{
    KvPoolResizeOperation, KvPoolResizeStage, KvResizeActor, KvShard, KvVmmSegmentDescriptor,
};
use std::sync::atomic::Ordering;

#[test]
fn worker_resize_response_renumbers_rank_local_handles_densely() {
    let operation = |binding_id: &str, handle_index: u32| KvPoolResizeOperation {
        participant_epoch: 1,
        resize_generation: 2,
        binding_id: binding_id.to_string(),
        stage: KvPoolResizeStage::MapWorkers,
        from_block_count: 4,
        target_block_count: 8,
        bytes_per_block: 4096,
        allocation_granularity_bytes: 8192,
        stripe_count: None,
        segments: vec![KvVmmSegmentDescriptor {
            segment_id: format!("{binding_id}-grow"),
            offset_bytes: 4 * 4096,
            length_bytes: 4 * 4096,
            handle_index,
            stripe: 0,
        }],
    };
    let mut operations = vec![operation("rank-1", 7), operation("rank-3", 19)];

    densify_worker_resize_handle_indices(&mut operations).unwrap();

    assert_eq!(operations[0].segments[0].handle_index, 0);
    assert_eq!(operations[1].segments[0].handle_index, 1);
    operations
        .iter()
        .for_each(|operation| operation.validate().unwrap());
}

#[test]
fn live_resize_orders_grow_and_shrink_and_releases_to_certified_minimum() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (memory, coordinator, backing, registration, receipt) = elastic_coordinator();
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
    let initial = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .expect("elastic snapshot");
    assert_eq!(initial.minimum_block_count, 2);
    assert_eq!(initial.current_block_count, 4);
    assert_eq!(initial.maximum_block_count, 8);
    #[cfg(unix)]
    {
        let handles = coordinator
            .response_vmm_handles(
                &KvControlRequest::Register {
                    registration: registration.clone(),
                },
                &KvControlResponse::Registered {
                    receipt: receipt.clone(),
                },
            )
            .unwrap();
        assert_eq!(handles.len(), 2);
    }

    let grow_generation = coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .unwrap();
    let worker = KvResizeActor::Worker {
        shard: KvShard::default(),
    };
    let worker_grow = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, worker, 0),
        )
        .unwrap();
    assert!(worker_grow.pending);
    assert_eq!(worker_grow.operations.len(), 1);
    let worker_grow = &worker_grow.operations[0];
    assert_eq!(worker_grow.stage, KvPoolResizeStage::MapWorkers);
    assert_eq!(worker_grow.target_block_count, 8);
    assert_eq!(worker_grow.resize_generation, grow_generation);
    #[cfg(unix)]
    {
        let handles = coordinator
            .response_vmm_handles(
                &KvControlRequest::ResizePoll {
                    participant_id: registration.participant_id.clone(),
                    request: resize_poll(&receipt, worker, 0),
                },
                &KvControlResponse::Resize {
                    pending: true,
                    operations: vec![worker_grow.clone()],
                },
            )
            .unwrap();
        assert_eq!(handles.len(), 1);
    }

    // Neither the wrong actor nor an inexact applied count may advance the
    // transaction after physical pages have been mapped.
    assert!(coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(worker_grow, KvResizeActor::Scheduler),
        )
        .is_err());
    let mut wrong_count = resize_ack(worker_grow, worker);
    wrong_count.applied_block_count -= 1;
    assert!(coordinator
        .ack_resize(&registration.participant_id, &wrong_count)
        .is_err());
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(worker_grow, worker),
        )
        .unwrap();

    let scheduler_grow = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, KvResizeActor::Scheduler, 0),
        )
        .unwrap();
    assert_eq!(scheduler_grow.operations.len(), 1);
    assert_eq!(
        scheduler_grow.operations[0].stage,
        KvPoolResizeStage::ActivateScheduler
    );
    assert!(scheduler_grow.operations[0].segments.is_empty());
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(&scheduler_grow.operations[0], KvResizeActor::Scheduler),
        )
        .unwrap();
    assert_eq!(kv_snapshot_bytes(&memory), (8 * 4096, 8 * 4096));
    assert_eq!(
        coordinator
            .managed_vllm_resize_snapshot("vllm")
            .unwrap()
            .unwrap()
            .current_block_count,
        8
    );

    // Six blocks is VMM-aligned but lies inside the single 4->8 growth
    // allocation. The coordinator resolves it to the preceding committed
    // boundary before asking the scheduler to retire blocks.
    let shrink_generation = coordinator
        .request_managed_vllm_resize("vllm", 6, false)
        .unwrap();
    let pending = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert_eq!(pending.pending_target_block_count, Some(4));
    let scheduler_shrink = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, KvResizeActor::Scheduler, grow_generation),
        )
        .unwrap();
    assert_eq!(scheduler_shrink.operations.len(), 1);
    assert_eq!(
        scheduler_shrink.operations[0].stage,
        KvPoolResizeStage::RetireScheduler
    );
    assert_eq!(scheduler_shrink.operations[0].target_block_count, 4);
    assert_eq!(
        scheduler_shrink.operations[0].resize_generation,
        shrink_generation
    );
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(&scheduler_shrink.operations[0], KvResizeActor::Scheduler),
        )
        .unwrap();
    let worker_shrink = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, worker, grow_generation),
        )
        .unwrap();
    assert_eq!(worker_shrink.operations.len(), 1);
    assert_eq!(
        worker_shrink.operations[0].stage,
        KvPoolResizeStage::UnmapWorkers
    );
    assert_eq!(
        worker_shrink.operations[0].segments[0].offset_bytes,
        4 * 4096
    );
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(&worker_shrink.operations[0], worker),
        )
        .unwrap();
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
    assert_eq!(backing.released_to_blocks.load(Ordering::Acquire), 4);

    let minimum_generation = coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .unwrap();
    let scheduler_minimum = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, KvResizeActor::Scheduler, shrink_generation),
        )
        .unwrap();
    assert_eq!(
        scheduler_minimum.operations[0].resize_generation,
        minimum_generation
    );
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(&scheduler_minimum.operations[0], KvResizeActor::Scheduler),
        )
        .unwrap();
    let worker_minimum = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, worker, shrink_generation),
        )
        .unwrap();
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(&worker_minimum.operations[0], worker),
        )
        .unwrap();

    let final_snapshot = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert_eq!(final_snapshot.current_block_count, 2);
    assert_eq!(final_snapshot.minimum_block_count, 2);
    assert_eq!(backing.released_to_blocks.load(Ordering::Acquire), 2);
    assert_eq!(kv_snapshot_bytes(&memory), (2 * 4096, 2 * 4096));
}

#[test]
fn live_resize_shrink_waits_for_a_moment_without_leases() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (_memory, coordinator, backing, registration, _receipt) = elastic_coordinator();
    let lease = coordinator
        .reserve(&registration.participant_id, &reservation(None))
        .unwrap();

    // vLLM chose the blocks for this sequence itself and may have taken
    // them from the tail, so the coordinator cannot retire it yet. The
    // refusal is an ordinary deferral: nothing is fenced or released.
    let error = coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .expect_err("a shrink under a running sequence must be deferred");
    assert!(error.contains("resize was not admitted"), "{error}");
    assert!(error.contains("1 active sequence lease"), "{error}");
    let deferred = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert_eq!(deferred.pending_generation, None);
    assert_eq!(deferred.failure, None);
    assert_eq!(deferred.current_block_count, 4);
    assert!(coordinator.managed_participant_is_active("vllm").unwrap());
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    assert_eq!(backing.released_to_blocks.load(Ordering::Acquire), 0);

    coordinator
        .release(&registration.participant_id, &lease.lease_id, None)
        .unwrap();
    coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .unwrap();
    let admitted = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert_eq!(admitted.pending_target_block_count, Some(2));
}

#[test]
fn live_resize_growth_is_admitted_while_sequences_run() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (_memory, coordinator, _backing, registration, _receipt) = elastic_coordinator();
    coordinator
        .reserve(&registration.participant_id, &reservation(None))
        .unwrap();

    // Growth only adds blocks behind the mapped tail.
    coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .unwrap();
}
