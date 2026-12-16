//! Trimming an idle KV pool, and the KV gauges a scrape shows.

use crate::{kv_trim_candidate, refresh_kv_gauges_of, ManagedVllmTelemetry};
use kapsl_engine_core::runtime::kv::{ManagedVllmKvDeviceSnapshot, ManagedVllmKvResizeSnapshot};
use std::sync::Arc;
use std::time::Duration;

fn kv_snapshot(backing_bytes: u64) -> ManagedVllmKvDeviceSnapshot {
    ManagedVllmKvDeviceSnapshot {
        device_id: 0,
        total_blocks: 320,
        allocated_blocks: backing_bytes / 196_608,
        backing_bytes,
        participant_active: true,
        ..Default::default()
    }
}

fn resize_shape(minimum: u64, current: u64, alignment: u64) -> ManagedVllmKvResizeSnapshot {
    ManagedVllmKvResizeSnapshot {
        minimum_block_count: minimum,
        current_block_count: current,
        maximum_block_count: 320,
        resize_alignment_blocks: alignment,
        ..Default::default()
    }
}

#[test]
fn an_idle_pool_is_trimmed_to_its_aligned_floor() {
    // 100 blocks mapped at 196 608 bytes each; floor 30, alignment 16.
    let devices = [kv_snapshot(100 * 196_608)];
    let candidate =
        kv_trim_candidate("p", &resize_shape(30, 100, 16), &devices).expect("trimmable");
    assert_eq!(candidate.target_block_count, 32);
    assert_eq!(candidate.alignment_blocks, 16);
    assert_eq!(candidate.grew_ago, None);
    assert_eq!(
        candidate.bytes,
        [(
            kapsl_engine_core::runtime::memory::MemoryDomain::Cuda { device_id: 0 },
            68 * 196_608
        )]
    );
}

#[test]
fn a_pool_in_use_resizing_or_at_its_floor_is_not_trimmed() {
    let shape = resize_shape(30, 100, 16);
    let busy = [ManagedVllmKvDeviceSnapshot {
        active_sequences: 1,
        ..kv_snapshot(100 * 196_608)
    }];
    assert!(kv_trim_candidate("p", &shape, &busy).is_none());

    let idle = [kv_snapshot(100 * 196_608)];
    let resizing = ManagedVllmKvResizeSnapshot {
        pending_generation: Some(4),
        ..shape.clone()
    };
    assert!(kv_trim_candidate("p", &resizing, &idle).is_none());
    // 32 mapped is already the aligned floor.
    assert!(kv_trim_candidate("p", &resize_shape(30, 32, 16), &idle).is_none());
    assert!(kv_trim_candidate("p", &shape, &[]).is_none());
}

#[test]
fn a_trim_candidate_says_when_its_pool_last_grew() {
    let grew = ManagedVllmKvResizeSnapshot {
        since_last_growth: Some(Duration::from_secs(2)),
        ..resize_shape(30, 100, 16)
    };
    let candidate =
        kv_trim_candidate("p", &grew, &[kv_snapshot(100 * 196_608)]).expect("trimmable");
    assert_eq!(candidate.grew_ago, Some(Duration::from_secs(2)));
}

fn backing_gauge(metrics: &kapsl_monitor::metrics::KapslMetrics) -> i64 {
    metrics
        .managed_backend
        .kv_backing_bytes
        .with_label_values(&["vllm", "m", "0", "0"])
        .get()
}

#[test]
fn a_scrape_shows_a_resize_without_waiting_for_the_autoscaler() {
    let registry = Arc::new(prometheus::Registry::new());
    let metrics = kapsl_monitor::metrics::KapslMetrics::new(&registry);
    let telemetry = ManagedVllmTelemetry::new(metrics.clone(), "m".to_string(), 0, &[0], 1);
    telemetry.refresh_live(&[kv_snapshot(18_874_368)]);
    assert_eq!(backing_gauge(&metrics), 18_874_368);

    // The coordinator completes a growth. Nothing asks the replica for its
    // metrics, so the gauge still shows the old size.
    let coordinator = std::cell::Cell::new(31_457_280_u64);
    assert_eq!(backing_gauge(&metrics), 18_874_368);

    // A scrape brings it up to date, and brings the shrink in as well.
    let live = [("p0", false, &*telemetry)];
    refresh_kv_gauges_of(live, |_| vec![kv_snapshot(coordinator.get())]);
    assert_eq!(backing_gauge(&metrics), 31_457_280);
    coordinator.set(18_874_368);
    refresh_kv_gauges_of(live, |_| vec![kv_snapshot(coordinator.get())]);
    assert_eq!(backing_gauge(&metrics), 18_874_368);
}

#[test]
fn a_scrape_leaves_a_released_replica_at_zero() {
    let registry = Arc::new(prometheus::Registry::new());
    let metrics = kapsl_monitor::metrics::KapslMetrics::new(&registry);
    let telemetry = ManagedVllmTelemetry::new(metrics.clone(), "m".to_string(), 0, &[0], 1);
    telemetry.refresh_live(&[kv_snapshot(18_874_368)]);
    telemetry.mark_released();
    assert_eq!(backing_gauge(&metrics), 0);

    // Even a coordinator that still reports the old size cannot bring a
    // retired replica back.
    refresh_kv_gauges_of([("p0", true, &*telemetry)], |_| {
        vec![kv_snapshot(18_874_368)]
    });
    assert_eq!(backing_gauge(&metrics), 0);
}

#[test]
fn a_scrape_asks_the_coordinator_about_each_replica_by_its_own_participant() {
    let registry = Arc::new(prometheus::Registry::new());
    let metrics = kapsl_monitor::metrics::KapslMetrics::new(&registry);
    let first = ManagedVllmTelemetry::new(metrics.clone(), "m".to_string(), 0, &[0], 1);
    let second = ManagedVllmTelemetry::new(metrics.clone(), "m".to_string(), 1, &[0], 1);
    refresh_kv_gauges_of([("p0", false, &*first), ("p1", false, &*second)], |id| {
        vec![kv_snapshot(if id == "p0" {
            31_457_280
        } else {
            18_874_368
        })]
    });
    let gauge = |replica: &str| {
        metrics
            .managed_backend
            .kv_backing_bytes
            .with_label_values(&["vllm", "m", replica, "0"])
            .get()
    };
    assert_eq!((gauge("0"), gauge("1")), (31_457_280, 18_874_368));
}
