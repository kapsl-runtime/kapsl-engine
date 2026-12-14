//! Metrics of a managed vLLM replica: reservation state, grants and live
//! KV gauges.

use crate::{reduced_kv_grant_notice, ManagedVllmExactPlanTemplate};
use kapsl_engine_core::runtime::kv::{ManagedVllmKvDeviceSnapshot, ProvisionalKvGrant};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// The backend label of the series this built-in server writes.
pub(crate) const VLLM_BACKEND: &str = "vllm";

const MANAGED_VLLM_RESERVATION_STATES: &[&str] =
    &["planned", "reserved", "active", "released", "rejected"];

struct ManagedVllmReservationMetricState {
    state: &'static str,
    reserved_at: Option<std::time::Instant>,
}

/// Refresh each replica's KV gauges from its coordinator snapshot. A replica
/// already retired keeps the zeros `mark_released` wrote, so a scrape does not
/// bring it back. A scrape that read "not retired" just before a shutdown can
/// still write once after the zeros, as the autoscaler's `metrics()` path can;
/// the next scrape reads the empty snapshot and zeroes it again.
pub(super) fn refresh_kv_gauges_of<'a>(
    replicas: impl IntoIterator<Item = (&'a str, bool, &'a ManagedVllmTelemetry)>,
    snapshot_of: impl Fn(&str) -> Vec<ManagedVllmKvDeviceSnapshot>,
) {
    for (participant_id, retired, telemetry) in replicas {
        if !retired {
            telemetry.refresh_live(&snapshot_of(participant_id));
        }
    }
}

pub(super) struct ManagedVllmTelemetry {
    pub(super) metrics: kapsl_monitor::metrics::KapslMetrics,
    pub(super) model: String,
    pub(super) replica: String,
    devices: Vec<String>,
    reservation: Mutex<ManagedVllmReservationMetricState>,
    effective_target_concurrency: AtomicU64,
}

impl ManagedVllmTelemetry {
    pub(super) fn new(
        metrics: kapsl_monitor::metrics::KapslMetrics,
        model: String,
        replica_id: u32,
        device_ids: &[usize],
        initial_target_concurrency: usize,
    ) -> Arc<Self> {
        let telemetry = Arc::new(Self {
            metrics,
            model,
            replica: replica_id.to_string(),
            devices: device_ids.iter().map(ToString::to_string).collect(),
            reservation: Mutex::new(ManagedVllmReservationMetricState {
                state: "planned",
                reserved_at: None,
            }),
            effective_target_concurrency: AtomicU64::new(
                u64::try_from(initial_target_concurrency.max(1)).unwrap_or(u64::MAX),
            ),
        });
        telemetry.set_reservation_state("planned", None);
        telemetry
    }

    fn replica_labels(&self) -> [&str; 3] {
        [VLLM_BACKEND, &self.model, &self.replica]
    }

    fn set_reservation_state(&self, state: &'static str, reserved_at: Option<std::time::Instant>) {
        debug_assert!(MANAGED_VLLM_RESERVATION_STATES.contains(&state));
        for &candidate in MANAGED_VLLM_RESERVATION_STATES {
            self.metrics
                .managed_backend
                .provisional_reservation_state
                .with_label_values(&[
                    VLLM_BACKEND,
                    self.model.as_str(),
                    self.replica.as_str(),
                    candidate,
                ])
                .set(i64::from(candidate == state));
        }
        let mut current = self.reservation.lock();
        current.state = state;
        current.reserved_at = reserved_at;
        drop(current);
        self.refresh_reservation_age();
    }

    fn refresh_reservation_age(&self) {
        let age = self
            .reservation
            .lock()
            .reserved_at
            .map_or(0.0, |started| started.elapsed().as_secs_f64());
        self.metrics
            .managed_backend
            .provisional_reservation_age_seconds
            .with_label_values(&self.replica_labels())
            .set(age);
    }

    pub(super) fn observe_grant(
        &self,
        plan: &ManagedVllmExactPlanTemplate,
        grant: &ProvisionalKvGrant,
    ) {
        for device in &self.devices {
            let labels = &[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                device.as_str(),
            ];
            self.metrics
                .managed_backend
                .kv_requested_bytes
                .with_label_values(labels)
                .set(metric_i64(plan.requested_bytes_per_rank));
            self.metrics
                .managed_backend
                .kv_granted_bytes
                .with_label_values(labels)
                .set(metric_i64(
                    grant
                        .selected_candidate
                        .block_count
                        .saturating_mul(grant.selected_candidate.bytes_per_block),
                ));
            self.metrics
                .managed_backend
                .kv_minimum_bytes
                .with_label_values(labels)
                .set(metric_i64(plan.minimum_bytes_per_rank));
        }
        self.metrics
            .managed_backend
            .effective_target_concurrency
            .with_label_values(&self.replica_labels())
            .set(metric_i64(
                grant.selected_candidate.effective_target_concurrency,
            ));
        self.effective_target_concurrency.store(
            grant.selected_candidate.effective_target_concurrency,
            Ordering::Release,
        );
        if grant.selected_candidate_index != 0 {
            self.metrics
                .managed_backend
                .planning_reductions_total
                .with_label_values(&[
                    VLLM_BACKEND,
                    self.model.as_str(),
                    self.replica.as_str(),
                    "authority_cap",
                ])
                .inc();
        }
        if grant.selected_candidate.effective_target_concurrency < plan.target_concurrency {
            self.metrics
                .managed_backend
                .planning_reductions_total
                .with_label_values(&[
                    VLLM_BACKEND,
                    self.model.as_str(),
                    self.replica.as_str(),
                    "concurrency",
                ])
                .inc();
            log::warn!(
                "{}",
                reduced_kv_grant_notice(
                    &self.model,
                    plan.target_concurrency,
                    grant.selected_candidate.effective_target_concurrency,
                    grant
                        .selected_candidate
                        .block_count
                        .saturating_mul(grant.selected_candidate.bytes_per_block),
                    plan.requested_bytes_per_rank,
                )
            );
        }
        self.set_reservation_state("reserved", Some(std::time::Instant::now()));
    }

    pub(super) fn planning_rejected(&self, reason: &'static str) {
        self.metrics
            .managed_backend
            .planning_rejections_total
            .with_label_values(&[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                reason,
            ])
            .inc();
        self.set_reservation_state("rejected", None);
    }

    pub(super) fn set_generation(&self, generation: u64) {
        self.metrics
            .managed_backend
            .restart_generation
            .with_label_values(&self.replica_labels())
            .set(metric_i64(generation));
    }

    pub(super) fn target_concurrency(&self) -> usize {
        metric_usize(
            self.effective_target_concurrency
                .load(Ordering::Acquire)
                .max(1),
        )
    }

    pub(super) fn mark_active(&self) {
        self.set_reservation_state("active", None);
    }

    pub(super) fn mark_released(&self) {
        self.set_reservation_state("released", None);
        for device in &self.devices {
            let labels = &[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                device.as_str(),
            ];
            self.metrics
                .managed_backend
                .kv_backing_bytes
                .with_label_values(labels)
                .set(0);
            self.metrics
                .managed_backend
                .kv_logical_leased_bytes
                .with_label_values(labels)
                .set(0);
            self.metrics
                .managed_backend
                .kv_blocks_total
                .with_label_values(labels)
                .set(0);
            self.metrics
                .managed_backend
                .kv_blocks_allocated
                .with_label_values(labels)
                .set(0);
            self.metrics
                .managed_backend
                .kv_blocks_active
                .with_label_values(labels)
                .set(0);
            self.metrics
                .managed_backend
                .kv_blocks_idle
                .with_label_values(labels)
                .set(0);
            self.metrics
                .managed_backend
                .kv_quarantine_bytes
                .with_label_values(labels)
                .set(0);
        }
    }

    pub(super) fn refresh_live(&self, snapshots: &[ManagedVllmKvDeviceSnapshot]) {
        self.refresh_reservation_age();
        let by_device = snapshots
            .iter()
            .map(|snapshot| (snapshot.device_id.to_string(), snapshot))
            .collect::<HashMap<_, _>>();
        for device in &self.devices {
            let labels = &[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                device.as_str(),
            ];
            let snapshot = by_device.get(device).copied();
            self.metrics
                .managed_backend
                .kv_backing_bytes
                .with_label_values(labels)
                .set(metric_i64(snapshot.map_or(0, |row| row.backing_bytes)));
            self.metrics
                .managed_backend
                .kv_logical_leased_bytes
                .with_label_values(labels)
                .set(metric_i64(
                    snapshot.map_or(0, |row| row.logical_leased_bytes),
                ));
            self.metrics
                .managed_backend
                .kv_blocks_total
                .with_label_values(labels)
                .set(metric_i64(snapshot.map_or(0, |row| row.total_blocks)));
            self.metrics
                .managed_backend
                .kv_blocks_allocated
                .with_label_values(labels)
                .set(metric_i64(snapshot.map_or(0, |row| row.allocated_blocks)));
            self.metrics
                .managed_backend
                .kv_blocks_active
                .with_label_values(labels)
                .set(metric_i64(snapshot.map_or(0, |row| row.active_blocks)));
            self.metrics
                .managed_backend
                .kv_blocks_idle
                .with_label_values(labels)
                .set(metric_i64(snapshot.map_or(0, |row| row.idle_blocks)));
            self.metrics
                .managed_backend
                .kv_quarantine_bytes
                .with_label_values(labels)
                .set(metric_i64(snapshot.map_or(0, |row| row.quarantine_bytes)));
        }
    }
}

fn metric_i64(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

pub(super) fn metric_usize(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}
