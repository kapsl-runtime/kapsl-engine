//! Prometheus exporters fed by the monitor: the co-tenancy KV ceiling
//! and the memory authority's snapshot.

use crate::runtime::memory::{CeilingSample, MemorySnapshot};
use std::collections::HashMap;

/// Prometheus gauges and transition logs for the co-tenancy KV ceiling, fed
/// with the `CeilingSample`s returned by `refresh_ceilings` each monitor tick.
/// Without this the shrink-fast/recover-slow behavior is invisible from outside
/// the process: an operator sees throughput drop (or the autoscaler hold back)
/// with nothing to correlate it against. Only constructed when the co-tenancy
/// guard is enabled, so the default configuration exports no new series.
pub(crate) struct CotenancyCeilingExporter {
    /// Smoothed live ceiling — the value that actually drives per-engine caps.
    ceiling_bytes: prometheus::IntGaugeVec,
    /// Instantaneous target; the smoothed gauge lags it during recovery, and
    /// that visible gap is the grow-slow hysteresis.
    ceiling_target_bytes: prometheus::IntGaugeVec,
    foreign_vram_bytes: prometheus::IntGaugeVec,
    squeeze_active: prometheus::IntGaugeVec,
    /// Last squeeze state per device, so the squeeze/recover log lines fire on
    /// transitions only — a steady trainer produces one WARN, not one per tick.
    squeezed_devices: HashMap<usize, bool>,
}

impl CotenancyCeilingExporter {
    pub(crate) fn new(registry: &prometheus::Registry) -> Self {
        let ceiling_bytes = prometheus::IntGaugeVec::new(
            prometheus::Opts::new(
                "kapsl_cotenancy_kv_ceiling_bytes",
                "Live smoothed foreign-aware KV ceiling per device (bytes); drives per-engine \
                 KV caps. Shrinks immediately under a co-tenant, recovers a quarter of the \
                 remaining gap per tick.",
            ),
            &["device"],
        )
        .unwrap();
        let ceiling_target_bytes = prometheus::IntGaugeVec::new(
            prometheus::Opts::new(
                "kapsl_cotenancy_kv_ceiling_target_bytes",
                "Instantaneous foreign-aware KV ceiling per device (bytes): declared budget \
                 minus co-tenant VRAM minus safety reserve. The smoothed ceiling lags this \
                 while recovering.",
            ),
            &["device"],
        )
        .unwrap();
        let foreign_vram_bytes = prometheus::IntGaugeVec::new(
            prometheus::Opts::new(
                "kapsl_cotenancy_foreign_vram_bytes",
                "VRAM held by co-tenant (non-kapsl) compute processes per device (bytes).",
            ),
            &["device"],
        )
        .unwrap();
        let squeeze_active = prometheus::IntGaugeVec::new(
            prometheus::Opts::new(
                "kapsl_cotenancy_squeeze_active",
                "1 while a co-tenant is squeezing this device's KV ceiling (queue-depth \
                 scale-ups suppressed), else 0.",
            ),
            &["device"],
        )
        .unwrap();
        registry
            .register(Box::new(ceiling_bytes.clone()))
            .expect("Failed to register kapsl_cotenancy_kv_ceiling_bytes");
        registry
            .register(Box::new(ceiling_target_bytes.clone()))
            .expect("Failed to register kapsl_cotenancy_kv_ceiling_target_bytes");
        registry
            .register(Box::new(foreign_vram_bytes.clone()))
            .expect("Failed to register kapsl_cotenancy_foreign_vram_bytes");
        registry
            .register(Box::new(squeeze_active.clone()))
            .expect("Failed to register kapsl_cotenancy_squeeze_active");
        Self {
            ceiling_bytes,
            ceiling_target_bytes,
            foreign_vram_bytes,
            squeeze_active,
            squeezed_devices: HashMap::new(),
        }
    }

    pub(crate) fn observe(&mut self, samples: &[CeilingSample]) {
        for sample in samples {
            let device = sample.device_id.to_string();
            self.ceiling_bytes
                .with_label_values(&[device.as_str()])
                .set(sample.smoothed_bytes as i64);
            self.ceiling_target_bytes
                .with_label_values(&[device.as_str()])
                .set(sample.target_bytes as i64);
            self.foreign_vram_bytes
                .with_label_values(&[device.as_str()])
                .set(sample.foreign_bytes as i64);
            self.squeeze_active
                .with_label_values(&[device.as_str()])
                .set(sample.squeezed as i64);

            // Every ceiling step at debug so the shrink-fast/recover-slow ramp
            // can be traced tick-by-tick; the operator-facing lines below fire
            // only on squeeze transitions.
            if sample.smoothed_bytes != sample.previous_bytes {
                log::debug!(
                    "co-tenancy guard: device {} KV ceiling {}B -> {}B (target {}B, foreign {}B)",
                    sample.device_id,
                    sample.previous_bytes,
                    sample.smoothed_bytes,
                    sample.target_bytes,
                    sample.foreign_bytes,
                );
            }

            let was_squeezed = self
                .squeezed_devices
                .insert(sample.device_id, sample.squeezed)
                .unwrap_or(false);
            if sample.squeezed && !was_squeezed {
                log::warn!(
                    "co-tenancy guard: device {} KV ceiling squeezed to {}B by {}B of foreign \
                     VRAM (instantaneous target {}B); admission is backing off and queue-depth \
                     scale-ups are suppressed",
                    sample.device_id,
                    sample.smoothed_bytes,
                    sample.foreign_bytes,
                    sample.target_bytes,
                );
            } else if !sample.squeezed && was_squeezed {
                log::info!(
                    "co-tenancy guard: device {} KV ceiling recovered to {}B (target {}B); \
                     scale-up suppression released",
                    sample.device_id,
                    sample.smoothed_bytes,
                    sample.target_bytes,
                );
            }
        }
    }
}

/// One normalized metric family for the authority snapshot. Every series uses
/// the same domain/model/replica/class/state labels, so host, CUDA, and provider
/// memory can be compared without backend-specific joins.
pub(crate) struct MemorySnapshotExporter {
    bytes: prometheus::IntGaugeVec,
}

impl MemorySnapshotExporter {
    pub(crate) fn new(registry: &prometheus::Registry) -> Self {
        let bytes = prometheus::IntGaugeVec::new(
            prometheus::Opts::new(
                "kapsl_memory_authority_bytes",
                "Unified memory authority bytes by domain, model, replica, allocation class, and accounting state.",
            ),
            &["domain", "model", "replica", "class", "state"],
        )
        .expect("valid memory authority metric labels");
        registry
            .register(Box::new(bytes.clone()))
            .expect("Failed to register kapsl_memory_authority_bytes");
        Self { bytes }
    }

    pub(crate) fn observe(&self, snapshot: &MemorySnapshot) {
        self.bytes.reset();
        let set =
            |domain: &str, model: &str, replica: &str, class: &str, state: &str, bytes: usize| {
                self.bytes
                    .with_label_values(&[domain, model, replica, class, state])
                    .set(i64::try_from(bytes).unwrap_or(i64::MAX));
            };
        for row in &snapshot.rows {
            let domain = row.domain.to_string();
            let model = row.owner.model_id.to_string();
            let replica = row.owner.replica_id.to_string();
            let class = row.class.to_string();
            for (state, bytes) in [
                ("planned", row.planned_bytes),
                ("reserved", row.reserved_bytes),
                ("committed", row.committed_bytes),
                ("observed", row.observed_bytes),
            ] {
                set(&domain, &model, &replica, &class, state, bytes);
            }
        }
        for domain in &snapshot.domains {
            let label = domain.domain.to_string();
            for (state, bytes) in [
                ("planned", domain.planned_bytes),
                ("reserved", domain.reserved_bytes),
                ("committed", domain.committed_bytes),
                ("observed", domain.observed_bytes),
                ("budget", domain.budget_bytes),
                ("available", domain.available_bytes),
            ] {
                set(&label, "all", "all", "all", state, bytes);
            }
        }
    }
}
