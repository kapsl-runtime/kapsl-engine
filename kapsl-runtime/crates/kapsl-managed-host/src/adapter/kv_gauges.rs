//! The KV pool of a pack replica's backend, as Prometheus gauges.
//!
//! The engine's KV control plane knows the pool a backend registered: its
//! bytes and its blocks on each device. A scrape publishes them as the
//! `kapsl_managed_backend_kv_*` series of the pack's backend, so the pool of
//! any backend pack reads the same way. What only a backend's own planner
//! knows (the bytes it asked for, its reservation) has no series here.

use kapsl_engine_core::runtime::kv::ManagedVllmKvDeviceSnapshot;
use kapsl_monitor::metrics::KapslMetrics;
use parking_lot::Mutex;
use std::collections::BTreeSet;

/// The pool gauges of `$metrics`, in the order [`KvGauges::set`] writes
/// them.
macro_rules! pool_gauges {
    ($metrics:expr) => {
        [
            &$metrics.kv_backing_bytes,
            &$metrics.kv_logical_leased_bytes,
            &$metrics.kv_blocks_total,
            &$metrics.kv_blocks_allocated,
            &$metrics.kv_blocks_active,
            &$metrics.kv_blocks_idle,
            &$metrics.kv_quarantine_bytes,
        ]
    };
}

/// The KV gauges of one replica.
pub(crate) struct KvGauges {
    metrics: KapslMetrics,
    backend: String,
    model: String,
    replica: String,
    /// The devices that have series. `None` once the replica is gone: its
    /// series are taken away and never written again.
    devices: Mutex<Option<BTreeSet<String>>>,
}

impl KvGauges {
    /// The gauges of replica `replica_id` of `model`, served by `backend`.
    pub(crate) fn new(metrics: KapslMetrics, backend: &str, model: &str, replica_id: u32) -> Self {
        Self {
            metrics,
            backend: backend.to_string(),
            model: model.to_string(),
            replica: replica_id.to_string(),
            devices: Mutex::new(Some(BTreeSet::new())),
        }
    }

    /// Publish the pool as the control plane shows it. A device the pool no
    /// longer has reads zero.
    pub(crate) fn publish(&self, snapshots: &[ManagedVllmKvDeviceSnapshot]) {
        let mut devices = self.devices.lock();
        let Some(devices) = devices.as_mut() else {
            return;
        };
        let mut shown = BTreeSet::new();
        for snapshot in snapshots {
            let device = snapshot.device_id.to_string();
            self.set(&device, Some(snapshot));
            shown.insert(device);
        }
        for device in devices.difference(&shown) {
            self.set(device, None);
        }
        devices.extend(shown);
    }

    /// Take the replica's series away: its backend is gone.
    pub(crate) fn clear(&self) {
        let Some(devices) = self.devices.lock().take() else {
            return;
        };
        for device in &devices {
            let labels = self.labels(device);
            for gauge in pool_gauges!(self.metrics.managed_backend) {
                // A series that was never written is not there to remove.
                let _ = gauge.remove_label_values(&labels);
            }
        }
    }

    fn labels<'a>(&'a self, device: &'a str) -> [&'a str; 4] {
        [&self.backend, &self.model, &self.replica, device]
    }

    fn set(&self, device: &str, snapshot: Option<&ManagedVllmKvDeviceSnapshot>) {
        let values = snapshot.map_or([0; 7], |pool| {
            [
                pool.backing_bytes,
                pool.logical_leased_bytes,
                pool.total_blocks,
                pool.allocated_blocks,
                pool.active_blocks,
                pool.idle_blocks,
                pool.quarantine_bytes,
            ]
        });
        let labels = self.labels(device);
        let gauges = pool_gauges!(self.metrics.managed_backend);
        for (gauge, value) in gauges.into_iter().zip(values) {
            gauge
                .with_label_values(&labels)
                .set(i64::try_from(value).unwrap_or(i64::MAX));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prometheus::{Encoder, Registry, TextEncoder};
    use std::sync::Arc;

    fn pool(device_id: u32, backing_bytes: u64, active_blocks: u64) -> ManagedVllmKvDeviceSnapshot {
        ManagedVllmKvDeviceSnapshot {
            device_id,
            total_blocks: 64,
            allocated_blocks: 32,
            active_blocks,
            idle_blocks: 32 - active_blocks,
            backing_bytes,
            logical_leased_bytes: active_blocks * 1024,
            ..ManagedVllmKvDeviceSnapshot::default()
        }
    }

    fn scrape(registry: &Registry) -> String {
        let mut text = Vec::new();
        TextEncoder::new()
            .encode(&registry.gather(), &mut text)
            .unwrap();
        String::from_utf8(text).unwrap()
    }

    #[test]
    fn a_replicas_pool_is_published_under_its_packs_backend() {
        let registry = Arc::new(Registry::new());
        let gauges = KvGauges::new(KapslMetrics::new(&registry), "fake-managed", "demo", 2);

        gauges.publish(&[pool(0, 4096, 3), pool(1, 8192, 0)]);
        let text = scrape(&registry);
        let series = |name: &str, device: u32, value: u64| {
            format!(
                "kapsl_managed_backend_{name}{{backend=\"fake-managed\",device=\"{device}\",model=\"demo\",replica=\"2\"}} {value}"
            )
        };
        for expected in [
            series("kv_backing_bytes", 0, 4096),
            series("kv_logical_leased_bytes", 0, 3 * 1024),
            series("kv_blocks_total", 0, 64),
            series("kv_blocks_allocated", 0, 32),
            series("kv_blocks_active", 0, 3),
            series("kv_blocks_idle", 0, 29),
            series("kv_quarantine_bytes", 0, 0),
            series("kv_backing_bytes", 1, 8192),
        ] {
            assert!(text.contains(&expected), "{expected}\n{text}");
        }
        // The 0.3.2 names are for the backend called `vllm` only.
        assert!(
            !text.contains("kapsl_managed_vllm_kv_backing_bytes{"),
            "{text}"
        );

        // A device the pool no longer has reads zero, and the others follow
        // the control plane.
        gauges.publish(&[pool(0, 2048, 1)]);
        let text = scrape(&registry);
        assert!(
            text.contains(&series("kv_backing_bytes", 0, 2048)),
            "{text}"
        );
        assert!(text.contains(&series("kv_backing_bytes", 1, 0)), "{text}");
        assert!(text.contains(&series("kv_blocks_total", 1, 0)), "{text}");
    }

    #[test]
    fn a_replica_that_is_gone_leaves_no_series() {
        let registry = Arc::new(Registry::new());
        let metrics = KapslMetrics::new(&registry);
        let gone = KvGauges::new(metrics.clone(), "fake-managed", "demo", 0);
        let stays = KvGauges::new(metrics, "fake-managed", "demo", 1);
        gone.publish(&[pool(0, 4096, 3)]);
        stays.publish(&[pool(0, 1024, 0)]);

        gone.clear();
        let text = scrape(&registry);
        assert!(!text.contains("replica=\"0\""), "{text}");
        assert!(text.contains("replica=\"1\""), "{text}");

        // A scrape that was already on its way does not bring them back.
        gone.publish(&[pool(0, 4096, 3)]);
        gone.clear();
        assert!(!scrape(&registry).contains("replica=\"0\""));
    }
}
