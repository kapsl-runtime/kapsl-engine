//! The series of one pack replica, as `kapsl_managed_backend_*` series of
//! the pack's backend, so that every backend pack reads the same way.
//!
//! The engine's KV control plane knows the pool a backend registered and
//! the grant it registered with: a scrape publishes both, for each device
//! of the pool. The replica counts the adapters it started, the requests it
//! relayed to them and the requests whose callers stopped waiting, and times
//! the steps of each request (issue #576).

use kapsl_engine_core::runtime::kv::{ManagedKvDeviceSnapshot, ManagedKvGrantSnapshot};
use kapsl_managed_abi::Input;
use kapsl_monitor::metrics::KapslMetrics;
use parking_lot::Mutex;
use std::collections::BTreeSet;
use std::time::Duration;

/// How a request reaches the adapter: as tensors, or as an OpenAI request
/// passed through as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Relay {
    Tensor,
    Wire,
}

impl Relay {
    const ALL: [Self; 2] = [Self::Tensor, Self::Wire];

    pub(crate) fn of(input: &Input) -> Self {
        match input {
            Input::OpenaiWire(_) => Self::Wire,
            _ => Self::Tensor,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Tensor => "tensor",
            Self::Wire => "wire",
        }
    }
}

/// A step of one request on its way through the replica, timed in
/// `kapsl_managed_backend_bridge_stage_seconds`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    /// The adapter's plan of the request's memory: one round trip.
    Plan,
    /// The wait for one of the replica's request slots.
    SlotWait,
    /// From the dispatch to the adapter's answer.
    Answer,
    /// From the dispatch to the head of a streamed answer.
    StreamHead,
}

impl Stage {
    const ALL: [Self; 4] = [Self::Plan, Self::SlotWait, Self::Answer, Self::StreamHead];

    fn label(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::SlotWait => "slot_wait",
            Self::Answer => "answer",
            Self::StreamHead => "stream_head",
        }
    }
}

/// The pool gauges of `$metrics`, in the order [`ReplicaGauges::set_pool`]
/// writes them.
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

/// The grant gauges of `$metrics`, in the order
/// [`ReplicaGauges::set_grant`] writes them.
macro_rules! grant_gauges {
    ($metrics:expr) => {
        [
            &$metrics.kv_requested_bytes,
            &$metrics.kv_granted_bytes,
            &$metrics.kv_minimum_bytes,
        ]
    };
}

/// What a replica has KV series for.
#[derive(Default)]
struct Shown {
    /// The devices with pool series, and with grant series once `grant`.
    devices: BTreeSet<String>,
    /// Whether the replica's backend registered with a grant, now or
    /// before.
    grant: bool,
}

/// The series of one replica.
pub(crate) struct ReplicaGauges {
    metrics: KapslMetrics,
    backend: String,
    model: String,
    replica: String,
    /// `None` once the replica is gone: its series are taken away and
    /// never written again.
    shown: Mutex<Option<Shown>>,
}

fn gauge_value(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

impl ReplicaGauges {
    /// The series of replica `replica_id` of `model`, served by `backend`.
    pub(crate) fn new(metrics: KapslMetrics, backend: &str, model: &str, replica_id: u32) -> Self {
        Self {
            metrics,
            backend: backend.to_string(),
            model: model.to_string(),
            replica: replica_id.to_string(),
            shown: Mutex::new(Some(Shown::default())),
        }
    }

    /// Publish the KV pool of the replica's backend and the grant it
    /// registered with, as the control plane shows them. A device the pool
    /// no longer has reads zero, and so does a grant that is gone.
    pub(crate) fn publish_kv(
        &self,
        pool: &[ManagedKvDeviceSnapshot],
        grant: Option<&ManagedKvGrantSnapshot>,
    ) {
        let mut shown = self.shown.lock();
        let Some(shown) = shown.as_mut() else {
            return;
        };
        let mut pooled = BTreeSet::new();
        for snapshot in pool {
            let device = snapshot.device_id.to_string();
            self.set_pool(&device, Some(snapshot));
            pooled.insert(device);
        }
        for device in shown.devices.difference(&pooled) {
            self.set_pool(device, None);
        }
        shown.devices.extend(pooled.iter().cloned());
        shown.grant |= grant.is_some();
        if !shown.grant {
            return;
        }
        // A grant is per device of the pool: it has the same devices.
        for device in &shown.devices {
            self.set_grant(device, grant.filter(|_| pooled.contains(device)));
        }
        self.metrics
            .managed_backend
            .effective_target_concurrency
            .with_label_values(&self.replica_labels())
            .set(gauge_value(
                grant.map_or(0, |grant| grant.effective_target_concurrency),
            ));
    }

    /// The adapter of the moment is the replica's `generation`th since its
    /// first, which is 0.
    pub(crate) fn set_generation(&self, generation: u64) {
        if self.shown.lock().is_some() {
            self.metrics
                .managed_backend
                .restart_generation
                .with_label_values(&self.replica_labels())
                .set(gauge_value(generation));
        }
    }

    /// `requests` requests were dispatched to the adapter.
    pub(crate) fn relayed(&self, relay: Relay, stream: bool, requests: usize) {
        if self.shown.lock().is_some() {
            self.metrics
                .managed_backend
                .bridge_requests_total
                .with_label_values(&self.bridge_labels(relay, Some(stream)))
                .inc_by(requests as u64);
        }
    }

    /// The adapter was told to stop `requests` requests whose callers
    /// stopped waiting for them.
    pub(crate) fn cancelled(&self, relay: Relay, requests: usize) {
        if self.shown.lock().is_some() {
            self.metrics
                .managed_backend
                .bridge_cancellations_total
                .with_label_values(&self.bridge_labels(relay, None))
                .inc_by(requests as u64);
        }
    }

    /// One request of the replica spent `elapsed` in `stage`.
    pub(crate) fn timed(&self, relay: Relay, stage: Stage, elapsed: Duration) {
        if self.shown.lock().is_some() {
            self.metrics
                .managed_backend
                .bridge_stage_seconds
                .with_label_values(&self.stage_labels(relay, stage))
                .observe(elapsed.as_secs_f64());
        }
    }

    /// Take the replica's series away: it is gone.
    pub(crate) fn clear(&self) {
        let Some(shown) = self.shown.lock().take() else {
            return;
        };
        let metrics = &self.metrics.managed_backend;
        // A series that was never written is not there to remove.
        for device in &shown.devices {
            let labels = self.device_labels(device);
            for gauge in pool_gauges!(metrics)
                .into_iter()
                .chain(grant_gauges!(metrics))
            {
                let _ = gauge.remove_label_values(&labels);
            }
        }
        let replica = self.replica_labels();
        let _ = metrics
            .effective_target_concurrency
            .remove_label_values(&replica);
        let _ = metrics.restart_generation.remove_label_values(&replica);
        for relay in Relay::ALL {
            for stream in [false, true] {
                let _ = metrics
                    .bridge_requests_total
                    .remove_label_values(&self.bridge_labels(relay, Some(stream)));
            }
            let _ = metrics
                .bridge_cancellations_total
                .remove_label_values(&self.bridge_labels(relay, None));
            for stage in Stage::ALL {
                let _ = metrics
                    .bridge_stage_seconds
                    .remove_label_values(&self.stage_labels(relay, stage));
            }
        }
    }

    fn replica_labels(&self) -> [&str; 3] {
        [&self.backend, &self.model, &self.replica]
    }

    fn device_labels<'a>(&'a self, device: &'a str) -> [&'a str; 4] {
        [&self.backend, &self.model, &self.replica, device]
    }

    /// The labels of a bridge series: with `stream` for the requests.
    fn bridge_labels(&self, relay: Relay, stream: Option<bool>) -> Vec<&str> {
        let mut labels = vec![
            self.backend.as_str(),
            &self.model,
            &self.replica,
            relay.label(),
        ];
        if let Some(stream) = stream {
            labels.push(if stream { "true" } else { "false" });
        }
        labels
    }

    fn stage_labels(&self, relay: Relay, stage: Stage) -> [&str; 5] {
        [
            &self.backend,
            &self.model,
            &self.replica,
            relay.label(),
            stage.label(),
        ]
    }

    fn set_pool(&self, device: &str, snapshot: Option<&ManagedKvDeviceSnapshot>) {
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
        let labels = self.device_labels(device);
        let gauges = pool_gauges!(self.metrics.managed_backend);
        for (gauge, value) in gauges.into_iter().zip(values) {
            gauge.with_label_values(&labels).set(gauge_value(value));
        }
    }

    fn set_grant(&self, device: &str, grant: Option<&ManagedKvGrantSnapshot>) {
        let values = grant.map_or([0; 3], |grant| {
            [
                grant.requested_bytes,
                grant.granted_bytes,
                grant.minimum_bytes,
            ]
        });
        let labels = self.device_labels(device);
        let gauges = grant_gauges!(self.metrics.managed_backend);
        for (gauge, value) in gauges.into_iter().zip(values) {
            gauge.with_label_values(&labels).set(gauge_value(value));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prometheus::{Encoder, Registry, TextEncoder};
    use std::sync::Arc;

    fn pool(device_id: u32, backing_bytes: u64, active_blocks: u64) -> ManagedKvDeviceSnapshot {
        ManagedKvDeviceSnapshot {
            device_id,
            total_blocks: 64,
            allocated_blocks: 32,
            active_blocks,
            idle_blocks: 32 - active_blocks,
            backing_bytes,
            logical_leased_bytes: active_blocks * 1024,
            ..ManagedKvDeviceSnapshot::default()
        }
    }

    fn grant() -> ManagedKvGrantSnapshot {
        ManagedKvGrantSnapshot {
            requested_bytes: 16_384,
            granted_bytes: 8192,
            minimum_bytes: 2048,
            effective_target_concurrency: 4,
        }
    }

    fn scrape(registry: &Registry) -> String {
        let mut text = Vec::new();
        TextEncoder::new()
            .encode(&registry.gather(), &mut text)
            .unwrap();
        String::from_utf8(text).unwrap()
    }

    /// A series of device `device` of replica 2.
    fn series(name: &str, device: u32, value: u64) -> String {
        format!(
            "kapsl_managed_backend_{name}{{backend=\"fake-managed\",device=\"{device}\",model=\"demo\",replica=\"2\"}} {value}"
        )
    }

    /// A series of replica 2.
    fn replica_series(name: &str, value: u64) -> String {
        format!(
            "kapsl_managed_backend_{name}{{backend=\"fake-managed\",model=\"demo\",replica=\"2\"}} {value}"
        )
    }

    /// A bridge series of replica 2.
    fn bridge_series(name: &str, mode: &str, stream: Option<&str>, value: u64) -> String {
        let stream = stream.map_or(String::new(), |stream| format!(",stream=\"{stream}\""));
        format!(
            "kapsl_managed_backend_{name}{{backend=\"fake-managed\",mode=\"{mode}\",model=\"demo\",replica=\"2\"{stream}}} {value}"
        )
    }

    #[test]
    fn a_replicas_pool_is_published_under_its_packs_backend() {
        let registry = Arc::new(Registry::new());
        let gauges = ReplicaGauges::new(KapslMetrics::new(&registry), "fake-managed", "demo", 2);

        gauges.publish_kv(&[pool(0, 4096, 3), pool(1, 8192, 0)], None);
        let text = scrape(&registry);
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
        // A pool registered without a grant shows no grant.
        assert!(!text.contains("kv_granted_bytes{"), "{text}");
        assert!(!text.contains("effective_target_concurrency{"), "{text}");
        // The 0.3.2 names are for the backend called `vllm` only.
        assert!(
            !text.contains("kapsl_managed_vllm_kv_backing_bytes{"),
            "{text}"
        );

        // A device the pool no longer has reads zero, and the others follow
        // the control plane.
        gauges.publish_kv(&[pool(0, 2048, 1)], None);
        let text = scrape(&registry);
        assert!(
            text.contains(&series("kv_backing_bytes", 0, 2048)),
            "{text}"
        );
        assert!(text.contains(&series("kv_backing_bytes", 1, 0)), "{text}");
        assert!(text.contains(&series("kv_blocks_total", 1, 0)), "{text}");
    }

    #[test]
    fn a_grant_is_published_for_the_devices_of_the_pool() {
        let registry = Arc::new(Registry::new());
        let gauges = ReplicaGauges::new(KapslMetrics::new(&registry), "fake-managed", "demo", 2);

        gauges.publish_kv(&[pool(0, 8192, 0), pool(1, 8192, 0)], Some(&grant()));
        let text = scrape(&registry);
        for device in [0, 1] {
            for expected in [
                series("kv_requested_bytes", device, 16_384),
                series("kv_granted_bytes", device, 8192),
                series("kv_minimum_bytes", device, 2048),
            ] {
                assert!(text.contains(&expected), "{expected}\n{text}");
            }
        }
        assert!(
            text.contains(&replica_series("effective_target_concurrency", 4)),
            "{text}"
        );

        // A device that is gone reads zero in both, so the grant and the
        // pool always show the same devices.
        gauges.publish_kv(&[pool(0, 8192, 0)], Some(&grant()));
        let text = scrape(&registry);
        assert!(
            text.contains(&series("kv_granted_bytes", 0, 8192)),
            "{text}"
        );
        assert!(text.contains(&series("kv_granted_bytes", 1, 0)), "{text}");
        assert!(text.contains(&series("kv_backing_bytes", 1, 0)), "{text}");

        // So does a grant whose participant is gone.
        gauges.publish_kv(&[], None);
        let text = scrape(&registry);
        assert!(text.contains(&series("kv_granted_bytes", 0, 0)), "{text}");
        assert!(text.contains(&series("kv_minimum_bytes", 1, 0)), "{text}");
        assert!(
            text.contains(&replica_series("effective_target_concurrency", 0)),
            "{text}"
        );
    }

    #[test]
    fn a_replica_counts_its_adapters_and_the_requests_it_relayed() {
        let registry = Arc::new(Registry::new());
        let gauges = ReplicaGauges::new(KapslMetrics::new(&registry), "fake-managed", "demo", 2);

        gauges.set_generation(0);
        gauges.set_generation(1);
        gauges.relayed(Relay::Wire, false, 1);
        gauges.relayed(Relay::Wire, true, 1);
        gauges.relayed(Relay::Tensor, false, 3);
        gauges.cancelled(Relay::Wire, 1);
        let text = scrape(&registry);
        for expected in [
            replica_series("restart_generation", 1),
            bridge_series("bridge_requests_total", "wire", Some("false"), 1),
            bridge_series("bridge_requests_total", "wire", Some("true"), 1),
            bridge_series("bridge_requests_total", "tensor", Some("false"), 3),
            bridge_series("bridge_cancellations_total", "wire", None, 1),
        ] {
            assert!(text.contains(&expected), "{expected}\n{text}");
        }
        assert!(
            !text.contains("bridge_cancellations_total{backend=\"fake-managed\",mode=\"tensor\""),
            "{text}"
        );
    }

    #[test]
    fn a_replica_times_the_steps_of_its_requests() {
        let registry = Arc::new(Registry::new());
        let gauges = ReplicaGauges::new(KapslMetrics::new(&registry), "fake-managed", "demo", 2);

        gauges.timed(Relay::Wire, Stage::Plan, Duration::from_millis(3));
        gauges.timed(Relay::Wire, Stage::Plan, Duration::from_millis(4));
        gauges.timed(Relay::Wire, Stage::Answer, Duration::from_millis(120));
        gauges.timed(Relay::Tensor, Stage::SlotWait, Duration::ZERO);
        let text = scrape(&registry);
        let count = |mode: &str, stage: &str, value: u64| {
            format!(
                "kapsl_managed_backend_bridge_stage_seconds_count{{backend=\"fake-managed\",mode=\"{mode}\",model=\"demo\",replica=\"2\",stage=\"{stage}\"}} {value}"
            )
        };
        for expected in [
            count("wire", "plan", 2),
            count("wire", "answer", 1),
            count("tensor", "slot_wait", 1),
        ] {
            assert!(text.contains(&expected), "{expected}\n{text}");
        }
        assert!(!text.contains("stage=\"stream_head\""), "{text}");

        gauges.clear();
        assert!(!scrape(&registry).contains("bridge_stage_seconds_count{"));
    }

    #[test]
    fn a_replica_that_is_gone_leaves_no_series() {
        let registry = Arc::new(Registry::new());
        let metrics = KapslMetrics::new(&registry);
        let gone = ReplicaGauges::new(metrics.clone(), "fake-managed", "demo", 0);
        let stays = ReplicaGauges::new(metrics, "fake-managed", "demo", 1);
        for gauges in [&gone, &stays] {
            gauges.publish_kv(&[pool(0, 4096, 3)], Some(&grant()));
            gauges.set_generation(2);
            gauges.relayed(Relay::Wire, true, 1);
            gauges.cancelled(Relay::Tensor, 1);
            gauges.timed(Relay::Wire, Stage::StreamHead, Duration::from_millis(5));
        }

        gone.clear();
        let text = scrape(&registry);
        assert!(!text.contains("replica=\"0\""), "{text}");
        assert!(text.contains("replica=\"1\""), "{text}");

        // A scrape or a request that was already on its way does not bring
        // them back.
        gone.publish_kv(&[pool(0, 4096, 3)], Some(&grant()));
        gone.set_generation(3);
        gone.relayed(Relay::Wire, false, 1);
        gone.cancelled(Relay::Wire, 1);
        gone.clear();
        assert!(!scrape(&registry).contains("replica=\"0\""));
    }
}
