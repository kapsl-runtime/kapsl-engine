//! The engine's KV control plane, as the adapters of a host see it.
//!
//! A backend that takes its KV memory from the engine registers a KV
//! participant with the engine's control socket. That goes over the KV ABI
//! and not over the adapter protocol. The host tells each adapter where the
//! socket is and under which name its backend registers, and it retires what
//! a backend registered once the backend's processes are proven gone.

use crate::{absolute_path, sanitize_identifier};
use kapsl_core::loader::Manifest;
use kapsl_engine_api::EngineMetrics;
use kapsl_engine_core::runtime::kv::{
    ExternalKvCoordinator, ManagedKvDeviceSnapshot, ManagedKvReadinessFence,
    ManagedOpaqueKvSnapshot, ProvisionalKvLauncher, ProvisionalKvLauncherPermit,
};
use kapsl_engine_core::runtime::memory::{KvGrowthDemand, LiveResize, MemoryDomain};
use parking_lot::{Mutex, RwLock};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

/// Where the adapters of a host reach the KV control plane, and the
/// coordinator behind it once the runtime has installed one.
pub(crate) struct KvLink {
    /// `unix://<socket>`.
    control_endpoint: String,
    lease_ttl_ms: u64,
    coordinator: RwLock<Option<Arc<ExternalKvCoordinator>>>,
    /// Where a pool that could not grow is reported, once the runtime
    /// listens.
    growth_demand: Mutex<Option<tokio::sync::mpsc::Sender<KvGrowthDemand>>>,
}

impl KvLink {
    pub(crate) fn new(control_socket: &Path, lease_ttl_ms: u64) -> Result<Self, String> {
        Ok(Self {
            control_endpoint: format!("unix://{}", absolute_path(control_socket)?.display()),
            lease_ttl_ms,
            coordinator: RwLock::new(None),
            growth_demand: Mutex::new(None),
        })
    }

    /// What an adapter is told at initialize: the part of a KV participant's
    /// configuration that the engine owns, under the KV ABI's field names.
    /// The backend adds the rest when it registers.
    ///
    /// `live_resize` is what the package says about elastic KV. An object
    /// turns it on: the backend then registers a pool the engine can resize,
    /// with room for `maximum_concurrency` requests when the package names
    /// it. The thresholds are the engine's to act on. `false` turns it off.
    /// Without the field the backend chooses.
    pub(crate) fn connection(
        &self,
        participant_base: &str,
        target_concurrency: usize,
        live_resize: &LiveResize,
    ) -> Value {
        let mut connection = json!({
            "kapsl_control_endpoint": self.control_endpoint,
            "kapsl_participant_id": participant_base,
            "lease_ttl_ms": self.lease_ttl_ms,
            "target_concurrency": target_concurrency,
        });
        match live_resize {
            LiveResize::Unset => {}
            LiveResize::Off => connection["live_resize"] = json!(false),
            LiveResize::On(live_resize) => {
                let mut elastic = json!({
                    "grow_utilization_percent": live_resize.grow_utilization_percent,
                    "shrink_utilization_percent": live_resize.shrink_utilization_percent,
                    "shrink_idle_seconds": live_resize.shrink_idle.as_secs(),
                });
                if let Some(maximum) = live_resize.maximum_concurrency {
                    elastic["maximum_concurrency"] = json!(maximum);
                }
                connection["live_resize"] = elastic;
            }
        }
        connection
    }

    /// Every managed backend of an engine shares one coordinator.
    pub(crate) fn install(&self, coordinator: Arc<ExternalKvCoordinator>) -> Result<(), String> {
        let mut installed = self.coordinator.write();
        if let Some(current) = installed.as_ref() {
            if Arc::ptr_eq(current, &coordinator) {
                return Ok(());
            }
            return Err(
                "the managed pack host already has another KV coordinator installed".to_string(),
            );
        }
        *installed = Some(coordinator);
        Ok(())
    }

    pub(crate) fn coordinator(&self) -> Option<Arc<ExternalKvCoordinator>> {
        self.coordinator.read().clone()
    }

    /// Send refused KV growth to the runtime's reclaim task from now on.
    pub(crate) fn install_growth_demand(&self, sender: tokio::sync::mpsc::Sender<KvGrowthDemand>) {
        *self.growth_demand.lock() = Some(sender);
    }

    /// A pool of `model_id` has to grow for a waiting reservation, and its
    /// devices lack `bytes`. Tell the reclaim task. This never blocks: a
    /// full channel drops the report, and the replica's supervisor repeats
    /// it while the demand lasts.
    pub(crate) fn report_growth_refused(&self, model_id: u32, bytes: Vec<(MemoryDomain, usize)>) {
        if let Some(sender) = self.growth_demand.lock().clone() {
            let _ = sender.try_send(KvGrowthDemand { model_id, bytes });
        }
    }

    /// Put what the backend registered under `participant_base` holds into
    /// the metrics its adapter reported. The adapter does not see the KV
    /// memory its backend takes from the engine, and the autoscaler reads the
    /// sequences to tell whether the backend has room for more. The report of
    /// an adapter whose backend registered nothing stays as it is.
    pub(crate) fn add_usage(&self, participant_base: &str, metrics: &mut EngineMetrics) {
        let Some(coordinator) = self.coordinator() else {
            return;
        };
        match coordinator.managed_kv_snapshot(participant_base) {
            Ok(pool) => set_pool_usage(metrics, &pool),
            // Registered without a shared pool: the backend allocates its own.
            Err(_) => {
                if let Ok(Some(kv)) = coordinator.managed_opaque_kv_snapshot(participant_base) {
                    set_opaque_usage(metrics, &kv);
                }
            }
        }
    }

    /// Let the backend of a replica ask the KV control plane for memory
    /// ahead of its registration, until the permit is dropped. Without a
    /// coordinator nothing serves the control plane, and there is nothing to
    /// permit.
    pub(crate) fn announce(
        &self,
        launcher: ProvisionalKvLauncher,
    ) -> Result<Option<ProvisionalKvLauncherPermit>, String> {
        self.coordinator()
            .map(|coordinator| coordinator.allow_provisional_launcher(launcher))
            .transpose()
    }

    /// A fence the coordinator advances before it takes KV memory away from
    /// what registers under `participant_base`: on a detach, a retirement
    /// or a failed resize. The coordinator keeps it for as long as the
    /// caller does. Without a coordinator nothing can be taken away.
    pub(crate) fn fence(
        &self,
        participant_base: &str,
    ) -> Result<Option<Arc<ManagedKvReadinessFence>>, String> {
        let Some(coordinator) = self.coordinator() else {
            return Ok(None);
        };
        let fence = Arc::new(ManagedKvReadinessFence::new());
        coordinator.register_managed_readiness_fence(participant_base, Arc::downgrade(&fence))?;
        Ok(Some(fence))
    }

    /// Retire every KV participant registered under `participant_base`,
    /// with its pools and leases. Only for a backend whose processes are
    /// proven gone: nothing may still import the memory. Returns how many
    /// participants were retired.
    pub(crate) fn retire(&self, participant_base: &str) -> Result<usize, String> {
        match self.coordinator() {
            Some(coordinator) => {
                coordinator.retire_participants_after_backend_exit(participant_base)
            }
            None => Ok(0),
        }
    }
}

fn metric_value(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// Put a shared pool the engine mapped, one row per device, into `metrics`.
fn set_pool_usage(metrics: &mut EngineMetrics, pool: &[ManagedKvDeviceSnapshot]) {
    if pool.is_empty() {
        return;
    }
    let sum = |bytes: fn(&ManagedKvDeviceSnapshot) -> u64| {
        metric_value(
            pool.iter()
                .fold(0_u64, |total, row| total.saturating_add(bytes(row))),
        )
    };
    // The ranks of one backend share one block table, so the fullest device
    // speaks for the blocks. The bytes are the devices' own.
    let fullest = |blocks: fn(&ManagedKvDeviceSnapshot) -> u64| {
        metric_value(pool.iter().map(blocks).min().unwrap_or(0))
    };
    metrics.kv_cache_bytes_capacity = sum(|row| row.backing_bytes);
    metrics.kv_cache_bytes_used = sum(|row| row.logical_leased_bytes);
    metrics.kv_cache_blocks_total = fullest(|row| row.total_blocks);
    metrics.kv_cache_blocks_free = fullest(|row| row.idle_blocks);
    metrics.kv_cache_sequences = metric_value(
        pool.iter()
            .map(|row| row.active_sequences)
            .max()
            .unwrap_or(0),
    );
    // The adapter reports the memory of its processes, and the pool is the
    // engine's.
    metrics.memory_usage = metrics
        .memory_usage
        .saturating_add(metrics.kv_cache_bytes_capacity);
}

/// Put a pool the backend allocated itself into `metrics`. Its adapter
/// already reports that memory, and the engine knows no blocks of it.
fn set_opaque_usage(metrics: &mut EngineMetrics, kv: &ManagedOpaqueKvSnapshot) {
    metrics.kv_cache_bytes_capacity = metric_value(kv.capacity_bytes.unwrap_or(0));
    metrics.kv_cache_bytes_used = metric_value(kv.leased_bytes);
    metrics.kv_cache_sequences = metric_value(kv.active_leases);
}

/// The name the KV participants of one replica register under. A backend
/// may append its own suffix, so the engine knows the name's base and not
/// the registered name.
pub(crate) fn participant_base(manifest: &Manifest, model_id: u32, replica_id: u32) -> String {
    format!(
        "kapsl-{}-{model_id}-{replica_id}",
        sanitize_identifier(&manifest.project_name)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(device_id: u32, idle_blocks: u64) -> ManagedKvDeviceSnapshot {
        ManagedKvDeviceSnapshot {
            device_id,
            total_blocks: 64,
            idle_blocks,
            backing_bytes: 4096,
            logical_leased_bytes: 1024,
            active_sequences: 3,
            ..Default::default()
        }
    }

    fn reported() -> EngineMetrics {
        EngineMetrics {
            memory_usage: 1000,
            batch_size: 16,
            generated_tokens_total: 7,
            ..Default::default()
        }
    }

    #[test]
    fn a_pool_the_engine_mapped_is_added_to_the_adapters_report() {
        let mut metrics = reported();
        set_pool_usage(&mut metrics, &[device(0, 40), device(1, 24)]);

        assert_eq!(metrics.kv_cache_bytes_capacity, 2 * 4096);
        assert_eq!(metrics.kv_cache_bytes_used, 2 * 1024);
        assert_eq!(metrics.kv_cache_blocks_total, 64);
        assert_eq!(metrics.kv_cache_blocks_free, 24);
        assert_eq!(metrics.kv_cache_sequences, 3);
        assert_eq!(metrics.memory_usage, 1000 + 2 * 4096);
        // What only the adapter knows stays.
        assert_eq!(metrics.batch_size, 16);
        assert_eq!(metrics.generated_tokens_total, 7);
    }

    #[test]
    fn a_pool_the_backend_allocated_is_not_counted_twice() {
        let mut metrics = reported();
        set_opaque_usage(
            &mut metrics,
            &ManagedOpaqueKvSnapshot {
                participant_epoch: 1,
                capacity_bytes: Some(8192),
                leased_bytes: 2048,
                active_leases: 2,
            },
        );

        assert_eq!(metrics.kv_cache_bytes_capacity, 8192);
        assert_eq!(metrics.kv_cache_bytes_used, 2048);
        assert_eq!(metrics.kv_cache_sequences, 2);
        assert_eq!(metrics.memory_usage, 1000);
    }

    /// The runner of a pack that brings a library reads the connection
    /// with the engine's own reader. It reads back what the host writes.
    #[cfg(unix)]
    #[test]
    fn the_runner_reads_back_the_connection_the_host_writes() {
        use kapsl_engine_core::runtime::kv::EngineKvConnection;
        use kapsl_engine_core::runtime::memory::KvLiveResize;
        use std::time::Duration;

        let link = KvLink::new(Path::new("/run/kapsl/kv.sock"), 30_000).unwrap();
        let resized = KvLiveResize {
            maximum_concurrency: Some(8),
            grow_utilization_percent: 90,
            shrink_utilization_percent: 10,
            shrink_idle: Duration::from_secs(120),
        };
        for live_resize in [LiveResize::Unset, LiveResize::Off, LiveResize::On(resized)] {
            let sent = link.connection("kapsl-chat-1-0", 4, &live_resize);
            assert_eq!(
                EngineKvConnection::parse(&sent),
                Ok(EngineKvConnection {
                    control_endpoint: "unix:///run/kapsl/kv.sock".to_string(),
                    participant_base: "kapsl-chat-1-0".to_string(),
                    lease_ttl: Duration::from_secs(30),
                    live_resize,
                }),
                "{sent}"
            );
        }
    }

    #[test]
    fn a_report_stays_as_it_is_without_a_pool() {
        let mut metrics = EngineMetrics {
            kv_cache_bytes_capacity: 512,
            kv_cache_sequences: 1,
            ..reported()
        };
        set_pool_usage(&mut metrics, &[]);

        assert_eq!(metrics.kv_cache_bytes_capacity, 512);
        assert_eq!(metrics.kv_cache_sequences, 1);
        assert_eq!(metrics.memory_usage, 1000);
    }
}
