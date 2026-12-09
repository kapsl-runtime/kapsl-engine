//! Releasing device memory: external reservations, pool regions and
//! reclaiming a pool.

use crate::runtime::memory::device::{
    DeviceMemoryManager, ExternalReservation, RELEASE_RETRY_ATTEMPTS, RELEASE_RETRY_INTERVAL,
};
use cudarc::driver::result as cuda_result;
use kapsl_hal::gpu_arena::PoolOwner;
use std::sync::atomic::Ordering;
use std::sync::Arc;

impl DeviceMemoryManager {
    pub(super) fn free_device_bytes(&self, device_id: usize) -> Result<usize, String> {
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        authority
            .cuda
            .bind_to_thread()
            .map_err(|error| format!("failed to bind CUDA device {device_id}: {error}"))?;
        cuda_result::mem_get_info()
            .map(|(free, _total)| free)
            .map_err(|error| format!("failed to query CUDA device {device_id} memory: {error}"))
    }

    pub(super) fn reconcile_external(
        &self,
        device_id: usize,
        allocation_id: &str,
        actual_bytes: usize,
    ) -> Result<(), String> {
        let result =
            self.budget
                .lock()
                .unwrap()
                .reconcile_external(device_id, allocation_id, actual_bytes);
        let snapshot = self
            .budget
            .lock()
            .unwrap()
            .snapshot(device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        self.publish_metrics(device_id, snapshot);
        log::info!(
            "[device-memory] CUDA device {} backend allocation `{}`: actual_external={} global_used={} global_available={} bytes",
            device_id,
            allocation_id,
            actual_bytes,
            snapshot.used_bytes(),
            snapshot.available_bytes()
        );
        result.map(|_| ())
    }

    pub(super) fn release_external_reservations(
        &self,
        device_id: usize,
        reservations: &[ExternalReservation],
    ) {
        let snapshot = {
            let mut budget = self.budget.lock().unwrap();
            for reservation in reservations {
                budget.release_external(
                    device_id,
                    &reservation.allocation_id,
                    reservation.memory_owner,
                );
            }
            budget.snapshot(device_id)
        };
        if let Some(snapshot) = snapshot {
            self.publish_metrics(device_id, snapshot);
        }
    }

    pub(super) fn release_one(
        self: &Arc<Self>,
        device_id: usize,
        owner: Option<PoolOwner>,
        reservations: &[ExternalReservation],
    ) {
        self.release_external_reservations(device_id, reservations);
        if let Some(owner) = owner {
            self.release_pool_one(device_id, owner);
        }
    }

    pub(super) fn publish_metrics(
        &self,
        device_id: usize,
        snapshot: crate::runtime::memory::device_budget::DeviceBudgetSnapshot,
    ) {
        let metrics = self.metrics.lock().unwrap().clone();
        let Some(metrics) = metrics else {
            return;
        };
        let device = device_id.to_string();
        let labels = &[device.as_str()];
        let to_i64 = |bytes: usize| i64::try_from(bytes).unwrap_or(i64::MAX);
        metrics
            .device_memory_budget_bytes
            .with_label_values(labels)
            .set(to_i64(snapshot.budget_bytes));
        metrics
            .device_memory_pooled_bytes
            .with_label_values(labels)
            .set(to_i64(snapshot.pooled_bytes));
        metrics
            .device_memory_planned_external_bytes
            .with_label_values(labels)
            .set(to_i64(snapshot.planned_external_bytes));
        metrics
            .device_memory_external_bytes
            .with_label_values(labels)
            .set(to_i64(snapshot.external_bytes));
        metrics
            .device_memory_available_bytes
            .with_label_values(labels)
            .set(to_i64(snapshot.available_bytes()));
    }

    pub(super) fn release_pool_one(self: &Arc<Self>, device_id: usize, owner: PoolOwner) {
        let key = (device_id, owner);
        let should_unadmit = {
            let mut refs = self.admission_refs.lock().unwrap();
            let Some(count) = refs.get_mut(&key) else {
                return;
            };
            *count = count.saturating_sub(1);
            *count == 0
        };
        if !should_unadmit {
            return;
        }

        if self.try_finish_release(device_id, owner) {
            return;
        }

        let usage = self
            .pools
            .lock()
            .unwrap()
            .get(&device_id)
            .map(|pool| pool.workload_usage_bytes(owner))
            .unwrap_or(0);
        log::info!(
            "[device-memory] deferring {:?} admission release on CUDA device {} until {} live bytes are freed",
            owner,
            device_id,
            usage
        );
        let manager = Arc::clone(self);
        std::thread::spawn(move || {
            for _ in 0..RELEASE_RETRY_ATTEMPTS {
                std::thread::sleep(RELEASE_RETRY_INTERVAL);
                if manager.try_finish_release(device_id, owner) {
                    return;
                }
            }
            let usage = manager
                .pools
                .lock()
                .unwrap()
                .get(&device_id)
                .map(|pool| pool.workload_usage_bytes(owner))
                .unwrap_or(0);
            log::warn!(
                "[device-memory] timed out releasing {:?} admission on CUDA device {}; {} bytes remain live",
                owner,
                device_id,
                usage
            );
        });
    }

    /// Complete a pending release once backend teardown has returned every
    /// allocation. The admission-ref lock serializes this with re-admission of
    /// the same model ID, preventing a delayed cleanup from unprotecting a
    /// newly started workload.
    fn try_finish_release(&self, device_id: usize, owner: PoolOwner) -> bool {
        let key = (device_id, owner);
        let mut refs = self.admission_refs.lock().unwrap();
        if refs.get(&key).copied().unwrap_or(0) != 0 {
            return true;
        }
        let Some(pool) = self.pools.lock().unwrap().get(&device_id).cloned() else {
            refs.remove(&key);
            return true;
        };
        if pool.workload_usage_bytes(owner) != 0 {
            return false;
        }
        match pool.set_owner_admitted(owner, false) {
            Ok(()) => {
                refs.remove(&key);
                log::info!(
                    "[device-memory] released {:?} admission on CUDA device {}",
                    owner,
                    device_id
                );
                drop(refs);
                drop(pool);
                self.try_reclaim_pool(device_id);
                true
            }
            Err(error) => {
                log::warn!(
                    "[device-memory] failed to release {:?} admission on CUDA device {}: {}",
                    owner,
                    device_id,
                    error
                );
                false
            }
        }
    }

    /// Drop an idle backing allocation after the final admitted consumer has
    /// torn down. Backend clients must retire their registrations before the
    /// backing allocation and its accounting can be released.
    pub(super) fn try_reclaim_pool(&self, device_id: usize) {
        let Some(authority) = self.devices.get(&device_id) else {
            return;
        };
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        if self
            .admission_refs
            .lock()
            .unwrap()
            .keys()
            .any(|(candidate, _)| *candidate == device_id)
        {
            return;
        }
        let Some(pool) = self.pools.lock().unwrap().get(&device_id).cloned() else {
            return;
        };
        if pool.free_bytes() != pool.capacity_bytes() {
            return;
        }
        match pool.clients.retire() {
            Ok(true) => {}
            Ok(false) => return,
            Err(error) => {
                log::warn!(
                    "[device-memory] cannot reclaim idle CUDA pool on device {}: {}",
                    device_id,
                    error
                );
                return;
            }
        }
        {
            let mut pools = self.pools.lock().unwrap();
            if Arc::strong_count(&pool) != 2 {
                return;
            }
            pools.remove(&device_id);
        }
        if !matches!(authority.regions.retire_arena(&pool.region), Ok(true)) {
            self.pools.lock().unwrap().insert(device_id, pool);
            return;
        }
        // Physical Drop and trimming complete before the authority charge is removed.
        drop(pool);
        if let Some(metrics) = self.metrics.lock().unwrap().clone() {
            metrics.remove_gpu_device_pool_metrics(&device_id.to_string());
        }
        authority
            .implicit_auto_attempted
            .store(false, Ordering::Release);
        let snapshot = self.budget.lock().unwrap().set_pooled_bytes(device_id, 0);
        if let Ok(snapshot) = snapshot {
            self.publish_metrics(device_id, snapshot);
        }
        log::info!(
            "[device-memory] reclaimed idle CUDA pool backing on device {}",
            device_id
        );
    }
}
