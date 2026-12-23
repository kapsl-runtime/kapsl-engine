//! Admission on a device: transient claims, load admission, swaps and
//! pool admission.

use crate::runtime::memory::device::{
    configured_quota, default_guarantee, default_guarantee_share, pool_admission_refusal,
    pool_owner_for, pool_workload_label, DeviceMemoryAdmission, DeviceMemoryManager,
    DeviceMemorySwapAdmission, DeviceMemoryTransientLease, ExternalReservation,
};
use crate::runtime::memory::{
    classify_external_allocation, MemoryClaim, MemoryClaimSource, MemoryDomain, MemoryOwner,
};
use kapsl_core::EngineKind;
use kapsl_engine_api::{ExternalDeviceMemory, ExternalDeviceMemoryReport};
use kapsl_hal::gpu_arena::{ArenaError, PoolAllocationClass, PoolBackend, PoolOwner};
use std::sync::atomic::Ordering;
use std::sync::Arc;

impl DeviceMemoryManager {
    /// Admit one request-lifetime CUDA claim without taking the model-load
    /// sampling lock. Backend-managed rows receive a unique ledger ID;
    /// runtime-managed rows are bounded by their pool workload quota.
    pub(crate) fn admit_transient(
        self: &Arc<Self>,
        claim: &MemoryClaim,
    ) -> Result<Option<DeviceMemoryTransientLease>, String> {
        let MemoryDomain::Cuda { device_id } = claim.domain else {
            return Err(format!(
                "device memory manager cannot admit a {} claim",
                claim.domain
            ));
        };
        if claim.bytes == 0 {
            return Ok(None);
        }
        if matches!(claim.source, MemoryClaimSource::Runtime { .. }) {
            if !self.has_pool(device_id) && self.runtime_allocatable(claim)?.is_none() {
                // An accounted device with no pool: nothing here to bound or charge.
                return Ok(None);
            }
            let allocatable = self.runtime_allocatable(claim)?.ok_or_else(|| {
                format!(
                    "runtime-managed CUDA claim for {} targets device {} without an admitted pool workload",
                    claim.owner, device_id
                )
            })?;
            if claim.bytes > allocatable {
                return Err(format!(
                    "CUDA memory admission rejected for {} class={}: requested={} allocatable={} device={} bytes",
                    claim.owner, claim.class, claim.bytes, allocatable, device_id
                ));
            }
            return Ok(None);
        }

        let reported_id = match &claim.source {
            MemoryClaimSource::External { allocation_id } => allocation_id.as_str(),
            MemoryClaimSource::Runtime { .. } => unreachable!("handled above"),
        };
        let allocation_id = format!(
            "request:{}:{}:{}:{}:{}",
            claim.owner.model_id,
            claim.owner.replica_id,
            device_id,
            self.next_fallback_allocation
                .fetch_add(1, Ordering::Relaxed),
            reported_id
        );
        let snapshot = {
            let mut budget = self.budget.lock().unwrap();
            let (snapshot, owns_charge) = budget.reserve_external(
                device_id,
                &allocation_id,
                claim.bytes,
                claim.owner,
                claim.class,
            )?;
            debug_assert!(owns_charge, "request allocation IDs are unique");
            snapshot
        };
        self.publish_metrics(device_id, snapshot);
        Ok(Some(DeviceMemoryTransientLease {
            manager: Arc::clone(self),
            device_id,
            reservation: ExternalReservation {
                allocation_id,
                memory_owner: claim.owner,
                owns_charge: true,
            },
            class: claim.class,
            bytes: claim.bytes,
        }))
    }

    /// Reserve this workload's planned external weight bytes and protect its
    /// configured elastic-pool guarantee during model load. Loads are
    /// serialized per device so the before/after CUDA samples can be attributed
    /// to one backend. The returned guard rolls both reservations back if load
    /// fails before `commit` is called.
    ///
    /// A workload that takes nothing from the device pool
    /// (`uses_device_pool: false`) is not admitted there: it holds no
    /// guarantee, and it does not keep the pool from being resized or
    /// released (#443). `pool_planned_bytes` is what the load plans to take
    /// from the pool on this device; without a configured guarantee it
    /// guarantees that much ([`default_guarantee_share`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn begin_admission(
        self: &Arc<Self>,
        device_id: usize,
        memory_owner: MemoryOwner,
        kind: EngineKind,
        planned_report: &ExternalDeviceMemoryReport,
        uses_device_pool: bool,
        pool_backend: Option<PoolBackend>,
        pool_planned_bytes: usize,
    ) -> Result<Option<DeviceMemoryAdmission>, String> {
        let Some(authority) = self.devices.get(&device_id) else {
            return Ok(None);
        };
        let load_guard = Arc::clone(&authority.load_lock).lock_owned().await;
        let pool_owner = uses_device_pool.then(|| match pool_backend {
            Some(backend) => PoolOwner::new(
                backend,
                memory_owner.model_id,
                memory_owner.replica_id,
                PoolAllocationClass::PersistentWeights,
            ),
            None => pool_owner_for(kind, memory_owner),
        });
        let mut planned_allocations: Vec<_> = planned_report
            .allocations
            .iter()
            .filter(|allocation| allocation.device_id == device_id)
            .cloned()
            .collect();
        if planned_allocations.is_empty() {
            planned_allocations.push(ExternalDeviceMemory {
                allocation_id: format!(
                    "runtime-fallback:{device_id}:{}",
                    self.next_fallback_allocation
                        .fetch_add(1, Ordering::Relaxed)
                ),
                device_id,
                bytes: 0,
            });
        }
        let mut reservations = Vec::with_capacity(planned_allocations.len());
        let snapshot = {
            let mut budget = self.budget.lock().unwrap();
            let mut current = budget.snapshot(device_id).ok_or_else(|| {
                format!("CUDA device {device_id} has no runtime memory authority")
            })?;
            for allocation in &planned_allocations {
                match budget.reserve_external(
                    device_id,
                    &allocation.allocation_id,
                    allocation.bytes,
                    memory_owner,
                    classify_external_allocation(&allocation.allocation_id),
                ) {
                    Ok((snapshot, owns_charge)) => {
                        current = snapshot;
                        reservations.push(ExternalReservation {
                            allocation_id: allocation.allocation_id.clone(),
                            memory_owner,
                            owns_charge,
                        });
                    }
                    Err(error) => {
                        for reservation in &reservations {
                            budget.release_external(
                                device_id,
                                &reservation.allocation_id,
                                reservation.memory_owner,
                            );
                        }
                        return Err(error);
                    }
                }
            }
            current
        };
        self.publish_metrics(device_id, snapshot);
        if let Some(pool_owner) = pool_owner {
            if let Err(error) = self.admit_pool(device_id, pool_owner, pool_planned_bytes) {
                self.release_external_reservations(device_id, &reservations);
                return Err(error);
            }
        }
        let free_before_load = match self.free_device_bytes(device_id) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.release_external_reservations(device_id, &reservations);
                if let Some(pool_owner) = pool_owner {
                    self.release_pool_one(device_id, pool_owner);
                }
                return Err(error);
            }
        };
        let planned_external_bytes = planned_allocations
            .iter()
            .map(|allocation| allocation.bytes)
            .sum::<usize>();
        log::info!(
            "[device-memory] admitted {} ({}) on CUDA device {}: planned_external={} global_used={} global_available={} bytes",
            memory_owner,
            pool_owner.map_or_else(
                || "outside the device pool".to_string(),
                |owner| format!("{owner:?}")
            ),
            device_id,
            planned_external_bytes,
            snapshot.used_bytes(),
            snapshot.available_bytes()
        );
        Ok(Some(DeviceMemoryAdmission {
            manager: Arc::clone(self),
            device_id,
            memory_owner,
            pool_owner,
            reservations,
            free_before_load,
            ledger_used_before_load: snapshot.used_bytes(),
            _load_guard: Some(load_guard),
            reconciled: false,
            committed: false,
        }))
    }

    /// Reserve the target model's full external footprint while a hot-swap
    /// uploads it alongside the active model. The temporary allocation IDs
    /// intentionally differ from the backend's stable weight IDs: during
    /// activation both copies are live, so shared-allocation de-duplication
    /// must not hide the peak.
    pub(crate) async fn begin_swap_admission(
        self: &Arc<Self>,
        device_id: usize,
        memory_owner: MemoryOwner,
        planned_report: &ExternalDeviceMemoryReport,
    ) -> Result<Option<DeviceMemorySwapAdmission>, String> {
        let Some(authority) = self.devices.get(&device_id) else {
            return Ok(None);
        };
        let planned_allocations: Vec<_> = planned_report
            .allocations
            .iter()
            .filter(|allocation| allocation.device_id == device_id)
            .collect();
        if planned_allocations.is_empty() {
            return Ok(None);
        }

        let load_guard = Arc::clone(&authority.load_lock).lock_owned().await;
        let swap_id = self
            .next_fallback_allocation
            .fetch_add(1, Ordering::Relaxed);
        let mut reservations = Vec::with_capacity(planned_allocations.len());
        let snapshot = {
            let mut budget = self.budget.lock().unwrap();
            let mut current = budget.snapshot(device_id).ok_or_else(|| {
                format!("CUDA device {device_id} has no runtime memory authority")
            })?;
            for (index, allocation) in planned_allocations.iter().enumerate() {
                let allocation_id = format!(
                    "runtime-swap-peak:{}:{}:{device_id}:{swap_id}:{index}",
                    memory_owner.model_id, memory_owner.replica_id
                );
                match budget.reserve_external(
                    device_id,
                    &allocation_id,
                    allocation.bytes,
                    memory_owner,
                    classify_external_allocation(&allocation.allocation_id),
                ) {
                    Ok((snapshot, owns_charge)) => {
                        debug_assert!(owns_charge);
                        current = snapshot;
                        reservations.push(ExternalReservation {
                            allocation_id,
                            memory_owner,
                            owns_charge,
                        });
                    }
                    Err(error) => {
                        for reservation in &reservations {
                            budget.release_external(
                                device_id,
                                &reservation.allocation_id,
                                reservation.memory_owner,
                            );
                        }
                        return Err(format!(
                            "hot-swap memory admission for {memory_owner} failed: {error}"
                        ));
                    }
                }
            }
            current
        };
        self.publish_metrics(device_id, snapshot);
        log::info!(
            "[device-memory] admitted hot-swap peak for {} on CUDA device {}: target_external={} global_used={} global_available={} bytes",
            memory_owner,
            device_id,
            planned_allocations
                .iter()
                .map(|allocation| allocation.bytes)
                .sum::<usize>(),
            snapshot.used_bytes(),
            snapshot.available_bytes()
        );
        Ok(Some(DeviceMemorySwapAdmission {
            manager: Arc::clone(self),
            device_id,
            reservations,
            _load_guard: load_guard,
        }))
    }

    fn admit_pool(&self, device_id: usize, owner: PoolOwner, planned: usize) -> Result<(), String> {
        let Some(authority) = self.devices.get(&device_id) else {
            return Ok(());
        };
        // Admission must retain the same backing that it protects. Serialize
        // pool lookup and owner admission with retirement and replacement.
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        let Some(pool) = self.pools.lock().unwrap().get(&device_id).cloned() else {
            return Ok(());
        };
        let quota = configured_quota(&pool, owner, device_id)?;
        let key = (device_id, owner);
        let mut refs = self.admission_refs.lock().unwrap();
        let count = refs.entry(key).or_default();
        if *count == 0 {
            let guaranteed = match quota.guaranteed {
                Some(guaranteed) => guaranteed,
                None => {
                    let share = default_guarantee_share(pool.capacity_bytes(), quota.max, planned);
                    let guaranteed = default_guarantee(
                        pool.capacity_bytes(),
                        quota.max,
                        planned,
                        &pool.snapshot(),
                        owner,
                    );
                    if guaranteed < share {
                        log::warn!(
                            "[device-memory] {} on CUDA device {} gets a pool guarantee of {} bytes, not the default {}: the rest of the free pool is held for other workloads' guarantees. Set {} to choose the guarantee",
                            pool_workload_label(owner),
                            device_id,
                            guaranteed,
                            share,
                            quota.guarantee_setting
                        );
                    }
                    guaranteed
                }
            };
            // The pool reports a guarantee it cannot protect as "requested
            // {guarantee}, {free} available", which reads as a contradiction
            // whenever the free bytes are held for other workloads (#250).
            let refused = |step: &str, error: ArenaError| match error {
                ArenaError::QuotaExceeded { requested, .. }
                    if guaranteed > 0 && requested == guaranteed =>
                {
                    pool_admission_refusal(
                        owner,
                        device_id,
                        guaranteed,
                        &quota.guarantee_setting,
                        &pool.snapshot(),
                    )
                }
                error => format!("device-pool {step} for {owner:?}: {error}"),
            };
            pool.set_owner_quota(owner, guaranteed, quota.max)
                .map_err(|error| refused("quota", error))?;
            pool.set_owner_admitted(owner, true)
                .map_err(|error| refused("admission", error))?;
            log::info!(
                "[device-memory] elastic quota for {:?} on CUDA device {}: guaranteed={} max={} currently_allocatable={} bytes",
                owner,
                device_id,
                guaranteed,
                quota.max,
                pool.max_allocatable(owner, 1, 1)
            );
        }
        *count += 1;
        Ok(())
    }
}
