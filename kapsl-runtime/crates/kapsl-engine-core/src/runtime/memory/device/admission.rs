//! An admission in progress on a device, and how its reservation ends.

use crate::runtime::memory::device::{DeviceMemoryLease, DeviceMemoryManager, ExternalReservation};
use crate::runtime::memory::{classify_external_allocation, MemoryAllocationClass, MemoryOwner};
use kapsl_engine_api::ExternalDeviceMemoryReport;
use kapsl_hal::gpu_arena::PoolOwner;
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::OwnedMutexGuard;

#[must_use = "commit the admission after model load succeeds"]
pub(crate) struct DeviceMemoryAdmission {
    pub(super) manager: Arc<DeviceMemoryManager>,
    pub(super) device_id: usize,
    pub(super) memory_owner: MemoryOwner,
    /// The workload admitted to the device pool; `None` when the backend
    /// takes nothing from the pool and was not admitted there.
    pub(super) pool_owner: Option<PoolOwner>,
    pub(super) reservations: Vec<ExternalReservation>,
    pub(super) free_before_load: usize,
    pub(super) ledger_used_before_load: usize,
    pub(super) _load_guard: Option<OwnedMutexGuard<()>>,
    pub(super) reconciled: bool,
    pub(super) committed: bool,
}

impl DeviceMemoryAdmission {
    /// Sample the backend's actual external footprint, reconcile the planned
    /// reservation, and retain the resulting charge in this guard. Multi-device
    /// loads reconcile every guard before committing any of them, so one device
    /// rejecting the load rolls the whole set back.
    pub(crate) fn reconcile(
        &mut self,
        actual_report: &ExternalDeviceMemoryReport,
    ) -> Result<(), String> {
        let free_after_load = self.manager.free_device_bytes(self.device_id)?;
        let observed_external_bytes = self.free_before_load.saturating_sub(free_after_load);
        // A supervised backend can ask Kapsl to provision runtime-owned memory
        // while it is loading. A backend pack does exactly that when
        // its connector registers and Kapsl allocates the isolated CUDA IPC KV
        // pool. Those bytes are already charged by MemoryAuthority, but they
        // also appear in the device-wide before/after free-memory sample. Keep
        // the sample useful for unreported backend overhead without charging
        // newly-authorized runtime allocations a second time.
        let ledger_used_after_load = self
            .manager
            .budget
            .lock()
            .unwrap()
            .snapshot(self.device_id)
            .ok_or_else(|| {
                format!(
                    "CUDA device {} has no runtime memory authority",
                    self.device_id
                )
            })?
            .used_bytes();
        let newly_authorized_bytes =
            ledger_used_after_load.saturating_sub(self.ledger_used_before_load);
        let mut actual_by_id = HashMap::<String, usize>::new();
        for allocation in actual_report
            .allocations
            .iter()
            .filter(|allocation| allocation.device_id == self.device_id)
        {
            let bytes = actual_by_id
                .entry(allocation.allocation_id.clone())
                .or_default();
            *bytes = bytes.saturating_add(allocation.bytes);
        }
        let mut newly_charged_reported_bytes = 0usize;

        // Decide per planned reservation how this report applies (see
        // `reservation_outcome`). The classes of reported allocations that match
        // no reservation tell us which unreported reservations were renamed or
        // migrated rather than omitted.
        let planned_ids: std::collections::HashSet<&str> = self
            .reservations
            .iter()
            .map(|reservation| reservation.allocation_id.as_str())
            .collect();
        let unmatched_report_classes: Vec<MemoryAllocationClass> = actual_by_id
            .keys()
            .filter(|id| !planned_ids.contains(id.as_str()))
            .map(|id| classify_external_allocation(id))
            .collect();
        let report_has_device_allocations = !actual_by_id.is_empty();
        // Bytes of reservations kept despite not being reported. They stay
        // charged until unload and come out of the residual below, since the
        // load-time free-memory sample already contains them.
        let mut retained_unreported_bytes = 0usize;
        for reservation in &self.reservations {
            let reported = actual_by_id.remove(&reservation.allocation_id);
            if !reservation.owns_charge {
                continue;
            }
            let outcome = reservation_outcome(
                reported,
                report_has_device_allocations,
                unmatched_report_classes
                    .contains(&classify_external_allocation(&reservation.allocation_id)),
            );
            let reconcile_to = match outcome {
                ReservationOutcome::Reconcile(bytes) => Some(bytes),
                ReservationOutcome::Release => Some(0),
                ReservationOutcome::Retain => None,
            };
            match reconcile_to {
                Some(actual_bytes) => {
                    newly_charged_reported_bytes =
                        newly_charged_reported_bytes.saturating_add(actual_bytes);
                    self.manager.reconcile_external(
                        self.device_id,
                        &reservation.allocation_id,
                        actual_bytes,
                    )?;
                }
                None => {
                    let retained = self
                        .manager
                        .budget
                        .lock()
                        .unwrap()
                        .external_bytes(self.device_id, &reservation.allocation_id);
                    retained_unreported_bytes = retained_unreported_bytes.saturating_add(retained);
                }
            }
        }
        for (allocation_id, actual_bytes) in actual_by_id {
            let (_, owns_charge) = self.manager.budget.lock().unwrap().reserve_external(
                self.device_id,
                &allocation_id,
                0,
                self.memory_owner,
                classify_external_allocation(&allocation_id),
            )?;
            self.reservations.push(ExternalReservation {
                allocation_id: allocation_id.clone(),
                memory_owner: self.memory_owner,
                owns_charge,
            });
            if owns_charge {
                newly_charged_reported_bytes =
                    newly_charged_reported_bytes.saturating_add(actual_bytes);
                self.manager
                    .reconcile_external(self.device_id, &allocation_id, actual_bytes)?;
            }
        }

        let residual_bytes = untracked_observed_bytes(
            observed_external_bytes,
            newly_charged_reported_bytes.saturating_add(retained_unreported_bytes),
            newly_authorized_bytes,
        );
        if newly_authorized_bytes > 0 {
            log::info!(
                "[device-memory] CUDA device {} load sample excluded {} bytes newly authorized elsewhere by the runtime",
                self.device_id,
                newly_authorized_bytes,
            );
        }
        if residual_bytes > 0 {
            let allocation_id = format!(
                "runtime-observed:{}:{}",
                self.device_id,
                self.manager
                    .next_fallback_allocation
                    .fetch_add(1, Ordering::Relaxed)
            );
            let (_, owns_charge) = self.manager.budget.lock().unwrap().reserve_external(
                self.device_id,
                &allocation_id,
                0,
                self.memory_owner,
                MemoryAllocationClass::ExternallyOwned,
            )?;
            debug_assert!(owns_charge);
            self.reservations.push(ExternalReservation {
                allocation_id: allocation_id.clone(),
                memory_owner: self.memory_owner,
                owns_charge,
            });
            self.manager
                .reconcile_external(self.device_id, &allocation_id, residual_bytes)?;
        }
        self.reconciled = true;
        Ok(())
    }

    pub(crate) fn commit(mut self) -> DeviceMemoryLease {
        assert!(
            self.reconciled,
            "device memory admission must be reconciled before commit"
        );
        self.committed = true;
        self._load_guard.take();
        DeviceMemoryLease {
            manager: Arc::clone(&self.manager),
            device_id: self.device_id,
            memory_owner: self.memory_owner,
            pool_owner: self.pool_owner,
            reservations: std::mem::take(&mut self.reservations),
        }
    }
}

/// How a load-time backend report applies to one planned reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReservationOutcome {
    /// The backend reported this allocation: charge exactly the reported bytes.
    Reconcile(usize),
    /// Not reported, but the backend reported nothing on this device, or
    /// reported the same class under a different id (renamed or migrated):
    /// release it. The measured residual is then attributed separately.
    Release,
    /// Not reported while the rest of the report is partial: the backend simply
    /// omitted it (for example a transient workspace it cannot attribute), so
    /// the admitted bytes stay charged until unload.
    Retain,
}

pub(super) fn reservation_outcome(
    reported: Option<usize>,
    report_has_device_allocations: bool,
    class_reported_under_another_id: bool,
) -> ReservationOutcome {
    match reported {
        Some(bytes) => ReservationOutcome::Reconcile(bytes),
        // An empty per-device report is the "no telemetry" signal (legacy and
        // shared-allocator ONNX wrappers): behave exactly as before.
        None if !report_has_device_allocations => ReservationOutcome::Release,
        None if class_reported_under_another_id => ReservationOutcome::Release,
        None => ReservationOutcome::Retain,
    }
}

pub(super) fn untracked_observed_bytes(
    observed_bytes: usize,
    reported_bytes: usize,
    newly_authorized_bytes: usize,
) -> usize {
    observed_bytes.saturating_sub(reported_bytes.saturating_add(newly_authorized_bytes))
}

impl Drop for DeviceMemoryAdmission {
    fn drop(&mut self) {
        if !self.committed {
            self.manager
                .release_one(self.device_id, self.pool_owner, &self.reservations);
        }
    }
}

/// Short-lived reservation for the second set of weights that exists during
/// hot-swap activation. Dropping it releases both the peak charge and the
/// per-device load/swap serialization guard.
#[must_use = "hold the swap admission until backend activation finishes"]
pub(crate) struct DeviceMemorySwapAdmission {
    pub(super) manager: Arc<DeviceMemoryManager>,
    pub(super) device_id: usize,
    pub(super) reservations: Vec<ExternalReservation>,
    pub(super) _load_guard: OwnedMutexGuard<()>,
}

impl Drop for DeviceMemorySwapAdmission {
    fn drop(&mut self) {
        self.manager
            .release_external_reservations(self.device_id, &self.reservations);
    }
}
