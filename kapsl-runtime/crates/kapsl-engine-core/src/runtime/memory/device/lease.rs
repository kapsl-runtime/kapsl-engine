//! Leases on device memory: the lease of a loaded model and the transient
//! lease of one request.

use crate::runtime::memory::device::{DeviceMemoryManager, ExternalReservation};
use crate::runtime::memory::{MemoryAllocationClass, MemoryClaim, MemoryDomain, MemoryOwner};
use kapsl_engine_api::ExternalDeviceMemoryReport;
use kapsl_hal::gpu_arena::PoolOwner;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) struct DeviceMemoryLease {
    pub(super) manager: Arc<DeviceMemoryManager>,
    pub(super) device_id: usize,
    pub(super) memory_owner: MemoryOwner,
    /// `None` when the model was not admitted to the device pool.
    pub(super) pool_owner: Option<PoolOwner>,
    pub(super) reservations: Vec<ExternalReservation>,
}

/// Request-lifetime reservation for CUDA memory allocated outside the pool.
pub(crate) struct DeviceMemoryTransientLease {
    pub(super) manager: Arc<DeviceMemoryManager>,
    pub(super) device_id: usize,
    pub(super) reservation: ExternalReservation,
    pub(super) class: MemoryAllocationClass,
    pub(super) bytes: usize,
}

impl DeviceMemoryTransientLease {
    pub(crate) fn matches(&self, claim: &MemoryClaim) -> bool {
        self.device_id
            == match claim.domain {
                MemoryDomain::Cuda { device_id } => device_id,
                _ => return false,
            }
            && self.reservation.memory_owner == claim.owner
            && self.class == claim.class
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn resize(&mut self, target_bytes: usize) -> Result<(), String> {
        let manager = Arc::clone(&self.manager);
        manager.reconcile_external(
            self.device_id,
            &self.reservation.allocation_id,
            target_bytes,
        )?;
        self.bytes = target_bytes;
        Ok(())
    }
}

impl Drop for DeviceMemoryTransientLease {
    fn drop(&mut self) {
        self.manager
            .release_external_reservations(self.device_id, std::slice::from_ref(&self.reservation));
    }
}

impl DeviceMemoryLease {
    pub(crate) fn owner(&self) -> MemoryOwner {
        self.memory_owner
    }

    /// Whether the device ledger already carries this backend allocation as a
    /// charge owned by this lease. `reconcile_report` sets such a charge to the
    /// reported bytes (absolute), so a row made of these allocations must not
    /// be charged again when the authority's own row grows to match.
    pub(crate) fn charges_allocation(&self, allocation_id: &str) -> bool {
        self.reservations.iter().any(|reservation| {
            reservation.owns_charge && reservation.allocation_id == allocation_id
        })
    }

    pub(crate) fn reconcile_report(
        &mut self,
        report: &ExternalDeviceMemoryReport,
    ) -> Result<(), String> {
        let actual_by_id: HashMap<_, _> = report
            .allocations
            .iter()
            .filter(|allocation| allocation.device_id == self.device_id)
            .map(|allocation| (allocation.allocation_id.as_str(), allocation.bytes))
            .collect();
        for reservation in &self.reservations {
            if !reservation.owns_charge {
                continue;
            }
            if let Some(&actual_bytes) = actual_by_id.get(reservation.allocation_id.as_str()) {
                self.manager.reconcile_external(
                    self.device_id,
                    &reservation.allocation_id,
                    actual_bytes,
                )?;
            }
        }
        Ok(())
    }
}

impl Drop for DeviceMemoryLease {
    fn drop(&mut self) {
        self.manager
            .release_one(self.device_id, self.pool_owner, &self.reservations);
    }
}
