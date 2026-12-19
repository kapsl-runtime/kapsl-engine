//! What the device pools need at startup: the pool mode, the bootstrap
//! demand and plan, and why a pool is refused.

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DevicePoolMode {
    Off,
    Fixed(usize),
    Auto { explicit: bool },
}

#[derive(Debug, Clone, Default)]
pub(super) struct DeviceBootstrapDemand {
    pub(super) wants_pool: bool,
    /// Some model takes its KV from the pool only where the device cannot
    /// give it an elastic pool of its own.
    wants_pool_without_elastic_kv: bool,
    pub(super) has_isolated_worker: bool,
    external_allocations: HashMap<String, usize>,
    pooled_allocations: HashMap<String, usize>,
}

impl DeviceBootstrapDemand {
    pub(super) fn planned_external_bytes(&self) -> usize {
        self.external_allocations
            .values()
            .copied()
            .fold(0usize, usize::saturating_add)
    }

    pub(super) fn minimum_pool_bytes(&self) -> usize {
        self.pooled_allocations
            .values()
            .copied()
            .fold(0usize, usize::saturating_add)
    }

    /// Whether automatic mode the operator did not request explicitly
    /// provisions a pool: some model's route allocates from it, and no
    /// isolated worker on the device would compete with a parent backing.
    /// `elastic_kv_by_default` is asked only when a model's route depends
    /// on it.
    pub(super) fn wants_implicit_pool(&self, elastic_kv_by_default: impl FnOnce() -> bool) -> bool {
        !self.has_isolated_worker
            && (self.wants_pool || (self.wants_pool_without_elastic_kv && !elastic_kv_by_default()))
    }
}

/// Why a dynamic load that needs a bigger pool than the one already admitted is refused. The harness
/// (`claude/gpu-verify/lib/gv.py`, check e on the pool opt-in path) parses exactly this text.
pub fn pool_floor_refusal(
    device_id: usize,
    current_capacity: usize,
    required_capacity: usize,
    cause: &str,
) -> String {
    format!(
        "automatic CUDA pool on device {device_id} is {current_capacity} bytes but the dynamic load requires at least {required_capacity} bytes; {cause} and cannot be rematerialized"
    )
}

pub(super) fn auto_pool_requires_rematerialization(
    current_capacity_bytes: usize,
    required_capacity_bytes: usize,
) -> bool {
    required_capacity_bytes > current_capacity_bytes
}

/// What the pool and the ledger could offer a dynamic load that the pool
/// cannot hold. Message only: it does not change when a load is refused. It
/// follows the harness-parsed `pool_floor_refusal` text, never replaces it.
#[derive(Debug, Clone, Copy)]
pub(super) struct PoolRefusal {
    pub(super) capacity_bytes: usize,
    pub(super) free_bytes: usize,
    pub(super) budget_bytes: Option<usize>,
    pub(super) available_bytes: Option<usize>,
}

impl PoolRefusal {
    pub(super) fn refuse(&self, device_id: usize, required_bytes: usize, cause: &str) -> String {
        let ledger = match (self.budget_bytes, self.available_bytes) {
            (Some(budget), Some(available)) => format!(
                "; the device ledger budget is {budget} bytes with {available} bytes available"
            ),
            _ => String::new(),
        };
        format!(
            "{} (the pool has {} of {} bytes free; this model plans {} pooled bytes, weights plus workspace{ledger})",
            pool_floor_refusal(device_id, self.capacity_bytes, required_bytes, cause),
            self.free_bytes,
            self.capacity_bytes,
            required_bytes,
        )
    }
}

/// Host-only demand summary built before a physical CUDA backing allocation is
/// chosen. Allocation IDs let duplicate immutable GGUF weights be counted once.
#[derive(Debug, Clone, Default)]
pub struct DeviceMemoryBootstrapPlan {
    pub(super) devices: HashMap<usize, DeviceBootstrapDemand>,
}

impl DeviceMemoryBootstrapPlan {
    pub(crate) fn mark_pool_consumer(&mut self, device_id: usize) {
        self.devices.entry(device_id).or_default().wants_pool = true;
    }

    /// A model on the device takes its KV from the pool unless the device
    /// gives it an elastic pool of its own.
    pub(crate) fn mark_pool_consumer_without_elastic_kv(&mut self, device_id: usize) {
        self.devices
            .entry(device_id)
            .or_default()
            .wants_pool_without_elastic_kv = true;
    }

    pub(crate) fn mark_isolated_worker(&mut self, device_id: usize) {
        self.devices
            .entry(device_id)
            .or_default()
            .has_isolated_worker = true;
    }

    pub(crate) fn add_external_allocation(
        &mut self,
        device_id: usize,
        allocation_id: impl Into<String>,
        bytes: usize,
    ) {
        let allocations = &mut self
            .devices
            .entry(device_id)
            .or_default()
            .external_allocations;
        allocations
            .entry(allocation_id.into())
            .and_modify(|current| *current = (*current).max(bytes))
            .or_insert(bytes);
    }

    pub(crate) fn add_pooled_allocation(
        &mut self,
        device_id: usize,
        allocation_id: impl Into<String>,
        bytes: usize,
    ) {
        let allocations = &mut self
            .devices
            .entry(device_id)
            .or_default()
            .pooled_allocations;
        allocations
            .entry(allocation_id.into())
            .and_modify(|current| *current = (*current).max(bytes))
            .or_insert(bytes);
    }

    pub(super) fn demand(&self, device_id: usize) -> DeviceBootstrapDemand {
        self.devices.get(&device_id).cloned().unwrap_or_default()
    }

    /// `(minimum pooled, planned external)` bytes on a device whose demand
    /// makes automatic mode provision a pool; `None` when it would not.
    /// `elastic_kv` says whether the device can hold elastic KV pools.
    #[cfg(test)]
    pub(crate) fn implicit_pool_demand(
        &self,
        device_id: usize,
        elastic_kv: bool,
    ) -> Option<(usize, usize)> {
        let demand = self.demand(device_id);
        demand
            .wants_implicit_pool(|| elastic_kv)
            .then(|| (demand.minimum_pool_bytes(), demand.planned_external_bytes()))
    }
}
