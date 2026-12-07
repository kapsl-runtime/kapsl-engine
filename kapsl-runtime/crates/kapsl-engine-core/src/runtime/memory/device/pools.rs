//! Materializing the device pools: configured, fixed and auto-sized.

use crate::runtime::memory::device::{
    auto_pool_requires_rematerialization, DeviceBootstrapDemand, DeviceMemoryBootstrapPlan,
    DeviceMemoryManager, DevicePoolMode, ManagedDevicePool, PoolRefusal,
};
use crate::runtime::memory::device_budget::{
    choose_auto_pool_capacity, AutoPoolSizingDecision, AutoPoolSizingInput,
};
use crate::runtime::memory::pool_clients::PoolClients;
use crate::runtime::memory::DevicePoolError;
use kapsl_hal::gpu_arena_region::GpuArenaRegion;
use std::sync::atomic::Ordering;
use std::sync::Arc;

impl DeviceMemoryManager {
    pub(super) fn materialize_configured_pools(
        &self,
        bootstrap: &DeviceMemoryBootstrapPlan,
    ) -> Result<(), String> {
        for (&device_id, authority) in &self.devices {
            let demand = bootstrap.demand(device_id);
            if matches!(
                authority.pool_mode,
                DevicePoolMode::Auto { explicit: false }
            ) && demand.has_isolated_worker
            {
                // A parent-owned backing allocation would compete with the
                // child before it can load weights. Keep the existing worker
                // isolation contract: only an explicit operator pool policy
                // may override this conservative suppression.
                authority
                    .implicit_auto_attempted
                    .store(true, Ordering::Release);
                log::info!(
                    "[device-memory] implicit parent CUDA pool suppressed on device {} because an isolated model worker targets that device",
                    device_id
                );
            }
        }

        // Validate every deterministic sizing decision before allocating the
        // first device pool. Physical allocation failures can still happen
        // later if live free VRAM changes, but a bad configuration cannot leave
        // startup partially allocated across devices.
        for (&device_id, authority) in &self.devices {
            let demand = bootstrap.demand(device_id);
            match authority.pool_mode {
                DevicePoolMode::Fixed(capacity) => {
                    self.validate_fixed_pool(device_id, capacity, &demand)?;
                }
                DevicePoolMode::Auto { explicit } if explicit || demand.wants_implicit_pool() => {
                    let (_, decision) = self.auto_pool_sizing_decision(device_id, &demand)?;
                    if explicit && decision.capacity_bytes.is_none() {
                        return Err(format!(
                            "automatic CUDA pool sizing failed on device {device_id}: {}",
                            decision
                                .reason
                                .unwrap_or_else(|| "no viable capacity".to_string())
                        ));
                    }
                }
                DevicePoolMode::Off | DevicePoolMode::Auto { .. } => {}
            }
        }

        for (&device_id, authority) in &self.devices {
            let demand = bootstrap.demand(device_id);
            match authority.pool_mode {
                DevicePoolMode::Off => {}
                DevicePoolMode::Fixed(capacity) => {
                    self.materialize_pool(device_id, capacity, false)?;
                }
                DevicePoolMode::Auto { explicit } if explicit || demand.wants_implicit_pool() => {
                    self.materialize_auto_pool(device_id, &demand, explicit)?;
                }
                DevicePoolMode::Auto { .. } => {}
            }
        }
        Ok(())
    }

    fn validate_fixed_pool(
        &self,
        device_id: usize,
        capacity: usize,
        demand: &DeviceBootstrapDemand,
    ) -> Result<(), String> {
        let planned = demand.planned_external_bytes();
        let minimum_pool = demand.minimum_pool_bytes();
        let safe_budget = self
            .budget
            .lock()
            .unwrap()
            .snapshot(device_id)
            .map(|snapshot| snapshot.budget_bytes)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        if capacity.saturating_add(planned) > safe_budget {
            return Err(format!(
                "fixed CUDA pool on device {device_id} ({capacity} bytes) plus planned external weights ({planned} bytes) exceeds the {safe_budget}-byte safe budget"
            ));
        }
        if capacity < minimum_pool {
            return Err(format!(
                "fixed CUDA pool on device {device_id} ({capacity} bytes) is smaller than the {minimum_pool}-byte planned pooled model footprint"
            ));
        }
        Ok(())
    }

    /// Materialize a deferred implicit-auto pool before constructing the first
    /// backend/session targeting that device. Existing pools remain immutable.
    pub(crate) fn ensure_pools_for_plan(
        &self,
        bootstrap: &DeviceMemoryBootstrapPlan,
    ) -> Result<(), DevicePoolError> {
        for (&device_id, demand) in &bootstrap.devices {
            if !demand.wants_implicit_pool() {
                continue;
            }
            let Some(authority) = self.devices.get(&device_id) else {
                continue;
            };
            match authority.pool_mode {
                DevicePoolMode::Fixed(capacity) => {
                    self.validate_fixed_pool(device_id, capacity, demand)?;
                    if !self.has_pool(device_id) {
                        self.materialize_pool(device_id, capacity, false)?;
                    }
                }
                DevicePoolMode::Auto { explicit } => {
                    let current_capacity = self.pool_capacity_bytes(device_id);
                    if current_capacity == 0 {
                        self.materialize_auto_pool(device_id, demand, explicit)?;
                    } else if auto_pool_requires_rematerialization(
                        current_capacity,
                        demand.minimum_pool_bytes(),
                    ) {
                        self.grow_idle_auto_pool(device_id, demand, explicit)?;
                    }
                }
                DevicePoolMode::Off => {}
            }
        }
        Ok(())
    }

    fn materialize_auto_pool(
        &self,
        device_id: usize,
        demand: &DeviceBootstrapDemand,
        explicit: bool,
    ) -> Result<(), DevicePoolError> {
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        // Serialize the sizing decision as well as allocation/registration.
        // Concurrent first model starts must not size competing immutable
        // pools from different demand snapshots.
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        self.materialize_auto_pool_locked(device_id, demand, explicit)
    }

    /// Materialize an automatic pool while the caller holds this device's
    /// `pool_init_lock`.
    fn materialize_auto_pool_locked(
        &self,
        device_id: usize,
        demand: &DeviceBootstrapDemand,
        explicit: bool,
    ) -> Result<(), DevicePoolError> {
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        if self.has_pool(device_id) {
            return Ok(());
        }
        if !explicit
            && authority
                .implicit_auto_attempted
                .swap(true, Ordering::AcqRel)
        {
            // An implicit-auto decision is process-lifetime. In particular,
            // do not retry a declined aggregate startup decision later with a
            // smaller single-model view that omits its peers' weights.
            return Ok(());
        }
        let (safe_budget, decision) = self.auto_pool_sizing_decision(device_id, demand)?;
        let Some(capacity) = decision.capacity_bytes else {
            let reason = decision
                .reason
                .unwrap_or_else(|| "no viable capacity".to_string());
            if explicit {
                return Err(DevicePoolError::capacity_refused(format!(
                    "automatic CUDA pool sizing failed on device {device_id}: {reason}"
                )));
            }
            log::warn!(
                "[device-memory] automatic CUDA pool disabled on device {}: {} (safe_budget={} planned_external={} unpooled_reserve={})",
                device_id,
                reason,
                safe_budget,
                decision.planned_external_bytes,
                decision.unpooled_reserve_bytes,
            );
            return Ok(());
        };
        log::info!(
            "[device-memory] automatic CUDA pool sizing on device {}: safe_budget={} planned_external={} minimum_pooled={} unpooled_reserve={} pooled={} bytes",
            device_id,
            safe_budget,
            decision.planned_external_bytes,
            demand.minimum_pool_bytes(),
            decision.unpooled_reserve_bytes,
            capacity,
        );
        self.materialize_pool_locked(device_id, capacity, !explicit)
    }

    /// Replace an idle automatic pool when a later dynamic model load has a
    /// larger pooled-memory floor than the process-start demand. CUDA backing
    /// is immutable, so growth is safe only before any workload admission and
    /// while every byte in the existing pool is free.
    fn grow_idle_auto_pool(
        &self,
        device_id: usize,
        demand: &DeviceBootstrapDemand,
        explicit: bool,
    ) -> Result<(), DevicePoolError> {
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        let Some(pool) = self.pools.lock().unwrap().get(&device_id).cloned() else {
            return self.materialize_auto_pool_locked(device_id, demand, explicit);
        };
        let current_capacity = pool.capacity_bytes();
        let required_capacity = demand.minimum_pool_bytes();
        if !auto_pool_requires_rematerialization(current_capacity, required_capacity) {
            return Ok(());
        }
        let refusal = {
            let snapshot = self.budget.lock().unwrap().snapshot(device_id);
            PoolRefusal {
                capacity_bytes: current_capacity,
                free_bytes: pool.free_bytes(),
                budget_bytes: snapshot.map(|snapshot| snapshot.budget_bytes),
                available_bytes: snapshot.map(|snapshot| snapshot.available_bytes()),
            }
        };
        if self
            .admission_refs
            .lock()
            .unwrap()
            .keys()
            .any(|(candidate, _)| *candidate == device_id)
        {
            return Err(DevicePoolError::capacity_refused(refusal.refuse(
                device_id,
                required_capacity,
                "the pool has admitted workloads",
            )));
        }
        if pool.free_bytes() != current_capacity {
            return Err(DevicePoolError::capacity_refused(refusal.refuse(
                device_id,
                required_capacity,
                "the pool still has live allocations",
            )));
        }
        if !pool.clients.retire().map_err(|error| {
            format!("cannot rematerialize automatic CUDA pool on device {device_id}: {error}")
        })? {
            return Err(format!(
                "cannot rematerialize automatic CUDA pool on device {device_id}: backend clients are still live"
            )
            .into());
        }
        {
            let mut pools = self.pools.lock().unwrap();
            if Arc::strong_count(&pool) != 2 {
                return Err("arena still has a runtime observer; retry capacity change".into());
            }
            pools.remove(&device_id);
        }
        match authority.regions.retire_arena(&pool.region) {
            Ok(true) => {}
            result => {
                self.pools.lock().unwrap().insert(device_id, pool);
                return Err(result
                    .err()
                    .unwrap_or_else(|| "arena still has live region or compatibility leases".into())
                    .into());
            }
        }
        if let Some(metrics) = self.metrics.lock().unwrap().clone() {
            metrics.remove_gpu_device_pool_metrics(&device_id.to_string());
        }
        drop(pool);
        authority
            .implicit_auto_attempted
            .store(false, Ordering::Release);
        let snapshot = self.budget.lock().unwrap().set_pooled_bytes(device_id, 0)?;
        self.publish_metrics(device_id, snapshot);
        log::info!(
            "[device-memory] rematerializing idle automatic CUDA pool on device {}: previous={} required_at_least={} bytes",
            device_id,
            current_capacity,
            required_capacity,
        );
        self.materialize_auto_pool_locked(device_id, demand, explicit)
    }

    fn auto_pool_sizing_decision(
        &self,
        device_id: usize,
        demand: &DeviceBootstrapDemand,
    ) -> Result<(usize, AutoPoolSizingDecision), String> {
        let snapshot = self
            .budget
            .lock()
            .unwrap()
            .snapshot(device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        let already_charged = snapshot
            .planned_external_bytes
            .saturating_add(snapshot.external_bytes);
        let planned_external = already_charged.saturating_add(demand.planned_external_bytes());
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        // A no-model process may defer allocation for hours. Refresh physical
        // availability at the one-time materialization point, while adding
        // already-ledgered bytes back before applying the same accounting so
        // they are not subtracted twice.
        let current_free = self.free_device_bytes(device_id)?;
        let live_adjusted_budget = current_free
            .saturating_sub(authority.auto_driver_reserve_bytes)
            .saturating_add(already_charged);
        let sizing_budget = snapshot.budget_bytes.min(live_adjusted_budget);
        let decision = choose_auto_pool_capacity(AutoPoolSizingInput {
            safe_budget_bytes: sizing_budget,
            planned_external_bytes: planned_external,
            minimum_pool_bytes: demand.minimum_pool_bytes(),
            unpooled_reserve_bytes: authority.unpooled_reserve_bytes,
        });
        Ok((sizing_budget, decision))
    }

    fn materialize_pool(
        &self,
        device_id: usize,
        capacity: usize,
        allow_allocation_fallback: bool,
    ) -> Result<(), DevicePoolError> {
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        self.materialize_pool_locked(device_id, capacity, allow_allocation_fallback)
    }

    /// Materialize while the caller holds this device's `pool_init_lock`.
    fn materialize_pool_locked(
        &self,
        device_id: usize,
        capacity: usize,
        allow_allocation_fallback: bool,
    ) -> Result<(), DevicePoolError> {
        if self.has_pool(device_id) {
            return Ok(());
        }
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;

        let previous = self
            .budget
            .lock()
            .unwrap()
            .snapshot(device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        let charged = self
            .budget
            .lock()
            .unwrap()
            .set_pooled_bytes(device_id, capacity)
            .map_err(DevicePoolError::capacity_refused)?;
        let pool = match GpuArenaRegion::new(Arc::clone(&authority.cuda), capacity) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                let _ = self
                    .budget
                    .lock()
                    .unwrap()
                    .set_pooled_bytes(device_id, previous.pooled_bytes);
                if allow_allocation_fallback {
                    log::warn!(
                        "[device-memory] automatic {}-byte CUDA pool allocation failed on device {}; continuing without a runtime-owned pool: {}",
                        capacity,
                        device_id,
                        error
                    );
                    return Ok(());
                }
                return Err(DevicePoolError::capacity_refused(format!(
                    "failed to create {capacity}-byte device pool on CUDA device {device_id}: {error}"
                )));
            }
        };
        let region = match authority.regions.install_arena(pool) {
            Ok(region) => region,
            Err(error) => {
                // install_arena consumes and drops rejected backing before its
                // physical charge can be rolled back.
                self.budget
                    .lock()
                    .unwrap()
                    .set_pooled_bytes(device_id, previous.pooled_bytes)?;
                return Err(error.into());
            }
        };
        self.pools.lock().unwrap().insert(
            device_id,
            Arc::new(ManagedDevicePool {
                region,
                clients: Arc::new(PoolClients::default()),
            }),
        );
        self.publish_metrics(device_id, charged);
        Ok(())
    }
}
