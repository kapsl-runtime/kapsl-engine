//! The growth preflight: whether new claims fit their domains, checked
//! against the same snapshot that pressure and autoscaling see.

use crate::runtime::memory::{
    MemoryAllocationClass, MemoryAuthority, MemoryDomain, MemoryPlan, MemorySnapshot,
    MemorySnapshotRow,
};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::{MemoryClaimSource, MemoryOwner};
use std::collections::HashMap;
use std::sync::atomic::Ordering;

impl MemoryAuthority {
    /// Validate a prospective lease increase against the exact state exposed
    /// to pressure and autoscaling policy. Callers hold `operations`, making
    /// this check and the following adapter reservations one transaction.
    pub(in crate::runtime::memory) fn preflight_growth_locked(
        &self,
        plan: &MemoryPlan,
    ) -> Result<(), String> {
        let snapshot = self.snapshot_unlocked();
        self.preflight_growth_against_snapshot_locked(plan, &snapshot)
    }

    pub(super) fn preflight_growth_against_snapshot_locked(
        &self,
        plan: &MemoryPlan,
        snapshot: &MemorySnapshot,
    ) -> Result<(), String> {
        if plan.claims().iter().all(|claim| claim.bytes == 0) {
            return Ok(());
        }
        let mut additions_by_domain = HashMap::<MemoryDomain, usize>::new();
        for claim in plan.claims() {
            let bytes = additions_by_domain.entry(claim.domain.clone()).or_default();
            *bytes = bytes.saturating_add(claim.bytes);
        }
        for (domain, requested) in additions_by_domain {
            if requested == 0 {
                continue;
            }
            let Some(current) = snapshot.domain(&domain) else {
                if matches!(
                    domain,
                    MemoryDomain::HostPinned { .. }
                        | MemoryDomain::HostMapped { .. }
                        | MemoryDomain::Provider { .. }
                ) {
                    // Provider-specific limits are intentionally deferred; the
                    // provider adapter still owns and reports the allocation.
                    // Pinned/mapped rows are enforced by the aggregate host
                    // snapshot immediately below.
                    continue;
                }
                return Err(format!(
                    "memory authority has no budget for {domain}: requested={requested} bytes"
                ));
            };
            if current.budget_bytes == 0 && matches!(domain, MemoryDomain::Provider { .. }) {
                continue;
            }
            if requested > current.available_bytes {
                return Err(format!(
                    "memory authority rejected growth in {domain}: requested={requested} available={} planned={} reserved={} committed={} observed={} budget={} bytes",
                    current.available_bytes,
                    current.planned_bytes,
                    current.reserved_bytes,
                    current.committed_bytes,
                    current.observed_bytes,
                    current.budget_bytes,
                ));
            }
        }

        #[cfg(feature = "gpu-device-pool")]
        if let Some(manager) = self.cuda.as_ref() {
            let mut additions_by_workload = HashMap::<(usize, MemoryOwner), usize>::new();
            for claim in plan.claims().iter().filter(|claim| {
                matches!(claim.domain, MemoryDomain::Cuda { .. })
                    && matches!(claim.source, MemoryClaimSource::Runtime { .. })
                    && claim.bytes > 0
            }) {
                let MemoryDomain::Cuda { device_id } = claim.domain else {
                    unreachable!("filtered CUDA claim")
                };
                let Some(pool_available) = manager.runtime_allocatable(claim)? else {
                    // Model-load admission establishes the workload quota after
                    // this central reservation; request paths always find it.
                    continue;
                };
                let reserved = snapshot
                    .rows
                    .iter()
                    .filter(|row| row.domain == claim.domain && row.owner == claim.owner)
                    .map(|row| row.reserved_bytes.max(row.committed_bytes))
                    .fold(0usize, usize::saturating_add);
                let observed = snapshot
                    .rows
                    .iter()
                    .filter(|row| row.domain == claim.domain && row.owner == claim.owner)
                    .map(|row| row.observed_bytes)
                    .fold(0usize, usize::saturating_add);
                let outstanding = reserved.saturating_sub(observed);
                let planned = additions_by_workload
                    .entry((device_id, claim.owner))
                    .or_default();
                let available = pool_available
                    .saturating_sub(outstanding)
                    .saturating_sub(*planned);
                if claim.bytes > available {
                    return Err(format!(
                        "CUDA memory authority rejected growth for {}: requested={} available={} outstanding={} pool_allocatable={} device={} bytes",
                        claim.owner,
                        claim.bytes,
                        available,
                        outstanding,
                        pool_available,
                        device_id,
                    ));
                }
                *planned = planned.saturating_add(claim.bytes);
            }
        }

        // Host, pinned, and mapped rows have distinct metric domains but draw
        // from one physical budget and the same two class groups.
        let is_host = |domain: &MemoryDomain| {
            matches!(
                domain,
                MemoryDomain::Host
                    | MemoryDomain::HostPinned { .. }
                    | MemoryDomain::HostMapped { .. }
            )
        };
        let host_additions = plan
            .claims()
            .iter()
            .filter(|claim| is_host(&claim.domain))
            .map(|claim| claim.bytes)
            .fold(0usize, usize::saturating_add);
        if host_additions > 0 {
            let host_reserved = snapshot
                .rows
                .iter()
                .filter(|row| is_host(&row.domain))
                .map(|row| row.reserved_bytes)
                .fold(0usize, usize::saturating_add);
            let host_committed = snapshot
                .rows
                .iter()
                .filter(|row| is_host(&row.domain))
                .map(|row| row.committed_bytes)
                .fold(0usize, usize::saturating_add);
            let attributed_observed = snapshot
                .rows
                .iter()
                .filter(|row| is_host(&row.domain))
                .map(|row| row.observed_bytes)
                .fold(0usize, usize::saturating_add);
            let sampled_observed = snapshot
                .domain(&MemoryDomain::Host)
                .map(|domain| domain.observed_bytes)
                .unwrap_or(0);
            let used = host_reserved
                .max(host_committed)
                .max(attributed_observed.max(sampled_observed));
            let host_available = self.host.budget().safe_bytes.saturating_sub(used);
            if host_additions > host_available {
                return Err(format!(
                    "host memory authority rejected growth: requested={host_additions} available={host_available} reserved={host_reserved} committed={host_committed} observed={} budget={} bytes",
                    attributed_observed.max(sampled_observed),
                    self.host.budget().safe_bytes,
                ));
            }

            for kv_group in [false, true] {
                let group_additions = plan
                    .claims()
                    .iter()
                    .filter(|claim| {
                        is_host(&claim.domain)
                            && (claim.class == MemoryAllocationClass::KvCache) == kv_group
                    })
                    .map(|claim| claim.bytes)
                    .fold(0usize, usize::saturating_add);
                let group_used = snapshot
                    .rows
                    .iter()
                    .filter(|row| {
                        is_host(&row.domain)
                            && (row.class == MemoryAllocationClass::KvCache) == kv_group
                    })
                    .map(MemorySnapshotRow::used_bytes)
                    .fold(0usize, usize::saturating_add);
                let class = if kv_group {
                    MemoryAllocationClass::KvCache
                } else {
                    MemoryAllocationClass::ModelSession
                };
                let class_limit = self.host.budget().class_limit(class);
                if group_additions > class_limit.saturating_sub(group_used) {
                    return Err(format!(
                        "host memory authority rejected {} growth: requested={} used={} class_budget={} bytes",
                        if kv_group { "KV" } else { "model/request" },
                        group_additions,
                        group_used,
                        class_limit,
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn budget_for_domain(&self, domain: &MemoryDomain) -> usize {
        match domain {
            MemoryDomain::Host
            | MemoryDomain::HostPinned { .. }
            | MemoryDomain::HostMapped { .. } => self.host.budget().safe_bytes,
            MemoryDomain::Cuda { device_id } => self
                .live_ceiling
                .lock()
                .get(device_id)
                .map(|value| value.load(Ordering::Relaxed))
                .or_else(|| self.domain_budgets.get(domain).copied())
                .unwrap_or(0),
            MemoryDomain::Provider { provider, .. } => self
                .domain_budgets
                .get(domain)
                .copied()
                .or_else(|| {
                    self.domain_budgets
                        .get(&MemoryDomain::Provider {
                            provider: provider.clone(),
                            device_id: None,
                        })
                        .copied()
                })
                .unwrap_or(0),
        }
    }
}
