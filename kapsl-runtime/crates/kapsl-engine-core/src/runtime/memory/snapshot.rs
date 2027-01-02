//! Point-in-time views of what the authority accounts, per row and per domain.

use crate::runtime::memory::{MemoryAllocationClass, MemoryDomain, MemoryOwner};

/// Unified per-owner view used by admission, pressure policy, and metrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemorySnapshotRow {
    pub domain: MemoryDomain,
    pub owner: MemoryOwner,
    pub(crate) class: MemoryAllocationClass,
    pub planned_bytes: usize,
    pub reserved_bytes: usize,
    pub committed_bytes: usize,
    pub observed_bytes: usize,
}

impl MemorySnapshotRow {
    /// Live footprint without double-counting accounting states during a
    /// reservation-to-observation transition.
    pub fn used_bytes(&self) -> usize {
        self.reserved_bytes
            .max(self.committed_bytes)
            .max(self.observed_bytes)
    }
}

/// One independently-budgeted domain in a [`MemorySnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryDomainSnapshot {
    pub domain: MemoryDomain,
    pub budget_bytes: usize,
    pub planned_bytes: usize,
    pub reserved_bytes: usize,
    pub committed_bytes: usize,
    pub observed_bytes: usize,
    pub available_bytes: usize,
    /// The part of the used bytes that models took for their runs and give
    /// back: the working memory of elastic pools.
    pub working_bytes: usize,
}

impl MemoryDomainSnapshot {
    pub fn used_bytes(&self) -> usize {
        self.reserved_bytes
            .max(self.committed_bytes)
            .max(self.observed_bytes)
    }
}

/// Atomic point-in-time accounting across every memory adapter.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemorySnapshot {
    pub rows: Vec<MemorySnapshotRow>,
    pub domains: Vec<MemoryDomainSnapshot>,
    pub foreign_pressure_active: bool,
}

impl MemorySnapshot {
    pub fn domain(&self, domain: &MemoryDomain) -> Option<&MemoryDomainSnapshot> {
        self.domains.iter().find(|item| &item.domain == domain)
    }

    pub(crate) fn max_host_ratio(&self) -> Option<f64> {
        let is_host = |domain: &MemoryDomain| {
            matches!(
                domain,
                MemoryDomain::Host
                    | MemoryDomain::HostPinned { .. }
                    | MemoryDomain::HostMapped { .. }
            )
        };
        let budget = self
            .domain(&MemoryDomain::Host)
            .map(|item| item.budget_bytes)
            .or_else(|| {
                self.domains
                    .iter()
                    .find(|item| is_host(&item.domain))
                    .map(|item| item.budget_bytes)
            })?;
        if budget == 0 {
            return None;
        }
        let (reserved, committed, attributed_observed) = self
            .rows
            .iter()
            .filter(|row| is_host(&row.domain))
            .fold((0usize, 0usize, 0usize), |acc, row| {
                (
                    acc.0.saturating_add(row.reserved_bytes),
                    acc.1.saturating_add(row.committed_bytes),
                    acc.2.saturating_add(row.observed_bytes),
                )
            });
        let sampled_observed = self
            .domain(&MemoryDomain::Host)
            .map(|item| item.observed_bytes)
            .unwrap_or(0);
        Some(
            reserved
                .max(committed)
                .max(attributed_observed.max(sampled_observed)) as f64
                / budget as f64,
        )
    }

    /// Highest pressure ratio across accelerator/provider domains. CUDA and
    /// accounting-only providers use identical pressure semantics once a
    /// provider budget is known.
    ///
    /// Working memory does not count. A run that finds no room is refused on
    /// its own, and what no run needs is given back when another model asks
    /// for it, so a device filled by it is in use and not short of memory.
    /// Counting it would limit every other model whenever one runs a large
    /// batch.
    pub(crate) fn max_device_ratio(&self) -> Option<f64> {
        self.domains
            .iter()
            .filter(|item| {
                matches!(
                    item.domain,
                    MemoryDomain::Cuda { .. } | MemoryDomain::Provider { .. }
                )
            })
            .filter(|item| item.budget_bytes > 0)
            .map(|item| {
                let used = item
                    .used_bytes()
                    .max(item.budget_bytes.saturating_sub(item.available_bytes));
                used.saturating_sub(item.working_bytes) as f64 / item.budget_bytes as f64
            })
            .reduce(f64::max)
    }

    pub(crate) fn cap_replica_target(
        &self,
        model_id: u32,
        current_replicas: u32,
        proposed_target: u32,
    ) -> u32 {
        if proposed_target <= current_replicas || current_replicas == 0 {
            return proposed_target;
        }
        let mut additions = proposed_target - current_replicas;
        let mut saw_memory = false;
        for domain in &self.domains {
            let model_bytes = self
                .rows
                .iter()
                .filter(|row| row.owner.model_id == model_id && row.domain == domain.domain)
                .map(|row| row.committed_bytes.max(row.observed_bytes))
                .fold(0usize, usize::saturating_add);
            if model_bytes == 0 {
                continue;
            }
            saw_memory = true;
            let per_replica = model_bytes.saturating_add(current_replicas as usize - 1)
                / current_replicas as usize;
            if let Some(fit) = domain.available_bytes.checked_div(per_replica) {
                additions = additions.min(fit as u32);
            }
        }
        if saw_memory {
            current_replicas.saturating_add(additions)
        } else {
            proposed_target
        }
    }
}
