//! Building the point-in-time snapshot of everything the authority
//! accounts.

use crate::runtime::memory::GpuRegionSnapshot;
use crate::runtime::memory::{
    MemoryAccountingBytes, MemoryAllocationClass, MemoryAuthority, MemoryDomain,
    MemoryDomainSnapshot, MemoryOwner, MemoryRowKey, MemorySnapshot, MemorySnapshotRow,
};
use std::collections::HashMap;
use std::sync::atomic::Ordering;

impl MemoryAuthority {
    pub fn snapshot(&self) -> MemorySnapshot {
        let _operation = self.operations.lock();
        self.snapshot_unlocked()
    }

    /// Sample physical backing separately from atomic admission accounting.
    /// These bytes describe existing charges, not additional budget claims.
    /// In particular, do not hold `operations` while sampling backing locks.
    pub(crate) fn gpu_region_snapshots(&self) -> Vec<GpuRegionSnapshot> {
        #[cfg(feature = "gpu-device-pool")]
        return self
            .cuda
            .as_ref()
            .map(|manager| manager.region_snapshots())
            .unwrap_or_default();
        #[cfg(not(feature = "gpu-device-pool"))]
        Vec::new()
    }

    pub(super) fn snapshot_unlocked(&self) -> MemorySnapshot {
        #[cfg(feature = "gpu-device-pool")]
        let pool_observations = self
            .cuda
            .as_ref()
            .map(|manager| manager.observed_pool_claims())
            .unwrap_or_default();
        #[cfg(feature = "gpu-device-pool")]
        let pool_observed_by_domain = pool_observations.iter().fold(
            HashMap::<MemoryDomain, usize>::new(),
            |mut domains, claim| {
                let bytes = domains.entry(claim.domain.clone()).or_default();
                *bytes = bytes.saturating_add(claim.bytes);
                domains
            },
        );
        let accounting = self.accounting.lock();
        let mut rows = HashMap::<MemoryRowKey, MemoryAccountingBytes>::new();
        for lease in accounting.leases.values() {
            for (key, value) in lease {
                let aggregate = rows.entry(key.clone()).or_default();
                aggregate.planned = aggregate.planned.saturating_add(value.planned);
                aggregate.reserved = aggregate.reserved.saturating_add(value.reserved);
                aggregate.committed = aggregate.committed.saturating_add(value.committed);
                aggregate.observed = aggregate.observed.saturating_add(value.observed);
            }
        }
        #[cfg(feature = "gpu-device-pool")]
        for claim in &pool_observations {
            let row = rows.entry(MemoryRowKey::from_claim(claim)).or_default();
            row.observed = row.observed.max(claim.bytes);
        }
        for (&device_id, &bytes) in &accounting.runtime_overhead {
            let key = MemoryRowKey {
                domain: MemoryDomain::Cuda { device_id },
                owner: MemoryOwner::runtime(device_id as u32),
                class: MemoryAllocationClass::RuntimeOverhead,
            };
            rows.entry(key).or_default().observed = bytes;
        }
        let mut snapshot_rows: Vec<_> = rows
            .iter()
            .map(|(key, value)| MemorySnapshotRow {
                domain: key.domain.clone(),
                owner: key.owner,
                class: key.class,
                planned_bytes: value.planned,
                reserved_bytes: value.reserved,
                committed_bytes: value.committed,
                observed_bytes: value.observed,
            })
            .collect();
        snapshot_rows.sort_by_key(|row| {
            (
                row.domain.to_string(),
                row.owner.model_id,
                row.owner.replica_id,
                row.class.to_string(),
            )
        });

        let mut domains = self.domain_budgets.clone();
        for (device_id, ceiling) in self.live_ceiling.lock().iter() {
            domains.insert(
                MemoryDomain::Cuda {
                    device_id: *device_id,
                },
                ceiling.load(Ordering::Relaxed),
            );
        }
        for row in &snapshot_rows {
            domains
                .entry(row.domain.clone())
                .or_insert_with(|| self.budget_for_domain(&row.domain));
        }
        for domain in accounting.observed_domains.keys() {
            domains
                .entry(domain.clone())
                .or_insert_with(|| self.budget_for_domain(domain));
        }
        let mut working_by_domain = HashMap::<MemoryDomain, usize>::new();
        for lease in &accounting.working_memory {
            for (key, value) in accounting.leases.get(lease).into_iter().flatten() {
                let bytes = working_by_domain.entry(key.domain.clone()).or_default();
                *bytes = bytes.saturating_add(value.reserved.max(value.committed));
            }
        }
        let mut domain_rows = Vec::with_capacity(domains.len());
        for (domain, budget_bytes) in domains {
            let (planned, reserved, committed, attributed_observed) = snapshot_rows
                .iter()
                .filter(|row| row.domain == domain)
                .fold((0usize, 0usize, 0usize, 0usize), |acc, row| {
                    // Runtime overhead is attribution only: it stays visible as
                    // a row but never feeds the domain's observed figure, which
                    // would otherwise lower `available` whenever no sampled
                    // value dominates the attributed sum.
                    let attributed = if row.owner.is_runtime() {
                        0
                    } else {
                        row.observed_bytes
                    };
                    (
                        acc.0.saturating_add(row.planned_bytes),
                        acc.1.saturating_add(row.reserved_bytes),
                        acc.2.saturating_add(row.committed_bytes),
                        acc.3.saturating_add(attributed),
                    )
                });
            let sampled_observed = accounting
                .observed_domains
                .get(&domain)
                .copied()
                .unwrap_or(0);
            #[cfg(feature = "gpu-device-pool")]
            let sampled_observed = if matches!(domain, MemoryDomain::Cuda { .. }) {
                sampled_observed
                    .saturating_add(pool_observed_by_domain.get(&domain).copied().unwrap_or(0))
            } else {
                sampled_observed
            };
            let observed = sampled_observed.max(attributed_observed);
            let used = reserved.max(committed).max(observed);
            let working_bytes = working_by_domain.get(&domain).copied().unwrap_or(0);
            domain_rows.push(MemoryDomainSnapshot {
                domain,
                budget_bytes,
                planned_bytes: planned,
                reserved_bytes: reserved,
                committed_bytes: committed,
                observed_bytes: observed,
                available_bytes: budget_bytes.saturating_sub(used),
                working_bytes,
            });
        }
        domain_rows.sort_by_key(|row| row.domain.to_string());
        drop(accounting);
        MemorySnapshot {
            rows: snapshot_rows,
            domains: domain_rows,
            foreign_pressure_active: self.foreign_pressure_active(),
        }
    }
}
