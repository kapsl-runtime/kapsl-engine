//! Growing and shrinking the reservations a lease holds.

use super::aggregate_claim_rows;
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryClaimSource, MemoryDomain, MemoryLease, MemoryPlan, MemoryRowKey,
};
use std::sync::Arc;

impl MemoryLease {
    /// Atomically reserve additional bytes before the backing allocator may
    /// grow. If any domain rejects the request, temporary reservations are
    /// dropped and the lease remains unchanged.
    pub(crate) fn grow(&mut self, plan: &MemoryPlan) -> Result<(), String> {
        let authority = Arc::clone(&self.authority);
        let _operation = authority.operations.lock();
        self.grow_locked(plan)
    }

    fn grow_locked(&mut self, plan: &MemoryPlan) -> Result<(), String> {
        self.grow_impl_locked(plan, true)
    }

    pub(in crate::runtime::memory) fn grow_pre_admitted_locked(
        &mut self,
        plan: &MemoryPlan,
    ) -> Result<(), String> {
        self.grow_impl_locked(plan, false)
    }

    fn grow_impl_locked(
        &mut self,
        plan: &MemoryPlan,
        requires_preflight: bool,
    ) -> Result<(), String> {
        if plan.claims().is_empty() {
            return Ok(());
        }
        self.validate_growth_plan(plan)?;
        if requires_preflight {
            self.authority.preflight_growth_locked(plan)?;
        }

        let mut staged_host = Vec::new();
        let mut staged_providers = Vec::new();
        #[cfg(feature = "gpu-device-pool")]
        let mut staged_cuda = Vec::new();

        for claim in plan.claims().iter().filter(|claim| claim.bytes > 0) {
            match &claim.domain {
                MemoryDomain::Host
                | MemoryDomain::HostPinned { .. }
                | MemoryDomain::HostMapped { .. } => {
                    if let Some(lease) = self.authority.host.admit(claim)? {
                        staged_host.push(lease);
                    }
                }
                MemoryDomain::Provider { .. } => {
                    if let Some(lease) = self.authority.providers.reserve(claim)? {
                        staged_providers.push(lease);
                    }
                }
                MemoryDomain::Cuda { .. } => {
                    #[cfg(feature = "gpu-device-pool")]
                    {
                        let manager = self.authority.cuda.as_ref().ok_or_else(|| {
                            format!(
                                "{} growth for {} has no CUDA memory authority",
                                claim.domain, claim.owner
                            )
                        })?;
                        if let Some(lease) = manager.admit_transient(claim)? {
                            staged_cuda.push(lease);
                        }
                    }
                    #[cfg(not(feature = "gpu-device-pool"))]
                    return Err(format!(
                        "{} growth for {} requires CUDA memory authority",
                        claim.domain, claim.owner
                    ));
                }
            }
        }

        self.host.extend(staged_host);
        self.providers.extend(staged_providers);
        #[cfg(feature = "gpu-device-pool")]
        self.cuda_transient.extend(staged_cuda);
        for claim in plan.claims() {
            self.add_claim_bytes(claim, claim.bytes);
            let planned = self
                .planned
                .entry(MemoryRowKey::from_claim(claim))
                .or_default();
            *planned = planned.saturating_add(claim.bytes);
        }
        self.refresh_accounting(false);
        Ok(())
    }

    /// Return bytes to every backing authority immediately. A shrink never
    /// drops below the last observed physical footprint for the row.
    pub(crate) fn shrink(&mut self, plan: &MemoryPlan) -> Result<(), String> {
        let authority = Arc::clone(&self.authority);
        let _operation = authority.operations.lock();
        self.shrink_locked(plan)
    }

    /// Return externally owned KV bytes after the caller has fenced every
    /// importer and physically released the backing. Unlike a speculative
    /// shrink, this is authoritative evidence that the old observed footprint
    /// no longer exists, so the observation floor may move down with it.
    pub(crate) fn shrink_after_external_release(
        &mut self,
        plan: &MemoryPlan,
    ) -> Result<(), String> {
        let authority = Arc::clone(&self.authority);
        let _operation = authority.operations.lock();
        if plan.claims().iter().any(|claim| {
            claim.class != MemoryAllocationClass::KvCache
                || !matches!(claim.source, MemoryClaimSource::External { .. })
        }) {
            return Err(
                "externally fenced shrink accepts only external KV-cache claims".to_string(),
            );
        }
        self.shrink_released_locked(plan)
    }

    /// Return bytes of a backend's own allocation after the backend has
    /// released them: it answered that it holds less, or its process is
    /// gone. Like a fenced KV shrink, that is evidence that the old observed
    /// footprint no longer exists, so the observation floor moves down too.
    pub(crate) fn shrink_after_backend_release(&mut self, plan: &MemoryPlan) -> Result<(), String> {
        let authority = Arc::clone(&self.authority);
        let _operation = authority.operations.lock();
        if plan
            .claims()
            .iter()
            .any(|claim| !matches!(claim.source, MemoryClaimSource::External { .. }))
        {
            return Err("a proven release accepts only a backend's own allocations".to_string());
        }
        self.shrink_released_locked(plan)
    }

    /// Take `plan` off the lease and off its observed footprint. The caller
    /// holds the authority's operation lock and has proof of the release.
    fn shrink_released_locked(&mut self, plan: &MemoryPlan) -> Result<(), String> {
        self.validate_growth_plan(plan)?;
        let current = aggregate_claim_rows(&self.claims);
        let reductions = aggregate_claim_rows(plan.claims());
        for (key, reduction) in reductions {
            let current_bytes = current.get(&key).copied().unwrap_or(0);
            if reduction > current_bytes {
                return Err(format!(
                    "a proven release exceeds the live {} allocation for {}",
                    key.class, key.owner
                ));
            }
            let target = current_bytes - reduction;
            self.observed.insert(key.clone(), target);
            self.resize_adapter_row(&key, target)?;
            self.set_claim_row_bytes(&key, target);
            if let Some(committed) = self.committed.get_mut(&key) {
                *committed = (*committed).min(target);
            }
            if let Some(planned) = self.planned.get_mut(&key) {
                *planned = planned.saturating_sub(reduction);
            }
        }
        self.refresh_accounting(false);
        Ok(())
    }

    pub(super) fn shrink_locked(&mut self, plan: &MemoryPlan) -> Result<(), String> {
        if plan.claims().is_empty() {
            return Ok(());
        }
        self.validate_growth_plan(plan)?;
        let current = aggregate_claim_rows(&self.claims);
        let reductions = aggregate_claim_rows(plan.claims());
        for (key, reduction) in reductions {
            let current_bytes = current.get(&key).copied().unwrap_or(0);
            let observed_floor = self.observed.get(&key).copied().unwrap_or(0);
            let target = current_bytes.saturating_sub(reduction).max(observed_floor);
            self.resize_adapter_row(&key, target)?;
            self.set_claim_row_bytes(&key, target);
            if let Some(committed) = self.committed.get_mut(&key) {
                *committed = (*committed).min(target);
            }
            if let Some(planned) = self.planned.get_mut(&key) {
                *planned = planned.saturating_sub(reduction);
            }
        }
        self.refresh_accounting(false);
        Ok(())
    }
}
