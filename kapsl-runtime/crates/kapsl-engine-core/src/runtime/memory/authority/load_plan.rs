//! Building the memory plan of a model load from the selected devices
//! and the backend's report.

#[cfg(test)]
use crate::runtime::memory::classify_external_allocation;
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryDomain, MemoryOwner, MemoryPlan,
};
#[cfg(test)]
use kapsl_engine_api::ExternalDeviceMemoryReport;
use kapsl_engine_api::MemoryReport as BackendMemoryReport;

impl MemoryAuthority {
    /// Build a load plan from the selected devices and the backend's external
    /// allocation report. Empty CUDA reports describe pool-backed allocations;
    /// non-CUDA providers are represented by accounting-only adapter claims.
    #[cfg(test)]
    pub(crate) fn model_load_plan(
        &self,
        domains: &[MemoryDomain],
        owner: MemoryOwner,
        session_bytes: usize,
        workspace_bytes: usize,
        external_report: &ExternalDeviceMemoryReport,
    ) -> Result<MemoryPlan, String> {
        if domains.is_empty() {
            return Err(format!("memory plan for {owner} has no target domains"));
        }
        let mut plan = MemoryPlan::new();
        let mut selected = Vec::new();
        for domain in domains {
            if !selected.contains(domain) {
                selected.push(domain.clone());
            }
        }
        let mut host_planned = false;

        for domain in selected {
            match &domain {
                MemoryDomain::Host
                | MemoryDomain::HostPinned { .. }
                | MemoryDomain::HostMapped { .. } => {
                    if host_planned {
                        continue;
                    }
                    host_planned = true;
                    plan.push(MemoryClaim::runtime(
                        domain.clone(),
                        owner,
                        MemoryAllocationClass::ModelSession,
                        session_bytes,
                    ));
                    plan.push(MemoryClaim::runtime(
                        domain.clone(),
                        owner,
                        MemoryAllocationClass::TransientWorkspace,
                        workspace_bytes,
                    ));
                    plan.push(MemoryClaim::runtime(
                        domain.clone(),
                        owner,
                        MemoryAllocationClass::KvCache,
                        0,
                    ));
                }
                MemoryDomain::Cuda { device_id } => {
                    let external: Vec<_> = external_report
                        .allocations
                        .iter()
                        .filter(|allocation| allocation.device_id == *device_id)
                        .collect();
                    if external.is_empty() {
                        plan.push(MemoryClaim::runtime(
                            domain.clone(),
                            owner,
                            MemoryAllocationClass::PersistentWeights,
                            session_bytes,
                        ));
                        plan.push(MemoryClaim::runtime(
                            domain.clone(),
                            owner,
                            MemoryAllocationClass::TransientWorkspace,
                            workspace_bytes,
                        ));
                    } else {
                        for allocation in external {
                            plan.push(MemoryClaim::external(
                                domain.clone(),
                                owner,
                                classify_external_allocation(&allocation.allocation_id),
                                allocation.allocation_id.clone(),
                                allocation.bytes,
                            ));
                        }
                    }
                    // Elastic KV has no fixed byte reservation at model-load
                    // time, but still belongs to this model/replica lease.
                    plan.push(MemoryClaim::runtime(
                        domain.clone(),
                        owner,
                        MemoryAllocationClass::KvCache,
                        0,
                    ));
                }
                MemoryDomain::Provider { .. } => {
                    plan.push(MemoryClaim::runtime(
                        domain.clone(),
                        owner,
                        MemoryAllocationClass::PersistentWeights,
                        session_bytes,
                    ));
                    plan.push(MemoryClaim::runtime(
                        domain.clone(),
                        owner,
                        MemoryAllocationClass::TransientWorkspace,
                        workspace_bytes,
                    ));
                    plan.push(MemoryClaim::runtime(
                        domain.clone(),
                        owner,
                        MemoryAllocationClass::KvCache,
                        0,
                    ));
                }
            }
        }
        Ok(plan)
    }

    /// Build a load plan from the backend-neutral report. Explicit backend
    /// rows retain their domain, class, source, and stable allocation ID;
    /// selected domains missing from a legacy report receive conservative
    /// model/session and workspace estimates.
    pub(crate) fn model_load_plan_with_report(
        &self,
        domains: &[MemoryDomain],
        owner: MemoryOwner,
        session_bytes: usize,
        workspace_bytes: usize,
        report: &BackendMemoryReport,
    ) -> Result<MemoryPlan, String> {
        if domains.is_empty() {
            return Err(format!("memory plan for {owner} has no target domains"));
        }
        let mut selected = Vec::new();
        for domain in domains {
            if !selected.contains(domain) {
                selected.push(domain.clone());
            }
        }
        let mut plan = MemoryPlan::from_backend_report(owner, report);
        plan.claims.retain(|claim| {
            matches!(
                claim.domain,
                MemoryDomain::Host
                    | MemoryDomain::HostPinned { .. }
                    | MemoryDomain::HostMapped { .. }
            ) || selected.contains(&claim.domain)
        });

        for domain in selected {
            let has_model = plan.claims.iter().any(|claim| {
                claim.domain == domain
                    && matches!(
                        claim.class,
                        MemoryAllocationClass::PersistentWeights
                            | MemoryAllocationClass::ModelSession
                    )
            });
            let has_workspace = plan.claims.iter().any(|claim| {
                claim.domain == domain && claim.class == MemoryAllocationClass::TransientWorkspace
            });
            let has_kv = plan.claims.iter().any(|claim| {
                claim.domain == domain && claim.class == MemoryAllocationClass::KvCache
            });
            if !has_model {
                plan.push(MemoryClaim::runtime(
                    domain.clone(),
                    owner,
                    if matches!(
                        domain,
                        MemoryDomain::Host
                            | MemoryDomain::HostPinned { .. }
                            | MemoryDomain::HostMapped { .. }
                    ) {
                        MemoryAllocationClass::ModelSession
                    } else {
                        MemoryAllocationClass::PersistentWeights
                    },
                    session_bytes,
                ));
            }
            if !has_workspace {
                plan.push(MemoryClaim::runtime(
                    domain.clone(),
                    owner,
                    MemoryAllocationClass::TransientWorkspace,
                    workspace_bytes,
                ));
            }
            if !has_kv {
                plan.push(MemoryClaim::runtime(
                    domain,
                    owner,
                    MemoryAllocationClass::KvCache,
                    0,
                ));
            }
        }
        Ok(plan)
    }
}
