//! Memory plans: the claims a load makes before any backend allocates.

#[cfg(test)]
use crate::runtime::memory::classify_external_allocation;
use crate::runtime::memory::{MemoryAllocationClass, MemoryDomain, MemoryOwner};
#[cfg(feature = "gpu-device-pool")]
use kapsl_engine_api::ExternalDeviceMemory;
#[cfg(any(feature = "gpu-device-pool", test))]
use kapsl_engine_api::ExternalDeviceMemoryReport;
use kapsl_engine_api::{
    MemoryAllocationSource as BackendMemoryAllocationSource, MemoryReport as BackendMemoryReport,
};

#[derive(Debug, Clone)]
pub(super) struct MemoryDomainPolicy {
    pub(super) domain: MemoryDomain,
    pub(super) budget_bytes: usize,
}

/// Whether bytes are runtime-managed or only accounted by an adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MemoryClaimSource {
    Runtime { allocation_id: Option<String> },
    External { allocation_id: String },
}

/// One independently-owned claim in a memory plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryClaim {
    pub(crate) domain: MemoryDomain,
    pub(crate) owner: MemoryOwner,
    pub(crate) class: MemoryAllocationClass,
    pub(crate) bytes: usize,
    pub(crate) source: MemoryClaimSource,
}

impl MemoryClaim {
    pub fn runtime(
        domain: MemoryDomain,
        owner: MemoryOwner,
        class: MemoryAllocationClass,
        bytes: usize,
    ) -> Self {
        Self {
            domain,
            owner,
            class,
            bytes,
            source: MemoryClaimSource::Runtime {
                allocation_id: None,
            },
        }
    }

    pub(crate) fn runtime_allocation(
        domain: MemoryDomain,
        owner: MemoryOwner,
        class: MemoryAllocationClass,
        allocation_id: impl Into<String>,
        bytes: usize,
    ) -> Self {
        Self {
            domain,
            owner,
            class,
            bytes,
            source: MemoryClaimSource::Runtime {
                allocation_id: Some(allocation_id.into()),
            },
        }
    }

    pub(crate) fn external(
        domain: MemoryDomain,
        owner: MemoryOwner,
        class: MemoryAllocationClass,
        allocation_id: impl Into<String>,
        bytes: usize,
    ) -> Self {
        Self {
            domain,
            owner,
            class,
            bytes,
            source: MemoryClaimSource::External {
                allocation_id: allocation_id.into(),
            },
        }
    }
}

/// Backend-neutral declaration of a workload's host and device memory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryPlan {
    pub(super) claims: Vec<MemoryClaim>,
}

impl MemoryPlan {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, claim: MemoryClaim) -> &mut Self {
        self.claims.push(claim);
        self
    }

    pub(crate) fn claims(&self) -> &[MemoryClaim] {
        &self.claims
    }

    pub(crate) fn extend(&mut self, other: Self) -> &mut Self {
        self.claims.extend(other.claims);
        self
    }

    pub(crate) fn contains_class(&self, class: MemoryAllocationClass) -> bool {
        self.claims.iter().any(|claim| claim.class == class)
    }

    #[cfg(test)]
    pub(crate) fn request_transient(owner: MemoryOwner, bytes: usize) -> Self {
        Self {
            claims: vec![MemoryClaim::runtime(
                MemoryDomain::Host,
                owner,
                MemoryAllocationClass::RequestTransient,
                bytes,
            )],
        }
    }

    pub(crate) fn from_backend_report(owner: MemoryOwner, report: &BackendMemoryReport) -> Self {
        let claims = report
            .allocations
            .iter()
            .map(|allocation| {
                let domain = MemoryDomain::from_backend(&allocation.domain);
                let class = MemoryAllocationClass::from_backend(allocation.class);
                match allocation.source {
                    BackendMemoryAllocationSource::RuntimeManaged => {
                        MemoryClaim::runtime_allocation(
                            domain,
                            owner,
                            class,
                            allocation.allocation_id.clone(),
                            allocation.bytes,
                        )
                    }
                    BackendMemoryAllocationSource::BackendManaged => MemoryClaim::external(
                        domain,
                        owner,
                        class,
                        allocation.allocation_id.clone(),
                        allocation.bytes,
                    ),
                }
            })
            .collect();
        Self { claims }
    }

    /// Request-time authority. Runtime-managed CUDA rows are enforced by the
    /// admitted workload's pool quota at allocation time; backend-managed CUDA
    /// rows receive a transient device-budget reservation. Host, pinned,
    /// mapped, and provider rows are retained for the request lifetime.
    pub(crate) fn request_from_backend_report(
        owner: MemoryOwner,
        report: &BackendMemoryReport,
    ) -> Self {
        let mut plan = Self::from_backend_report(owner, report);
        plan.claims.retain(|claim| {
            matches!(
                claim.domain,
                MemoryDomain::Host
                    | MemoryDomain::HostPinned { .. }
                    | MemoryDomain::HostMapped { .. }
                    | MemoryDomain::Provider { .. }
            ) || (cfg!(feature = "gpu-device-pool")
                && matches!(claim.domain, MemoryDomain::Cuda { .. }))
        });
        plan
    }

    #[cfg(test)]
    pub(crate) fn external_cuda_report(
        owner: MemoryOwner,
        report: &ExternalDeviceMemoryReport,
    ) -> Self {
        let mut plan = Self::new();
        for allocation in &report.allocations {
            plan.push(MemoryClaim::external(
                MemoryDomain::Cuda {
                    device_id: allocation.device_id,
                },
                owner,
                classify_external_allocation(&allocation.allocation_id),
                allocation.allocation_id.clone(),
                allocation.bytes,
            ));
        }
        plan
    }

    #[cfg(feature = "gpu-device-pool")]
    pub(super) fn external_report_for_cuda(&self, device_id: usize) -> ExternalDeviceMemoryReport {
        ExternalDeviceMemoryReport {
            allocations: self
                .claims
                .iter()
                .filter_map(|claim| match (&claim.domain, &claim.source) {
                    (
                        MemoryDomain::Cuda {
                            device_id: candidate,
                        },
                        MemoryClaimSource::External { allocation_id },
                    ) if *candidate == device_id => Some(ExternalDeviceMemory {
                        allocation_id: allocation_id.clone(),
                        device_id,
                        bytes: claim.bytes,
                    }),
                    _ => None,
                })
                .collect(),
        }
    }

    /// The bytes of this plan's runtime-managed CUDA claims on `device_id`:
    /// what the load takes from the device pool there.
    #[cfg(feature = "gpu-device-pool")]
    pub(super) fn runtime_bytes_for_cuda(&self, device_id: usize) -> usize {
        self.claims
            .iter()
            .filter(|claim| {
                matches!(
                    (&claim.domain, &claim.source),
                    (
                        MemoryDomain::Cuda { device_id: candidate },
                        MemoryClaimSource::Runtime { .. },
                    ) if *candidate == device_id
                )
            })
            .fold(0usize, |total, claim| total.saturating_add(claim.bytes))
    }

    #[cfg(any(feature = "gpu-device-pool", test))]
    pub(super) fn cuda_device_ids(&self) -> Vec<usize> {
        let mut device_ids: Vec<_> = self
            .claims
            .iter()
            .filter_map(|claim| match claim.domain {
                MemoryDomain::Cuda { device_id } => Some(device_id),
                _ => None,
            })
            .collect();
        device_ids.sort_unstable();
        device_ids.dedup();
        device_ids
    }
}
