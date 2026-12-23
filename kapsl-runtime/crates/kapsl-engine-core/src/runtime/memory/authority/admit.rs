//! Admission: reserving a plan's claims and returning the lease or the
//! load transaction that holds them.

use crate::runtime::memory::ArenaHold;
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::{owner_for_device, MemorySwapLease};
use crate::runtime::memory::{
    GovernedHostLease, MemoryAdmission, MemoryAllocationClass, MemoryAuthority, MemoryClaim,
    MemoryDomain, MemoryLease, MemoryOwner, MemoryPlan, MemorySnapshot,
};
use kapsl_core::EngineKind;
use std::sync::Arc;

impl MemoryAuthority {
    /// Admit every claim whose adapter is synchronous. If a later claim fails,
    /// already-created leases are dropped and the plan is atomic to callers.
    pub fn admit(self: &Arc<Self>, plan: &MemoryPlan) -> Result<MemoryLease, String> {
        let mut lease = MemoryLease::new(Arc::clone(self), Vec::new());
        lease.grow(plan)?;
        Ok(lease)
    }

    /// Reserve host memory for one allocation the runtime makes on a native
    /// backend's behalf, before the allocation exists.
    pub fn admit_governed_host(
        self: &Arc<Self>,
        owner: MemoryOwner,
        class: MemoryAllocationClass,
        bytes: usize,
    ) -> Result<GovernedHostLease, String> {
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::runtime(
            MemoryDomain::Host,
            owner,
            class,
            bytes,
        ));
        let lease = self.admit(&plan)?;
        self.host.add_governed(bytes);
        Ok(GovernedHostLease {
            _lease: lease,
            host: Arc::clone(&self.host),
            bytes,
        })
    }

    /// Admit the first candidate that fits, preserving caller order.
    ///
    /// All candidates are evaluated and the winner is reserved while holding
    /// the same authority operation lock. This is intended for plans such as
    /// an exact external KV cache where capacity may be reduced only in whole,
    /// precomputed geometry units; callers provide candidates from most to
    /// least preferred and include their hard minimum as the final entry.
    /// Returning the snapshot used for the decision makes the grant auditable.
    #[allow(dead_code)]
    pub(crate) fn admit_first_fitting(
        self: &Arc<Self>,
        candidates: &[MemoryPlan],
    ) -> Result<(MemoryLease, usize, MemorySnapshot), String> {
        if candidates.is_empty() {
            return Err("memory admission requires at least one candidate".to_string());
        }

        let _operation = self.operations.lock();
        // Candidate order is part of one auditable decision. Observed-domain
        // samplers do not all participate in `operations`, so freeze their
        // point-in-time values once instead of allowing a later fallback to
        // be judged against a different snapshot from the preferred plan.
        let decision_snapshot = self.snapshot_unlocked();
        let mut failures = Vec::with_capacity(candidates.len());

        for (index, candidate) in candidates.iter().enumerate() {
            if candidate.claims().iter().all(|claim| claim.bytes == 0) {
                failures.push(format!(
                    "candidate {index}: memory admission candidate has no positive-byte claims"
                ));
                continue;
            }
            if let Err(error) =
                self.preflight_growth_against_snapshot_locked(candidate, &decision_snapshot)
            {
                failures.push(format!("candidate {index}: {error}"));
                continue;
            }

            let mut lease = MemoryLease::new_locked(Arc::clone(self), Vec::new());
            match lease.grow_pre_admitted_locked(candidate) {
                Ok(()) => return Ok((lease, index, decision_snapshot.clone())),
                Err(error) => {
                    // `grow_impl_locked` stages physical adapter leases and
                    // publishes claims only after every reservation succeeds,
                    // so a failed candidate leaves this registered lease empty.
                    self.unregister_lease_locked(lease.lease_id);
                    lease.released = true;
                    failures.push(format!("candidate {index}: {error}"));
                }
            }
        }

        Err(format!(
            "memory authority rejected every candidate: {}",
            failures.join("; ")
        ))
    }

    /// Begin a model-load transaction. Host and provider claims are reserved
    /// first; CUDA adapters then serialize load sampling per device.
    /// `uses_device_pool` says whether the backend allocates from the device
    /// pool; only then is the model admitted there, with its guarantee, under
    /// `pool_backend` when it is a backend pack's label and under its engine
    /// kind's otherwise.
    pub(crate) async fn begin_load(
        self: &Arc<Self>,
        plan: &MemoryPlan,
        kind: EngineKind,
        uses_device_pool: bool,
        pool_backend: Option<kapsl_hal::pool_backend::PoolBackend>,
    ) -> Result<MemoryAdmission, String> {
        let non_cuda_plan = MemoryPlan {
            claims: plan
                .claims()
                .iter()
                .filter(|claim| !matches!(claim.domain, MemoryDomain::Cuda { .. }))
                .cloned()
                .collect(),
        };
        let tracks_host_load = non_cuda_plan.claims().iter().any(|claim| {
            matches!(
                claim.domain,
                MemoryDomain::Host
                    | MemoryDomain::HostPinned { .. }
                    | MemoryDomain::HostMapped { .. }
            ) && claim.bytes != 0
                && matches!(
                    claim.class,
                    MemoryAllocationClass::PersistentWeights
                        | MemoryAllocationClass::ModelSession
                        | MemoryAllocationClass::TransientWorkspace
                        | MemoryAllocationClass::ExternallyOwned
                )
        });
        let host_load = if tracks_host_load {
            Some(self.host.begin_load_reconciliation().await)
        } else {
            None
        };
        let lease = self.admit(&non_cuda_plan)?;
        #[allow(unused_mut)]
        let mut admission = MemoryAdmission {
            _authority: Arc::clone(self),
            lease: Some(lease),
            host_load,
            cuda_plan: MemoryPlan {
                claims: plan
                    .claims()
                    .iter()
                    .filter(|claim| matches!(claim.domain, MemoryDomain::Cuda { .. }))
                    .cloned()
                    .collect(),
            },
            #[cfg(feature = "gpu-device-pool")]
            cuda: Vec::new(),
            arena_hold: crate::runtime::model::load_plan::onnx_arena_claims_held(kind)
                .then(|| ArenaHold::from_plan(plan.claims()))
                .flatten(),
            reconciled: false,
        };

        if !admission.cuda_plan.claims().is_empty() {
            #[cfg(feature = "gpu-device-pool")]
            admission
                .lease
                .as_mut()
                .expect("memory admission lease")
                .add_unbacked_claims(admission.cuda_plan.claims())?;
            #[cfg(not(feature = "gpu-device-pool"))]
            return Err("CUDA load requires the CUDA memory authority".to_string());
        }

        #[cfg(not(feature = "gpu-device-pool"))]
        let _ = (kind, uses_device_pool, pool_backend);

        #[cfg(feature = "gpu-device-pool")]
        if let Some(manager) = self.cuda.as_ref() {
            for device_id in admission.cuda_plan.cuda_device_ids() {
                let report = admission.cuda_plan.external_report_for_cuda(device_id);
                let pool_planned = admission.cuda_plan.runtime_bytes_for_cuda(device_id);
                let owner = owner_for_device(&admission.cuda_plan, device_id)?;
                if let Some(cuda) = manager
                    .begin_admission(
                        device_id,
                        owner,
                        kind,
                        &report,
                        uses_device_pool,
                        pool_backend,
                        pool_planned,
                    )
                    .await?
                {
                    admission.cuda.push(cuda);
                }
            }
        }
        Ok(admission)
    }

    #[cfg(feature = "gpu-device-pool")]
    pub(crate) async fn begin_swap(
        self: &Arc<Self>,
        plan: &MemoryPlan,
    ) -> Result<MemorySwapLease, String> {
        let non_cuda_plan = MemoryPlan {
            claims: plan
                .claims()
                .iter()
                .filter(|claim| !matches!(claim.domain, MemoryDomain::Cuda { .. }))
                .cloned()
                .collect(),
        };
        let cuda_plan = MemoryPlan {
            claims: plan
                .claims()
                .iter()
                .filter(|claim| matches!(claim.domain, MemoryDomain::Cuda { .. }))
                .cloned()
                .collect(),
        };
        let mut lease = self.admit(&non_cuda_plan)?;
        if !cuda_plan.claims().is_empty() {
            lease.add_unbacked_claims(cuda_plan.claims())?;
        }

        let mut cuda = Vec::new();
        if !cuda_plan.claims().is_empty() {
            let manager = self
                .cuda
                .as_ref()
                .ok_or_else(|| "CUDA swap requires the CUDA memory authority".to_string())?;
            for device_id in cuda_plan.cuda_device_ids() {
                let report = cuda_plan.external_report_for_cuda(device_id);
                let owner = owner_for_device(&cuda_plan, device_id)?;
                if let Some(admission) = manager
                    .begin_swap_admission(device_id, owner, &report)
                    .await?
                {
                    cuda.push(admission);
                }
            }
        }
        Ok(MemorySwapLease {
            _lease: lease,
            _cuda: cuda,
        })
    }
}
