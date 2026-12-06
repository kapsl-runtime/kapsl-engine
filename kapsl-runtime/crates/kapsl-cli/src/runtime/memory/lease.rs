//! Admissions and leases: the reservations a model or replica holds from
//! admission until it is unloaded, and how they are resized and swapped.

#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::device::{
    DeviceMemoryAdmission, DeviceMemoryLease, DeviceMemorySwapAdmission, DeviceMemoryTransientLease,
};
use crate::runtime::memory::host::{HostMemoryLease, HostMemoryLoadAdmission, HostMemoryManager};
use crate::runtime::memory::ArenaHold;
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryClaimSource, MemoryDomain,
    MemoryOwner, MemoryPlan, MemoryRowKey, ProviderMemoryLease,
};
#[cfg(any(feature = "gpu-device-pool", test))]
use kapsl_engine_api::{
    ExternalDeviceMemory, ExternalDeviceMemoryReport, MemoryDomain as BackendMemoryDomain,
};
use kapsl_engine_api::{
    MemoryAllocationSource as BackendMemoryAllocationSource, MemoryReport as BackendMemoryReport,
};
use std::collections::HashMap;
use std::sync::Arc;

mod reconcile;
mod resize;

#[cfg(any(feature = "gpu-device-pool", test))]
pub(super) fn external_cuda_report_from_backend(
    report: &BackendMemoryReport,
) -> ExternalDeviceMemoryReport {
    ExternalDeviceMemoryReport {
        allocations: report
            .allocations
            .iter()
            .filter_map(|allocation| {
                let BackendMemoryDomain::Cuda { device_id } = &allocation.domain else {
                    return None;
                };
                if allocation.source != BackendMemoryAllocationSource::BackendManaged {
                    return None;
                }
                Some(ExternalDeviceMemory {
                    allocation_id: allocation.allocation_id.clone(),
                    device_id: *device_id,
                    bytes: allocation.bytes,
                })
            })
            .collect(),
    }
}

/// Host reservation backing one governed native allocation. It is charged
/// like any lease, so the host budget and pressure see it, and it is kept out
/// of the backend's memory report so lease reconciliation never charges the
/// same bytes again.
pub(crate) struct GovernedHostLease {
    pub(super) _lease: MemoryLease,
    pub(super) host: Arc<HostMemoryManager>,
    pub(super) bytes: usize,
}

impl Drop for GovernedHostLease {
    fn drop(&mut self) {
        self.host.sub_governed(self.bytes);
    }
}

/// In-flight load transaction. Dropping it rolls back every domain.
#[must_use = "reconcile and commit the memory admission after backend load"]
pub(crate) struct MemoryAdmission {
    pub(super) _authority: Arc<MemoryAuthority>,
    pub(super) lease: Option<MemoryLease>,
    pub(super) host_load: Option<HostMemoryLoadAdmission>,
    pub(super) cuda_plan: MemoryPlan,
    #[cfg(feature = "gpu-device-pool")]
    pub(super) cuda: Vec<DeviceMemoryAdmission>,
    /// ONNX arena claims held at their peak; moved to the lease on commit.
    pub(super) arena_hold: Option<ArenaHold>,
    pub(super) reconciled: bool,
}

impl MemoryAdmission {
    pub(crate) fn reconcile(&mut self, actual_report: &BackendMemoryReport) -> Result<(), String> {
        if let Some(mut host_load) = self.host_load.take() {
            let lease = self.lease.as_mut().expect("memory admission lease");
            host_load.reconcile(&mut lease.host)?;
        }

        // The device budget follows the held report (never below the peak plan
        // or the observed high-water mark); `observed` keeps the real bytes.
        let held_report = held_report(&mut self.arena_hold, actual_report);
        #[cfg(feature = "gpu-device-pool")]
        {
            let external_cuda = external_cuda_report_from_backend(&held_report);
            for admission in &mut self.cuda {
                admission.reconcile(&external_cuda)?;
            }
        }
        if let Some(lease) = self.lease.as_mut() {
            lease.record_loaded_report(actual_report)?;
        }
        reconcile_backend_claim_bytes(&mut self.cuda_plan.claims, &held_report);
        self.reconciled = true;
        Ok(())
    }

    pub(crate) fn commit(mut self) -> MemoryLease {
        assert!(
            self.reconciled,
            "memory admission must be reconciled before commit"
        );
        let mut lease = self.lease.take().expect("memory admission lease");
        #[cfg(feature = "gpu-device-pool")]
        for item in std::mem::take(&mut self.cuda) {
            let item = item.commit();
            debug_assert!(self
                .cuda_plan
                .claims()
                .iter()
                .any(|claim| claim.owner == item.owner()));
            lease.cuda.push(item);
        }
        lease.arena_hold = self.arena_hold.take();
        lease.mark_committed();
        lease
    }
}

/// The report to reserve device memory against: the backend's report with the
/// held ONNX arena claims raised to their floor, or the report itself when
/// nothing is held.
pub(super) fn held_report(
    hold: &mut Option<ArenaHold>,
    report: &BackendMemoryReport,
) -> BackendMemoryReport {
    match hold {
        Some(hold) => hold.hold(report),
        None => report.clone(),
    }
}

/// RAII ownership of all admitted memory in a plan.
pub(crate) struct MemoryLease {
    pub(super) authority: Arc<MemoryAuthority>,
    pub(super) lease_id: u64,
    claims: Vec<MemoryClaim>,
    pub(super) planned: HashMap<MemoryRowKey, usize>,
    committed: HashMap<MemoryRowKey, usize>,
    observed: HashMap<MemoryRowKey, usize>,
    host: Vec<HostMemoryLease>,
    providers: Vec<ProviderMemoryLease>,
    #[cfg(feature = "gpu-device-pool")]
    pub(super) cuda: Vec<DeviceMemoryLease>,
    #[cfg(feature = "gpu-device-pool")]
    cuda_transient: Vec<DeviceMemoryTransientLease>,
    pub(super) arena_hold: Option<ArenaHold>,
    pub(super) released: bool,
}

impl MemoryLease {
    pub(super) fn new(authority: Arc<MemoryAuthority>, claims: Vec<MemoryClaim>) -> Self {
        let lease_id = authority.register_lease(&claims);
        Self::from_registered(authority, lease_id, claims)
    }

    #[allow(dead_code)]
    pub(super) fn new_locked(authority: Arc<MemoryAuthority>, claims: Vec<MemoryClaim>) -> Self {
        let lease_id = authority.register_lease_locked(&claims);
        Self::from_registered(authority, lease_id, claims)
    }

    fn from_registered(
        authority: Arc<MemoryAuthority>,
        lease_id: u64,
        claims: Vec<MemoryClaim>,
    ) -> Self {
        let planned = aggregate_claim_rows(&claims);
        Self {
            authority,
            lease_id,
            claims,
            planned,
            committed: HashMap::new(),
            observed: HashMap::new(),
            host: Vec::new(),
            providers: Vec::new(),
            #[cfg(feature = "gpu-device-pool")]
            cuda: Vec::new(),
            #[cfg(feature = "gpu-device-pool")]
            cuda_transient: Vec::new(),
            arena_hold: None,
            released: false,
        }
    }

    pub(crate) fn claims(&self) -> &[MemoryClaim] {
        &self.claims
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.claims.is_empty()
    }

    pub(crate) fn backend_claim_templates_for_class(
        &self,
        class: MemoryAllocationClass,
    ) -> Vec<MemoryClaim> {
        let mut claims = Vec::new();
        for claim in self.claims.iter().filter(|claim| {
            claim.class == class
                && match &claim.source {
                    MemoryClaimSource::Runtime { allocation_id } => allocation_id.is_some(),
                    MemoryClaimSource::External { .. } => true,
                }
        }) {
            if !claims
                .iter()
                .any(|existing: &MemoryClaim| existing.domain == claim.domain)
            {
                let mut claim = claim.clone();
                claim.bytes = 0;
                claims.push(claim);
            }
        }
        claims
    }

    pub(crate) fn reserved_bytes_for_class(&self, class: MemoryAllocationClass) -> usize {
        self.claims
            .iter()
            .filter(|claim| claim.class == class)
            .map(|claim| claim.bytes)
            .fold(0usize, usize::saturating_add)
    }

    /// Move a request-time reservation into committed accounting while keeping
    /// the same physical authority leases alive.
    pub(crate) fn commit_capacity(&mut self) {
        self.mark_committed();
    }

    fn validate_growth_plan(&self, plan: &MemoryPlan) -> Result<(), String> {
        let owners: Vec<_> = self.claims.iter().map(|claim| claim.owner).collect();
        for claim in plan.claims() {
            if !owners.is_empty() && !owners.contains(&claim.owner) {
                return Err(format!(
                    "cannot resize lease for {} with a claim owned by {}",
                    owners[0], claim.owner
                ));
            }
        }
        Ok(())
    }

    fn single_owner(&self) -> Result<MemoryOwner, String> {
        let Some(owner) = self.claims.first().map(|claim| claim.owner) else {
            return Err("cannot reconcile an ownerless memory lease".to_string());
        };
        if self.claims.iter().any(|claim| claim.owner != owner) {
            return Err("cannot reconcile a memory lease containing multiple owners".to_string());
        }
        Ok(owner)
    }

    fn add_claim_bytes(&mut self, claim: &MemoryClaim, bytes: usize) {
        let key = MemoryRowKey::from_claim(claim);
        if let Some(existing) = self
            .claims
            .iter_mut()
            .find(|existing| MemoryRowKey::from_claim(existing) == key)
        {
            existing.bytes = existing.bytes.saturating_add(bytes);
        } else {
            let mut claim = claim.clone();
            claim.bytes = bytes;
            self.claims.push(claim);
        }
    }

    fn ensure_claim_template(&mut self, template: &MemoryClaim) {
        let key = MemoryRowKey::from_claim(template);
        if self
            .claims
            .iter()
            .all(|claim| MemoryRowKey::from_claim(claim) != key)
        {
            let mut template = template.clone();
            template.bytes = 0;
            self.claims.push(template);
        }
    }

    fn set_claim_row_bytes(&mut self, key: &MemoryRowKey, target: usize) {
        let mut assigned = false;
        for claim in &mut self.claims {
            if MemoryRowKey::from_claim(claim) != *key {
                continue;
            }
            if assigned {
                claim.bytes = 0;
            } else {
                claim.bytes = target;
                assigned = true;
            }
        }
        if !assigned && target > 0 {
            self.claims.push(MemoryClaim::runtime(
                key.domain.clone(),
                key.owner,
                key.class,
                target,
            ));
        }
    }

    /// Whether every claim of the row `key` in `plan` is a backend-managed CUDA
    /// allocation whose device-ledger charge one of this lease's device leases
    /// already owns. Growing such a row in the authority must not reserve it in
    /// the ledger again.
    #[cfg(feature = "gpu-device-pool")]
    fn device_ledger_charges_row(&self, plan: &MemoryPlan, key: &MemoryRowKey) -> bool {
        if !matches!(key.domain, MemoryDomain::Cuda { .. }) {
            return false;
        }
        let mut seen = false;
        for claim in plan
            .claims()
            .iter()
            .filter(|claim| MemoryRowKey::from_claim(claim) == *key)
        {
            let MemoryClaimSource::External { allocation_id } = &claim.source else {
                return false;
            };
            if !self
                .cuda
                .iter()
                .any(|lease| lease.charges_allocation(allocation_id))
            {
                return false;
            }
            seen = true;
        }
        seen
    }

    fn resize_adapter_row(&mut self, key: &MemoryRowKey, target: usize) -> Result<(), String> {
        let probe = MemoryClaim::runtime(key.domain.clone(), key.owner, key.class, target);
        match key.domain {
            MemoryDomain::Host
            | MemoryDomain::HostPinned { .. }
            | MemoryDomain::HostMapped { .. } => {
                resize_host_leases(&mut self.host, &probe, target)?;
            }
            MemoryDomain::Provider { .. } => {
                resize_provider_leases(&mut self.providers, &probe, target)?;
            }
            MemoryDomain::Cuda { .. } => {
                #[cfg(feature = "gpu-device-pool")]
                resize_cuda_transient_leases(&mut self.cuda_transient, &probe, target)?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "gpu-device-pool")]
    pub(super) fn add_unbacked_claims(&mut self, claims: &[MemoryClaim]) -> Result<(), String> {
        let authority = Arc::clone(&self.authority);
        let _operation = authority.operations.lock();
        let plan = MemoryPlan {
            claims: claims.to_vec(),
        };
        self.validate_growth_plan(&plan)?;
        self.authority.preflight_growth_locked(&plan)?;
        for claim in claims {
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

    pub(super) fn mark_committed(&mut self) {
        let authority = Arc::clone(&self.authority);
        let _operation = authority.operations.lock();
        self.committed = aggregate_claim_rows(&self.claims);
        for (key, bytes) in &self.committed {
            self.observed.entry(key.clone()).or_insert(*bytes);
        }
        self.refresh_accounting(true);
    }

    #[cfg(any(test, feature = "gpu-device-pool"))]
    pub(super) fn release_locked(&mut self) -> Result<(), String> {
        if self.released {
            return Ok(());
        }
        self.observed.clear();
        let release = MemoryPlan {
            claims: self.claims.clone(),
        };
        self.shrink_locked(&release)?;
        self.authority.unregister_lease_locked(self.lease_id);
        self.released = true;
        Ok(())
    }

    fn refresh_accounting(&self, mark_committed: bool) {
        self.authority.replace_lease_rows(
            self.lease_id,
            &self.planned,
            &self.claims,
            &self.committed,
            &self.observed,
            mark_committed,
        );
    }
}

impl Drop for MemoryLease {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.observed.clear();
        let release = MemoryPlan {
            claims: self.claims.clone(),
        };
        if let Err(error) = self.shrink(&release) {
            log::warn!(
                "[memory-authority] lease {} release reconciliation failed: {}",
                self.lease_id,
                error
            );
        }
        self.authority.unregister_lease(self.lease_id);
    }
}

fn aggregate_claim_rows(claims: &[MemoryClaim]) -> HashMap<MemoryRowKey, usize> {
    let mut rows = HashMap::new();
    for claim in claims {
        let bytes = rows
            .entry(MemoryRowKey::from_claim(claim))
            .or_insert(0usize);
        *bytes = bytes.saturating_add(claim.bytes);
    }
    rows
}

/// True when `reported` carries the same owner and class in another domain,
/// i.e. the backend moved that allocation (host to pinned, device to device)
/// rather than merely omitting it from a partial report.
fn row_migrated_by_report(key: &MemoryRowKey, reported: &HashMap<MemoryRowKey, usize>) -> bool {
    reported.keys().any(|other| {
        other.owner == key.owner && other.class == key.class && other.domain != key.domain
    })
}

/// Overlay a backend report on the previous per-row accounting. Rows the
/// backend did not report keep their prior value: a partial report is not
/// evidence that the omitted rows were released. Rows the report moved to a
/// different domain are dropped from the source domain.
fn overlay_reported_rows(
    previous: &HashMap<MemoryRowKey, usize>,
    reported: &HashMap<MemoryRowKey, usize>,
) -> HashMap<MemoryRowKey, usize> {
    let mut merged: HashMap<_, _> = previous
        .iter()
        .filter(|(key, _)| reported.contains_key(*key) || !row_migrated_by_report(key, reported))
        .map(|(key, bytes)| (key.clone(), *bytes))
        .collect();
    merged.extend(reported.iter().map(|(key, bytes)| (key.clone(), *bytes)));
    merged
}

fn resize_host_leases(
    leases: &mut Vec<HostMemoryLease>,
    claim: &MemoryClaim,
    target: usize,
) -> Result<(), String> {
    let mut current = leases
        .iter()
        .filter(|lease| lease.matches(claim))
        .map(HostMemoryLease::bytes)
        .fold(0usize, usize::saturating_add);
    if target > current {
        return Err(format!(
            "host lease for {} class={} is missing {} admitted bytes",
            claim.owner,
            claim.class,
            target - current
        ));
    }
    let mut index = leases.len();
    while current > target && index > 0 {
        index -= 1;
        if !leases[index].matches(claim) {
            continue;
        }
        let release = (current - target).min(leases[index].bytes());
        let retained = leases[index].bytes() - release;
        leases[index].resize(retained)?;
        current -= release;
        if retained == 0 {
            leases.swap_remove(index);
        }
    }
    Ok(())
}

fn resize_provider_leases(
    leases: &mut Vec<ProviderMemoryLease>,
    claim: &MemoryClaim,
    target: usize,
) -> Result<(), String> {
    let mut matching: Vec<_> = leases
        .iter()
        .enumerate()
        .filter(|(_, lease)| lease.matches(claim))
        .map(|(index, lease)| (index, lease.bytes()))
        .collect();
    let mut current = matching
        .iter()
        .map(|(_, bytes)| *bytes)
        .fold(0usize, usize::saturating_add);
    while current > target {
        let Some((index, bytes)) = matching.pop() else {
            break;
        };
        let release = (current - target).min(bytes);
        let retained = bytes - release;
        leases[index].resize(retained)?;
        current -= release;
    }
    leases.retain(|lease| lease.bytes() != 0);
    if current != target {
        return Err(format!(
            "provider lease for {} class={} could not resize to {} bytes",
            claim.owner, claim.class, target
        ));
    }
    Ok(())
}

#[cfg(feature = "gpu-device-pool")]
fn resize_cuda_transient_leases(
    leases: &mut Vec<DeviceMemoryTransientLease>,
    claim: &MemoryClaim,
    target: usize,
) -> Result<(), String> {
    let mut matching: Vec<_> = leases
        .iter()
        .enumerate()
        .filter(|(_, lease)| lease.matches(claim))
        .map(|(index, lease)| (index, lease.bytes()))
        .collect();
    let mut current = matching
        .iter()
        .map(|(_, bytes)| *bytes)
        .fold(0usize, usize::saturating_add);
    while current > target {
        let Some((index, bytes)) = matching.pop() else {
            break;
        };
        let release = (current - target).min(bytes);
        let retained = bytes - release;
        leases[index].resize(retained)?;
        current -= release;
    }
    leases.retain(|lease| lease.bytes() != 0);
    if current != target && !matches!(claim.source, MemoryClaimSource::Runtime { .. }) {
        return Err(format!(
            "CUDA lease for {} class={} could not resize to {} bytes",
            claim.owner, claim.class, target
        ));
    }
    Ok(())
}

fn reconcile_backend_claim_bytes(claims: &mut [MemoryClaim], report: &BackendMemoryReport) {
    for claim in claims {
        let expected_source = match &claim.source {
            MemoryClaimSource::Runtime { .. } => BackendMemoryAllocationSource::RuntimeManaged,
            MemoryClaimSource::External { .. } => BackendMemoryAllocationSource::BackendManaged,
        };
        let expected_id = match &claim.source {
            MemoryClaimSource::Runtime { allocation_id } => allocation_id.as_deref(),
            MemoryClaimSource::External { allocation_id } => Some(allocation_id.as_str()),
        };
        let mut matched = false;
        let mut actual_bytes = 0usize;
        for allocation in &report.allocations {
            if MemoryDomain::from_backend(&allocation.domain) != claim.domain
                || MemoryAllocationClass::from_backend(allocation.class) != claim.class
                || allocation.source != expected_source
                || expected_id.is_some_and(|id| id != allocation.allocation_id.as_str())
            {
                continue;
            }
            matched = true;
            actual_bytes = actual_bytes.saturating_add(allocation.bytes);
        }
        if matched {
            claim.bytes = actual_bytes;
        }
    }
}

/// Short-lived lease for the second copy of externally-owned weights during
/// activation. It also retains the per-device CUDA serialization guards.
#[cfg(feature = "gpu-device-pool")]
#[must_use = "hold the swap lease until backend activation finishes"]
pub(crate) struct MemorySwapLease {
    pub(super) _lease: MemoryLease,
    pub(super) _cuda: Vec<DeviceMemorySwapAdmission>,
}

#[cfg(feature = "gpu-device-pool")]
impl MemorySwapLease {
    /// Atomically transfer the already-admitted target footprint onto the
    /// persistent model lease after activation. The temporary peak remains
    /// owned until the persistent rows and long-lived CUDA admission match the
    /// backend's actual report.
    pub(crate) fn finish(
        mut self,
        persistent: &mut MemoryLease,
        report: &BackendMemoryReport,
    ) -> Result<(), String> {
        if !Arc::ptr_eq(&self._lease.authority, &persistent.authority) {
            return Err("cannot transfer a swap lease between memory authorities".to_string());
        }
        let authority = Arc::clone(&persistent.authority);
        let _operation = authority.operations.lock();
        let target_planned = self._lease.planned.clone();
        self._lease.release_locked()?;
        persistent.reconcile_pre_admitted_locked(report, target_planned)?;
        self._cuda.clear();
        Ok(())
    }
}
