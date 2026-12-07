//! Reconciling a lease with what its backend reports it really holds,
//! at load time and afterwards.

use super::{aggregate_claim_rows, overlay_reported_rows, row_migrated_by_report};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::external_cuda_report_from_backend;
use crate::runtime::memory::host::HostMemoryLease;
use crate::runtime::memory::{
    held_report, MemoryClaim, MemoryDomain, MemoryLease, MemoryPlan, MemoryRowKey,
    ProviderMemoryLease,
};
use kapsl_engine_api::MemoryReport as BackendMemoryReport;
#[cfg(any(feature = "gpu-device-pool", test))]
use std::collections::HashMap;
use std::sync::Arc;

impl MemoryLease {
    /// Reconcile the lease to a backend's authoritative cross-domain report.
    /// Domain changes are treated as migrations: the destination is admitted
    /// before the source reservation is released.
    pub(crate) fn reconcile(&mut self, report: &BackendMemoryReport) -> Result<(), String> {
        let authority = Arc::clone(&self.authority);
        let _operation = authority.operations.lock();
        self.reconcile_locked(report)
    }

    fn reconcile_locked(&mut self, report: &BackendMemoryReport) -> Result<(), String> {
        // An empty report is the legacy/decorator signal for "no unified
        // memory telemetry", not proof that a still-loaded backend owns zero
        // bytes. Keep the admitted fallback rows until unload drops the lease.
        // This is especially important for ONNX task wrappers using a shared
        // CUDA allocator: their legacy external report is intentionally empty.
        if report.allocations.is_empty() {
            return Ok(());
        }
        let owner = self.single_owner()?;
        // `actual` is what the backend really holds (observed and committed);
        // `held` is what stays reserved: a held ONNX arena claim never drops
        // below its peak plan or its observed high-water mark.
        let held = held_report(&mut self.arena_hold, report);
        let actual = aggregate_claim_rows(MemoryPlan::from_backend_report(owner, report).claims());
        let held_plan = MemoryPlan::from_backend_report(owner, &held);
        let held_rows = aggregate_claim_rows(held_plan.claims());

        #[cfg(feature = "gpu-device-pool")]
        {
            let external_cuda = external_cuda_report_from_backend(&held);
            let result = self
                .cuda
                .iter_mut()
                .try_for_each(|lease| lease.reconcile_report(&external_cuda));
            if let Err(error) = result {
                // The backend already owns these bytes. Preserve that physical
                // observation even when the authority cannot raise its
                // reservation, so pressure and every subsequent admission see
                // the overage instead of stale planned values.
                self.observed = overlay_reported_rows(&self.observed, &actual);
                self.refresh_accounting(false);
                return Err(error);
            }
        }

        let current = aggregate_claim_rows(&self.claims);

        let mut growth = MemoryPlan::new();
        // CUDA rows whose device-ledger charge `reconcile_report` has just set to
        // the held bytes (absolute). The authority's row grows to match, but the
        // ledger must not be charged for the growth a second time: run 9 charged
        // YOLOX's plan (1,625,423,128 B) plus the hold's shortfall (1,528,954,136 B)
        // again as a request-lifetime lease, 3,154,377,264 B for one model, and a
        // tight budget refused the second charge.
        #[cfg(feature = "gpu-device-pool")]
        let mut ledger_charged = Vec::new();
        for (key, actual_bytes) in &held_rows {
            let current_bytes = current.get(key).copied().unwrap_or(0);
            if *actual_bytes > current_bytes {
                let mut claim = held_plan
                    .claims()
                    .iter()
                    .find(|claim| MemoryRowKey::from_claim(claim) == *key)
                    .cloned()
                    .expect("aggregated backend row has a claim template");
                claim.bytes = actual_bytes - current_bytes;
                #[cfg(feature = "gpu-device-pool")]
                if self.device_ledger_charges_row(&held_plan, key) {
                    ledger_charged.push(claim);
                    continue;
                }
                growth.push(claim);
            }
        }
        // These bytes already exist in the backend and are already represented
        // by the observed snapshot. Reserve through each physical adapter
        // without charging the central preflight a second time. Host, CUDA,
        // and provider adapters still enforce their hard domain/class limits.
        if let Err(error) = self.grow_pre_admitted_locked(&growth) {
            // Reconciliation is observational after the backend has allocated.
            // A rejected reservation must not erase evidence of the physical
            // footprint; retaining it drives pressure and closes admission.
            self.observed = overlay_reported_rows(&self.observed, &actual);
            self.refresh_accounting(false);
            return Err(error);
        }

        #[cfg(feature = "gpu-device-pool")]
        if !ledger_charged.is_empty() {
            for claim in &ledger_charged {
                self.add_claim_bytes(claim, claim.bytes);
                let planned = self
                    .planned
                    .entry(MemoryRowKey::from_claim(claim))
                    .or_default();
                *planned = planned.saturating_add(claim.bytes);
            }
            self.refresh_accounting(false);
        }

        // Publish the new observed floors before shrinking so a concurrent or
        // stale report can never release authority below known physical use.
        self.observed = overlay_reported_rows(&self.observed, &actual);
        let after_growth = aggregate_claim_rows(&self.claims);
        let mut shrink = MemoryPlan::new();
        for (key, current_bytes) in after_growth {
            // Only rows the backend reported (or moved to another domain) may
            // shrink. Anything else (e.g. the transient workspace admitted for
            // the load) keeps its admitted bytes until unload.
            let target = match held_rows.get(&key) {
                Some(&target) => target,
                None if row_migrated_by_report(&key, &held_rows) => 0,
                None => continue,
            };
            if current_bytes > target {
                shrink.push(MemoryClaim::runtime(
                    key.domain.clone(),
                    key.owner,
                    key.class,
                    current_bytes - target,
                ));
            }
        }
        self.shrink_locked(&shrink)?;
        self.committed = overlay_reported_rows(&self.committed, &actual);
        self.refresh_accounting(false);
        Ok(())
    }

    pub(in crate::runtime::memory) fn record_loaded_report(
        &mut self,
        report: &BackendMemoryReport,
    ) -> Result<(), String> {
        let authority = Arc::clone(&self.authority);
        let _operation = authority.operations.lock();
        self.record_loaded_report_locked(report)
    }

    fn record_loaded_report_locked(&mut self, report: &BackendMemoryReport) -> Result<(), String> {
        if report.allocations.is_empty() {
            return Ok(());
        }
        let owner = self.single_owner()?;
        let actual_plan = MemoryPlan::from_backend_report(owner, report);
        let actual = aggregate_claim_rows(actual_plan.claims());
        for (key, target) in &actual {
            let probe = MemoryClaim::runtime(key.domain.clone(), key.owner, key.class, *target);
            match key.domain {
                MemoryDomain::Host
                | MemoryDomain::HostPinned { .. }
                | MemoryDomain::HostMapped { .. } => {
                    let reserved = self
                        .host
                        .iter()
                        .filter(|lease| lease.matches(&probe))
                        .map(HostMemoryLease::bytes)
                        .fold(0usize, usize::saturating_add);
                    if *target > reserved {
                        let mut delta = probe.clone();
                        delta.bytes = target - reserved;
                        if let Some(lease) = self.authority.host.admit(&delta)? {
                            self.host.push(lease);
                        }
                    }
                }
                MemoryDomain::Provider { .. } => {
                    let reserved = self
                        .providers
                        .iter()
                        .filter(|lease| lease.matches(&probe))
                        .map(ProviderMemoryLease::bytes)
                        .fold(0usize, usize::saturating_add);
                    if *target > reserved {
                        let mut delta = probe;
                        delta.bytes = target - reserved;
                        if let Some(lease) = self.authority.providers.reserve(&delta)? {
                            self.providers.push(lease);
                        }
                    }
                }
                MemoryDomain::Cuda { .. } => {}
            }
        }
        for template in actual_plan.claims() {
            self.ensure_claim_template(template);
        }
        // Unreported rows keep their admitted bytes; only reported rows (and
        // rows the report moved to another domain) change.
        let existing: Vec<_> = aggregate_claim_rows(&self.claims).into_keys().collect();
        for key in existing {
            if !actual.contains_key(&key) && row_migrated_by_report(&key, &actual) {
                self.set_claim_row_bytes(&key, 0);
            }
        }
        for (key, bytes) in &actual {
            self.set_claim_row_bytes(key, *bytes);
        }

        // Host load reconciliation may have conservatively raised one row to
        // the measured RSS delta. Retain that physical reservation in the
        // unified snapshot even when a backend under-reports host allocations.
        let host_rows = self
            .host
            .iter()
            .map(HostMemoryLease::claim)
            .collect::<Vec<_>>();
        for (key, bytes) in aggregate_claim_rows(&host_rows) {
            let reported = aggregate_claim_rows(&self.claims)
                .get(&key)
                .copied()
                .unwrap_or(0);
            self.set_claim_row_bytes(&key, reported.max(bytes));
        }
        self.observed = overlay_reported_rows(&self.observed, &actual);
        self.committed = aggregate_claim_rows(&self.claims);
        self.refresh_accounting(false);
        Ok(())
    }

    #[cfg(any(test, feature = "gpu-device-pool"))]
    pub(in crate::runtime::memory) fn reconcile_pre_admitted_locked(
        &mut self,
        report: &BackendMemoryReport,
        target_planned: HashMap<MemoryRowKey, usize>,
    ) -> Result<(), String> {
        // Reserve against the held report (see `reconcile_locked`); observed
        // and committed below take the real one.
        let held = held_report(&mut self.arena_hold, report);
        #[cfg(feature = "gpu-device-pool")]
        {
            let external_cuda = external_cuda_report_from_backend(&held);
            for lease in &mut self.cuda {
                lease.reconcile_report(&external_cuda)?;
            }
        }

        let owner = self.single_owner()?;
        let measured =
            aggregate_claim_rows(MemoryPlan::from_backend_report(owner, report).claims());
        let actual_plan = MemoryPlan::from_backend_report(owner, &held);
        let actual = aggregate_claim_rows(actual_plan.claims());
        let current = aggregate_claim_rows(&self.claims);

        // Activation has already freed the source allocation. Release rows
        // that contracted or migrated before attaching the pre-admitted target
        // to this persistent lease; `operations` hides the transfer from
        // snapshots and competing admissions.
        for (key, current_bytes) in &current {
            let target = actual.get(key).copied().unwrap_or(0);
            if *current_bytes > target {
                self.resize_adapter_row(key, target)?;
                self.set_claim_row_bytes(key, target);
                if let Some(committed) = self.committed.get_mut(key) {
                    *committed = (*committed).min(target);
                }
                if let Some(observed) = self.observed.get_mut(key) {
                    *observed = (*observed).min(target);
                }
            }
        }
        self.refresh_accounting(false);

        let after_shrink = aggregate_claim_rows(&self.claims);
        let mut non_cuda_growth = MemoryPlan::new();
        let mut cuda_growth = Vec::new();
        for (key, target) in &actual {
            let current_bytes = after_shrink.get(key).copied().unwrap_or(0);
            if *target <= current_bytes {
                continue;
            }
            let mut claim = actual_plan
                .claims()
                .iter()
                .find(|claim| MemoryRowKey::from_claim(claim) == *key)
                .cloned()
                .expect("aggregated backend row has a claim template");
            claim.bytes = target - current_bytes;
            if matches!(key.domain, MemoryDomain::Cuda { .. }) {
                cuda_growth.push(claim);
            } else {
                non_cuda_growth.push(claim);
            }
        }
        self.grow_pre_admitted_locked(&non_cuda_growth)?;
        for claim in cuda_growth {
            self.add_claim_bytes(&claim, claim.bytes);
        }

        let existing: Vec<_> = aggregate_claim_rows(&self.claims).into_keys().collect();
        for key in existing {
            self.set_claim_row_bytes(&key, actual.get(&key).copied().unwrap_or(0));
        }
        for (key, bytes) in &actual {
            self.set_claim_row_bytes(key, *bytes);
        }
        self.planned = target_planned;
        self.observed = measured.clone();
        self.committed = measured;
        self.refresh_accounting(false);
        Ok(())
    }
}
