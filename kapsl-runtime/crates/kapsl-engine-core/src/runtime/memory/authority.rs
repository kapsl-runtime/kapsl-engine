//! The process-wide memory authority: it routes each claim to the manager
//! of its domain and keeps the unified accounting.

#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::device::{
    pack_quota_is_set, DeviceMemoryBootstrapPlan, DeviceMemoryManager,
};
use crate::runtime::memory::device_limits::{device_vram_cap_bytes, effective_ceiling_bytes};
use crate::runtime::memory::host::{self, HostMemoryManager};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::{gpu_pool, DevicePoolError};
use crate::runtime::memory::{
    AuthorityAccounting, KvLiveResize, LiveResize, MemoryAccountingBytes, MemoryAllocationClass,
    MemoryClaim, MemoryDomain, MemoryDomainPolicy, MemoryRowKey, ProviderMemoryLedger,
    ProviderMemoryLimits,
};
#[cfg(any(feature = "gpu-device-pool", test))]
use crate::runtime::memory::{MemoryOwner, MemoryPlan};
use kapsl_hal::device::DeviceInfo;
#[cfg(feature = "gpu-device-pool")]
use kapsl_hal::pool_backend::PoolBackend;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

mod admit;
mod load_plan;
mod preflight;
mod sampling;
mod snapshots;

/// One device's externally-observed, authority-owned KV ceiling transition.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CeilingSample {
    pub(crate) device_id: usize,
    pub(crate) foreign_bytes: usize,
    pub(crate) target_bytes: usize,
    pub(crate) smoothed_bytes: usize,
    pub(crate) previous_bytes: usize,
    pub(crate) squeezed: bool,
}

fn ceiling_is_squeezed(device_id: usize, declared: usize, live_bytes: usize) -> bool {
    let _ = device_id;
    live_bytes < declared.saturating_mul(9) / 10
}

/// Process-wide authority spanning host, CUDA, and provider adapter domains.
pub struct MemoryAuthority {
    pub(super) host: Arc<HostMemoryManager>,
    #[cfg(feature = "gpu-device-pool")]
    pub(super) cuda: Option<Arc<DeviceMemoryManager>>,
    pub(super) providers: Arc<ProviderMemoryLedger>,
    /// Serializes cross-domain lease mutations with unified snapshots so a
    /// reader never observes only one side of an atomic grow/shrink/reconcile.
    pub(super) operations: Mutex<()>,
    pub(super) accounting: Mutex<AuthorityAccounting>,
    pub(super) next_lease_id: AtomicU64,
    pub(super) device_domains: HashMap<usize, MemoryDomainPolicy>,
    pub(super) domain_budgets: HashMap<MemoryDomain, usize>,
    pub(super) live_ceiling: Mutex<HashMap<usize, Arc<AtomicUsize>>>,
}

pub(super) fn authority_domain_policies(
    device_info: &DeviceInfo,
    host_budget: host::HostMemoryBudget,
    provider_limits: &ProviderMemoryLimits,
) -> (
    HashMap<usize, MemoryDomainPolicy>,
    HashMap<MemoryDomain, usize>,
) {
    let mut devices = HashMap::new();
    let mut domains = HashMap::new();
    domains.insert(MemoryDomain::Host, host_budget.safe_bytes);

    for device in &device_info.devices {
        let provider = device.backend.to_string();
        let is_cpu = provider.eq_ignore_ascii_case("cpu");
        let domain = MemoryDomain::for_provider(&provider, device.id);
        let mut budget_bytes = if is_cpu {
            host_budget.safe_bytes
        } else {
            (device.memory_mb as usize).saturating_mul(1024 * 1024)
        };
        if matches!(domain, MemoryDomain::Cuda { .. }) {
            budget_bytes =
                device_vram_cap_bytes(device.id).map_or(budget_bytes, |cap| budget_bytes.min(cap));
            budget_bytes = effective_ceiling_bytes(device.id, budget_bytes, 0);
        } else if matches!(domain, MemoryDomain::Provider { .. }) {
            if let Some(limit) = provider_limits.limit_for_domain(&domain) {
                budget_bytes = if budget_bytes == 0 {
                    limit
                } else {
                    budget_bytes.min(limit)
                };
            }
        }
        if budget_bytes == 0 {
            continue;
        }
        domains
            .entry(domain.clone())
            .and_modify(|current| *current = (*current).max(budget_bytes))
            .or_insert(budget_bytes);

        // Device IDs are backend-local in HAL. Prefer an accelerator when a
        // CPU and accelerator both use index zero, which is the placement the
        // LLM pipeline selects as its primary memory domain.
        let replace = devices
            .get(&device.id)
            .is_none_or(|current: &MemoryDomainPolicy| {
                matches!(current.domain, MemoryDomain::Host) && !is_cpu
            });
        if replace {
            devices.insert(
                device.id,
                MemoryDomainPolicy {
                    domain,
                    budget_bytes,
                },
            );
        }
    }
    // A configured adapter may not be visible to the generic HAL probe (for
    // example an ONNX execution provider loaded dynamically). Retain its limit
    // so backend reports still enter a bounded authority domain.
    for (key, limit) in &provider_limits.bytes {
        domains
            .entry(key.domain())
            .and_modify(|current| *current = (*current).min(*limit))
            .or_insert(*limit);
    }
    (devices, domains)
}

fn provider_domain_budgets(budgets: &HashMap<MemoryDomain, usize>) -> HashMap<MemoryDomain, usize> {
    budgets
        .iter()
        .filter(|(domain, _)| matches!(domain, MemoryDomain::Provider { .. }))
        .map(|(domain, bytes)| (domain.clone(), *bytes))
        .collect()
}

/// Remove every CUDA domain whose device the CUDA manager does not manage
/// (hidden by `CUDA_VISIBLE_DEVICES`, or not matched to a CUDA ordinal).
#[cfg(feature = "gpu-device-pool")]
pub(super) fn drop_unmanaged_cuda_domains(
    device_domains: &mut HashMap<usize, MemoryDomainPolicy>,
    domain_budgets: &mut HashMap<MemoryDomain, usize>,
    managed: &[usize],
) {
    device_domains.retain(|device_id, policy| {
        !matches!(policy.domain, MemoryDomain::Cuda { .. }) || managed.contains(device_id)
    });
    domain_budgets.retain(|domain, _| match domain {
        MemoryDomain::Cuda { device_id } => managed.contains(device_id),
        _ => true,
    });
}

/// The smaller of the authority's available bytes and the ledger's, when the
/// ledger manages the device.
#[cfg_attr(not(feature = "gpu-device-pool"), allow(dead_code))]
pub fn stricter_available(authority_available: usize, ledger_available: Option<usize>) -> usize {
    ledger_available.map_or(authority_available, |ledger| {
        ledger.min(authority_available)
    })
}

impl MemoryAuthority {
    /// Build the policy/accounting half of a CUDA authority without opening a
    /// physical device. Synthetic-device unit tests use this constructor so
    /// their deliberately unique IDs cannot be mistaken for CUDA ordinals.
    #[cfg(all(any(test, feature = "test-util"), feature = "gpu-device-pool"))]
    pub fn new_accounting_only_for_test(device_info: &DeviceInfo) -> Result<Arc<Self>, String> {
        let host = HostMemoryManager::new(device_info);
        let provider_limits = ProviderMemoryLimits::from_env()?;
        let (device_domains, domain_budgets) =
            authority_domain_policies(device_info, host.budget(), &provider_limits);
        let provider_budgets = provider_domain_budgets(&domain_budgets);
        Ok(Arc::new(Self {
            host,
            cuda: None,
            providers: Arc::new(ProviderMemoryLedger::with_budgets(provider_budgets)),
            operations: Mutex::new(()),
            accounting: Mutex::new(AuthorityAccounting::default()),
            next_lease_id: AtomicU64::new(1),
            device_domains,
            domain_budgets,
            live_ceiling: Mutex::new(HashMap::new()),
        }))
    }

    /// A host-only authority whose host budget is exactly `safe_bytes`.
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_host_budget_for_test(safe_bytes: usize) -> Arc<Self> {
        let host = HostMemoryManager::with_budget(host::HostMemoryBudget {
            limit_bytes: safe_bytes,
            safe_bytes,
        });
        Arc::new(Self {
            host,
            #[cfg(feature = "gpu-device-pool")]
            cuda: None,
            providers: Arc::new(ProviderMemoryLedger::with_budgets(HashMap::new())),
            operations: Mutex::new(()),
            accounting: Mutex::new(AuthorityAccounting::default()),
            next_lease_id: AtomicU64::new(1),
            device_domains: HashMap::new(),
            domain_budgets: HashMap::from([(MemoryDomain::Host, safe_bytes)]),
            live_ceiling: Mutex::new(HashMap::new()),
        })
    }

    pub fn new(device_info: &DeviceInfo) -> Result<Arc<Self>, String> {
        #[cfg(feature = "gpu-device-pool")]
        {
            Self::new_with_cuda_plan(device_info, &DeviceMemoryBootstrapPlan::default())
        }
        #[cfg(not(feature = "gpu-device-pool"))]
        {
            let host = HostMemoryManager::new(device_info);
            let provider_limits = ProviderMemoryLimits::from_env()?;
            let (device_domains, domain_budgets) =
                authority_domain_policies(device_info, host.budget(), &provider_limits);
            let provider_budgets = provider_domain_budgets(&domain_budgets);
            Ok(Arc::new(Self {
                host,
                providers: Arc::new(ProviderMemoryLedger::with_budgets(provider_budgets)),
                operations: Mutex::new(()),
                accounting: Mutex::new(AuthorityAccounting::default()),
                next_lease_id: AtomicU64::new(1),
                device_domains,
                domain_budgets,
                live_ceiling: Mutex::new(HashMap::new()),
            }))
        }
    }

    #[cfg(feature = "gpu-device-pool")]
    pub(crate) fn new_with_cuda_plan(
        device_info: &DeviceInfo,
        bootstrap: &DeviceMemoryBootstrapPlan,
    ) -> Result<Arc<Self>, String> {
        let host = HostMemoryManager::new(device_info);
        let cuda = DeviceMemoryManager::from_env_with_plan(device_info, bootstrap)?;
        let provider_limits = ProviderMemoryLimits::from_env()?;
        let (mut device_domains, mut domain_budgets) =
            authority_domain_policies(device_info, host.budget(), &provider_limits);
        if let Some(manager) = cuda.as_ref() {
            // The manager leaves devices this process cannot see (or could not
            // match to a CUDA ordinal) unmanaged. They must not stay behind as
            // domains either: `observe_cuda_memory_total` would split the
            // process's usage over them and report bytes for a GPU it cannot use.
            let managed: Vec<usize> = manager
                .domain_budgets()
                .into_iter()
                .map(|(device_id, _)| device_id)
                .collect();
            drop_unmanaged_cuda_domains(&mut device_domains, &mut domain_budgets, &managed);
            for (device_id, budget_bytes) in manager.domain_budgets() {
                let domain = MemoryDomain::Cuda { device_id };
                device_domains.insert(
                    device_id,
                    MemoryDomainPolicy {
                        domain: domain.clone(),
                        budget_bytes,
                    },
                );
                domain_budgets.insert(domain, budget_bytes);
            }
        }
        let provider_budgets = provider_domain_budgets(&domain_budgets);
        let authority = Arc::new(Self {
            host,
            cuda,
            providers: Arc::new(ProviderMemoryLedger::with_budgets(provider_budgets)),
            operations: Mutex::new(()),
            accounting: Mutex::new(AuthorityAccounting::default()),
            next_lease_id: AtomicU64::new(1),
            device_domains,
            domain_budgets,
            live_ceiling: Mutex::new(HashMap::new()),
        });
        if let Some(manager) = authority.cuda.as_ref() {
            for (device_id, bytes) in manager.runtime_overhead() {
                authority.record_runtime_overhead(device_id, bytes);
            }
        }
        Ok(authority)
    }

    pub(crate) fn domain_for_device(&self, device_id: usize) -> MemoryDomain {
        self.device_domains
            .get(&device_id)
            .map(|policy| policy.domain.clone())
            .unwrap_or(MemoryDomain::Host)
    }

    #[cfg(all(feature = "gpu-device-pool", any(target_os = "linux", all(test, unix))))]
    pub(crate) fn cuda_device(
        &self,
        device_id: usize,
    ) -> Result<Arc<cudarc::driver::CudaStream>, String> {
        self.cuda
            .as_ref()
            .ok_or_else(|| "runtime has no CUDA memory authority".to_string())?
            .cuda_device(device_id)
    }

    #[cfg(feature = "gpu-device-pool")]
    pub fn gpu_device_pool(
        &self,
        device_id: usize,
    ) -> Result<Arc<gpu_pool::GpuDevicePool>, String> {
        self.cuda
            .as_ref()
            .and_then(|manager| manager.device_pool(device_id))
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))
    }

    /// How the KV pool the engine keeps for a model of the backend `pack` on
    /// `device_id` is resized. `None` when the model takes its KV from the
    /// device's pool, which has a fixed size.
    ///
    /// The package decides. Where it does not say, the model gets an elastic
    /// pool of its own if the device can hold one, unless the operator set
    /// the device pool up or gave the pack a share of it.
    pub fn engine_kv_resize(
        &self,
        live_resize: LiveResize,
        pack: &str,
        device_id: usize,
    ) -> Option<KvLiveResize> {
        match live_resize {
            LiveResize::On(live_resize) => Some(live_resize),
            LiveResize::Off => None,
            LiveResize::Unset => self
                .elastic_kv_by_default(pack, device_id)
                .then(KvLiveResize::default),
        }
    }

    #[cfg(feature = "gpu-device-pool")]
    fn elastic_kv_by_default(&self, pack: &str, device_id: usize) -> bool {
        !pack_quota_is_set(PoolBackend::named(pack), device_id)
            && self
                .cuda
                .as_ref()
                .is_some_and(|manager| manager.elastic_kv_by_default(device_id))
    }

    #[cfg(not(feature = "gpu-device-pool"))]
    fn elastic_kv_by_default(&self, _pack: &str, _device_id: usize) -> bool {
        false
    }

    /// KV policy capacity for one HAL device. The authority owns the physical
    /// budget; callers only translate these bytes into logical blocks.
    pub(crate) fn kv_budget_bytes(&self, device_id: usize) -> usize {
        let Some(policy) = self.device_domains.get(&device_id) else {
            return self
                .host
                .budget()
                .class_limit(MemoryAllocationClass::KvCache);
        };
        if matches!(policy.domain, MemoryDomain::Host) {
            return self
                .host
                .budget()
                .class_limit(MemoryAllocationClass::KvCache);
        }
        let ceiling = self
            .live_ceiling
            .lock()
            .get(&device_id)
            .map(|value| value.load(Ordering::Relaxed))
            .unwrap_or(policy.budget_bytes);
        ceiling / 2
    }

    pub(crate) fn kv_device_budgets(&self) -> Vec<(usize, usize)> {
        let mut budgets: Vec<_> = self
            .device_domains
            .keys()
            .copied()
            .map(|device_id| (device_id, self.kv_budget_bytes(device_id)))
            .collect();
        budgets.sort_unstable_by_key(|(device_id, _)| *device_id);
        budgets
    }

    /// Hard admission budget for a backend-declared physical domain. External
    /// KV participants use this during registration so an unknown device or an
    /// unbounded provider fails before its first request.
    pub(crate) fn domain_budget_bytes(&self, domain: &MemoryDomain) -> usize {
        self.budget_for_domain(domain)
    }

    /// Bytes a new allocation on `domain` can actually be granted. Admission
    /// passes two gates and the stricter one wins: the authority's own
    /// `available_bytes` (`authority_available`, which counts only the pool
    /// bytes in use) and, for a CUDA device, the device ledger, which also
    /// charges the idle part of the pool backing. Reporting the authority's
    /// number alone advertised room the ledger then refused (MEM-12: 18.27 GB
    /// shown, 17.41 GB grantable).
    pub fn grantable_bytes(&self, domain: &MemoryDomain, authority_available: usize) -> usize {
        #[cfg(feature = "gpu-device-pool")]
        if let (MemoryDomain::Cuda { device_id }, Some(manager)) = (domain, self.cuda.as_ref()) {
            return stricter_available(
                authority_available,
                manager.ledger_available_bytes(*device_id),
            );
        }
        let _ = domain;
        authority_available
    }

    pub(crate) fn supports_external_leases(&self, domain: &MemoryDomain) -> bool {
        if self.domain_budget_bytes(domain) == 0 {
            return false;
        }
        match domain {
            MemoryDomain::Cuda { .. } => {
                #[cfg(feature = "gpu-device-pool")]
                {
                    self.cuda.is_some()
                }
                #[cfg(not(feature = "gpu-device-pool"))]
                {
                    false
                }
            }
            MemoryDomain::Host
            | MemoryDomain::HostPinned { .. }
            | MemoryDomain::HostMapped { .. }
            | MemoryDomain::Provider { .. } => true,
        }
    }

    pub(super) fn register_lease(&self, claims: &[MemoryClaim]) -> u64 {
        let _operation = self.operations.lock();
        self.register_lease_locked(claims)
    }

    /// Register one lease while the caller holds [`Self::operations`].
    ///
    /// Startup reservations sometimes need to choose among several whole,
    /// geometry-aligned candidates and reserve the selected candidate in the
    /// same authority transaction. Splitting registration from the locked
    /// form would either deadlock on the non-reentrant operation mutex or
    /// reopen the admission race between selection and reservation.
    pub(super) fn register_lease_locked(&self, claims: &[MemoryClaim]) -> u64 {
        let lease_id = self.next_lease_id.fetch_add(1, Ordering::Relaxed);
        let mut rows = HashMap::<MemoryRowKey, MemoryAccountingBytes>::new();
        for claim in claims {
            let bytes = rows.entry(MemoryRowKey::from_claim(claim)).or_default();
            bytes.planned = bytes.planned.saturating_add(claim.bytes);
            bytes.reserved = bytes.reserved.saturating_add(claim.bytes);
        }
        self.accounting.lock().leases.insert(lease_id, rows);
        lease_id
    }

    pub(super) fn replace_lease_rows(
        &self,
        lease_id: u64,
        planned: &HashMap<MemoryRowKey, usize>,
        claims: &[MemoryClaim],
        committed: &HashMap<MemoryRowKey, usize>,
        observed: &HashMap<MemoryRowKey, usize>,
        mark_committed: bool,
    ) {
        let mut rows = HashMap::<MemoryRowKey, MemoryAccountingBytes>::new();
        for (key, bytes) in planned {
            rows.entry(key.clone()).or_default().planned = *bytes;
        }
        for claim in claims {
            let row = rows.entry(MemoryRowKey::from_claim(claim)).or_default();
            row.reserved = row.reserved.saturating_add(claim.bytes);
        }
        for (key, bytes) in committed {
            rows.entry(key.clone()).or_default().committed = *bytes;
        }
        for (key, bytes) in observed {
            rows.entry(key.clone()).or_default().observed = *bytes;
        }
        if mark_committed {
            for row in rows.values_mut() {
                row.committed = row.committed.max(row.reserved);
            }
        }
        self.accounting.lock().leases.insert(lease_id, rows);
    }

    pub(super) fn unregister_lease(&self, lease_id: u64) {
        let _operation = self.operations.lock();
        self.unregister_lease_locked(lease_id);
    }

    pub(super) fn unregister_lease_locked(&self, lease_id: u64) {
        self.accounting.lock().leases.remove(&lease_id);
    }

    #[cfg(any(test, feature = "gpu-device-pool"))]
    /// Record the runtime's own per-process footprint on a CUDA device so the
    /// unified snapshot attributes it instead of leaving an unexplained gap
    /// between model leases and the device's observed usage. Zero clears it.
    pub(crate) fn record_runtime_overhead(&self, device_id: usize, bytes: usize) {
        let _operation = self.operations.lock();
        let mut accounting = self.accounting.lock();
        if bytes == 0 {
            accounting.runtime_overhead.remove(&device_id);
        } else {
            accounting.runtime_overhead.insert(device_id, bytes);
        }
    }

    #[cfg(feature = "gpu-device-pool")]
    pub(crate) fn cuda_pool(
        &self,
        device_id: usize,
    ) -> Option<Arc<kapsl_hal::gpu_arena::GpuDevicePool>> {
        self.cuda
            .as_ref()
            .and_then(|manager| manager.pool(device_id))
    }

    #[cfg(feature = "gpu-device-pool")]
    pub(crate) fn ensure_cuda_pools(
        &self,
        bootstrap: &DeviceMemoryBootstrapPlan,
    ) -> Result<(), DevicePoolError> {
        if let Some(manager) = self.cuda.as_ref() {
            manager.ensure_pools_for_plan(bootstrap)?;
        }
        Ok(())
    }

    #[cfg(feature = "gpu-device-pool")]
    pub(crate) fn attach_cuda_metrics(&self, metrics: kapsl_monitor::metrics::KapslMetrics) {
        if let Some(manager) = self.cuda.as_ref() {
            manager.attach_metrics(metrics);
        }
    }

    pub(crate) fn refresh_cuda_pool_metrics(&self) {
        #[cfg(feature = "gpu-device-pool")]
        if let Some(manager) = self.cuda.as_ref() {
            manager.refresh_pool_metrics();
        }
    }
}

#[cfg(any(feature = "gpu-device-pool", test))]
pub(super) fn owner_for_device(plan: &MemoryPlan, device_id: usize) -> Result<MemoryOwner, String> {
    let mut owners = plan.claims().iter().filter_map(|claim| match claim.domain {
        MemoryDomain::Cuda {
            device_id: candidate,
        } if candidate == device_id => Some(claim.owner),
        _ => None,
    });
    let owner = owners
        .next()
        .ok_or_else(|| format!("CUDA device {device_id} plan has no owner"))?;
    if owners.any(|candidate| candidate != owner) {
        return Err(format!(
            "CUDA device {device_id} plan mixes multiple model/replica owners"
        ));
    }
    Ok(owner)
}
