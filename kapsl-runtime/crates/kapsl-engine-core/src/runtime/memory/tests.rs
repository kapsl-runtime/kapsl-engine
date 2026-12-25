use crate::runtime::memory::host::HostMemoryManager;
use crate::runtime::memory::{
    AuthorityAccounting, MemoryAuthority, MemoryDomain, ProviderMemoryLedger,
};
use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod domains;
mod elastic_memory;
mod external_ceiling;
mod first_fitting;
mod host_reports;
mod lease;
mod multi_device;
mod provider;
#[cfg(feature = "gpu-device-pool")]
mod reported_growth;
#[cfg(feature = "gpu-device-pool")]
mod request_without_a_pool;
mod runtime_overhead;
mod sampling;

const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * 1024 * 1024;

fn cpu_device_info() -> DeviceInfo {
    DeviceInfo {
        cpu_cores: 1,
        total_memory: 10 * 1024 * 1024,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: vec![Device {
            id: 0,
            name: "test-cpu".to_string(),
            backend: DeviceBackend::Cpu,
            memory_mb: 0,
            compute_units: 1,
            pci_bus_id: None,
            partition_id: None,
            driver_version: None,
            cuda_version: None,
            compute_capability: None,
            utilization_gpu_pct: None,
            temperature_c: None,
            supports_fp16: false,
            supports_int8: true,
        }],
    }
}

fn authority_with_provider_budget(domain: MemoryDomain, budget: usize) -> Arc<MemoryAuthority> {
    let host = HostMemoryManager::new(&cpu_device_info());
    let domain_budgets = HashMap::from([
        (MemoryDomain::Host, host.budget().safe_bytes),
        (domain.clone(), budget),
    ]);
    Arc::new(MemoryAuthority {
        host,
        #[cfg(feature = "gpu-device-pool")]
        cuda: None,
        providers: Arc::new(ProviderMemoryLedger::with_budgets(HashMap::from([(
            domain, budget,
        )]))),
        operations: Mutex::new(()),
        accounting: Mutex::new(AuthorityAccounting::default()),
        next_lease_id: AtomicU64::new(1),
        device_domains: HashMap::new(),
        domain_budgets,
        live_ceiling: Mutex::new(HashMap::new()),
    })
}

/// An authority with a hard budget per listed accelerator domain, standing in
/// for a multi-GPU host (no device is touched).
fn authority_with_budgets(budgets: &[(MemoryDomain, usize)]) -> Arc<MemoryAuthority> {
    let host = HostMemoryManager::new(&cpu_device_info());
    let mut domain_budgets = HashMap::from([(MemoryDomain::Host, host.budget().safe_bytes)]);
    for (domain, budget) in budgets {
        domain_budgets.insert(domain.clone(), *budget);
    }
    Arc::new(MemoryAuthority {
        host,
        #[cfg(feature = "gpu-device-pool")]
        cuda: None,
        providers: Arc::new(ProviderMemoryLedger::with_budgets(
            budgets.iter().cloned().collect(),
        )),
        operations: Mutex::new(()),
        accounting: Mutex::new(AuthorityAccounting::default()),
        next_lease_id: AtomicU64::new(1),
        device_domains: HashMap::new(),
        domain_budgets,
        live_ceiling: Mutex::new(HashMap::new()),
    })
}

fn cuda0() -> MemoryDomain {
    MemoryDomain::Cuda { device_id: 0 }
}

fn set_sampling_ages(
    authority: &MemoryAuthority,
    armed_secs_ago: Option<u64>,
    observed_secs_ago: Option<u64>,
) {
    let ago = |secs: u64| Instant::now() - Duration::from_secs(secs);
    let mut accounting = authority.accounting.lock();
    accounting.cuda_sampling_armed_at = armed_secs_ago.map(ago);
    accounting.cuda_last_observed_at = observed_secs_ago.map(ago);
    accounting.observed_domains.insert(cuda0(), 2 * GIB);
}
