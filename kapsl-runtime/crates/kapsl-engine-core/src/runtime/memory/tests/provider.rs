//! Provider limits, the provider ledger and reconciliation against a
//! provider's cap.

use crate::runtime::memory::host::HostMemoryBudget;
use crate::runtime::memory::tests::{authority_with_provider_budget, cpu_device_info, GIB, MIB};
use crate::runtime::memory::{
    authority_domain_policies, MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryDomain,
    MemoryDomainSnapshot, MemoryOwner, MemoryPlan, MemorySnapshot, ProviderMemoryLedger,
    ProviderMemoryLimits,
};
use kapsl_engine_api::{
    MemoryAllocationClass as BackendMemoryAllocationClass,
    MemoryAllocationSource as BackendMemoryAllocationSource, MemoryDomain as BackendMemoryDomain,
    MemoryReport as BackendMemoryReport,
};
use kapsl_hal::device::{Device, DeviceBackend};
use std::collections::HashMap;
use std::sync::Arc;

fn backend_report(
    allocation_id: &str,
    domain: BackendMemoryDomain,
    class: BackendMemoryAllocationClass,
    bytes: usize,
) -> BackendMemoryReport {
    BackendMemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: allocation_id.to_string(),
            domain,
            class,
            source: BackendMemoryAllocationSource::BackendManaged,
            bytes,
        }],
    }
}

#[test]
fn provider_limits_parse_aliases_and_device_overrides() {
    let limits = ProviderMemoryLimits::parse("coreml=8g,directml=6g,dml:1=4g").unwrap();
    assert_eq!(
        limits.limit_for_domain(&MemoryDomain::Provider {
            provider: "metal".to_string(),
            device_id: Some(0),
        }),
        Some(8 * GIB)
    );
    assert_eq!(
        limits.limit_for_domain(&MemoryDomain::Provider {
            provider: "directml".to_string(),
            device_id: Some(1),
        }),
        Some(4 * GIB)
    );
    assert_eq!(
        limits.limit_for_domain(&MemoryDomain::Provider {
            provider: "directml".to_string(),
            device_id: Some(2),
        }),
        Some(6 * GIB)
    );
    assert!(ProviderMemoryLimits::parse("cuda=8g").is_err());
    assert!(ProviderMemoryLimits::parse("metal=8g,coreml=4g").is_err());
    assert!(ProviderMemoryLimits::parse("metal=unbounded").is_err());
}

#[test]
fn provider_limits_clamp_probed_domains_and_register_unprobed_adapters() {
    let mut info = cpu_device_info();
    info.devices.push(Device {
        id: 2,
        name: "test-metal".to_string(),
        backend: DeviceBackend::Metal,
        memory_mb: 16,
        compute_units: 1,
        pci_bus_id: None,
        partition_id: None,
        driver_version: None,
        cuda_version: None,
        compute_capability: None,
        utilization_gpu_pct: None,
        temperature_c: None,
        supports_fp16: true,
        supports_int8: true,
    });
    let limits = ProviderMemoryLimits::parse("metal=8m,directml:4=6m").unwrap();
    let (_, domains) = authority_domain_policies(
        &info,
        HostMemoryBudget {
            limit_bytes: 10 * MIB,
            safe_bytes: 8 * MIB,
        },
        &limits,
    );
    assert_eq!(
        domains[&MemoryDomain::Provider {
            provider: "metal".to_string(),
            device_id: Some(2),
        }],
        8 * MIB
    );
    assert_eq!(
        domains[&MemoryDomain::Provider {
            provider: "directml".to_string(),
            device_id: Some(4),
        }],
        6 * MIB
    );
}

#[test]
fn provider_ledger_enforces_limits_and_counts_elastic_deltas_additively() {
    let domain = MemoryDomain::Provider {
        provider: "metal".to_string(),
        device_id: Some(0),
    };
    let ledger = Arc::new(ProviderMemoryLedger::with_budgets(HashMap::from([(
        domain.clone(),
        100,
    )])));
    let owner = MemoryOwner::new(7, 0);
    let claim = |allocation: &str, bytes| {
        MemoryClaim::external(
            domain.clone(),
            owner,
            MemoryAllocationClass::KvCache,
            allocation,
            bytes,
        )
    };
    let first = ledger.reserve(&claim("arena", 60)).unwrap().unwrap();
    let mut delta = ledger.reserve(&claim("arena", 30)).unwrap().unwrap();
    assert!(ledger.reserve(&claim("other", 20)).is_err());

    delta.resize(10).unwrap();
    let other = ledger.reserve(&claim("other", 20)).unwrap().unwrap();
    assert_eq!(ledger.allocation_count(), 2);

    drop(other);
    drop(delta);
    drop(first);
    assert_eq!(ledger.allocation_count(), 0);
}

#[test]
fn provider_reconciliation_enforces_cap_and_retains_overage_observation() {
    let domain = MemoryDomain::Provider {
        provider: "directml".to_string(),
        device_id: Some(0),
    };
    let authority = authority_with_provider_budget(domain.clone(), 100);
    let owner = MemoryOwner::new(8, 0);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::external(
        domain,
        owner,
        MemoryAllocationClass::ModelSession,
        "directml:arena",
        40,
    ));
    let mut lease = authority.admit(&plan).unwrap();
    lease.mark_committed();

    let report = |bytes| {
        backend_report(
            "directml:arena",
            BackendMemoryDomain::Provider {
                provider: "directml".to_string(),
                device_id: Some(0),
            },
            BackendMemoryAllocationClass::ModelSession,
            bytes,
        )
    };
    assert!(lease.reconcile(&report(120)).is_err());
    let snapshot = authority.snapshot();
    let row = snapshot.rows.iter().find(|row| row.owner == owner).unwrap();
    assert_eq!(row.reserved_bytes, 40);
    assert_eq!(row.observed_bytes, 120);
    let domain = snapshot
        .domain(&MemoryDomain::Provider {
            provider: "directml".to_string(),
            device_id: Some(0),
        })
        .unwrap();
    assert_eq!(domain.available_bytes, 0);

    lease.reconcile(&report(80)).unwrap();
    let row = authority
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner == owner)
        .unwrap();
    assert_eq!(row.reserved_bytes, 80);
    assert_eq!(row.committed_bytes, 80);
    assert_eq!(row.observed_bytes, 80);
}

#[test]
fn rejected_continuous_reconciliation_still_publishes_physical_observation() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(11, 0);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::ModelSession,
        MIB,
    ));
    let mut lease = authority.admit(&plan).unwrap();
    lease.mark_committed();

    let over_limit = backend_report(
        "session",
        BackendMemoryDomain::Host,
        BackendMemoryAllocationClass::ModelSession,
        5 * GIB,
    );
    assert!(lease.reconcile(&over_limit).is_err());
    let row = authority
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner == owner)
        .unwrap();
    assert_eq!(row.reserved_bytes, MIB);
    assert_eq!(row.committed_bytes, MIB);
    assert_eq!(row.observed_bytes, 5 * GIB);

    // Once usage returns inside the class limit, the same lease recovers
    // and its reservation catches up to the current physical report.
    let recovered = backend_report(
        "session",
        BackendMemoryDomain::Host,
        BackendMemoryAllocationClass::ModelSession,
        2 * GIB,
    );
    lease.reconcile(&recovered).unwrap();
    let row = authority
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner == owner)
        .unwrap();
    assert_eq!(row.reserved_bytes, 2 * GIB);
    assert_eq!(row.committed_bytes, 2 * GIB);
    assert_eq!(row.observed_bytes, 2 * GIB);
}

#[test]
fn provider_domains_participate_in_device_pressure() {
    let snapshot = MemorySnapshot {
        domains: vec![MemoryDomainSnapshot {
            domain: MemoryDomain::Provider {
                provider: "directml".to_string(),
                device_id: Some(0),
            },
            budget_bytes: 100,
            planned_bytes: 90,
            reserved_bytes: 90,
            committed_bytes: 90,
            observed_bytes: 90,
            available_bytes: 10,
            working_bytes: 0,
        }],
        ..MemorySnapshot::default()
    };
    assert_eq!(snapshot.max_device_ratio(), Some(0.9));
}
