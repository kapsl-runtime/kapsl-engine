#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::drop_unmanaged_cuda_domains;
use crate::runtime::memory::host::{HostMemoryBudget, HostMemoryManager};
use crate::runtime::memory::ArenaHold;
use crate::runtime::memory::{
    authority_domain_policies, device_budget, external_cuda_report_from_backend, held_report,
    owner_for_device, stricter_available, AuthorityAccounting, CudaSamplingState,
    MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryClaimSource, MemoryDomain,
    MemoryDomainPolicy, MemoryDomainSnapshot, MemoryOwner, MemoryPlan, MemorySnapshot,
    ProviderMemoryLedger, ProviderMemoryLimits,
};
use crate::runtime::resources::{evaluate_authority_pressure_state, RuntimePressureConfig};
use kapsl_engine_api::{
    ExternalDeviceMemory, ExternalDeviceMemoryReport,
    MemoryAllocationClass as BackendMemoryAllocationClass,
    MemoryAllocationSource as BackendMemoryAllocationSource, MemoryDomain as BackendMemoryDomain,
    MemoryReport as BackendMemoryReport,
};
use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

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
fn governed_host_leases_are_tracked_apart_until_dropped() {
    let authority = MemoryAuthority::with_host_budget_for_test(8 * MIB);
    let lease = authority
        .admit_governed_host(
            MemoryOwner::new(7, 2),
            MemoryAllocationClass::TransientWorkspace,
            MIB,
        )
        .unwrap();
    assert_eq!(authority.host.governed_bytes(), MIB);
    assert_eq!(authority.host.reserved_bytes(), MIB);
    drop(lease);
    assert_eq!(authority.host.governed_bytes(), 0);
    assert_eq!(authority.host.reserved_bytes(), 0);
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

fn accel(index: usize) -> MemoryDomain {
    MemoryDomain::Provider {
        provider: "rocm".to_string(),
        device_id: Some(index),
    }
}

/// A model split over `domains`: one weights row and one KV row per device,
/// each `weights`/`kv` bytes, plus a host row for the host-resident part.
fn split_plan(
    owner: MemoryOwner,
    domains: &[MemoryDomain],
    weights: usize,
    kv: usize,
    host: usize,
) -> MemoryPlan {
    let mut plan = MemoryPlan::new();
    for domain in domains {
        plan.push(MemoryClaim::runtime(
            domain.clone(),
            owner,
            MemoryAllocationClass::PersistentWeights,
            weights,
        ));
        plan.push(MemoryClaim::runtime(
            domain.clone(),
            owner,
            MemoryAllocationClass::KvCache,
            kv,
        ));
    }
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::ModelSession,
        host,
    ));
    plan
}

fn available(authority: &MemoryAuthority, domain: &MemoryDomain) -> usize {
    authority
        .snapshot()
        .domain(domain)
        .unwrap_or_else(|| panic!("{domain} missing from snapshot"))
        .available_bytes
}

#[test]
fn a_split_model_is_leased_as_one_row_per_device_on_two_identical_devices() {
    let (d0, d1) = (accel(0), accel(1));
    let authority = authority_with_budgets(&[(d0.clone(), 100), (d1.clone(), 100)]);
    let owner = MemoryOwner::new(90, 0);
    let lease = authority
        .admit(&split_plan(owner, &[d0.clone(), d1.clone()], 60, 20, 10))
        .expect("both devices have room");

    assert_eq!(
        available(&authority, &d0),
        20,
        "weights 60 + kv 20 on device 0"
    );
    assert_eq!(
        available(&authority, &d1),
        20,
        "weights 60 + kv 20 on device 1"
    );
    let snapshot = authority.snapshot();
    for domain in [&d0, &d1] {
        let rows: Vec<_> = snapshot
            .rows
            .iter()
            .filter(|row| &row.domain == domain)
            .collect();
        assert_eq!(rows.len(), 2, "weights and kv row for {domain}");
    }
    drop(lease);
    assert_eq!(available(&authority, &d0), 100);
    assert_eq!(available(&authority, &d1), 100);
}

#[test]
fn a_split_model_is_admitted_on_two_different_devices_by_each_devices_own_budget() {
    let (big, small) = (accel(0), accel(1));
    let authority = authority_with_budgets(&[(big.clone(), 240), (small.clone(), 80)]);
    let owner = MemoryOwner::new(91, 0);
    let mut plan = MemoryPlan::new();
    for (domain, bytes) in [(big.clone(), 180usize), (small.clone(), 60)] {
        plan.push(MemoryClaim::runtime(
            domain,
            owner,
            MemoryAllocationClass::PersistentWeights,
            bytes,
        ));
    }
    let _lease = authority
        .admit(&plan)
        .expect("each device fits its own share");
    assert_eq!(available(&authority, &big), 60);
    assert_eq!(available(&authority, &small), 20);
}

#[test]
fn a_split_model_is_denied_whole_when_one_device_lacks_room_and_nothing_is_reserved() {
    let (d0, d1) = (accel(0), accel(1));
    let authority = authority_with_budgets(&[(d0.clone(), 100), (d1.clone(), 50)]);
    let owner = MemoryOwner::new(92, 0);
    let host_before = authority
        .snapshot()
        .domain(&MemoryDomain::Host)
        .unwrap()
        .available_bytes;

    let error = match authority.admit(&split_plan(owner, &[d0.clone(), d1.clone()], 60, 20, 10)) {
        Ok(_) => panic!("device 1 only has 50 bytes for a 80 byte share"),
        Err(error) => error,
    };
    assert!(!error.is_empty());

    assert!(
        authority.snapshot().rows.is_empty(),
        "a denied split model must leave no rows on any device"
    );
    assert_eq!(available(&authority, &d0), 100, "device 0 was not charged");
    assert_eq!(available(&authority, &d1), 50);
    assert_eq!(
        authority
            .snapshot()
            .domain(&MemoryDomain::Host)
            .unwrap()
            .available_bytes,
        host_before,
        "the host part was not charged either"
    );
    // Nothing leaked: the same devices still admit a plan that does fit.
    let _lease = authority
        .admit(&split_plan(owner, &[d0, d1], 30, 10, 10))
        .expect("a smaller split fits afterwards");
}

#[test]
fn a_cuda_split_preflight_denies_the_whole_plan_when_the_second_gpu_lacks_room() {
    let (cuda0, cuda1) = (
        MemoryDomain::Cuda { device_id: 0 },
        MemoryDomain::Cuda { device_id: 1 },
    );
    let authority = authority_with_budgets(&[(cuda0.clone(), 4 * GIB), (cuda1.clone(), GIB)]);
    let owner = MemoryOwner::new(93, 0);
    let preflight = |plan: &MemoryPlan| {
        let _operation = authority.operations.lock();
        authority.preflight_growth_locked(plan)
    };

    let too_big = split_plan(owner, &[cuda0.clone(), cuda1.clone()], 3 * GIB, 0, 0);
    let error = preflight(&too_big).expect_err("3 GiB does not fit the 1 GiB second GPU");
    assert!(
        error.contains("cuda:1"),
        "the denial names the device that lacks room: {error}"
    );

    let fits = split_plan(owner, &[cuda0, cuda1], GIB / 2, 0, 0);
    preflight(&fits).expect("a split that fits both GPUs preflights");
    assert!(
        authority.snapshot().rows.is_empty(),
        "preflight reserves nothing"
    );
}

#[test]
fn first_fitting_admission_selects_and_reserves_under_one_snapshot() {
    let domain = MemoryDomain::Provider {
        provider: "metal".to_string(),
        device_id: Some(0),
    };
    let authority = authority_with_provider_budget(domain.clone(), 100);
    let owner = MemoryOwner::new(71, 2);
    let candidate = |bytes: usize| {
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::external(
            domain.clone(),
            owner,
            MemoryAllocationClass::KvCache,
            "managed-vllm-provisional",
            bytes,
        ));
        plan
    };
    let candidates = vec![candidate(120), candidate(80), candidate(40)];

    let (mut lease, selected, decision) = authority
        .admit_first_fitting(&candidates)
        .expect("the second whole candidate should fit");
    assert_eq!(selected, 1);
    assert_eq!(decision.domain(&domain).unwrap().available_bytes, 100);
    assert_eq!(
        authority
            .snapshot()
            .domain(&domain)
            .unwrap()
            .available_bytes,
        20
    );
    assert_eq!(
        lease.reserved_bytes_for_class(MemoryAllocationClass::KvCache),
        80
    );

    lease.commit_capacity();
    drop(lease);
    assert_eq!(
        authority
            .snapshot()
            .domain(&domain)
            .unwrap()
            .available_bytes,
        100
    );
}

#[test]
fn first_fitting_admission_rejects_all_without_leaking_a_lease() {
    let domain = MemoryDomain::Provider {
        provider: "directml".to_string(),
        device_id: Some(4),
    };
    let authority = authority_with_provider_budget(domain.clone(), 64);
    let owner = MemoryOwner::new(72, 0);
    let candidates = [80usize, 65].map(|bytes| {
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::external(
            domain.clone(),
            owner,
            MemoryAllocationClass::KvCache,
            "managed-vllm-provisional",
            bytes,
        ));
        plan
    });

    let error = match authority.admit_first_fitting(&candidates) {
        Ok(_) => panic!("every candidate exceeds the hard budget"),
        Err(error) => error,
    };
    assert!(error.contains("rejected every candidate"));
    assert!(authority.snapshot().rows.is_empty());
    assert_eq!(
        authority
            .snapshot()
            .domain(&domain)
            .unwrap()
            .available_bytes,
        64
    );
}

#[test]
fn first_fitting_admission_rejects_empty_and_zero_candidates() {
    let domain = MemoryDomain::Provider {
        provider: "metal".to_string(),
        device_id: Some(0),
    };
    let authority = authority_with_provider_budget(domain.clone(), 64);
    let owner = MemoryOwner::new(73, 0);
    let mut zero = MemoryPlan::new();
    zero.push(MemoryClaim::external(
        domain,
        owner,
        MemoryAllocationClass::KvCache,
        "managed-vllm-provisional",
        0,
    ));

    assert!(authority.admit_first_fitting(&[]).is_err());
    let error = match authority.admit_first_fitting(&[MemoryPlan::new(), zero]) {
        Ok(_) => panic!("zero-byte candidates cannot satisfy a hard minimum"),
        Err(error) => error,
    };
    assert!(error.contains("no positive-byte claims"));
    assert!(authority.snapshot().rows.is_empty());
}

#[test]
fn concurrent_first_fitting_admissions_have_one_winner() {
    let domain = MemoryDomain::Provider {
        provider: "metal".to_string(),
        device_id: Some(0),
    };
    let authority = authority_with_provider_budget(domain.clone(), 100);
    let barrier = Arc::new(std::sync::Barrier::new(3));
    let mut workers = Vec::new();
    for replica_id in 0..2 {
        let authority = authority.clone();
        let domain = domain.clone();
        let barrier = barrier.clone();
        workers.push(std::thread::spawn(move || {
            let mut plan = MemoryPlan::new();
            plan.push(MemoryClaim::external(
                domain,
                MemoryOwner::new(74, replica_id),
                MemoryAllocationClass::KvCache,
                "managed-vllm-provisional",
                80,
            ));
            barrier.wait();
            let admission = authority.admit_first_fitting(&[plan]);
            barrier.wait();
            admission.is_ok()
        }));
    }
    barrier.wait();
    barrier.wait();
    let winners = workers
        .into_iter()
        .map(|worker| worker.join().unwrap())
        .filter(|won| *won)
        .count();
    assert_eq!(winners, 1);
    assert_eq!(
        authority
            .snapshot()
            .domain(&domain)
            .unwrap()
            .available_bytes,
        100
    );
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
        }],
        ..MemorySnapshot::default()
    };
    assert_eq!(snapshot.max_device_ratio(), Some(0.9));
}

#[test]
fn host_plan_preserves_owner_and_allocation_classes() {
    let owner = MemoryOwner::new(7, 3);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::ModelSession,
        2 * GIB,
    ));
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::TransientWorkspace,
        GIB,
    ));
    assert_eq!(plan.claims().len(), 2);
    assert!(plan.claims().iter().all(|claim| claim.owner == owner));
    assert_eq!(plan.claims()[0].class, MemoryAllocationClass::ModelSession);
    assert_eq!(
        plan.claims()[1].class,
        MemoryAllocationClass::TransientWorkspace
    );
}

#[test]
fn external_report_maps_domains_and_classes() {
    let owner = MemoryOwner::new(9, 2);
    let plan = MemoryPlan::external_cuda_report(
        owner,
        &ExternalDeviceMemoryReport {
            allocations: vec![
                ExternalDeviceMemory {
                    allocation_id: "weights:model".to_string(),
                    device_id: 4,
                    bytes: 100,
                },
                ExternalDeviceMemory {
                    allocation_id: "weights:model:scratch".to_string(),
                    device_id: 4,
                    bytes: 20,
                },
            ],
        },
    );
    assert_eq!(plan.cuda_device_ids(), vec![4]);
    assert_eq!(
        plan.claims()[0].class,
        MemoryAllocationClass::PersistentWeights
    );
    assert_eq!(
        plan.claims()[1].class,
        MemoryAllocationClass::TransientWorkspace
    );
    assert_eq!(owner_for_device(&plan, 4).unwrap(), owner);
}

#[test]
fn backend_report_preserves_domains_sources_and_stable_ids() {
    let owner = MemoryOwner::new(21, 6);
    let report = BackendMemoryReport {
        allocations: vec![
            kapsl_engine_api::MemoryAllocation {
                allocation_id: "pinned-input".to_string(),
                domain: BackendMemoryDomain::HostPinned {
                    provider: "cuda".to_string(),
                    device_id: Some(3),
                },
                class: BackendMemoryAllocationClass::RequestTransient,
                source: BackendMemoryAllocationSource::BackendManaged,
                bytes: 64,
            },
            kapsl_engine_api::MemoryAllocation {
                allocation_id: "pooled-weights".to_string(),
                domain: BackendMemoryDomain::Cuda { device_id: 3 },
                class: BackendMemoryAllocationClass::PersistentWeights,
                source: BackendMemoryAllocationSource::RuntimeManaged,
                bytes: 128,
            },
        ],
    };
    let plan = MemoryPlan::from_backend_report(owner, &report);
    assert_eq!(plan.claims().len(), 2);
    assert_eq!(
        plan.claims()[0].domain,
        MemoryDomain::HostPinned {
            provider: "cuda".to_string(),
            device_id: Some(3),
        }
    );
    assert_eq!(
        plan.claims()[0].source,
        MemoryClaimSource::External {
            allocation_id: "pinned-input".to_string(),
        }
    );
    assert_eq!(
        plan.claims()[1].source,
        MemoryClaimSource::Runtime {
            allocation_id: Some("pooled-weights".to_string()),
        }
    );
    assert!(plan.claims().iter().all(|claim| claim.owner == owner));
}

#[test]
fn coreml_backend_reports_join_the_selected_metal_domain() {
    let owner = MemoryOwner::new(31, 4);
    let report = BackendMemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "coreml-weights".to_string(),
            domain: BackendMemoryDomain::Provider {
                provider: "coreml".to_string(),
                device_id: Some(2),
            },
            class: BackendMemoryAllocationClass::PersistentWeights,
            source: BackendMemoryAllocationSource::BackendManaged,
            bytes: 512,
        }],
    };
    let plan = MemoryPlan::from_backend_report(owner, &report);
    assert_eq!(
        plan.claims()[0].domain,
        MemoryDomain::Provider {
            provider: "metal".to_string(),
            device_id: Some(2),
        }
    );
}

#[test]
fn request_report_retains_every_host_domain_and_provider_adapter() {
    let owner = MemoryOwner::new(22, 1);
    let report = BackendMemoryReport {
        allocations: vec![
            kapsl_engine_api::MemoryAllocation {
                allocation_id: "host".to_string(),
                domain: BackendMemoryDomain::Host,
                class: BackendMemoryAllocationClass::RequestTransient,
                source: BackendMemoryAllocationSource::BackendManaged,
                bytes: 10,
            },
            kapsl_engine_api::MemoryAllocation {
                allocation_id: "mapped".to_string(),
                domain: BackendMemoryDomain::HostMapped {
                    provider: "cuda".to_string(),
                    device_id: Some(0),
                },
                class: BackendMemoryAllocationClass::RequestTransient,
                source: BackendMemoryAllocationSource::BackendManaged,
                bytes: 20,
            },
            kapsl_engine_api::MemoryAllocation {
                allocation_id: "provider".to_string(),
                domain: BackendMemoryDomain::Provider {
                    provider: "metal".to_string(),
                    device_id: Some(0),
                },
                class: BackendMemoryAllocationClass::RequestTransient,
                source: BackendMemoryAllocationSource::BackendManaged,
                bytes: 30,
            },
        ],
    };
    let plan = MemoryPlan::request_from_backend_report(owner, &report);
    assert_eq!(plan.claims().len(), 3);
    assert!(plan
        .claims()
        .iter()
        .all(|claim| claim.class == MemoryAllocationClass::RequestTransient));
}

#[test]
fn host_lease_releases_all_claims_atomically() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(11, 5);
    let plan = authority
        .model_load_plan(
            &[MemoryDomain::Host],
            owner,
            2 * GIB,
            GIB,
            &ExternalDeviceMemoryReport::default(),
        )
        .unwrap();
    let lease = authority.admit(&plan).unwrap();
    assert_eq!(authority.host.reserved_bytes(), 3 * GIB);
    assert_eq!(lease.claims().len(), 3);
    drop(lease);
    assert_eq!(authority.host.reserved_bytes(), 0);
}

#[test]
fn model_plan_classifies_every_domain() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(13, 2);
    let cuda = MemoryDomain::Cuda { device_id: 0 };
    let provider = MemoryDomain::Provider {
        provider: "metal".to_string(),
        device_id: Some(0),
    };
    let plan = authority
        .model_load_plan(
            &[MemoryDomain::Host, cuda.clone(), provider.clone()],
            owner,
            100,
            20,
            &ExternalDeviceMemoryReport::default(),
        )
        .unwrap();

    let classes_for = |domain: &MemoryDomain| {
        plan.claims()
            .iter()
            .filter(|claim| &claim.domain == domain)
            .map(|claim| (claim.class, claim.bytes))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        classes_for(&MemoryDomain::Host),
        vec![
            (MemoryAllocationClass::ModelSession, 100),
            (MemoryAllocationClass::TransientWorkspace, 20),
            (MemoryAllocationClass::KvCache, 0),
        ]
    );
    for domain in [&cuda, &provider] {
        assert_eq!(
            classes_for(domain),
            vec![
                (MemoryAllocationClass::PersistentWeights, 100),
                (MemoryAllocationClass::TransientWorkspace, 20),
                (MemoryAllocationClass::KvCache, 0),
            ]
        );
    }
    assert!(plan.claims().iter().all(|claim| claim.owner == owner));
}

#[test]
fn compatibility_kv_templates_require_a_backend_allocation_identity() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(13, 3);
    let mut synthetic = MemoryPlan::new();
    synthetic.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        0,
    ));
    let synthetic_lease = authority.admit(&synthetic).unwrap();
    assert!(synthetic_lease
        .backend_claim_templates_for_class(MemoryAllocationClass::KvCache)
        .is_empty());

    let mut reported = MemoryPlan::new();
    reported.push(MemoryClaim::runtime_allocation(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        "backend:kv",
        0,
    ));
    let reported_lease = authority.admit(&reported).unwrap();
    assert_eq!(
        reported_lease
            .backend_claim_templates_for_class(MemoryAllocationClass::KvCache)
            .len(),
        1
    );
}

#[test]
fn backend_rows_outside_selected_device_domains_are_ignored() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let report = BackendMemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "legacy-cuda-estimate".to_string(),
            domain: BackendMemoryDomain::Cuda { device_id: 0 },
            class: BackendMemoryAllocationClass::PersistentWeights,
            source: BackendMemoryAllocationSource::BackendManaged,
            bytes: GIB,
        }],
    };
    let plan = authority
        .model_load_plan_with_report(
            &[MemoryDomain::Host],
            MemoryOwner::new(3, 0),
            100,
            20,
            &report,
        )
        .unwrap();
    assert!(plan
        .claims()
        .iter()
        .all(|claim| !matches!(claim.domain, MemoryDomain::Cuda { .. })));
    assert_eq!(plan.claims().len(), 3);
}

#[cfg(feature = "gpu-device-pool")]
#[test]
fn a_device_the_cuda_manager_does_not_manage_keeps_no_cuda_domain() {
    let policy = |device_id, domain: MemoryDomain| {
        (
            device_id,
            MemoryDomainPolicy {
                domain,
                budget_bytes: 24 * GIB,
            },
        )
    };
    let mut device_domains: HashMap<usize, MemoryDomainPolicy> = [
        policy(0, MemoryDomain::Cuda { device_id: 0 }),
        policy(1, MemoryDomain::Cuda { device_id: 1 }),
        policy(
            2,
            MemoryDomain::Provider {
                provider: "directml".into(),
                device_id: Some(2),
            },
        ),
    ]
    .into_iter()
    .collect();
    let mut domain_budgets: HashMap<MemoryDomain, usize> = device_domains
        .values()
        .map(|p| (p.domain.clone(), p.budget_bytes))
        .collect();
    domain_budgets.insert(MemoryDomain::Host, 8 * GIB);
    // CUDA_VISIBLE_DEVICES=0: only device 0 is managed.
    drop_unmanaged_cuda_domains(&mut device_domains, &mut domain_budgets, &[0]);
    assert!(device_domains.contains_key(&0));
    assert!(
        !device_domains.contains_key(&1),
        "hidden device kept a domain"
    );
    assert!(
        device_domains.contains_key(&2),
        "non-CUDA domains are untouched"
    );
    assert!(!domain_budgets.contains_key(&MemoryDomain::Cuda { device_id: 1 }));
    assert!(domain_budgets.contains_key(&MemoryDomain::Cuda { device_id: 0 }));
    assert!(domain_budgets.contains_key(&MemoryDomain::Host));
}

#[test]
fn provider_adapter_reference_counts_stable_allocations() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let plan_for = |replica_id| {
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::external(
            MemoryDomain::Provider {
                provider: "metal".to_string(),
                device_id: Some(0),
            },
            MemoryOwner::new(4, replica_id),
            MemoryAllocationClass::PersistentWeights,
            "weights:shared",
            GIB,
        ));
        plan
    };
    let first = authority.admit(&plan_for(1)).unwrap();
    let second = authority.admit(&plan_for(2)).unwrap();
    assert_eq!(authority.providers.allocation_count(), 1);
    drop(first);
    assert_eq!(authority.providers.allocation_count(), 1);
    drop(second);
    assert_eq!(authority.providers.allocation_count(), 0);
}

#[test]
fn provider_request_allocations_are_counted_additively() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(5, 1);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::external(
        MemoryDomain::Provider {
            provider: "metal".to_string(),
            device_id: Some(0),
        },
        owner,
        MemoryAllocationClass::RequestTransient,
        "request:staging",
        100,
    ));
    let first = authority.admit(&plan).unwrap();
    let second = authority.admit(&plan).unwrap();
    assert_eq!(authority.providers.allocation_count(), 2);
    drop(first);
    assert_eq!(authority.providers.allocation_count(), 1);
    drop(second);
    assert_eq!(authority.providers.allocation_count(), 0);
}

#[test]
fn mixed_owners_in_one_cuda_domain_are_rejected() {
    let mut plan = MemoryPlan::new();
    for owner in [MemoryOwner::new(1, 0), MemoryOwner::new(1, 1)] {
        plan.push(MemoryClaim::external(
            MemoryDomain::Cuda { device_id: 0 },
            owner,
            MemoryAllocationClass::ExternallyOwned,
            format!("allocation:{}", owner.replica_id),
            1,
        ));
    }
    assert!(owner_for_device(&plan, 0)
        .unwrap_err()
        .contains("mixes multiple"));
}

#[test]
fn typed_domains_distinguish_cpu_zero_from_cuda_zero() {
    let host = MemoryDomain::for_provider("cpu", 0);
    let cuda = MemoryDomain::for_provider("tensorrt", 0);
    assert_eq!(host, MemoryDomain::Host);
    assert_eq!(cuda, MemoryDomain::Cuda { device_id: 0 });
    assert_ne!(host, cuda);
}

#[test]
fn request_transient_is_owned_and_released() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(12, 4);
    let lease = authority
        .admit(&MemoryPlan::request_transient(owner, GIB))
        .unwrap();
    assert_eq!(authority.host.reserved_bytes(), GIB);
    assert_eq!(lease.claims()[0].owner, owner);
    assert_eq!(
        lease.claims()[0].class,
        MemoryAllocationClass::RequestTransient
    );
    drop(lease);
    assert_eq!(authority.host.reserved_bytes(), 0);
}

#[test]
fn elastic_host_lease_grows_shrinks_and_updates_one_snapshot() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(44, 2);
    let mut lease = authority.admit(&MemoryPlan::new()).unwrap();
    let mut growth = MemoryPlan::new();
    growth.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        2 * GIB,
    ));
    lease.grow(&growth).unwrap();

    let snapshot = authority.snapshot();
    let row = snapshot
        .rows
        .iter()
        .find(|row| row.owner == owner && row.class == MemoryAllocationClass::KvCache)
        .unwrap();
    assert_eq!(row.planned_bytes, 2 * GIB);
    assert_eq!(row.reserved_bytes, 2 * GIB);
    assert_eq!(authority.host.reserved_bytes(), 2 * GIB);

    let mut shrink = MemoryPlan::new();
    shrink.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        GIB,
    ));
    lease.shrink(&shrink).unwrap();
    assert_eq!(authority.host.reserved_bytes(), GIB);
    assert_eq!(
        authority.snapshot().rows[0].reserved_bytes,
        GIB,
        "snapshot and host adapter must move atomically"
    );

    drop(lease);
    assert_eq!(authority.host.reserved_bytes(), 0);
    assert!(authority.snapshot().rows.is_empty());
}

#[test]
fn pressure_ratio_includes_in_flight_reservations() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(44, 3);
    let lease = authority
        .admit(&MemoryPlan::request_transient(owner, 2 * GIB))
        .unwrap();

    let snapshot = authority.snapshot();
    let expected = 2.0 / 8.0;
    assert!((snapshot.max_host_ratio().unwrap() - expected).abs() < f64::EPSILON);

    drop(lease);
    assert_eq!(authority.snapshot().max_host_ratio(), Some(0.0));
}

#[test]
fn rejected_elastic_growth_leaves_existing_capacity_unchanged() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(45, 0);
    let mut lease = authority.admit(&MemoryPlan::new()).unwrap();
    let mut admitted = MemoryPlan::new();
    admitted.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        4 * GIB,
    ));
    lease.grow(&admitted).unwrap();

    let mut over_budget = MemoryPlan::new();
    over_budget.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        1,
    ));
    assert!(lease.grow(&over_budget).is_err());
    assert_eq!(authority.host.reserved_bytes(), 4 * GIB);
    let row = authority
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner == owner)
        .unwrap();
    assert_eq!(row.reserved_bytes, 4 * GIB);
}

#[test]
fn observed_snapshot_pressure_is_an_admission_gate() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    authority.observe_process_memory(8 * GIB);
    let owner = MemoryOwner::new(45, 1);
    let mut lease = authority.admit(&MemoryPlan::new()).unwrap();
    let mut growth = MemoryPlan::new();
    growth.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        1,
    ));

    let error = lease.grow(&growth).unwrap_err();
    assert!(error.contains("available=0"));
    assert_eq!(authority.host.reserved_bytes(), 0);
}

#[test]
fn reconcile_releases_capacity_and_rejected_regrowth_is_atomic() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(46, 3);
    let mut lease = authority.admit(&MemoryPlan::new()).unwrap();
    let mut initial = MemoryPlan::new();
    initial.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        3 * GIB,
    ));
    lease.grow(&initial).unwrap();
    lease.mark_committed();

    let report = |bytes| BackendMemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "host-kv".to_string(),
            domain: BackendMemoryDomain::Host,
            class: BackendMemoryAllocationClass::KvCache,
            source: BackendMemoryAllocationSource::BackendManaged,
            bytes,
        }],
    };
    lease.reconcile(&report(GIB)).unwrap();
    assert_eq!(authority.host.reserved_bytes(), GIB);
    let row = authority.snapshot().rows.into_iter().next().unwrap();
    assert_eq!(row.planned_bytes, GIB);
    assert_eq!(row.reserved_bytes, GIB);
    assert_eq!(row.committed_bytes, GIB);
    assert_eq!(row.observed_bytes, GIB);

    assert!(lease.reconcile(&report(5 * GIB)).is_err());
    assert_eq!(authority.host.reserved_bytes(), GIB);
    let row = authority.snapshot().rows.into_iter().next().unwrap();
    assert_eq!(row.reserved_bytes, GIB);
    assert_eq!(row.committed_bytes, GIB);
    assert_eq!(
        row.observed_bytes,
        5 * GIB,
        "a rejected reservation must still publish the physical overage"
    );
}

#[test]
fn empty_backend_report_preserves_admitted_fallback_rows() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(46, 4);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::ModelSession,
        GIB,
    ));
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::TransientWorkspace,
        MIB,
    ));
    let mut lease = authority.admit(&plan).unwrap();
    lease.mark_committed();
    let before = authority.snapshot().rows;

    lease
        .record_loaded_report(&BackendMemoryReport::default())
        .unwrap();
    lease.reconcile(&BackendMemoryReport::default()).unwrap();

    let rows = authority.snapshot().rows;
    assert_eq!(rows.len(), 2);
    assert_eq!(
        rows.iter().map(|row| row.planned_bytes).sum::<usize>(),
        GIB + MIB
    );
    assert_eq!(rows, before);
}

#[test]
fn runtime_overhead_is_attributed_without_changing_any_domain() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(46, 7);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        GIB,
    ));
    let mut lease = authority.admit(&plan).unwrap();
    lease.mark_committed();
    let host_before = authority.snapshot().domain(&MemoryDomain::Host).cloned();

    authority.record_runtime_overhead(0, 360 * MIB);

    let snapshot = authority.snapshot();
    let cuda0 = MemoryDomain::Cuda { device_id: 0 };
    let row = snapshot
        .rows
        .iter()
        .find(|row| row.owner.is_runtime())
        .expect("runtime overhead row");
    assert_eq!(row.domain, cuda0);
    assert_eq!(row.class, MemoryAllocationClass::RuntimeOverhead);
    assert_eq!(row.owner.runtime_device(), Some(0));
    assert_eq!(row.observed_bytes, 360 * MIB);
    assert_eq!(
        (row.planned_bytes, row.reserved_bytes, row.committed_bytes),
        (0, 0, 0),
        "attribution only: nothing is planned, reserved, or committed"
    );
    // Never confusable with a model or an external-KV participant.
    assert!(!row.owner.is_external_kv());
    assert!(row.owner.model_id >= MemoryOwner::RUNTIME_BASE);
    assert!(row.owner.model_id < MemoryOwner::EXTERNAL_KV_BASE);
    assert_eq!(
        snapshot
            .rows
            .iter()
            .filter(|row| !row.owner.is_runtime())
            .count(),
        1,
        "the model lease row is untouched"
    );
    // No admission-visible change to any pre-existing domain.
    assert_eq!(snapshot.domain(&MemoryDomain::Host).cloned(), host_before);

    // Zero clears it again.
    authority.record_runtime_overhead(0, 0);
    assert!(authority
        .snapshot()
        .rows
        .iter()
        .all(|row| !row.owner.is_runtime()));
    drop(lease);
}

#[test]
fn runtime_overhead_row_leaves_availability_unchanged_without_an_nvml_sample() {
    // No NVML sample is ever recorded here, so the domain's observed value
    // falls back to the sum of its attributed rows. The runtime row must not
    // be part of that sum, or an attribution-only row would shrink
    // `available` by the process overhead.
    let cuda0 = MemoryDomain::Cuda { device_id: 0 };
    let authority = authority_with_provider_budget(cuda0.clone(), 4 * GIB);
    let whole_budget = {
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::runtime(
            cuda0.clone(),
            MemoryOwner::new(1, 0),
            MemoryAllocationClass::PersistentWeights,
            4 * GIB,
        ));
        plan
    };
    let domain = |authority: &MemoryAuthority| {
        authority
            .snapshot()
            .domain(&MemoryDomain::Cuda { device_id: 0 })
            .cloned()
            .expect("cuda:0 domain")
    };
    let preflight = |authority: &MemoryAuthority| {
        let _operation = authority.operations.lock();
        authority.preflight_growth_locked(&whole_budget)
    };

    let before = domain(&authority);
    assert_eq!(before.available_bytes, 4 * GIB);
    assert_eq!(before.observed_bytes, 0);
    preflight(&authority).expect("the whole budget is requestable before the row");

    authority.record_runtime_overhead(0, 360 * MIB);

    let after = domain(&authority);
    assert_eq!(after, before, "the row must not change any domain figure");
    assert_eq!(after.available_bytes, 4 * GIB);
    assert_eq!(after.observed_bytes, 0);
    preflight(&authority).expect("the whole budget is still requestable after the row");

    // Still attributed: the row is visible and carries its bytes.
    let snapshot = authority.snapshot();
    let row = snapshot
        .rows
        .iter()
        .find(|row| row.owner.is_runtime())
        .expect("runtime overhead row");
    assert_eq!(row.observed_bytes, 360 * MIB);
}

#[test]
fn runtime_owners_are_per_device_and_never_alias_models() {
    let zero = MemoryOwner::runtime(0);
    let one = MemoryOwner::runtime(1);
    assert_ne!(zero, one);
    assert_eq!(zero.runtime_device(), Some(0));
    assert_eq!(one.runtime_device(), Some(1));
    assert_eq!(MemoryOwner::new(0, 0).runtime_device(), None);
    assert!(!MemoryOwner::new(0, 0).is_runtime());
    assert_eq!(zero.to_string(), "runtime (device 0)");
    assert!(!MemoryOwner::external_kv(0).unwrap().is_runtime());
}

#[test]
fn partial_loaded_report_keeps_unreported_scratch_row() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(46, 6);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        2 * GIB,
    ));
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::TransientWorkspace,
        512 * MIB,
    ));
    let mut lease = authority.admit(&plan).unwrap();
    lease.mark_committed();

    // The load path records the first backend report and then reconciles
    // it; scratch is absent from both.
    let report = BackendMemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "host-kv".to_string(),
            domain: BackendMemoryDomain::Host,
            class: BackendMemoryAllocationClass::KvCache,
            source: BackendMemoryAllocationSource::BackendManaged,
            bytes: GIB,
        }],
    };
    lease.record_loaded_report(&report).unwrap();
    let scratch_after_record = authority
        .snapshot()
        .rows
        .iter()
        .find(|row| row.class == MemoryAllocationClass::TransientWorkspace)
        .map(|row| row.reserved_bytes);
    assert_eq!(scratch_after_record, Some(512 * MIB));
    lease.reconcile(&report).unwrap();

    let rows = authority.snapshot().rows;
    let reserved = |class| {
        rows.iter()
            .find(|row| row.class == class)
            .map(|row| row.reserved_bytes)
    };
    assert_eq!(reserved(MemoryAllocationClass::KvCache), Some(GIB));
    assert_eq!(
        reserved(MemoryAllocationClass::TransientWorkspace),
        Some(512 * MIB)
    );
}

#[test]
fn partial_backend_report_keeps_unreported_rows_and_shrinks_reported_ones() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(46, 5);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        2 * GIB,
    ));
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::TransientWorkspace,
        512 * MIB,
    ));
    let mut lease = authority.admit(&plan).unwrap();
    lease.mark_committed();

    // The backend reports only its KV row; it says nothing about the
    // transient workspace admitted for the load.
    lease
        .reconcile(&BackendMemoryReport {
            allocations: vec![kapsl_engine_api::MemoryAllocation {
                allocation_id: "host-kv".to_string(),
                domain: BackendMemoryDomain::Host,
                class: BackendMemoryAllocationClass::KvCache,
                source: BackendMemoryAllocationSource::BackendManaged,
                bytes: GIB,
            }],
        })
        .unwrap();

    let rows = authority.snapshot().rows;
    let row = |class: MemoryAllocationClass| {
        rows.iter()
            .find(|row| row.class == class)
            .unwrap_or_else(|| panic!("missing {class} row"))
    };
    let kv = row(MemoryAllocationClass::KvCache);
    assert_eq!(kv.reserved_bytes, GIB, "a reported row still shrinks");
    assert_eq!(kv.observed_bytes, GIB);
    let scratch = row(MemoryAllocationClass::TransientWorkspace);
    assert_eq!(
        scratch.reserved_bytes,
        512 * MIB,
        "an unreported row keeps its admitted bytes until unload"
    );
    assert_eq!(scratch.committed_bytes, 512 * MIB);
    assert_eq!(authority.host.reserved_bytes(), GIB + 512 * MIB);
}

#[test]
fn preadmitted_swap_transfers_to_the_persistent_lease_without_a_gap() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(47, 0);
    let plan = |bytes| {
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::runtime(
            MemoryDomain::Host,
            owner,
            MemoryAllocationClass::ModelSession,
            bytes,
        ));
        plan
    };
    let mut persistent = authority.admit(&plan(GIB)).unwrap();
    persistent.mark_committed();
    let mut target = authority.admit(&plan(2 * GIB)).unwrap();
    assert_eq!(authority.host.reserved_bytes(), 3 * GIB);

    let report = BackendMemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "target-session".to_string(),
            domain: BackendMemoryDomain::Host,
            class: BackendMemoryAllocationClass::ModelSession,
            source: BackendMemoryAllocationSource::BackendManaged,
            bytes: 2 * GIB,
        }],
    };
    let target_planned = target.planned.clone();
    {
        let _operation = authority.operations.lock();
        target.release_locked().unwrap();
        persistent
            .reconcile_pre_admitted_locked(&report, target_planned)
            .unwrap();
    }

    assert_eq!(authority.host.reserved_bytes(), 2 * GIB);
    let row = authority.snapshot().rows.into_iter().next().unwrap();
    assert_eq!(row.planned_bytes, 2 * GIB);
    assert_eq!(row.reserved_bytes, 2 * GIB);
    assert_eq!(row.committed_bytes, 2 * GIB);
    assert_eq!(row.observed_bytes, 2 * GIB);
    drop((target, persistent));
    assert_eq!(authority.host.reserved_bytes(), 0);
}

#[test]
fn reconcile_migrates_authority_before_releasing_the_source() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(48, 2);
    let mut lease = authority
        .admit(&MemoryPlan {
            claims: vec![MemoryClaim::runtime(
                MemoryDomain::Host,
                owner,
                MemoryAllocationClass::KvCache,
                GIB,
            )],
        })
        .unwrap();
    lease.mark_committed();
    let pinned = MemoryDomain::HostPinned {
        provider: "cuda".to_string(),
        device_id: Some(0),
    };
    lease
        .reconcile(&BackendMemoryReport {
            allocations: vec![kapsl_engine_api::MemoryAllocation {
                allocation_id: "migrated-host-kv".to_string(),
                domain: BackendMemoryDomain::HostPinned {
                    provider: "cuda".to_string(),
                    device_id: Some(0),
                },
                class: BackendMemoryAllocationClass::KvCache,
                source: BackendMemoryAllocationSource::BackendManaged,
                bytes: GIB,
            }],
        })
        .unwrap();

    assert_eq!(authority.host.reserved_bytes(), GIB);
    let snapshot = authority.snapshot();
    assert!(snapshot
        .rows
        .iter()
        .any(|row| row.domain == pinned && row.reserved_bytes == GIB));
    assert!(lease.claims().iter().any(|claim| {
        claim.domain == pinned
            && matches!(claim.source, MemoryClaimSource::External { .. })
            && claim.bytes == GIB
    }));
}

#[test]
fn model_plan_requires_an_explicit_domain() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let error = authority
        .model_load_plan(
            &[],
            MemoryOwner::new(1, 0),
            1,
            1,
            &ExternalDeviceMemoryReport::default(),
        )
        .unwrap_err();
    assert!(error.contains("no target domains"));
}

/// What `OnnxBackend::actual_memory` reports after load: the host session
/// and host workspace rows, measured.
fn onnx_host_report(session: usize, workspace: usize) -> BackendMemoryReport {
    let row = |id: &str, class, bytes| kapsl_engine_api::MemoryAllocation {
        allocation_id: id.to_string(),
        domain: BackendMemoryDomain::Host,
        class,
        source: BackendMemoryAllocationSource::BackendManaged,
        bytes,
    };
    BackendMemoryReport {
        allocations: vec![
            row(
                "onnx-session:0:1:host-session",
                BackendMemoryAllocationClass::ModelSession,
                session,
            ),
            row(
                "onnx-session:0:1:workspace",
                BackendMemoryAllocationClass::TransientWorkspace,
                workspace,
            ),
            // Present so a provider-domain weights estimate migrates here.
            row(
                "onnx-session:0:1",
                BackendMemoryAllocationClass::PersistentWeights,
                0,
            ),
        ],
    }
}

fn reserved_of(
    authority: &MemoryAuthority,
    owner: MemoryOwner,
    domain: &MemoryDomain,
    class: MemoryAllocationClass,
) -> usize {
    authority
        .snapshot()
        .rows
        .iter()
        .filter(|row| row.owner == owner && &row.domain == domain && row.class == class)
        .map(|row| row.reserved_bytes)
        .sum()
}

/// Every row's reservation is accounted for in the host domain, and the
/// domain holds nothing else: the ledger closes.
fn assert_host_ledger_closed(authority: &MemoryAuthority) {
    let snapshot = authority.snapshot();
    let rows: usize = snapshot
        .rows
        .iter()
        .filter(|row| row.domain == MemoryDomain::Host)
        .map(|row| row.reserved_bytes)
        .sum();
    assert_eq!(
        rows,
        authority.host.reserved_bytes(),
        "host ledger is not closed"
    );
}

/// The device budget as the load path drives it: reserve both rows at the
/// peak plan, then reconcile with the report `held_report` hands the ledger.
/// ResNet-50, 4 sessions (run 8): the plan puts 410,306,372 B in the
/// weights row and 1,610,612,736 B in the workspace row.
struct ArenaLedger {
    ledger: device_budget::DeviceBudgetLedger,
    hold: Option<ArenaHold>,
}

const ARENA_WEIGHTS_ID: &str = "onnx-session:60:0";
const ARENA_WORKSPACE_ID: &str = "onnx-session:60:0:workspace";
const ARENA_PLAN_WEIGHTS: usize = 410_306_372;
const ARENA_PLAN_WORKSPACE: usize = 1_610_612_736;
const ARENA_PLAN_TOTAL: usize = 2_020_919_108;

impl ArenaLedger {
    fn new(budget: usize, held: bool) -> Self {
        Self::with_plan(budget, ARENA_PLAN_WEIGHTS, ARENA_PLAN_WORKSPACE, held)
    }

    fn with_plan(budget: usize, weights: usize, workspace: usize, held: bool) -> Self {
        let owner = MemoryOwner::new(60, 0);
        let mut ledger = device_budget::DeviceBudgetLedger::default();
        ledger.insert_device(0, budget, 0).unwrap();
        let rows = [
            (
                ARENA_WEIGHTS_ID,
                weights,
                MemoryAllocationClass::PersistentWeights,
            ),
            (
                ARENA_WORKSPACE_ID,
                workspace,
                MemoryAllocationClass::TransientWorkspace,
            ),
        ];
        for (id, bytes, class) in rows {
            ledger.reserve_external(0, id, bytes, owner, class).unwrap();
        }
        let hold = held.then(|| {
            let claims: Vec<_> = rows
                .iter()
                .map(|(id, bytes, class)| MemoryClaim {
                    domain: MemoryDomain::Cuda { device_id: 0 },
                    owner,
                    class: *class,
                    bytes: *bytes,
                    source: MemoryClaimSource::External {
                        allocation_id: id.to_string(),
                    },
                })
                .collect();
            ArenaHold::from_plan(&claims).unwrap()
        });
        Self { ledger, hold }
    }

    /// One sample: the backend's measured weights and workspace rows.
    fn report(&mut self, weights: usize, workspace: usize) {
        let row = |id: &str, class, bytes| kapsl_engine_api::MemoryAllocation {
            allocation_id: id.to_string(),
            domain: BackendMemoryDomain::Cuda { device_id: 0 },
            class,
            source: BackendMemoryAllocationSource::BackendManaged,
            bytes,
        };
        let report = BackendMemoryReport {
            allocations: vec![
                row(
                    ARENA_WEIGHTS_ID,
                    BackendMemoryAllocationClass::PersistentWeights,
                    weights,
                ),
                row(
                    ARENA_WORKSPACE_ID,
                    BackendMemoryAllocationClass::TransientWorkspace,
                    workspace,
                ),
            ],
        };
        let held = held_report(&mut self.hold, &report);
        for external in external_cuda_report_from_backend(&held).allocations {
            self.ledger
                .reconcile_external(0, &external.allocation_id, external.bytes)
                .unwrap();
        }
    }

    /// Bytes the first model holds against the device budget.
    fn reserved(&self) -> usize {
        self.ledger.external_bytes(0, ARENA_WEIGHTS_ID)
            + self.ledger.external_bytes(0, ARENA_WORKSPACE_ID)
    }

    fn release(&mut self) {
        for id in [ARENA_WEIGHTS_ID, ARENA_WORKSPACE_ID] {
            self.ledger.release_external(0, id, MemoryOwner::new(60, 0));
        }
    }

    fn second_model_admitted(&mut self, bytes: usize) -> bool {
        self.ledger
            .reserve_external(
                0,
                "model-b",
                bytes,
                MemoryOwner::new(61, 0),
                MemoryAllocationClass::TransientWorkspace,
            )
            .is_ok()
    }
}

// Run 8 measurements for the same model.
const IDLE: (usize, usize) = (559_939_584, 67_108_864);
const BUSY: (usize, usize) = (1_094_713_344, 671_088_640);
const _: () = assert!(BUSY.0 + BUSY.1 < ARENA_PLAN_TOTAL);

#[test]
fn the_first_models_claim_is_the_plan_total_at_idle_and_busy_not_the_per_row_sum() {
    let mut held = ArenaLedger::new(4_000_000_000, true);
    for (weights, workspace) in [IDLE, BUSY, IDLE, BUSY] {
        held.report(weights, workspace);
        assert_eq!(
            held.reserved(),
            ARENA_PLAN_TOTAL,
            "the plan total, not 2,705,326,080"
        );
    }
    // The measured bytes are below the plan: only the reservation is held.
    // Rows follow the report; the shortfall sits on the workspace row.
    assert_eq!(held.ledger.external_bytes(0, ARENA_WEIGHTS_ID), BUSY.0);
    assert_eq!(
        held.ledger.external_bytes(0, ARENA_WORKSPACE_ID),
        ARENA_PLAN_TOTAL - BUSY.0
    );
}

#[test]
fn a_second_model_is_not_admitted_against_memory_the_first_reclaims_under_load() {
    // 3,400 MB budget; B needs 1,500 MB. Beside A at its measured size it
    // fits (3,400 - 627 = 2,773 MB free at idle); beside A at its plan it
    // does not (3,400 - 2,021 = 1,379 MB).
    let (budget, b) = (3_400_000_000, 1_500_000_000);

    // Held (the policy): B stays out through idle, busy and idle again.
    let mut held = ArenaLedger::new(budget, true);
    held.report(IDLE.0, IDLE.1);
    assert!(
        !held.second_model_admitted(b),
        "idle A still claims its plan"
    );
    held.report(BUSY.0, BUSY.1);
    assert!(!held.second_model_admitted(b), "busy A");
    held.report(IDLE.0, IDLE.1);
    assert!(
        !held.second_model_admitted(b),
        "idle again: the claim did not shrink back"
    );
    // Unload A and B fits.
    held.release();
    assert!(held.second_model_admitted(b), "A's claim ends with A");

    // Without the hold (what run 7 did) B is admitted at idle: the defect.
    let mut unheld = ArenaLedger::new(budget, false);
    unheld.report(IDLE.0, IDLE.1);
    assert!(unheld.second_model_admitted(b), "reconciling down admits B");
}

// ---- run 9, check e: YOLOX on ORT's own arena beside a Qwen GGUF, through the lease ----
//
// Run 9 logged, at admission, `global_used=4,334,943,512` (the pool 1,669,332,992 B, Qwen
// 1,040,187,392 B and YOLOX's plan 1,625,423,128 B), and after the first continuous reconcile
// `global_used=5,863,897,648`: YOLOX charged 3,154,377,264 B, its plan plus 1,528,954,136 B, which is
// exactly the hold's shortfall. Under the tight 3,498,049,536 B budget the same reconcile was
// refused ("continuous reconciliation rejected ... external_planned=1528954136").
#[cfg(feature = "gpu-device-pool")]
mod yolox_beside_qwen {
    use super::*;
    use crate::runtime::memory::device::{DeviceMemoryLease, DeviceMemoryManager};
    use crate::runtime::memory::MemoryLease;

    const WEIGHTS_ID: &str = "onnx-session:0:1";
    const WORKSPACE_ID: &str = "onnx-session:0:1:workspace";
    // 4 sessions of the 3,702,598 B model: 4 x model and 4 x max(0.9 x model, 384 MiB).
    const PLAN_WEIGHTS: usize = 14_810_392;
    const PLAN_WORKSPACE: usize = 1_610_612_736;
    const PLAN_TOTAL: usize = PLAN_WEIGHTS + PLAN_WORKSPACE; // 1,625,423,128
                                                             // What ORT really held (run 9 `after` snapshot): committed 96,468,992 B.
    const REAL_WEIGHTS: usize = 29_360_128;
    const REAL_WORKSPACE: usize = 67_108_864;
    // Qwen's ledger rows (run 9): 1,038,077,440 B lease plus the 2,109,952 B residual.
    const QWEN: usize = 1_040_187_392;

    struct Case {
        manager: Arc<DeviceMemoryManager>,
        lease: MemoryLease,
        report: BackendMemoryReport,
        budget: usize,
        pool: usize,
    }

    fn cuda0() -> MemoryDomain {
        MemoryDomain::Cuda { device_id: 0 }
    }

    fn backend_row(
        id: &str,
        class: BackendMemoryAllocationClass,
        bytes: usize,
    ) -> kapsl_engine_api::MemoryAllocation {
        kapsl_engine_api::MemoryAllocation {
            allocation_id: id.to_string(),
            domain: BackendMemoryDomain::Cuda { device_id: 0 },
            class,
            source: BackendMemoryAllocationSource::BackendManaged,
            bytes,
        }
    }

    /// The state after a load: the ledger carries Qwen and YOLOX at the held report
    /// (what `MemoryAdmission::reconcile` does at load), the lease's own claims sit at the
    /// rows the backend reported, and the hold knows the peak plan.
    fn loaded(budget: usize, pool: usize) -> Case {
        let owner = MemoryOwner::new(1, 0);
        let manager = DeviceMemoryManager::for_ledger_tests(0, budget, pool);
        manager
            .reserve_for_tests(
                0,
                "qwen",
                QWEN,
                MemoryOwner::new(0, 0),
                MemoryAllocationClass::PersistentWeights,
            )
            .unwrap();
        manager.reconcile_for_tests(0, "qwen", QWEN).unwrap();
        let plan_claims: Vec<MemoryClaim> = [
            (
                WEIGHTS_ID,
                PLAN_WEIGHTS,
                MemoryAllocationClass::PersistentWeights,
            ),
            (
                WORKSPACE_ID,
                PLAN_WORKSPACE,
                MemoryAllocationClass::TransientWorkspace,
            ),
        ]
        .into_iter()
        .map(|(id, bytes, class)| MemoryClaim {
            domain: cuda0(),
            owner,
            class,
            bytes,
            source: MemoryClaimSource::External {
                allocation_id: id.to_string(),
            },
        })
        .collect();
        for claim in &plan_claims {
            let MemoryClaimSource::External { allocation_id } = &claim.source else {
                unreachable!()
            };
            manager
                .reserve_for_tests(0, allocation_id, claim.bytes, owner, claim.class)
                .unwrap();
        }
        let mut hold = Some(ArenaHold::from_plan(&plan_claims).unwrap());
        let report = BackendMemoryReport {
            allocations: vec![
                backend_row(
                    WEIGHTS_ID,
                    BackendMemoryAllocationClass::PersistentWeights,
                    REAL_WEIGHTS,
                ),
                backend_row(
                    WORKSPACE_ID,
                    BackendMemoryAllocationClass::TransientWorkspace,
                    REAL_WORKSPACE,
                ),
            ],
        };
        // Admission-time reconcile: the ledger follows the held report.
        let held = held_report(&mut hold, &report);
        for allocation in external_cuda_report_from_backend(&held).allocations {
            manager
                .reconcile_for_tests(0, &allocation.allocation_id, allocation.bytes)
                .unwrap();
        }
        let authority = Arc::new(MemoryAuthority {
            host: HostMemoryManager::new(&cpu_device_info()),
            cuda: Some(Arc::clone(&manager)),
            providers: Arc::new(ProviderMemoryLedger::with_budgets(HashMap::new())),
            operations: Mutex::new(()),
            accounting: Mutex::new(AuthorityAccounting::default()),
            next_lease_id: AtomicU64::new(1),
            device_domains: HashMap::new(),
            domain_budgets: HashMap::from([(cuda0(), budget)]),
            live_ceiling: Mutex::new(HashMap::new()),
        });
        // The lease's claims are the rows the backend reported at commit.
        let actual_claims = MemoryPlan::from_backend_report(owner, &report)
            .claims()
            .to_vec();
        let mut lease = MemoryLease::new(authority, actual_claims);
        lease.cuda = vec![DeviceMemoryLease::for_ledger_tests(
            &manager,
            0,
            owner,
            &[WEIGHTS_ID, WORKSPACE_ID],
        )];
        lease.arena_hold = hold;
        lease.mark_committed();
        Case {
            manager,
            lease,
            report,
            budget,
            pool,
        }
    }

    fn lease_cuda_rows(lease: &MemoryLease) -> usize {
        lease
            .claims()
            .iter()
            .filter(|claim| claim.domain == cuda0())
            .map(|claim| claim.bytes)
            .sum()
    }

    #[test]
    fn the_device_ledger_carries_the_held_claim_once_after_a_continuous_reconcile() {
        // Unconstrained run 9: a 22.4 GB budget, the auto pool at 1,592 MiB.
        let mut case = loaded(22_440_339_047, 1_669_332_992);
        let at_admission = case.manager.ledger_used_for_tests(0);
        assert_eq!(at_admission, case.pool + QWEN + PLAN_TOTAL);
        assert_eq!(at_admission, 4_334_943_512, "the run 9 log at admission");

        case.lease
            .reconcile(&case.report)
            .expect("the reconcile fits");

        assert_eq!(
            case.manager.ledger_used_for_tests(0),
            case.pool + QWEN + PLAN_TOTAL,
            "the ledger charges YOLOX's held claim once (run 9: 5,863,897,648 B, +1,528,954,136)"
        );
        assert_eq!(
            case.manager.ledger_available_bytes(0),
            Some(case.budget - case.pool - QWEN - PLAN_TOTAL)
        );
        assert_eq!(
            lease_cuda_rows(&case.lease),
            PLAN_TOTAL,
            "the authority's row follows the held report"
        );
    }

    #[test]
    fn a_continuous_reconcile_does_not_fail_when_the_held_claim_fits() {
        // Tight run 9: a 3,498,049,536 B budget, the pool at 512 MiB. The held claim was
        // already in the ledger, so reconciling it again must not ask for more room.
        let mut case = loaded(3_498_049_536, 536_870_912);
        assert_eq!(
            case.manager.ledger_available_bytes(0),
            Some(295_568_104),
            "the run 9 log after YOLOX's admission"
        );
        case.lease.reconcile(&case.report).unwrap_or_else(|error| {
            panic!("run 9 logged: continuous reconciliation rejected: {error}")
        });
        assert_eq!(case.manager.ledger_available_bytes(0), Some(295_568_104));
        assert_eq!(lease_cuda_rows(&case.lease), PLAN_TOTAL);
    }

    #[test]
    fn what_available_bytes_reports_is_what_the_ledger_admits() {
        // The reported figure and admission read the same ledger: a claim of exactly the
        // reported room is admitted, one byte more is refused, after the reconcile.
        for (budget, pool) in [
            (22_440_339_047, 1_669_332_992),
            (3_498_049_536, 536_870_912),
        ] {
            let mut case = loaded(budget, pool);
            case.lease.reconcile(&case.report).unwrap();
            let reported = case.manager.ledger_available_bytes(0).unwrap();
            let claim = |bytes| MemoryClaim {
                domain: cuda0(),
                owner: MemoryOwner::new(2, 0),
                class: MemoryAllocationClass::TransientWorkspace,
                bytes,
                source: MemoryClaimSource::External {
                    allocation_id: "second-model".to_string(),
                },
            };
            assert!(
                case.manager.admit_transient(&claim(reported + 1)).is_err(),
                "one byte over the reported room is refused (budget {budget})"
            );
            let lease = case.manager.admit_transient(&claim(reported));
            assert!(
                lease.is_ok(),
                "exactly the reported room is admitted (budget {budget})"
            );
        }
    }

    #[test]
    fn a_growing_report_is_charged_for_the_growth_only() {
        // The arena outgrowing the plan (the high-water mark above it) raises the held
        // claim by the growth, and the ledger by the same bytes, once.
        let mut case = loaded(22_440_339_047, 1_669_332_992);
        case.lease.reconcile(&case.report).unwrap();
        let before = case.manager.ledger_used_for_tests(0);
        let busy = BackendMemoryReport {
            allocations: vec![
                backend_row(
                    WEIGHTS_ID,
                    BackendMemoryAllocationClass::PersistentWeights,
                    PLAN_WEIGHTS,
                ),
                backend_row(
                    WORKSPACE_ID,
                    BackendMemoryAllocationClass::TransientWorkspace,
                    PLAN_WORKSPACE + 100 * 1024 * 1024,
                ),
            ],
        };
        case.lease.reconcile(&busy).unwrap();
        assert_eq!(
            case.manager.ledger_used_for_tests(0),
            before + 100 * 1024 * 1024
        );
        assert_eq!(lease_cuda_rows(&case.lease), PLAN_TOTAL + 100 * 1024 * 1024);
    }
}

// ---- run 9b, check o: a running model's request on a device with no physical pool ----
//
// With `KAPSL_GPU_DEVICE_POOL_DISABLED=1` (what check o set for its engine, and what every isolated
// worker runs with) the device manager keeps its ledger but materialises no pool. A request grows the
// lease by a runtime-managed KV claim; the pool-quota check used to treat "no pool" as an error, so the
// running Qwen answered HTTP 429 "runtime-managed CUDA claim for model 0 replica 0 targets device 0
// without a physical pool". Nothing in that path reads the sampling state.
#[cfg(feature = "gpu-device-pool")]
mod request_without_a_pool {
    use super::*;
    use crate::runtime::memory::device::{DeviceMemoryLease, DeviceMemoryManager};
    use crate::runtime::memory::MemoryLease;

    const WEIGHTS: usize = 491_400_032;
    const KV: usize = 16 * 1024 * 1024;

    fn running_qwen(budget: usize) -> (Arc<DeviceMemoryManager>, MemoryLease) {
        let owner = MemoryOwner::new(0, 0);
        let manager = DeviceMemoryManager::for_ledger_tests(0, budget, 0);
        manager
            .reserve_for_tests(
                0,
                "gguf:0:weights",
                WEIGHTS,
                owner,
                MemoryAllocationClass::PersistentWeights,
            )
            .unwrap();
        let authority = Arc::new(MemoryAuthority {
            host: HostMemoryManager::new(&cpu_device_info()),
            cuda: Some(Arc::clone(&manager)),
            providers: Arc::new(ProviderMemoryLedger::with_budgets(HashMap::new())),
            operations: Mutex::new(()),
            accounting: Mutex::new(AuthorityAccounting::default()),
            next_lease_id: AtomicU64::new(1),
            device_domains: HashMap::new(),
            domain_budgets: HashMap::from([(cuda0(), budget)]),
            live_ceiling: Mutex::new(HashMap::new()),
        });
        let mut lease = MemoryLease::new(
            authority,
            vec![MemoryClaim {
                domain: cuda0(),
                owner,
                class: MemoryAllocationClass::PersistentWeights,
                bytes: WEIGHTS,
                source: MemoryClaimSource::External {
                    allocation_id: "gguf:0:weights".to_string(),
                },
            }],
        );
        lease.cuda = vec![DeviceMemoryLease::for_ledger_tests(
            &manager,
            0,
            owner,
            &["gguf:0:weights"],
        )];
        lease.mark_committed();
        (manager, lease)
    }

    fn request_plan() -> MemoryPlan {
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::runtime(
            cuda0(),
            MemoryOwner::new(0, 0),
            MemoryAllocationClass::KvCache,
            KV,
        ));
        plan
    }

    #[test]
    fn a_running_model_serves_a_request_when_the_device_has_no_pool() {
        let (_manager, mut lease) = running_qwen(4 * GIB);
        lease
            .grow(&request_plan())
            .unwrap_or_else(|error| panic!("run 9b logged HTTP 429: {error}"));
    }

    #[test]
    fn a_running_model_keeps_serving_while_cuda_sampling_has_failed() {
        let (_manager, mut lease) = running_qwen(4 * GIB);
        // Armed 400 s ago, never a successful sample: failed, as in check o after +300 s.
        set_sampling_ages(&lease.authority, Some(400), None);
        assert_eq!(lease.authority.cuda_sampling_state().as_str(), "failed");
        lease
            .grow(&request_plan())
            .unwrap_or_else(|error| panic!("run 9b logged HTTP 429: {error}"));
        // New loads are still refused in that state: only running models are exempt.
        assert!(lease
            .authority
            .check_cuda_load_sampling(&request_plan())
            .is_err());
    }

    #[test]
    fn a_request_beyond_the_domain_budget_is_still_refused_without_a_pool() {
        // The pool quota is gone, the authority's own budget is not: the 429 is replaced by the
        // limit that applies, not by unbounded growth.
        let (_manager, mut lease) = running_qwen(WEIGHTS + KV / 2);
        let error = lease
            .grow(&request_plan())
            .expect_err("16 MiB does not fit in 8 MiB of room");
        assert!(!error.contains("without a physical pool"), "{error}");
    }

    #[test]
    fn a_device_the_manager_does_not_account_is_still_an_error() {
        let (_manager, mut lease) = running_qwen(4 * GIB);
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::runtime(
            MemoryDomain::Cuda { device_id: 7 },
            MemoryOwner::new(0, 0),
            MemoryAllocationClass::KvCache,
            KV,
        ));
        assert!(lease.grow(&plan).is_err());
    }
}

#[test]
fn available_bytes_never_advertises_room_the_hold_keeps_back() {
    // `grantable_bytes` takes the stricter of the authority's figure and the
    // ledger's. The ledger charges the held claim (the plan total), so even if the
    // authority's figure followed the arena down to its idle size, what is
    // reported is the room beside the held claim, which is what admission
    // would grant a second model.
    let budget = 3_400_000_000;
    let mut held = ArenaLedger::new(budget, true);
    for (weights, workspace) in [IDLE, BUSY, IDLE] {
        held.report(weights, workspace);
        let ledger_available = held.ledger.snapshot(0).map(|s| s.available_bytes());
        assert_eq!(ledger_available, Some(budget - ARENA_PLAN_TOTAL));
        let authority_at_idle_size = budget - (IDLE.0 + IDLE.1);
        assert_eq!(
            stricter_available(authority_at_idle_size, ledger_available),
            budget - ARENA_PLAN_TOTAL
        );
    }
}

#[test]
fn the_hold_does_not_refuse_a_model_that_fits_beside_the_plan_total() {
    // 1,300 MB fits in the 1,379 MB left beside A's plan total. Per-row
    // flooring (run 8) held A at 2,705 MB busy and left only 695 MB.
    let mut held = ArenaLedger::new(3_400_000_000, true);
    held.report(BUSY.0, BUSY.1);
    assert!(held.second_model_admitted(1_300_000_000));
}

#[test]
fn a_high_water_total_above_the_plan_is_what_the_second_model_must_clear() {
    // The arena outgrows its 1,000 MB plan (1,400 MB) and later falls back
    // to 300 MB: the claim stays at 1,400 MB.
    let mut held = ArenaLedger::with_plan(2000 * MIB, 200 * MIB, 800 * MIB, true);
    held.report(100 * MIB, 200 * MIB);
    assert_eq!(held.reserved(), 1000 * MIB);
    held.report(900 * MIB, 500 * MIB);
    assert_eq!(held.reserved(), 1400 * MIB);
    held.report(100 * MIB, 200 * MIB);
    assert_eq!(held.reserved(), 1400 * MIB);
    assert!(
        !held.second_model_admitted(700 * MIB),
        "2000 - 1400 = 600 MB free"
    );
    assert!(held.second_model_admitted(600 * MIB));
}

#[test]
fn claims_that_are_not_held_still_follow_the_backend_down() {
    // GGUF, native and pool opt-in plans carry no hold: `None` is a
    // pass-through, so their reconcile shrinks exactly as before.
    let mut none: Option<ArenaHold> = None;
    let report = BackendMemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "gguf:weights".to_string(),
            domain: BackendMemoryDomain::Cuda { device_id: 0 },
            class: BackendMemoryAllocationClass::PersistentWeights,
            source: BackendMemoryAllocationSource::BackendManaged,
            bytes: 100 * MIB,
        }],
    };
    assert_eq!(held_report(&mut none, &report), report);
}

#[test]
fn onnx_measured_report_replaces_the_lease_echo_and_closes_the_ledger() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(60, 0);
    // Admission: the backend plan is the file size (14 MiB); the engine
    // adds its estimate rows (5/4 x file session, 256 MiB workspace).
    let planned = BackendMemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "onnx-session:0:1:host-session".to_string(),
            domain: BackendMemoryDomain::Host,
            class: BackendMemoryAllocationClass::ModelSession,
            source: BackendMemoryAllocationSource::BackendManaged,
            bytes: 14 * MIB,
        }],
    };
    let plan = authority
        .model_load_plan_with_report(
            &[MemoryDomain::Host],
            owner,
            14 * MIB * 5 / 4,
            256 * MIB,
            &planned,
        )
        .unwrap();
    let mut lease = authority.admit(&plan).unwrap();
    lease.mark_committed();
    let host = MemoryDomain::Host;
    assert_eq!(
        reserved_of(
            &authority,
            owner,
            &host,
            MemoryAllocationClass::TransientWorkspace
        ),
        256 * MIB,
        "before the report the workspace is the engine's estimate"
    );

    // Load report: 53 MiB session, 0 workspace (nothing has run yet).
    lease
        .record_loaded_report(&onnx_host_report(53 * MIB, 0))
        .unwrap();
    lease.reconcile(&onnx_host_report(53 * MIB, 0)).unwrap();
    assert_eq!(
        reserved_of(
            &authority,
            owner,
            &host,
            MemoryAllocationClass::ModelSession
        ),
        53 * MIB,
        "the lease follows the measured session bytes, not the plan"
    );
    assert_eq!(
        reserved_of(
            &authority,
            owner,
            &host,
            MemoryAllocationClass::TransientWorkspace
        ),
        0,
        "a measured workspace replaces the 256 MiB estimate"
    );
    assert_host_ledger_closed(&authority);

    // After warm-up the arena grew: the workspace row grows with it.
    lease
        .reconcile(&onnx_host_report(53 * MIB, 14 * MIB))
        .unwrap();
    assert_eq!(
        reserved_of(
            &authority,
            owner,
            &host,
            MemoryAllocationClass::TransientWorkspace
        ),
        14 * MIB
    );
    assert_eq!(authority.host.reserved_bytes(), 67 * MIB);
    assert_host_ledger_closed(&authority);

    // A smaller later measurement is honoured too (this is the reclaim).
    lease
        .reconcile(&onnx_host_report(40 * MIB, 14 * MIB))
        .unwrap();
    assert_eq!(authority.host.reserved_bytes(), 54 * MIB);
    assert_host_ledger_closed(&authority);

    drop(lease);
    assert_eq!(
        authority.host.reserved_bytes(),
        0,
        "unload releases everything"
    );
}

#[test]
fn coreml_host_report_releases_every_estimate_row_of_the_provider_domain() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(61, 0);
    let metal = MemoryDomain::Provider {
        provider: "metal".to_string(),
        device_id: Some(0),
    };
    // What the SDK plans for CoreML on Apple silicon: host rows only.
    let planned = onnx_host_report(14 * MIB, 64 * MIB);
    // The engine selects the device's `metal` domain and, finding no
    // weights/workspace row there, adds its own estimates in it.
    let plan = authority
        .model_load_plan_with_report(
            std::slice::from_ref(&metal),
            owner,
            14 * MIB * 5 / 4,
            256 * MIB,
            &BackendMemoryReport {
                allocations: planned
                    .allocations
                    .into_iter()
                    .filter(|row| row.class != BackendMemoryAllocationClass::PersistentWeights)
                    .collect(),
            },
        )
        .unwrap();
    let mut lease = authority.admit(&plan).unwrap();
    lease.mark_committed();
    let provider_bytes = |authority: &MemoryAuthority| {
        [
            MemoryAllocationClass::PersistentWeights,
            MemoryAllocationClass::TransientWorkspace,
            MemoryAllocationClass::ModelSession,
        ]
        .into_iter()
        .map(|class| reserved_of(authority, owner, &metal, class))
        .sum::<usize>()
    };
    assert!(
        provider_bytes(&authority) > 256 * MIB,
        "the engine's estimates sit in the metal domain before the report"
    );

    lease
        .reconcile(&onnx_host_report(69 * MIB, 5 * MIB))
        .unwrap();
    assert_eq!(
        provider_bytes(&authority),
        0,
        "no estimate may survive in the provider domain"
    );
    let host = MemoryDomain::Host;
    assert_eq!(
        reserved_of(
            &authority,
            owner,
            &host,
            MemoryAllocationClass::ModelSession
        ),
        69 * MIB
    );
    assert_eq!(
        reserved_of(
            &authority,
            owner,
            &host,
            MemoryAllocationClass::TransientWorkspace
        ),
        5 * MIB
    );
    assert_host_ledger_closed(&authority);
}

#[test]
fn a_host_report_without_a_weights_row_leaves_the_provider_weights_estimate() {
    // Documents why the SDK reports a zero PersistentWeights row for host
    // placements: without it the engine's weights estimate in the
    // provider domain has nothing to migrate to and stays until unload.
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(62, 0);
    let metal = MemoryDomain::Provider {
        provider: "metal".to_string(),
        device_id: Some(0),
    };
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        metal.clone(),
        owner,
        MemoryAllocationClass::PersistentWeights,
        17 * MIB,
    ));
    let mut lease = authority.admit(&plan).unwrap();
    lease.mark_committed();
    let mut report = onnx_host_report(69 * MIB, 5 * MIB);
    report
        .allocations
        .retain(|row| row.class != BackendMemoryAllocationClass::PersistentWeights);
    lease.reconcile(&report).unwrap();
    assert_eq!(
        reserved_of(
            &authority,
            owner,
            &metal,
            MemoryAllocationClass::PersistentWeights
        ),
        17 * MIB
    );
}

#[test]
fn onnx_next_to_a_gguf_model_grants_and_denies_on_measured_bytes() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let budget = authority.host.budget().safe_bytes;
    // Qwen2.5-0.5B GGUF as the memory admission work reports it:
    // weights, KV and compute buffer, all in the host domain.
    let gguf = MemoryOwner::new(70, 0);
    let mut gguf_plan = MemoryPlan::new();
    for (class, bytes) in [
        (MemoryAllocationClass::PersistentWeights, 491_400_032),
        (MemoryAllocationClass::KvCache, 402_653_184),
        (MemoryAllocationClass::TransientWorkspace, 90_097_280),
    ] {
        gguf_plan.push(MemoryClaim::runtime(MemoryDomain::Host, gguf, class, bytes));
    }
    let mut gguf_lease = authority.admit(&gguf_plan).unwrap();
    gguf_lease.mark_committed();
    let gguf_bytes = authority.host.reserved_bytes();

    // An ONNX model is granted and its measured rows add exactly their
    // bytes next to the GGUF rows.
    let onnx = MemoryOwner::new(71, 0);
    let plan = authority
        .model_load_plan_with_report(
            &[MemoryDomain::Host],
            onnx,
            4 * MIB,
            256 * MIB,
            &BackendMemoryReport::default(),
        )
        .unwrap();
    let mut onnx_lease = authority.admit(&plan).unwrap();
    onnx_lease.mark_committed();
    onnx_lease
        .reconcile(&onnx_host_report(30 * MIB, 14 * MIB))
        .unwrap();
    assert_eq!(authority.host.reserved_bytes(), gguf_bytes + 44 * MIB);
    assert_host_ledger_closed(&authority);

    // A model that cannot fit next to them is denied and reserves nothing.
    let before = authority.host.reserved_bytes();
    let huge = authority
        .model_load_plan_with_report(
            &[MemoryDomain::Host],
            MemoryOwner::new(72, 0),
            budget,
            MIB,
            &BackendMemoryReport::default(),
        )
        .unwrap();
    assert!(
        authority.admit(&huge).is_err(),
        "over-budget ONNX load must be denied"
    );
    assert_eq!(
        authority.host.reserved_bytes(),
        before,
        "a denial reserves nothing"
    );
    assert_host_ledger_closed(&authority);
}

// --- GPU sample staleness (MEM-03/04) --------------------------------

fn cuda0() -> MemoryDomain {
    MemoryDomain::Cuda { device_id: 0 }
}

fn cuda_available(authority: &MemoryAuthority) -> usize {
    authority
        .snapshot()
        .domain(&cuda0())
        .expect("cuda domain")
        .available_bytes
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

#[test]
fn sampling_state_thresholds() {
    let secs = |s| Some(Duration::from_secs(s));
    assert_eq!(CudaSamplingState::from_ages(None), CudaSamplingState::Fresh);
    assert_eq!(
        CudaSamplingState::from_ages(secs(44)),
        CudaSamplingState::Fresh
    );
    assert!(matches!(
        CudaSamplingState::from_ages(secs(45)),
        CudaSamplingState::Stale { .. }
    ));
    assert!(matches!(
        CudaSamplingState::from_ages(secs(300)),
        CudaSamplingState::Failed { .. }
    ));
}

fn cuda_plan_of(bytes: usize) -> MemoryPlan {
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        cuda0(),
        MemoryOwner::new(91, 0),
        MemoryAllocationClass::PersistentWeights,
        bytes,
    ));
    plan
}

#[test]
fn fresh_samples_and_hosts_without_a_sampler_gate_nothing() {
    let authority = authority_with_budgets(&[(cuda0(), 20 * GIB)]);
    set_sampling_ages(&authority, Some(600), Some(1));
    assert_eq!(cuda_available(&authority), 18 * GIB);
    assert_eq!(authority.cuda_sampling_state(), CudaSamplingState::Fresh);
    authority
        .check_cuda_load_sampling(&cuda_plan_of(18 * GIB))
        .expect("fresh samples leave the full room");
    // No sampler armed (CPU host, unit tests): never stale.
    set_sampling_ages(&authority, None, None);
    authority
        .check_cuda_load_sampling(&cuda_plan_of(18 * GIB))
        .expect("no sampler, no staleness");
}

#[test]
fn stale_samples_hold_back_a_margin_for_new_loads_instead_of_trusting_leases_alone() {
    let authority = authority_with_budgets(&[(cuda0(), 20 * GIB)]);
    set_sampling_ages(&authority, Some(600), Some(100));
    // 10% of the 20 GiB budget is held back from a new load: 18 -> 16 GiB.
    authority
        .check_cuda_load_sampling(&cuda_plan_of(16 * GIB))
        .expect("fits after the margin");
    let error = authority
        .check_cuda_load_sampling(&cuda_plan_of(17 * GIB))
        .expect_err("17 GiB > 16 GiB");
    assert!(error.contains("samples are 100s old"), "{error}");
    // The margin has a floor of 1 GiB on small budgets.
    let small = authority_with_budgets(&[(cuda0(), 4 * GIB)]);
    set_sampling_ages(&small, Some(600), Some(100));
    assert_eq!(
        CudaSamplingState::Stale {
            age: Duration::from_secs(60)
        }
        .clamp_available(2 * GIB, 4 * GIB),
        GIB
    );
    small
        .check_cuda_load_sampling(&cuda_plan_of(GIB))
        .expect("1 GiB fits the 1 GiB left");
    assert!(small
        .check_cuda_load_sampling(&cuda_plan_of(2 * GIB))
        .is_err());
}

#[test]
fn failed_sampling_refuses_new_cuda_loads_only_and_recovers() {
    let authority = authority_with_budgets(&[(cuda0(), 20 * GIB)]);
    // Armed 400 s ago, never a successful sample.
    set_sampling_ages(&authority, Some(400), None);
    assert_eq!(authority.cuda_sampling_state().as_str(), "failed");
    let error = authority
        .check_cuda_load_sampling(&cuda_plan_of(MIB))
        .expect_err("fail closed");
    assert!(error.contains("sampling has failed"), "{error}");
    // A plan with no CUDA bytes (a host model) is not gated.
    authority
        .check_cuda_load_sampling(&MemoryPlan::new())
        .expect("no CUDA claim");
    // A sample arrives: new loads are admitted again.
    authority.accounting.lock().cuda_last_observed_at = Some(Instant::now());
    assert_eq!(authority.cuda_sampling_state(), CudaSamplingState::Fresh);
    authority
        .check_cuda_load_sampling(&cuda_plan_of(MIB))
        .expect("recovered");
}

#[test]
fn stale_sampling_leaves_snapshots_pressure_and_running_models_alone() {
    // The snapshot feeds the pressure state, KV policy, autoscaling and the
    // request-time growth of models that are already admitted. A dead
    // sampler must not shrink any of them (that would shed traffic from
    // healthy models); only the new-load gate reacts.
    let authority = authority_with_budgets(&[(cuda0(), 20 * GIB)]);
    set_sampling_ages(&authority, Some(600), Some(1));
    let fresh = authority.snapshot();
    let fresh_pressure =
        evaluate_authority_pressure_state(&fresh, 0.0, &RuntimePressureConfig::from_env());
    set_sampling_ages(&authority, Some(600), None);
    assert_eq!(authority.cuda_sampling_state().as_str(), "failed");
    let failed = authority.snapshot();
    assert_eq!(failed.domain(&cuda0()), fresh.domain(&cuda0()));
    assert_eq!(cuda_available(&authority), 18 * GIB);
    assert_eq!(
        evaluate_authority_pressure_state(&failed, 0.0, &RuntimePressureConfig::from_env()),
        fresh_pressure
    );
    // Request-time growth on the host of an admitted owner still works.
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        MemoryOwner::new(92, 0),
        MemoryAllocationClass::ModelSession,
        MIB,
    ));
    let mut lease = authority.admit(&plan).expect("host model admitted");
    lease
        .grow(&plan)
        .expect("request-time growth is not gated by GPU sampling");
}

#[test]
fn observing_gpu_memory_refreshes_the_sample_clock() {
    let host = HostMemoryManager::new(&cpu_device_info());
    let domain_budgets = HashMap::from([
        (MemoryDomain::Host, host.budget().safe_bytes),
        (cuda0(), 20 * GIB),
    ]);
    let authority = Arc::new(MemoryAuthority {
        host,
        #[cfg(feature = "gpu-device-pool")]
        cuda: None,
        providers: Arc::new(ProviderMemoryLedger::with_budgets(HashMap::new())),
        operations: Mutex::new(()),
        accounting: Mutex::new(AuthorityAccounting::default()),
        next_lease_id: AtomicU64::new(1),
        device_domains: HashMap::from([(
            0usize,
            MemoryDomainPolicy {
                domain: cuda0(),
                budget_bytes: 20 * GIB,
            },
        )]),
        domain_budgets,
        live_ceiling: Mutex::new(HashMap::new()),
    });
    authority.expect_cuda_sampling();
    {
        let mut accounting = authority.accounting.lock();
        accounting.cuda_sampling_armed_at = Some(Instant::now() - Duration::from_secs(400));
    }
    assert_eq!(authority.cuda_sampling_state().as_str(), "failed");
    authority.observe_cuda_memory_by_device(&HashMap::from([(0usize, GIB)]));
    assert_eq!(authority.cuda_sampling_state(), CudaSamplingState::Fresh);
    authority.accounting.lock().cuda_last_observed_at =
        Some(Instant::now() - Duration::from_secs(60));
    assert_eq!(authority.cuda_sampling_state().as_str(), "stale");
    authority.observe_cuda_memory_total(GIB);
    assert_eq!(authority.cuda_sampling_state(), CudaSamplingState::Fresh);
}
