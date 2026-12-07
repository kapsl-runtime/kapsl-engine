//! How plans and backend reports are sorted into domains, owners and
//! allocation classes.

use crate::runtime::memory::tests::{cpu_device_info, GIB};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::{drop_unmanaged_cuda_domains, MemoryDomainPolicy};
use crate::runtime::memory::{
    owner_for_device, MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryClaimSource,
    MemoryDomain, MemoryOwner, MemoryPlan,
};
use kapsl_engine_api::{
    ExternalDeviceMemory, ExternalDeviceMemoryReport,
    MemoryAllocationClass as BackendMemoryAllocationClass,
    MemoryAllocationSource as BackendMemoryAllocationSource, MemoryDomain as BackendMemoryDomain,
    MemoryReport as BackendMemoryReport,
};
#[cfg(feature = "gpu-device-pool")]
use std::collections::HashMap;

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
