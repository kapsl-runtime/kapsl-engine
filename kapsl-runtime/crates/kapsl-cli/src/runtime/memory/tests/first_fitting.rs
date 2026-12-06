//! First-fitting admission: choosing among candidates under one snapshot.

use crate::runtime::memory::tests::authority_with_provider_budget;
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryClaim, MemoryDomain, MemoryOwner, MemoryPlan,
};
use std::sync::Arc;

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
