//! A model split over several devices: one lease, one row per device.

use crate::runtime::memory::tests::{authority_with_budgets, GIB};
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryDomain, MemoryOwner, MemoryPlan,
};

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
