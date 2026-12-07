//! A lease over its life: growth, shrink, reconciliation with backend
//! reports, swap and release.

use crate::runtime::memory::tests::{cpu_device_info, GIB, MIB};
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryClaimSource, MemoryDomain,
    MemoryOwner, MemoryPlan,
};
use kapsl_engine_api::{
    MemoryAllocationClass as BackendMemoryAllocationClass,
    MemoryAllocationSource as BackendMemoryAllocationSource, MemoryDomain as BackendMemoryDomain,
    MemoryReport as BackendMemoryReport,
};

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
