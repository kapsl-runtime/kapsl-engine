//! The lease for memory a loaded model takes and gives back while it serves.

use crate::runtime::memory::tests::MIB;
use crate::runtime::memory::{
    ElasticMemoryLease, MemoryAllocationClass, MemoryAuthority, MemoryDomain, MemoryOwner,
    MemoryPlan, MemorySnapshotRow,
};
use std::sync::Arc;

const OWNER: MemoryOwner = MemoryOwner::new(7, 0);

/// On the host, everything but KV shares half of the budget: 8 MiB here.
fn host_authority() -> Arc<MemoryAuthority> {
    MemoryAuthority::with_host_budget_for_test(16 * MIB)
}

fn batch_workspace(authority: &Arc<MemoryAuthority>) -> ElasticMemoryLease {
    ElasticMemoryLease::new(
        authority,
        OWNER,
        MemoryDomain::Host,
        MemoryAllocationClass::TransientWorkspace,
        "batch-workspace",
    )
}

fn row(authority: &MemoryAuthority) -> Option<MemorySnapshotRow> {
    authority
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner == OWNER)
}

#[test]
fn memory_is_reserved_before_it_is_used_and_free_once_it_is_released() {
    let authority = host_authority();
    let mut lease = batch_workspace(&authority);
    assert_eq!(lease.bytes(), 0);
    assert_eq!(lease.owner(), OWNER);
    assert_eq!(lease.domain(), &MemoryDomain::Host);
    assert_eq!(authority.host.reserved_bytes(), 0);

    // Set aside for a growth the backend has not answered yet.
    lease.reserve(3 * MIB).unwrap();
    assert_eq!(lease.bytes(), 3 * MIB);
    assert_eq!(authority.host.reserved_bytes(), 3 * MIB);
    let reserved = row(&authority).unwrap();
    assert_eq!(reserved.class, MemoryAllocationClass::TransientWorkspace);
    assert_eq!(reserved.reserved_bytes, 3 * MIB);
    assert_eq!(reserved.committed_bytes, 0);

    // The backend holds it.
    lease.confirm();
    assert_eq!(row(&authority).unwrap().committed_bytes, 3 * MIB);

    // The backend gave two thirds back: they are free, although the lease
    // had seen all three in use.
    lease.release(2 * MIB).unwrap();
    assert_eq!(lease.bytes(), MIB);
    assert_eq!(authority.host.reserved_bytes(), MIB);
    assert_eq!(row(&authority).unwrap().used_bytes(), MIB);

    drop(lease);
    assert_eq!(authority.host.reserved_bytes(), 0);
    assert!(row(&authority).is_none());
}

#[test]
fn only_the_memory_taken_for_runs_counts_as_working_memory() {
    let authority = host_authority();
    let working = || {
        let snapshot = authority.snapshot();
        snapshot.domain(&MemoryDomain::Host).unwrap().working_bytes
    };
    let mut batches = batch_workspace(&authority);
    let mut kv = ElasticMemoryLease::new(
        &authority,
        OWNER,
        MemoryDomain::Host,
        MemoryAllocationClass::KvCache,
        "kv-pool",
    );
    batches.reserve(3 * MIB).unwrap();
    kv.reserve(2 * MIB).unwrap();
    assert_eq!(working(), 3 * MIB);

    batches.confirm();
    batches.release(MIB).unwrap();
    assert_eq!(working(), 2 * MIB);

    drop(batches);
    assert_eq!(working(), 0);
}

#[test]
fn a_lease_for_a_row_of_the_backends_plan_is_charged_as_that_row() {
    let authority = host_authority();
    let mut lease = ElasticMemoryLease::for_allocation(
        &authority,
        OWNER,
        &kapsl_engine_api::MemoryAllocation {
            allocation_id: "batch-workspace".to_string(),
            domain: kapsl_engine_api::MemoryDomain::Host,
            class: kapsl_engine_api::MemoryAllocationClass::TransientWorkspace,
            source: Default::default(),
            bytes: 5 * MIB,
        },
    );
    // The row's own bytes are the model's lease's to pay.
    assert_eq!(lease.bytes(), 0);
    assert_eq!(lease.domain(), &MemoryDomain::Host);
    assert_eq!(authority.host.reserved_bytes(), 0);

    lease.reserve(MIB).unwrap();
    let reserved = row(&authority).unwrap();
    assert_eq!(reserved.class, MemoryAllocationClass::TransientWorkspace);
    assert_eq!(reserved.reserved_bytes, MIB);
}

#[test]
fn a_growth_without_room_reserves_nothing() {
    let authority = host_authority();
    let neighbor = authority
        .admit(&MemoryPlan::request_transient(
            MemoryOwner::new(1, 0),
            6 * MIB,
        ))
        .unwrap();
    let mut lease = batch_workspace(&authority);
    lease.reserve(MIB).unwrap();

    assert!(lease.reserve(4 * MIB).is_err());
    assert_eq!(lease.bytes(), MIB);
    assert_eq!(authority.host.reserved_bytes(), 7 * MIB);

    // The same growth fits once the neighbor is gone.
    drop(neighbor);
    lease.reserve(4 * MIB).unwrap();
    assert_eq!(lease.bytes(), 5 * MIB);
    assert_eq!(authority.host.reserved_bytes(), 5 * MIB);
}

#[test]
fn a_refused_growth_gives_its_reservation_back_unused() {
    let authority = host_authority();
    let mut lease = batch_workspace(&authority);
    lease.reserve(2 * MIB).unwrap();
    lease.confirm();

    // Reserved for the next step, which the backend then refuses.
    lease.reserve(4 * MIB).unwrap();
    lease.release(4 * MIB).unwrap();
    assert_eq!(lease.bytes(), 2 * MIB);
    assert_eq!(authority.host.reserved_bytes(), 2 * MIB);
    assert_eq!(row(&authority).unwrap().used_bytes(), 2 * MIB);
}

#[test]
fn no_more_is_released_than_the_lease_holds() {
    let authority = host_authority();
    let mut lease = batch_workspace(&authority);
    lease.release(0).unwrap();
    lease.reserve(0).unwrap();
    assert!(row(&authority).is_none());

    lease.reserve(MIB).unwrap();
    let error = lease.release(2 * MIB).unwrap_err();
    assert!(error.contains("cannot release"), "{error}");
    assert_eq!(lease.bytes(), MIB);
    assert_eq!(authority.host.reserved_bytes(), MIB);

    lease.release(MIB).unwrap();
    assert_eq!(lease.bytes(), 0);
    assert_eq!(authority.host.reserved_bytes(), 0);
}
