//! A replica's pools on the host domain, over a backing that maps nothing.

use super::*;
use crate::runtime::memory::MemoryAuthority;
use std::time::Duration;

const MIB: usize = 1 << 20;
const IDLE: Duration = Duration::from_secs(60);
const OWNER: (u32, u32) = (7, 2);

struct Fixture {
    memory: Arc<MemoryAuthority>,
    pools: Arc<ElasticKvPools>,
    backing: ElasticTestBacking,
    replica: Arc<ElasticReplicaMemory>,
}

impl Fixture {
    /// `budget` is what the authority grants weights and working memory
    /// together, for a backend that has at most two runs at once.
    fn new(budget: usize) -> Self {
        // The host adapter gives each group of classes half of its budget.
        let memory = MemoryAuthority::with_host_budget_for_test(2 * budget);
        let pools = Arc::new(ElasticKvPools::new(memory.clone()));
        let backing = ElasticTestBacking::default();
        let replica = pools.replica_for_test(
            ElasticReplicaRequest {
                device_id: 0,
                model_id: OWNER.0,
                replica_id: OWNER.1,
                max_runs: 2,
                policy: ElasticKvPolicy { shrink_idle: IDLE },
            },
            1024 * MIB,
            &backing,
        );
        Self {
            memory,
            pools,
            backing,
            replica,
        }
    }

    fn charged(&self) -> usize {
        self.memory.host.reserved_bytes()
    }

    fn release(&self) -> Result<(), String> {
        // SAFETY: the test backing maps nothing.
        unsafe { self.replica.release_after_fence() }
    }

    /// The rooms of one plan, whose rows all belong to the pools.
    fn hold(&self, rows: &[MemoryClaim]) -> Result<Vec<super::super::ElasticRoom>, String> {
        let (rest, rooms) = self.pools.hold_request_room(&plan(rows))?.unwrap();
        assert!(rest.claims().is_empty());
        Ok(rooms)
    }
}

fn plan(claims: &[MemoryClaim]) -> MemoryPlan {
    let mut plan = MemoryPlan::new();
    for claim in claims {
        plan.push(claim.clone());
    }
    plan
}

fn claim(class: MemoryAllocationClass, id: &str, bytes: usize) -> MemoryClaim {
    MemoryClaim::runtime_allocation(
        MemoryDomain::Host,
        MemoryOwner::new(OWNER.0, OWNER.1),
        class,
        id,
        bytes,
    )
}

fn measured(bytes: usize) -> MemoryClaim {
    claim(
        MemoryAllocationClass::TransientWorkspace,
        "request:device-workspace:measured",
        bytes,
    )
}

fn estimated(bytes: usize) -> MemoryClaim {
    claim(
        MemoryAllocationClass::TransientWorkspace,
        "request:device-workspace:estimated",
        bytes,
    )
}

#[test]
fn a_load_maps_from_what_it_reserved_and_returns_the_rest() {
    let fixture = Fixture::new(1024 * MIB);
    let kv = claim(MemoryAllocationClass::KvCache, "kv", 0);
    let load = plan(&[
        claim(
            MemoryAllocationClass::PersistentWeights,
            "weights",
            100 * MIB,
        ),
        claim(MemoryAllocationClass::TransientWorkspace, "work", 256 * MIB),
        kv.clone(),
    ]);
    let (rest, reserve) = fixture.replica.split_load_plan(&load);
    assert_eq!(rest.claims(), &[kv]);

    fixture.replica.reserve(reserve).unwrap();
    assert_eq!(fixture.replica.mapped_bytes(), 0);
    assert_eq!(fixture.charged(), 356 * MIB);

    let weight = |bytes| {
        fixture
            .replica
            .allocate(MemoryAllocationClass::PersistentWeights, bytes, 256)
            .unwrap()
    };
    // The first 64 MiB step is charged already.
    let first = weight(10 * MIB);
    assert_eq!(fixture.replica.mapped_bytes(), 64 * MIB);
    assert_eq!(fixture.charged(), 356 * MIB);
    // Of the second, 36 MiB are.
    let second = weight(80 * MIB);
    assert_eq!(fixture.replica.mapped_bytes(), 128 * MIB);
    assert_eq!(fixture.charged(), (356 + 28) * MIB);

    fixture.replica.end_reserve();
    assert_eq!(fixture.charged(), 128 * MIB);

    first.free().unwrap();
    second.free().unwrap();
    fixture.release().unwrap();
    assert_eq!(fixture.charged(), 0);
}

#[test]
fn a_load_without_room_reserves_nothing() {
    let fixture = Fixture::new(300 * MIB);
    let load = plan(&[
        claim(
            MemoryAllocationClass::PersistentWeights,
            "weights",
            100 * MIB,
        ),
        claim(MemoryAllocationClass::TransientWorkspace, "work", 256 * MIB),
    ]);
    let (_, reserve) = fixture.replica.split_load_plan(&load);
    assert!(fixture.replica.reserve(reserve).is_err());
    assert_eq!(fixture.charged(), 0);

    // An allocation beyond the plan that finds no room is remembered once,
    // for the denial of the load.
    fixture
        .replica
        .allocate(MemoryAllocationClass::PersistentWeights, 400 * MIB, 256)
        .err()
        .unwrap();
    assert_eq!(
        fixture.replica.take_refused(),
        Some(vec![(MemoryDomain::Host, 400 * MIB)])
    );
    assert_eq!(fixture.replica.take_refused(), None);
    fixture.release().unwrap();
}

#[test]
fn room_is_mapped_before_a_run_for_no_more_requests_than_run_at_once() {
    let fixture = Fixture::new(1024 * MIB);
    let rooms: Vec<_> = (0..5)
        .map(|_| fixture.hold(&[measured(100 * MIB)]).unwrap())
        .collect();
    assert!(rooms.iter().all(|rooms| rooms.len() == 1));
    // Two run at once; three wait for one of them to end.
    assert_eq!(fixture.replica.mapped_bytes(), 200 * MIB);

    // Nothing is taken from them while they are admitted.
    let start = Instant::now();
    fixture.pools.release_idle_tails(start + 2 * IDLE);
    assert!(fixture
        .pools
        .trim_candidates(OWNER.0, Instant::now())
        .is_empty());
    assert_eq!(fixture.replica.mapped_bytes(), 200 * MIB);

    // Idle, the replica gives all of its working memory back.
    drop(rooms);
    fixture.pools.release_idle_tails(start + 4 * IDLE);
    assert_eq!(fixture.replica.mapped_bytes(), 0);
    assert_eq!(fixture.charged(), 0);
    fixture.release().unwrap();
}

#[test]
fn only_a_measured_request_is_refused_and_the_next_one_works() {
    let fixture = Fixture::new(150 * MIB);
    let running = fixture.hold(&[measured(100 * MIB)]).unwrap();
    assert!(fixture.hold(&[measured(100 * MIB)]).is_err());
    // An estimate may be wrong, so its run starts and maps what it needs.
    assert!(fixture.hold(&[estimated(100 * MIB)]).unwrap().is_empty());

    drop(running);
    assert_eq!(fixture.hold(&[measured(100 * MIB)]).unwrap().len(), 1);
    fixture.release().unwrap();
}

#[test]
fn a_batch_holds_room_for_one_run_of_all_its_requests() {
    let fixture = Fixture::new(150 * MIB);
    let rooms = fixture
        .hold(&[measured(70 * MIB), estimated(70 * MIB)])
        .unwrap();
    assert_eq!(rooms.len(), 1);
    assert_eq!(fixture.replica.mapped_bytes(), 140 * MIB);
    drop(rooms);
    fixture.pools.release_idle_tails(Instant::now() + 2 * IDLE);
    assert_eq!(fixture.replica.mapped_bytes(), 0);

    // Their sum has no room, but it is not measured. The largest request is.
    let rooms = fixture
        .hold(&[measured(90 * MIB), measured(100 * MIB)])
        .unwrap();
    assert_eq!(rooms.len(), 1);
    assert_eq!(fixture.replica.mapped_bytes(), 100 * MIB);
    assert!(fixture
        .hold(&[measured(160 * MIB), estimated(MIB)])
        .is_err());
    drop(rooms);
    fixture.release().unwrap();
}

#[test]
fn the_rows_of_a_run_leave_the_plan_of_a_replica_without_elastic_pools() {
    let pools = ElasticKvPools::new(MemoryAuthority::with_host_budget_for_test(MIB));
    let other = [
        claim(
            MemoryAllocationClass::TransientWorkspace,
            "request:other",
            1,
        ),
        claim(
            MemoryAllocationClass::RequestTransient,
            "request:device-workspace:measured",
            1,
        ),
    ];
    // Far more than the budget: nobody asks the authority for it.
    let rows = [measured(100 * MIB), estimated(100 * MIB)];
    let (rest, rooms) = pools
        .hold_request_room(&plan(&[&rows[..], &other[..]].concat()))
        .unwrap()
        .unwrap();
    assert_eq!(rest.claims(), &other);
    assert!(rooms.is_empty());
    assert!(pools.hold_request_room(&plan(&other)).unwrap().is_none());
}

#[test]
fn a_failed_release_keeps_its_charge_until_a_retry() {
    let fixture = Fixture::new(1024 * MIB);
    let allocate = || {
        fixture
            .replica
            .allocate(MemoryAllocationClass::TransientWorkspace, MIB, 256)
    };
    allocate().unwrap().free().unwrap();
    assert_eq!(fixture.charged(), 64 * MIB);

    fixture.backing.fail_release(true);
    assert!(fixture.release().is_err());
    assert_eq!(fixture.charged(), 64 * MIB);
    assert!(fixture.replica.is_open());
    assert!(allocate().is_err(), "the pools are closed");

    fixture.backing.fail_release(false);
    fixture.release().unwrap();
    assert_eq!(fixture.charged(), 0);
    assert!(!fixture.replica.is_open());
    assert_eq!(fixture.backing.opened(), 2);

    // The next load of the same replica opens new pools.
    allocate().unwrap().free().unwrap();
    assert_eq!(fixture.backing.opened(), 4);
    fixture.release().unwrap();
}

#[test]
fn reclaim_finds_the_working_memory_and_not_the_weights() {
    let fixture = Fixture::new(1024 * MIB);
    let weights = fixture
        .replica
        .allocate(MemoryAllocationClass::PersistentWeights, MIB, 256)
        .unwrap();
    fixture
        .replica
        .allocate(MemoryAllocationClass::TransientWorkspace, MIB, 256)
        .unwrap()
        .free()
        .unwrap();

    let mut offers = fixture.pools.trim_candidates(OWNER.0, Instant::now());
    let (replica_id, offer) = offers.pop().unwrap();
    assert!(offers.is_empty());
    assert_eq!(replica_id, OWNER.1);
    assert_eq!(offer.bytes, vec![(MemoryDomain::Host, 64 * MIB)]);
    // The same bytes are the ones that put nothing under pressure.
    let working = || {
        let snapshot = fixture.memory.snapshot();
        snapshot.domain(&MemoryDomain::Host).unwrap().working_bytes
    };
    assert_eq!(working(), 64 * MIB);
    let pool = fixture.pools.find(&offer.participant_id).unwrap();
    assert_eq!(pool.trim_to(offer.target_block_count), Ok(0));
    // The weights stay.
    assert_eq!(fixture.replica.mapped_bytes(), 64 * MIB);
    assert_eq!(working(), 0);

    weights.free().unwrap();
    fixture.release().unwrap();
}
