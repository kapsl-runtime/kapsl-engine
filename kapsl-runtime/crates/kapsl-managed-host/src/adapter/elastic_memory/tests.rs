//! The elastic memory of a replica against a scripted adapter and a real
//! memory authority.

use super::*;
use kapsl_engine_api::{MemoryAllocation, MemoryAllocationClass};
use std::cell::{Cell, RefCell};

const MIB: usize = 1024 * 1024;
const OWNER: MemoryOwner = MemoryOwner::new(7, 2);
const BASE: &str = "kapsl-demo-7-2";
const WORKSPACE: &str = "batch-workspace";
const TRIM_ID: &str = "kapsl-demo-7-2/memory/batch-workspace";
const STEPS: [usize; 4] = [2 * MIB, 4 * MIB, 8 * MIB, 16 * MIB];

/// On the host, everything but KV shares half of the budget: 24 MiB here.
fn authority() -> Arc<MemoryAuthority> {
    MemoryAuthority::with_host_budget_for_test(48 * MIB)
}

fn row(allocation_id: &str, class: MemoryAllocationClass, bytes: usize) -> MemoryAllocation {
    MemoryAllocation {
        allocation_id: allocation_id.to_string(),
        domain: BackendMemoryDomain::Host,
        class,
        source: Default::default(),
        bytes,
    }
}

/// A memory report of the model: its weights, and `workspace` bytes of the
/// elastic allocation.
fn report(workspace: usize) -> MemoryReport {
    MemoryReport {
        allocations: vec![
            row(
                "weights",
                MemoryAllocationClass::PersistentWeights,
                10 * MIB,
            ),
            row(
                WORKSPACE,
                MemoryAllocationClass::TransientWorkspace,
                workspace,
            ),
        ],
    }
}

/// The plan the model was admitted with: the workspace at its smallest step.
fn plan() -> MemoryReport {
    report(STEPS[0])
}

/// What the authority has charged for the replica. No test admits the
/// model's plan, so this is what its elastic leases hold.
fn charged(authority: &MemoryAuthority) -> usize {
    authority
        .snapshot()
        .rows
        .iter()
        .filter(|row| row.owner == OWNER)
        .map(|row| row.used_bytes())
        .sum()
}

/// Another model that holds `bytes` of the host's memory.
fn neighbor(authority: &Arc<MemoryAuthority>, bytes: usize) -> ElasticMemoryLease {
    let mut lease = ElasticMemoryLease::for_allocation(
        authority,
        MemoryOwner::new(1, 0),
        &row("neighbor", MemoryAllocationClass::TransientWorkspace, 0),
    );
    lease.reserve(bytes).unwrap();
    lease
}

fn elastic(authority: &Arc<MemoryAuthority>) -> ElasticMemory {
    ElasticMemory::new(Arc::clone(authority), OWNER, BASE, ElasticPolicy::default())
}

/// An adapter whose model has one elastic allocation. It takes all of every
/// grant unless it is told to fail the next one.
struct Adapter {
    authority: Arc<MemoryAuthority>,
    held: Cell<usize>,
    required: Cell<usize>,
    wanted: Cell<usize>,
    /// How the adapter fails the next resize.
    fails: RefCell<Option<ControlFailure>>,
    /// Every grant the adapter was sent: the workspace's bytes in it, and
    /// what was charged for the replica when it arrived.
    grants: RefCell<Vec<(usize, usize)>>,
}

impl Adapter {
    fn new(authority: &Arc<MemoryAuthority>) -> Self {
        Self {
            authority: Arc::clone(authority),
            held: Cell::new(STEPS[0]),
            required: Cell::new(STEPS[0]),
            wanted: Cell::new(STEPS[0]),
            fails: RefCell::new(None),
            grants: RefCell::default(),
        }
    }

    /// The work that waits needs `required`, and the recent work could
    /// have used `wanted`.
    fn work(&self, required: usize, wanted: usize) {
        self.required.set(required);
        self.wanted.set(wanted);
    }

    fn fail_next(&self, failure: ControlFailure) {
        *self.fails.borrow_mut() = Some(failure);
    }

    fn grants(&self) -> Vec<(usize, usize)> {
        self.grants.borrow().clone()
    }
}

impl ElasticControl for Adapter {
    fn memory_demand(&self) -> Result<Vec<ElasticAllocation>, String> {
        Ok(vec![ElasticAllocation {
            allocation_id: WORKSPACE.to_string(),
            domain: BackendMemoryDomain::Host,
            steps: STEPS.to_vec(),
            held: self.held.get(),
            required: self.required.get(),
            wanted: self.wanted.get(),
        }])
    }

    fn resize_memory(&self, limits: MemoryReport) -> Result<MemoryReport, ControlFailure> {
        let granted = limits
            .allocations
            .iter()
            .find(|row| row.allocation_id == WORKSPACE)
            .unwrap()
            .bytes;
        self.grants
            .borrow_mut()
            .push((granted, charged(&self.authority)));
        if let Some(failure) = self.fails.borrow_mut().take() {
            return Err(failure);
        }
        self.held.set(granted);
        Ok(report(granted))
    }
}

/// An adapter that only says what its allocations hold.
struct Demand(Vec<ElasticAllocation>);

impl ElasticControl for Demand {
    fn memory_demand(&self) -> Result<Vec<ElasticAllocation>, String> {
        Ok(self.0.clone())
    }

    fn resize_memory(&self, _limits: MemoryReport) -> Result<MemoryReport, ControlFailure> {
        panic!("no resize is expected");
    }
}

fn workspace(allocation_id: &str, steps: &[usize], held: usize) -> ElasticAllocation {
    ElasticAllocation {
        allocation_id: allocation_id.to_string(),
        domain: BackendMemoryDomain::Host,
        steps: steps.to_vec(),
        held,
        required: held,
        wanted: held,
    }
}

#[test]
fn an_allocation_grows_to_what_its_work_could_use_once_the_bytes_are_reserved() {
    let authority = authority();
    let adapter = Adapter::new(&authority);
    let mut elastic = elastic(&authority);
    let now = Instant::now();
    assert!(!elastic.has_headroom());

    // Nothing to do while the work fits.
    assert_eq!(elastic.step(&adapter, &plan(), now), Ok(Step::default()));
    assert!(elastic.has_headroom());
    assert_eq!(charged(&authority), 0);

    adapter.work(4 * MIB, 8 * MIB);
    let step = elastic.step(&adapter, &plan(), now).unwrap();
    assert_eq!(
        step,
        Step {
            resized: Some(Resized {
                grown_bytes: 6 * MIB,
                shrunk_bytes: 0,
            }),
            ..Default::default()
        }
    );
    // The bytes were charged when the adapter heard of them.
    assert_eq!(adapter.grants(), [(8 * MIB, 6 * MIB)]);
    assert_eq!(adapter.held.get(), 8 * MIB);
    assert_eq!(charged(&authority), 6 * MIB);
    assert_eq!(elastic.charged_bytes(), 6 * MIB);

    // The same demand asks for nothing more.
    assert_eq!(elastic.step(&adapter, &plan(), now), Ok(Step::default()));
    assert_eq!(adapter.grants().len(), 1);

    adapter.work(16 * MIB, 16 * MIB);
    elastic.step(&adapter, &plan(), now).unwrap();
    assert_eq!(adapter.grants()[1], (16 * MIB, 14 * MIB));
    assert_eq!(charged(&authority), 14 * MIB);
    assert!(!elastic.has_headroom());
}

#[test]
fn an_allocation_shrinks_once_its_work_could_have_done_with_less_for_a_while() {
    let authority = authority();
    let adapter = Adapter::new(&authority);
    let mut elastic = elastic(&authority);
    let idle = ElasticPolicy::default().shrink_idle;
    let start = Instant::now();
    adapter.work(2 * MIB, 16 * MIB);
    elastic.step(&adapter, &plan(), start).unwrap();
    assert_eq!(charged(&authority), 14 * MIB);

    // Less would have done, but not for long enough yet.
    adapter.work(2 * MIB, 4 * MIB);
    assert_eq!(elastic.step(&adapter, &plan(), start), Ok(Step::default()));
    adapter.work(2 * MIB, 8 * MIB);
    assert_eq!(
        elastic.step(&adapter, &plan(), start + idle / 2),
        Ok(Step::default())
    );

    // It shrinks to the most its work could have used meanwhile, and the
    // bytes stay charged until the adapter has answered.
    adapter.work(2 * MIB, 2 * MIB);
    let step = elastic.step(&adapter, &plan(), start + idle).unwrap();
    assert_eq!(
        step.resized,
        Some(Resized {
            grown_bytes: 0,
            shrunk_bytes: 8 * MIB,
        })
    );
    assert_eq!(adapter.grants()[1], (8 * MIB, 14 * MIB));
    assert_eq!(charged(&authority), 6 * MIB);

    // The wait starts again after a resize, and after work that used it all.
    let later = start + idle + idle / 2;
    assert_eq!(elastic.step(&adapter, &plan(), later), Ok(Step::default()));
    adapter.work(2 * MIB, 8 * MIB);
    assert_eq!(elastic.step(&adapter, &plan(), later), Ok(Step::default()));
    adapter.work(2 * MIB, 2 * MIB);
    assert_eq!(
        elastic.step(&adapter, &plan(), later + idle / 2),
        Ok(Step::default())
    );
    assert_eq!(adapter.grants().len(), 2);

    // Down to the plan: nothing is charged above it any more.
    elastic.step(&adapter, &plan(), later + idle * 2).unwrap();
    assert_eq!(adapter.grants()[2], (2 * MIB, 6 * MIB));
    assert_eq!(charged(&authority), 0);
}

#[test]
fn a_growth_takes_the_largest_step_the_device_has_room_for() {
    let authority = authority();
    let adapter = Adapter::new(&authority);
    let mut elastic = elastic(&authority);
    // 4 MiB are left.
    let _neighbor = neighbor(&authority, 20 * MIB);

    adapter.work(2 * MIB, 16 * MIB);
    let step = elastic.step(&adapter, &plan(), Instant::now()).unwrap();
    assert_eq!(
        step.resized,
        Some(Resized {
            grown_bytes: 2 * MIB,
            shrunk_bytes: 0,
        })
    );
    assert_eq!(step.refused, None);
    assert_eq!(adapter.grants(), [(4 * MIB, 2 * MIB)]);
}

#[test]
fn a_growth_without_room_is_reported_with_what_the_waiting_work_needs() {
    let authority = authority();
    let adapter = Adapter::new(&authority);
    let mut elastic = elastic(&authority);
    let now = Instant::now();
    // 1 MiB is left.
    let neighbor = neighbor(&authority, 23 * MIB);

    // More would only have been useful: nothing is missing.
    adapter.work(2 * MIB, 16 * MIB);
    let refused = elastic
        .step(&adapter, &plan(), now)
        .unwrap()
        .refused
        .unwrap();
    assert!(refused.missing.is_empty());
    assert!(!refused.reason.is_empty());

    // Work waits for the 8 MiB step, which is 6 MiB above the plan.
    adapter.work(8 * MIB, 16 * MIB);
    let step = elastic.step(&adapter, &plan(), now).unwrap();
    assert_eq!(step.resized, None);
    assert_eq!(
        step.refused.unwrap().missing,
        [(MemoryDomain::Host, 6 * MIB)]
    );
    // The adapter heard of nothing, and nothing stays reserved.
    assert!(adapter.grants().is_empty());
    assert_eq!(charged(&authority), 0);

    // The next look asks again, and the room is there.
    drop(neighbor);
    elastic.step(&adapter, &plan(), now).unwrap();
    assert_eq!(adapter.grants(), [(16 * MIB, 14 * MIB)]);
}

#[test]
fn an_adapter_that_refuses_a_grant_holds_what_it_held_and_is_not_asked_at_every_look() {
    let authority = authority();
    let adapter = Adapter::new(&authority);
    let mut elastic = elastic(&authority);
    let pause = ElasticPolicy::default().refused_pause;
    let now = Instant::now();

    adapter.work(4 * MIB, 8 * MIB);
    adapter.fail_next(ControlFailure::Refused("out of resources".to_string()));
    let step = elastic.step(&adapter, &plan(), now).unwrap();
    assert_eq!(step.resized, None);
    assert_eq!(step.declined.as_deref(), Some("out of resources"));
    assert_eq!(adapter.grants().len(), 1);
    // The reservation is free again.
    assert_eq!(charged(&authority), 0);
    assert_eq!(elastic.lost(), None);

    // The demand is the same at the next looks.
    assert_eq!(
        elastic.step(&adapter, &plan(), now + pause / 2),
        Ok(Step::default())
    );
    assert_eq!(adapter.grants().len(), 1);

    elastic.step(&adapter, &plan(), now + pause).unwrap();
    assert_eq!(adapter.grants()[1], (8 * MIB, 6 * MIB));
    assert_eq!(charged(&authority), 6 * MIB);
}

#[test]
fn an_adapter_that_does_not_answer_a_grant_keeps_its_charge_until_it_is_gone() {
    let authority = authority();
    let adapter = Adapter::new(&authority);
    let mut elastic = elastic(&authority);
    let now = Instant::now();

    adapter.work(4 * MIB, 8 * MIB);
    adapter.fail_next(ControlFailure::Lost("no answer".to_string()));
    assert_eq!(
        elastic.step(&adapter, &plan(), now),
        Err("no answer".to_string())
    );
    // It may hold the larger step.
    assert_eq!(elastic.lost(), Some("no answer"));
    assert_eq!(charged(&authority), 6 * MIB);

    // Nothing is sent to it any more, and nothing of it is offered.
    assert!(elastic.step(&adapter, &plan(), now).is_err());
    assert!(elastic.trim(&adapter, &plan(), TRIM_ID, 2, now).is_err());
    assert_eq!(elastic.trim_candidate(now), None);
    assert!(!elastic.has_headroom());
    assert_eq!(adapter.grants().len(), 1);

    // Its process is proven gone.
    elastic.reset();
    assert_eq!(elastic.lost(), None);
    assert_eq!(charged(&authority), 0);
    assert_eq!(elastic.charged_bytes(), 0);
}

#[test]
fn the_live_memory_is_reported_without_what_the_elastic_leases_pay_for() {
    let authority = authority();
    let adapter = Adapter::new(&authority);
    let mut elastic = elastic(&authority);

    // Nothing is known of the allocation before the first reading.
    assert_eq!(
        elastic.charges().without_extra(report(2 * MIB)),
        report(2 * MIB)
    );

    adapter.work(8 * MIB, 8 * MIB);
    elastic.step(&adapter, &plan(), Instant::now()).unwrap();
    assert_eq!(elastic.charges().without_extra(report(8 * MIB)), plan());
    // An adapter that holds less than its grant is not reported below its
    // plan.
    assert_eq!(elastic.charges().without_extra(report(4 * MIB)), plan());
    assert_eq!(elastic.charges().without_extra(report(MIB)), report(MIB));
}

#[test]
fn spare_memory_is_offered_to_the_reclaim_planner_and_trimmed_to_a_step() {
    let authority = authority();
    let adapter = Adapter::new(&authority);
    let mut elastic = elastic(&authority);
    let now = Instant::now();
    assert_eq!(elastic.trim_candidate(now), None);
    assert!(!elastic.charges().owns(TRIM_ID));

    adapter.work(4 * MIB, 16 * MIB);
    elastic.step(&adapter, &plan(), now).unwrap();
    assert!(elastic.charges().owns(TRIM_ID));
    assert!(!elastic.charges().owns("kapsl-demo-7-2"));
    assert_eq!(
        elastic.trim_candidate(now + Duration::from_secs(5)),
        Some(KvTrimCandidate {
            participant_id: TRIM_ID.to_string(),
            current_block_count: 16,
            target_block_count: 4,
            alignment_blocks: 1,
            grew_ago: Some(Duration::from_secs(5)),
            bytes: vec![(MemoryDomain::Host, 12 * MIB)],
        })
    );

    // Five blocks are no step: the allocation keeps the next one above.
    assert_eq!(elastic.trim(&adapter, &plan(), TRIM_ID, 5, now), Ok(8));
    assert_eq!(adapter.grants()[1], (8 * MIB, 14 * MIB));
    assert_eq!(charged(&authority), 6 * MIB);

    // Never below what the waiting work needs.
    assert_eq!(elastic.trim(&adapter, &plan(), TRIM_ID, 1, now), Ok(4));
    assert_eq!(charged(&authority), 2 * MIB);
    assert_eq!(elastic.trim_candidate(now), None);
    let error = elastic
        .trim(&adapter, &plan(), TRIM_ID, 1, now)
        .unwrap_err();
    assert!(error.contains("nothing to give back"), "{error}");
    assert_eq!(adapter.grants().len(), 3);

    let error = elastic
        .trim(&adapter, &plan(), "kapsl-demo-7-2/memory/other", 1, now)
        .unwrap_err();
    assert!(error.contains("no elastic allocation"), "{error}");
}

#[test]
fn a_trim_takes_nothing_from_work_that_arrived_since_the_last_look() {
    let authority = authority();
    let adapter = Adapter::new(&authority);
    let mut elastic = elastic(&authority);
    let now = Instant::now();
    adapter.work(2 * MIB, 16 * MIB);
    elastic.step(&adapter, &plan(), now).unwrap();
    assert!(elastic.trim_candidate(now).is_some());

    adapter.work(16 * MIB, 16 * MIB);
    let error = elastic
        .trim(&adapter, &plan(), TRIM_ID, 2, now)
        .unwrap_err();
    assert!(error.contains("nothing to give back"), "{error}");
    assert_eq!(adapter.grants().len(), 1);
    assert_eq!(charged(&authority), 14 * MIB);
}

#[test]
fn an_adapter_that_refuses_a_trim_keeps_its_charge() {
    let authority = authority();
    let adapter = Adapter::new(&authority);
    let mut elastic = elastic(&authority);
    let now = Instant::now();
    adapter.work(2 * MIB, 16 * MIB);
    elastic.step(&adapter, &plan(), now).unwrap();

    adapter.fail_next(ControlFailure::Refused("busy".to_string()));
    assert_eq!(
        elastic.trim(&adapter, &plan(), TRIM_ID, 2, now),
        Err("busy".to_string())
    );
    assert_eq!(charged(&authority), 14 * MIB);
    assert_eq!(elastic.lost(), None);
    assert_eq!(elastic.trim(&adapter, &plan(), TRIM_ID, 2, now), Ok(2));
    assert_eq!(charged(&authority), 0);
}

#[test]
fn a_demand_the_engine_cannot_account_for_is_an_error() {
    let authority = authority();
    let now = Instant::now();
    let step = |demand: Vec<ElasticAllocation>| {
        elastic(&authority)
            .step(&Demand(demand), &plan(), now)
            .unwrap_err()
    };

    let error = step(vec![workspace("other", &STEPS, STEPS[0])]);
    assert!(error.contains("memory plan does not have"), "{error}");

    let error = step(vec![workspace(WORKSPACE, &STEPS, STEPS[1])]);
    assert!(error.contains("before any growth was granted"), "{error}");

    // A model without elastic allocations has nothing to resize.
    let mut elastic = elastic(&authority);
    assert_eq!(
        elastic.step(&Demand(Vec::new()), &plan(), now),
        Ok(Step::default())
    );
    assert!(!elastic.has_headroom());

    let known = Demand(vec![workspace(WORKSPACE, &STEPS, STEPS[0])]);
    assert_eq!(elastic.step(&known, &plan(), now), Ok(Step::default()));
    let error = elastic
        .step(
            &Demand(vec![workspace(WORKSPACE, &STEPS[..3], STEPS[0])]),
            &plan(),
            now,
        )
        .unwrap_err();
    assert!(error.contains("steps"), "{error}");
    let error = elastic
        .step(
            &Demand(vec![workspace(WORKSPACE, &STEPS, STEPS[2])]),
            &plan(),
            now,
        )
        .unwrap_err();
    assert!(error.contains("its grant allows"), "{error}");
    let error = elastic.step(&Demand(Vec::new()), &plan(), now).unwrap_err();
    assert!(error.contains("no longer names"), "{error}");
    assert_eq!(charged(&authority), 0);
}
