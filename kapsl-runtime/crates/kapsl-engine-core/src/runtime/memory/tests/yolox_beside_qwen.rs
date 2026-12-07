// ---- run 9, check e: YOLOX on ORT's own arena beside a Qwen GGUF, through the lease ----
//
// Run 9 logged, at admission, `global_used=4,334,943,512` (the pool 1,669,332,992 B, Qwen
// 1,040,187,392 B and YOLOX's plan 1,625,423,128 B), and after the first continuous reconcile
// `global_used=5,863,897,648`: YOLOX charged 3,154,377,264 B, its plan plus 1,528,954,136 B, which is
// exactly the hold's shortfall. Under the tight 3,498,049,536 B budget the same reconcile was
// refused ("continuous reconciliation rejected ... external_planned=1528954136").

use crate::runtime::memory::device::{DeviceMemoryLease, DeviceMemoryManager};
use crate::runtime::memory::host::HostMemoryManager;
use crate::runtime::memory::tests::cpu_device_info;
use crate::runtime::memory::{
    external_cuda_report_from_backend, held_report, ArenaHold, AuthorityAccounting,
    MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryClaimSource, MemoryDomain,
    MemoryLease, MemoryOwner, MemoryPlan, ProviderMemoryLedger,
};
use kapsl_engine_api::{
    MemoryAllocationClass as BackendMemoryAllocationClass,
    MemoryAllocationSource as BackendMemoryAllocationSource, MemoryDomain as BackendMemoryDomain,
    MemoryReport as BackendMemoryReport,
};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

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
