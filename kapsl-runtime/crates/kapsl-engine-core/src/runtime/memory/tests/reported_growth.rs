//! A continuous reconcile against the device ledger, through the lease.
//!
//! `DeviceMemoryLease::reconcile_report` sets the ledger charge of each allocation the
//! lease owns to the bytes the backend reports. The authority's own row then grows to
//! match, and that growth must not be reserved in the ledger a second time. GPU run 9
//! showed the double charge: one model's growth was charged again as a request-lifetime
//! lease, and under a tight budget the second charge was refused ("continuous
//! reconciliation rejected").
//!
//! The figures are from that run: a vision model's two rows beside a Qwen GGUF.

use crate::runtime::memory::device::{DeviceMemoryLease, DeviceMemoryManager};
use crate::runtime::memory::host::HostMemoryManager;
use crate::runtime::memory::tests::cpu_device_info;
use crate::runtime::memory::{
    AuthorityAccounting, MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryClaimSource,
    MemoryDomain, MemoryLease, MemoryOwner, MemoryPlan, ProviderMemoryLedger,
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
// What the backend held after the load (run 9 `after` snapshot): 96,468,992 B.
const WEIGHTS: usize = 29_360_128;
const WORKSPACE: usize = 67_108_864;
const REPORTED: usize = WEIGHTS + WORKSPACE;
// Qwen's ledger rows (run 9): 1,038,077,440 B lease plus the 2,109,952 B residual.
const QWEN: usize = 1_040_187_392;
// Run 9's two set-ups, as (budget, pool): a 22.4 GB budget with the auto pool at
// 1,592 MiB, and a tight budget with the pool at 512 MiB.
const ROOMY: (usize, usize) = (22_440_339_047, 1_669_332_992);
const TIGHT: (usize, usize) = (3_498_049_536, 536_870_912);

struct Case {
    manager: Arc<DeviceMemoryManager>,
    lease: MemoryLease,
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

/// One sample: the backend's weights and workspace rows.
fn report(weights: usize, workspace: usize) -> BackendMemoryReport {
    BackendMemoryReport {
        allocations: vec![
            backend_row(
                WEIGHTS_ID,
                BackendMemoryAllocationClass::PersistentWeights,
                weights,
            ),
            backend_row(
                WORKSPACE_ID,
                BackendMemoryAllocationClass::TransientWorkspace,
                workspace,
            ),
        ],
    }
}

/// The state after a load: the ledger carries Qwen and the model at the bytes its
/// backend reported (what `MemoryAdmission::reconcile` leaves), and the lease's claims
/// are the reported rows.
fn loaded((budget, pool): (usize, usize)) -> Case {
    let owner = MemoryOwner::new(1, 0);
    let manager = DeviceMemoryManager::for_ledger_tests(0, budget, pool);
    for (id, bytes, row_owner, class) in [
        (
            "qwen",
            QWEN,
            MemoryOwner::new(0, 0),
            MemoryAllocationClass::PersistentWeights,
        ),
        (
            WEIGHTS_ID,
            WEIGHTS,
            owner,
            MemoryAllocationClass::PersistentWeights,
        ),
        (
            WORKSPACE_ID,
            WORKSPACE,
            owner,
            MemoryAllocationClass::TransientWorkspace,
        ),
    ] {
        manager
            .reserve_for_tests(0, id, bytes, row_owner, class)
            .unwrap();
        manager.reconcile_for_tests(0, id, bytes).unwrap();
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
    let claims = MemoryPlan::from_backend_report(owner, &report(WEIGHTS, WORKSPACE))
        .claims()
        .to_vec();
    let mut lease = MemoryLease::new(authority, claims);
    lease.cuda = vec![DeviceMemoryLease::for_ledger_tests(
        &manager,
        0,
        owner,
        &[WEIGHTS_ID, WORKSPACE_ID],
    )];
    lease.mark_committed();
    Case {
        manager,
        lease,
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
fn a_reconcile_with_the_same_report_leaves_the_ledger_as_it_was() {
    for setup in [ROOMY, TIGHT] {
        let mut case = loaded(setup);
        let at_load = case.manager.ledger_used_for_tests(0);
        assert_eq!(at_load, case.pool + QWEN + REPORTED);

        case.lease
            .reconcile(&report(WEIGHTS, WORKSPACE))
            .expect("the reconcile fits");

        assert_eq!(case.manager.ledger_used_for_tests(0), at_load);
        assert_eq!(
            case.manager.ledger_available_bytes(0),
            Some(case.budget - at_load)
        );
        assert_eq!(lease_cuda_rows(&case.lease), REPORTED);
    }
}

#[test]
fn a_growing_report_is_charged_for_the_growth_only() {
    const GROWTH: usize = 100 * 1024 * 1024;
    let mut case = loaded(ROOMY);
    let before = case.manager.ledger_used_for_tests(0);

    case.lease
        .reconcile(&report(WEIGHTS, WORKSPACE + GROWTH))
        .unwrap();

    assert_eq!(case.manager.ledger_used_for_tests(0), before + GROWTH);
    assert_eq!(lease_cuda_rows(&case.lease), REPORTED + GROWTH);
}

#[test]
fn a_growth_that_fits_the_budget_once_is_not_refused() {
    // The tight set-up has 1,824,522,240 B free after the load: a growth of 1 GB fits
    // once and would not fit a second time.
    const GROWTH: usize = 1_000_000_000;
    let mut case = loaded(TIGHT);
    let free = case.manager.ledger_available_bytes(0).unwrap();
    assert_eq!(free, 1_824_522_240);
    const { assert!(GROWTH < 1_824_522_240 && 2 * GROWTH > 1_824_522_240) };

    case.lease
        .reconcile(&report(WEIGHTS, WORKSPACE + GROWTH))
        .unwrap_or_else(|error| panic!("the growth was charged twice: {error}"));

    assert_eq!(case.manager.ledger_available_bytes(0), Some(free - GROWTH));
    assert_eq!(lease_cuda_rows(&case.lease), REPORTED + GROWTH);
}

#[test]
fn what_available_bytes_reports_is_what_the_ledger_admits() {
    // The reported figure and admission read the same ledger: a claim of exactly the
    // reported room is admitted, one byte more is refused, after the reconcile.
    for setup in [ROOMY, TIGHT] {
        let mut case = loaded(setup);
        case.lease.reconcile(&report(WEIGHTS, WORKSPACE)).unwrap();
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
            "one byte over the reported room is refused (budget {})",
            case.budget
        );
        let lease = case.manager.admit_transient(&claim(reported));
        assert!(
            lease.is_ok(),
            "exactly the reported room is admitted (budget {})",
            case.budget
        );
    }
}
