//! The arena hold: what a held claim keeps reserved while the backend's
//! report moves.

use crate::runtime::memory::tests::MIB;
use crate::runtime::memory::{
    device_budget, external_cuda_report_from_backend, held_report, stricter_available, ArenaHold,
    MemoryAllocationClass, MemoryClaim, MemoryClaimSource, MemoryDomain, MemoryOwner,
};
use kapsl_engine_api::{
    MemoryAllocationClass as BackendMemoryAllocationClass,
    MemoryAllocationSource as BackendMemoryAllocationSource, MemoryDomain as BackendMemoryDomain,
    MemoryReport as BackendMemoryReport,
};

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
