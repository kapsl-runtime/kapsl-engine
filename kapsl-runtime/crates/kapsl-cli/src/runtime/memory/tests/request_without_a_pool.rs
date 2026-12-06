// ---- run 9b, check o: a running model's request on a device with no physical pool ----
//
// With `KAPSL_GPU_DEVICE_POOL_DISABLED=1` (what check o set for its engine, and what every isolated
// worker runs with) the device manager keeps its ledger but materialises no pool. A request grows the
// lease by a runtime-managed KV claim; the pool-quota check used to treat "no pool" as an error, so the
// running Qwen answered HTTP 429 "runtime-managed CUDA claim for model 0 replica 0 targets device 0
// without a physical pool". Nothing in that path reads the sampling state.

use crate::runtime::memory::device::{DeviceMemoryLease, DeviceMemoryManager};
use crate::runtime::memory::host::HostMemoryManager;
use crate::runtime::memory::tests::{cpu_device_info, cuda0, set_sampling_ages, GIB};
use crate::runtime::memory::{
    AuthorityAccounting, MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryClaimSource,
    MemoryDomain, MemoryLease, MemoryOwner, MemoryPlan, ProviderMemoryLedger,
};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

const WEIGHTS: usize = 491_400_032;
const KV: usize = 16 * 1024 * 1024;

fn running_qwen(budget: usize) -> (Arc<DeviceMemoryManager>, MemoryLease) {
    let owner = MemoryOwner::new(0, 0);
    let manager = DeviceMemoryManager::for_ledger_tests(0, budget, 0);
    manager
        .reserve_for_tests(
            0,
            "gguf:0:weights",
            WEIGHTS,
            owner,
            MemoryAllocationClass::PersistentWeights,
        )
        .unwrap();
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
    let mut lease = MemoryLease::new(
        authority,
        vec![MemoryClaim {
            domain: cuda0(),
            owner,
            class: MemoryAllocationClass::PersistentWeights,
            bytes: WEIGHTS,
            source: MemoryClaimSource::External {
                allocation_id: "gguf:0:weights".to_string(),
            },
        }],
    );
    lease.cuda = vec![DeviceMemoryLease::for_ledger_tests(
        &manager,
        0,
        owner,
        &["gguf:0:weights"],
    )];
    lease.mark_committed();
    (manager, lease)
}

fn request_plan() -> MemoryPlan {
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        cuda0(),
        MemoryOwner::new(0, 0),
        MemoryAllocationClass::KvCache,
        KV,
    ));
    plan
}

#[test]
fn a_running_model_serves_a_request_when_the_device_has_no_pool() {
    let (_manager, mut lease) = running_qwen(4 * GIB);
    lease
        .grow(&request_plan())
        .unwrap_or_else(|error| panic!("run 9b logged HTTP 429: {error}"));
}

#[test]
fn a_running_model_keeps_serving_while_cuda_sampling_has_failed() {
    let (_manager, mut lease) = running_qwen(4 * GIB);
    // Armed 400 s ago, never a successful sample: failed, as in check o after +300 s.
    set_sampling_ages(&lease.authority, Some(400), None);
    assert_eq!(lease.authority.cuda_sampling_state().as_str(), "failed");
    lease
        .grow(&request_plan())
        .unwrap_or_else(|error| panic!("run 9b logged HTTP 429: {error}"));
    // New loads are still refused in that state: only running models are exempt.
    assert!(lease
        .authority
        .check_cuda_load_sampling(&request_plan())
        .is_err());
}

#[test]
fn a_request_beyond_the_domain_budget_is_still_refused_without_a_pool() {
    // The pool quota is gone, the authority's own budget is not: the 429 is replaced by the
    // limit that applies, not by unbounded growth.
    let (_manager, mut lease) = running_qwen(WEIGHTS + KV / 2);
    let error = lease
        .grow(&request_plan())
        .expect_err("16 MiB does not fit in 8 MiB of room");
    assert!(!error.contains("without a physical pool"), "{error}");
}

#[test]
fn a_device_the_manager_does_not_account_is_still_an_error() {
    let (_manager, mut lease) = running_qwen(4 * GIB);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Cuda { device_id: 7 },
        MemoryOwner::new(0, 0),
        MemoryAllocationClass::KvCache,
        KV,
    ));
    assert!(lease.grow(&plan).is_err());
}
