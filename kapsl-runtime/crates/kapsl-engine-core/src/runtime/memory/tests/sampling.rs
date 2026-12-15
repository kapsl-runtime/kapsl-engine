//! GPU sample staleness (MEM-03/04).

use crate::runtime::memory::host::HostMemoryManager;
use crate::runtime::memory::tests::{
    authority_with_budgets, cpu_device_info, cuda0, set_sampling_ages, GIB, MIB,
};
use crate::runtime::memory::{
    AuthorityAccounting, CudaSamplingState, MemoryAllocationClass, MemoryAuthority, MemoryClaim,
    MemoryDomain, MemoryDomainPolicy, MemoryOwner, MemoryPlan, ProviderMemoryLedger,
};
use crate::runtime::resources::{evaluate_authority_pressure_state, RuntimePressureConfig};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn cuda_available(authority: &MemoryAuthority) -> usize {
    authority
        .snapshot()
        .domain(&cuda0())
        .expect("cuda domain")
        .available_bytes
}

#[test]
fn sampling_state_thresholds() {
    let secs = |s| Some(Duration::from_secs(s));
    assert_eq!(CudaSamplingState::from_ages(None), CudaSamplingState::Fresh);
    assert_eq!(
        CudaSamplingState::from_ages(secs(44)),
        CudaSamplingState::Fresh
    );
    assert!(matches!(
        CudaSamplingState::from_ages(secs(45)),
        CudaSamplingState::Stale { .. }
    ));
    assert!(matches!(
        CudaSamplingState::from_ages(secs(300)),
        CudaSamplingState::Failed { .. }
    ));
}

fn cuda_plan_of(bytes: usize) -> MemoryPlan {
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        cuda0(),
        MemoryOwner::new(91, 0),
        MemoryAllocationClass::PersistentWeights,
        bytes,
    ));
    plan
}

#[test]
fn fresh_samples_and_hosts_without_a_sampler_gate_nothing() {
    let authority = authority_with_budgets(&[(cuda0(), 20 * GIB)]);
    set_sampling_ages(&authority, Some(600), Some(1));
    assert_eq!(cuda_available(&authority), 18 * GIB);
    assert_eq!(authority.cuda_sampling_state(), CudaSamplingState::Fresh);
    authority
        .check_cuda_load_sampling(&cuda_plan_of(18 * GIB))
        .expect("fresh samples leave the full room");
    // No sampler armed (CPU host, unit tests): never stale.
    set_sampling_ages(&authority, None, None);
    authority
        .check_cuda_load_sampling(&cuda_plan_of(18 * GIB))
        .expect("no sampler, no staleness");
}

#[test]
fn stale_samples_hold_back_a_margin_for_new_loads_instead_of_trusting_leases_alone() {
    let authority = authority_with_budgets(&[(cuda0(), 20 * GIB)]);
    set_sampling_ages(&authority, Some(600), Some(100));
    // 10% of the 20 GiB budget is held back from a new load: 18 -> 16 GiB.
    authority
        .check_cuda_load_sampling(&cuda_plan_of(16 * GIB))
        .expect("fits after the margin");
    let error = authority
        .check_cuda_load_sampling(&cuda_plan_of(17 * GIB))
        .expect_err("17 GiB > 16 GiB");
    assert!(error.contains("samples are 100s old"), "{error}");
    // The margin has a floor of 1 GiB on small budgets.
    let small = authority_with_budgets(&[(cuda0(), 4 * GIB)]);
    set_sampling_ages(&small, Some(600), Some(100));
    assert_eq!(
        CudaSamplingState::Stale {
            age: Duration::from_secs(60)
        }
        .clamp_available(2 * GIB, 4 * GIB),
        GIB
    );
    small
        .check_cuda_load_sampling(&cuda_plan_of(GIB))
        .expect("1 GiB fits the 1 GiB left");
    assert!(small
        .check_cuda_load_sampling(&cuda_plan_of(2 * GIB))
        .is_err());
}

#[test]
fn failed_sampling_refuses_new_cuda_loads_only_and_recovers() {
    let authority = authority_with_budgets(&[(cuda0(), 20 * GIB)]);
    // Armed 400 s ago, never a successful sample.
    set_sampling_ages(&authority, Some(400), None);
    assert_eq!(authority.cuda_sampling_state().as_str(), "failed");
    let error = authority
        .check_cuda_load_sampling(&cuda_plan_of(MIB))
        .expect_err("fail closed");
    assert!(error.contains("sampling has failed"), "{error}");
    // A plan with no CUDA bytes (a host model) is not gated.
    authority
        .check_cuda_load_sampling(&MemoryPlan::new())
        .expect("no CUDA claim");
    // A sample arrives: new loads are admitted again.
    authority.accounting.lock().cuda_last_observed_at = Some(Instant::now());
    assert_eq!(authority.cuda_sampling_state(), CudaSamplingState::Fresh);
    authority
        .check_cuda_load_sampling(&cuda_plan_of(MIB))
        .expect("recovered");
}

#[test]
fn stale_sampling_leaves_snapshots_pressure_and_running_models_alone() {
    // The snapshot feeds the pressure state, KV policy, autoscaling and the
    // request-time growth of models that are already admitted. A dead
    // sampler must not shrink any of them (that would shed traffic from
    // healthy models); only the new-load gate reacts.
    let authority = authority_with_budgets(&[(cuda0(), 20 * GIB)]);
    set_sampling_ages(&authority, Some(600), Some(1));
    let fresh = authority.snapshot();
    let fresh_pressure =
        evaluate_authority_pressure_state(&fresh, 0.0, &RuntimePressureConfig::from_env());
    set_sampling_ages(&authority, Some(600), None);
    assert_eq!(authority.cuda_sampling_state().as_str(), "failed");
    let failed = authority.snapshot();
    assert_eq!(failed.domain(&cuda0()), fresh.domain(&cuda0()));
    assert_eq!(cuda_available(&authority), 18 * GIB);
    assert_eq!(
        evaluate_authority_pressure_state(&failed, 0.0, &RuntimePressureConfig::from_env()),
        fresh_pressure
    );
    // Request-time growth on the host of an admitted owner still works.
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        MemoryOwner::new(92, 0),
        MemoryAllocationClass::ModelSession,
        MIB,
    ));
    let mut lease = authority.admit(&plan).expect("host model admitted");
    lease
        .grow(&plan)
        .expect("request-time growth is not gated by GPU sampling");
}

#[test]
fn observing_gpu_memory_refreshes_the_sample_clock() {
    let host = HostMemoryManager::new(&cpu_device_info());
    let domain_budgets = HashMap::from([
        (MemoryDomain::Host, host.budget().safe_bytes),
        (cuda0(), 20 * GIB),
    ]);
    let authority = Arc::new(MemoryAuthority {
        host,
        #[cfg(feature = "gpu-device-pool")]
        cuda: None,
        providers: Arc::new(ProviderMemoryLedger::with_budgets(HashMap::new())),
        operations: Mutex::new(()),
        accounting: Mutex::new(AuthorityAccounting::default()),
        next_lease_id: AtomicU64::new(1),
        device_domains: HashMap::from([(
            0usize,
            MemoryDomainPolicy {
                domain: cuda0(),
                budget_bytes: 20 * GIB,
            },
        )]),
        domain_budgets,
        live_ceiling: Mutex::new(HashMap::new()),
    });
    authority.expect_cuda_sampling();
    {
        let mut accounting = authority.accounting.lock();
        accounting.cuda_sampling_armed_at = Some(Instant::now() - Duration::from_secs(400));
    }
    assert_eq!(authority.cuda_sampling_state().as_str(), "failed");
    authority.observe_cuda_memory_by_device(&HashMap::from([(0usize, GIB)]));
    assert_eq!(authority.cuda_sampling_state(), CudaSamplingState::Fresh);
    authority.accounting.lock().cuda_last_observed_at =
        Some(Instant::now() - Duration::from_secs(60));
    assert_eq!(authority.cuda_sampling_state().as_str(), "stale");
    authority.observe_cuda_memory_total(GIB);
    assert_eq!(authority.cuda_sampling_state(), CudaSamplingState::Fresh);
}
