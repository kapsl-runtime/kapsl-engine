//! Runtime overhead: attributed to a per-device runtime owner, outside every
//! model's claim.

use crate::runtime::memory::tests::{authority_with_provider_budget, cpu_device_info, GIB, MIB};
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryDomain, MemoryOwner, MemoryPlan,
};

#[test]
fn runtime_overhead_is_attributed_without_changing_any_domain() {
    let authority = MemoryAuthority::new(&cpu_device_info()).unwrap();
    let owner = MemoryOwner::new(46, 7);
    let mut plan = MemoryPlan::new();
    plan.push(MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        GIB,
    ));
    let mut lease = authority.admit(&plan).unwrap();
    lease.mark_committed();
    let host_before = authority.snapshot().domain(&MemoryDomain::Host).cloned();

    authority.record_runtime_overhead(0, 360 * MIB);

    let snapshot = authority.snapshot();
    let cuda0 = MemoryDomain::Cuda { device_id: 0 };
    let row = snapshot
        .rows
        .iter()
        .find(|row| row.owner.is_runtime())
        .expect("runtime overhead row");
    assert_eq!(row.domain, cuda0);
    assert_eq!(row.class, MemoryAllocationClass::RuntimeOverhead);
    assert_eq!(row.owner.runtime_device(), Some(0));
    assert_eq!(row.observed_bytes, 360 * MIB);
    assert_eq!(
        (row.planned_bytes, row.reserved_bytes, row.committed_bytes),
        (0, 0, 0),
        "attribution only: nothing is planned, reserved, or committed"
    );
    // Never confusable with a model or an external-KV participant.
    assert!(!row.owner.is_external_kv());
    assert!(row.owner.model_id >= MemoryOwner::RUNTIME_BASE);
    assert!(row.owner.model_id < MemoryOwner::EXTERNAL_KV_BASE);
    assert_eq!(
        snapshot
            .rows
            .iter()
            .filter(|row| !row.owner.is_runtime())
            .count(),
        1,
        "the model lease row is untouched"
    );
    // No admission-visible change to any pre-existing domain.
    assert_eq!(snapshot.domain(&MemoryDomain::Host).cloned(), host_before);

    // Zero clears it again.
    authority.record_runtime_overhead(0, 0);
    assert!(authority
        .snapshot()
        .rows
        .iter()
        .all(|row| !row.owner.is_runtime()));
    drop(lease);
}

#[test]
fn runtime_overhead_row_leaves_availability_unchanged_without_an_nvml_sample() {
    // No NVML sample is ever recorded here, so the domain's observed value
    // falls back to the sum of its attributed rows. The runtime row must not
    // be part of that sum, or an attribution-only row would shrink
    // `available` by the process overhead.
    let cuda0 = MemoryDomain::Cuda { device_id: 0 };
    let authority = authority_with_provider_budget(cuda0.clone(), 4 * GIB);
    let whole_budget = {
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::runtime(
            cuda0.clone(),
            MemoryOwner::new(1, 0),
            MemoryAllocationClass::PersistentWeights,
            4 * GIB,
        ));
        plan
    };
    let domain = |authority: &MemoryAuthority| {
        authority
            .snapshot()
            .domain(&MemoryDomain::Cuda { device_id: 0 })
            .cloned()
            .expect("cuda:0 domain")
    };
    let preflight = |authority: &MemoryAuthority| {
        let _operation = authority.operations.lock();
        authority.preflight_growth_locked(&whole_budget)
    };

    let before = domain(&authority);
    assert_eq!(before.available_bytes, 4 * GIB);
    assert_eq!(before.observed_bytes, 0);
    preflight(&authority).expect("the whole budget is requestable before the row");

    authority.record_runtime_overhead(0, 360 * MIB);

    let after = domain(&authority);
    assert_eq!(after, before, "the row must not change any domain figure");
    assert_eq!(after.available_bytes, 4 * GIB);
    assert_eq!(after.observed_bytes, 0);
    preflight(&authority).expect("the whole budget is still requestable after the row");

    // Still attributed: the row is visible and carries its bytes.
    let snapshot = authority.snapshot();
    let row = snapshot
        .rows
        .iter()
        .find(|row| row.owner.is_runtime())
        .expect("runtime overhead row");
    assert_eq!(row.observed_bytes, 360 * MIB);
}

#[test]
fn runtime_owners_are_per_device_and_never_alias_models() {
    let zero = MemoryOwner::runtime(0);
    let one = MemoryOwner::runtime(1);
    assert_ne!(zero, one);
    assert_eq!(zero.runtime_device(), Some(0));
    assert_eq!(one.runtime_device(), Some(1));
    assert_eq!(MemoryOwner::new(0, 0).runtime_device(), None);
    assert!(!MemoryOwner::new(0, 0).is_runtime());
    assert_eq!(zero.to_string(), "runtime (device 0)");
    assert!(!MemoryOwner::external_kv(0).unwrap().is_runtime());
}
