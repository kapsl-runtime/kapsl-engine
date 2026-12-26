use crate::runtime::memory::device::pack_bytes_in;
use crate::runtime::memory::device::{
    arena_region_usage, auto_pool_requires_rematerialization, auto_safe_budget_from_inputs,
    default_guarantee, default_guarantee_share, elastic_kv_by_default, guarantees_held_for_others,
    init_error_means_no_visible_device, parse_nonnegative_cuda_bytes, pool_admission_refusal,
    pool_floor_refusal, pool_owner_metric_label, pool_snapshot_metrics, reservation_outcome,
    resolve_device_pool_mode_values, unprotected_free_bytes, untracked_observed_bytes,
    DeviceMemoryBootstrapPlan, DevicePoolMode, PoolRefusal, ReservationOutcome,
};
use crate::runtime::memory::{classify_external_allocation, MemoryAllocationClass, MemoryOwner};
use kapsl_hal::cuda_ordinal::CudaMatch;
use kapsl_hal::gpu_arena::{
    GpuDevicePoolSnapshot, PoolAllocationClass, PoolBackend, PoolOwner, PoolOwnerSnapshot,
};

fn admitted(owner: PoolOwner, usage_bytes: usize, guaranteed_bytes: usize) -> PoolOwnerSnapshot {
    PoolOwnerSnapshot {
        owner,
        usage_bytes,
        guaranteed_bytes,
        max_bytes: 2_400,
        admitted: true,
        allocatable_bytes: 0,
    }
}

fn pool_snapshot(capacity_bytes: usize, owners: Vec<PoolOwnerSnapshot>) -> GpuDevicePoolSnapshot {
    let allocated_bytes = owners.iter().map(|owner| owner.usage_bytes).sum();
    GpuDevicePoolSnapshot {
        capacity_bytes,
        allocated_bytes,
        live_allocation_count: owners.len(),
        free_bytes: capacity_bytes - allocated_bytes,
        free_range_count: 1,
        largest_free_range_bytes: capacity_bytes - allocated_bytes,
        fragmentation_ratio: 0.0,
        owners,
    }
}

/// The labels of three backend packs.
const ONNX_POOL_BACKEND: PoolBackend = PoolBackend::from_static("onnx");
const LLAMA_CPP_POOL_BACKEND: PoolBackend = PoolBackend::from_static("llama-cpp");
const MOCK_POOL_BACKEND: PoolBackend = PoolBackend::from_static("mock-pack");

const STT: PoolOwner = PoolOwner::new(
    ONNX_POOL_BACKEND,
    1,
    0,
    PoolAllocationClass::PersistentWeights,
);
const LLM: PoolOwner = PoolOwner::new(
    LLAMA_CPP_POOL_BACKEND,
    2,
    0,
    PoolAllocationClass::PersistentWeights,
);
const LLM_KV: PoolOwner =
    PoolOwner::new(LLAMA_CPP_POOL_BACKEND, 2, 0, PoolAllocationClass::KvCache);
const TTS: PoolOwner = PoolOwner::new(
    ONNX_POOL_BACKEND,
    3,
    0,
    PoolAllocationClass::PersistentWeights,
);
const DETECTOR: PoolOwner = PoolOwner::new(
    ONNX_POOL_BACKEND,
    4,
    0,
    PoolAllocationClass::PersistentWeights,
);

/// The pool of #250 scaled to 2,400 bytes: three residents with the default
/// guarantee of a quarter (600). The llama.cpp one has grown past its quarter,
/// across two allocation classes. 900 bytes are in use and 1,500 are free.
fn pool_with_a_resident_above_its_share() -> GpuDevicePoolSnapshot {
    pool_snapshot(
        2_400,
        vec![
            admitted(STT, 100, 600),
            admitted(LLM, 500, 600),
            admitted(LLM_KV, 200, 600),
            admitted(TTS, 100, 600),
        ],
    )
}

#[test]
fn a_default_guarantee_shrinks_to_what_the_pool_can_still_protect() {
    let snapshot = pool_with_a_resident_above_its_share();
    // The llama.cpp workload uses 700 of its 600, so it holds nothing back.
    assert_eq!(
        guarantees_held_for_others(&snapshot, DETECTOR),
        vec![(STT, 500), (TTS, 500)]
    );
    assert_eq!(unprotected_free_bytes(&snapshot, DETECTOR), 500);

    // Admission used to ask for the full quarter. The pool refuses a
    // guarantee that does not fit beside the 1,000 bytes already held.
    let share = default_guarantee_share(2_400, 2_400, 0);
    assert_eq!(share, 600);
    assert!(1_000 + share > snapshot.free_bytes);
    // The default now asks for what is left, which the pool accepts.
    let guaranteed = default_guarantee(2_400, 2_400, 0, &snapshot, DETECTOR);
    assert_eq!(guaranteed, 500);
    assert!(1_000 + guaranteed <= snapshot.free_bytes);

    // A workload's own guarantee is not held against it.
    assert_eq!(unprotected_free_bytes(&snapshot, STT), 1_000);
    // An emptier pool still gives the full quarter, capped by the maximum.
    let quiet = pool_snapshot(2_400, vec![admitted(STT, 100, 600)]);
    assert_eq!(default_guarantee(2_400, 2_400, 0, &quiet, DETECTOR), 600);
    assert_eq!(default_guarantee(2_400, 256, 0, &quiet, DETECTOR), 256);
    // Nothing left to protect is a guarantee of zero, not a refusal.
    let full = pool_snapshot(
        2_400,
        vec![
            admitted(STT, 0, 600),
            admitted(LLM, 0, 600),
            admitted(TTS, 0, 600),
            admitted(
                PoolOwner::new(MOCK_POOL_BACKEND, 5, 0, PoolAllocationClass::KvCache),
                0,
                600,
            ),
        ],
    );
    assert_eq!(default_guarantee(2_400, 2_400, 0, &full, DETECTOR), 0);
}

#[test]
fn a_default_guarantee_is_what_the_load_plans_so_a_fifth_model_still_fits() {
    const POOL: usize = 1_200;
    let fourth = PoolOwner::new(MOCK_POOL_BACKEND, 5, 0, PoolAllocationClass::KvCache);
    // #538: with a quarter each, four models that use 80 bytes reserved the
    // whole pool. A fifth got a guarantee of nothing, and every free byte
    // was held for someone else.
    let quarters = pool_snapshot(
        POOL,
        vec![
            admitted(STT, 80, 300),
            admitted(LLM, 80, 300),
            admitted(TTS, 80, 300),
            admitted(fourth, 80, 300),
        ],
    );
    assert_eq!(unprotected_free_bytes(&quarters, DETECTOR), 0);
    // Each guarantees what its load planned instead, and the fifth gets its
    // own plan.
    let planned = pool_snapshot(
        POOL,
        vec![
            admitted(STT, 80, 100),
            admitted(LLM, 80, 100),
            admitted(TTS, 80, 100),
            admitted(fourth, 80, 100),
        ],
    );
    assert_eq!(unprotected_free_bytes(&planned, DETECTOR), 800);
    assert_eq!(default_guarantee(POOL, POOL, 100, &planned, DETECTOR), 100);

    // A plan is capped at a quarter of the pool and at the maximum; a load
    // that plans nothing gets the quarter.
    assert_eq!(default_guarantee_share(POOL, POOL, 100), 100);
    assert_eq!(default_guarantee_share(POOL, POOL, 1_000), 300);
    assert_eq!(default_guarantee_share(POOL, 50, 100), 50);
    assert_eq!(default_guarantee_share(POOL, POOL, 0), 300);
}

#[test]
fn a_workload_that_is_not_admitted_holds_no_guarantee() {
    let mut leaving = admitted(TTS, 0, 600);
    leaving.admitted = false;
    let snapshot = pool_snapshot(2_400, vec![admitted(STT, 100, 600), leaving]);
    assert_eq!(
        guarantees_held_for_others(&snapshot, DETECTOR),
        vec![(STT, 500)]
    );
}

#[test]
fn a_refused_pool_admission_says_who_the_free_bytes_are_held_for() {
    let snapshot = pool_with_a_resident_above_its_share();
    let message = pool_admission_refusal(
        DETECTOR,
        0,
        600,
        "KAPSL_GPU_PACK_GUARANTEED_BYTES (onnx=<bytes>)",
        &snapshot,
    );
    assert_eq!(
        message,
        "device-pool admission for onnx model 4 replica 0 on CUDA device 0 was refused: \
             its guarantee of 600 bytes does not fit in the 500 bytes of the pool that are free \
             and not held for another workload (pool capacity 2400, free 1500, held for unused \
             guarantees 1000: onnx model 1 replica 0 holds 500, onnx model 3 replica 0 holds 500). \
             Lower KAPSL_GPU_PACK_GUARANTEED_BYTES (onnx=<bytes>) or the other workloads' guarantees, or give \
             the pool more memory (KAPSL_GPU_DEVICE_POOL_BYTES)"
    );
}

#[test]
fn a_process_that_sees_no_device_gets_an_empty_enumeration_that_hides_every_device() {
    use cudarc::driver::sys::CUresult;
    use kapsl_hal::cuda_ordinal::{CudaOrdinalMap, EngineCudaDevice};

    // `CUDA_VISIBLE_DEVICES=""`: `cuInit` fails with this code.
    assert!(init_error_means_no_visible_device(
        CUresult::CUDA_ERROR_NO_DEVICE
    ));
    // Every other failure leaves the question unanswered.
    for code in [
        CUresult::CUDA_ERROR_OUT_OF_MEMORY,
        CUresult::CUDA_ERROR_NOT_INITIALIZED,
        CUresult::CUDA_ERROR_SYSTEM_DRIVER_MISMATCH,
        CUresult::CUDA_ERROR_UNKNOWN,
    ] {
        assert!(!init_error_means_no_visible_device(code), "{code:?}");
    }

    let engine = [0, 1].map(|id| EngineCudaDevice {
        id,
        pci_bus_id: Some(format!("00000000:0{}:00.0", id + 2)),
    });
    let map = CudaOrdinalMap::build(&engine, &[]);
    for device in &engine {
        assert_eq!(map.status(device.id), Some(&CudaMatch::Hidden));
    }
}

#[test]
fn internal_disable_wins_over_every_public_pool_setting() {
    assert_eq!(
        resolve_device_pool_mode_values(true, Some(8), Some(("MODE", "auto"))).unwrap(),
        DevicePoolMode::Off
    );
}

#[test]
fn kv_is_elastic_by_default_only_where_the_operator_left_the_pool_alone() {
    let implicit = DevicePoolMode::Auto { explicit: false };
    assert!(elastic_kv_by_default(implicit, || true));
    assert!(!elastic_kv_by_default(implicit, || false));
    for set_up in [
        DevicePoolMode::Auto { explicit: true },
        DevicePoolMode::Fixed(1 << 30),
        DevicePoolMode::Off,
    ] {
        // The device is not even tried.
        assert!(!elastic_kv_by_default(set_up, || panic!("tried")));
    }
}

#[test]
fn a_device_is_tried_for_elastic_kv_only_when_a_model_depends_on_it() {
    let demand = |plan: &dyn Fn(&mut DeviceMemoryBootstrapPlan)| {
        let mut bootstrap = DeviceMemoryBootstrapPlan::default();
        plan(&mut bootstrap);
        bootstrap.demand(0)
    };
    let untried = || -> bool { panic!("tried") };
    assert!(!demand(&|_| {}).resolved(untried).wants_pool);
    let pooled = demand(&|plan| {
        plan.mark_pool_consumer(0);
        plan.add_pooled_allocation(0, "model", 100);
    });
    assert!(pooled.resolved(untried).wants_pool);

    let depends = |plan: &mut DeviceMemoryBootstrapPlan| {
        plan.mark_pool_consumer_without_elastic_kv(0);
    };
    assert!(demand(&depends).resolved(|| false).wants_pool);
    assert!(!demand(&depends).resolved(|| true).wants_pool);
    // Another model on the device still wants the pool.
    let both = |plan: &mut DeviceMemoryBootstrapPlan| {
        depends(plan);
        plan.mark_pool_consumer(0);
    };
    assert!(demand(&both).resolved(|| true).wants_pool);
}

#[test]
fn memory_that_may_be_elastic_is_planned_in_the_pool_or_beside_it() {
    let mut bootstrap = DeviceMemoryBootstrapPlan::default();
    bootstrap.add_external_allocation(0, "weights", 10);
    bootstrap.add_pooled_allocation_unless_elastic(0, "model", 300);
    bootstrap.add_pooled_allocation_unless_elastic(0, "model", 200);
    bootstrap.add_pooled_allocation_unless_elastic(0, "other", 50);
    assert_eq!(bootstrap.implicit_pool_demand(0, false), Some((350, 10)));
    // No model needs the pool.
    assert_eq!(bootstrap.implicit_pool_demand(0, true), None);

    // One that does finds the elastic memory counted beside its own.
    bootstrap.mark_pool_consumer(0);
    bootstrap.add_pooled_allocation(0, "pooled", 1000);
    assert_eq!(bootstrap.implicit_pool_demand(0, true), Some((1000, 360)));
    assert_eq!(bootstrap.implicit_pool_demand(0, false), Some((1350, 10)));
}

#[test]
fn no_configured_mode_or_bytes_is_implicit_automatic_sizing() {
    assert_eq!(
        resolve_device_pool_mode_values(false, None, None).unwrap(),
        DevicePoolMode::Auto { explicit: false }
    );
}

#[test]
fn exact_bytes_remain_a_fixed_override() {
    assert_eq!(
        resolve_device_pool_mode_values(false, Some(4096), None).unwrap(),
        DevicePoolMode::Fixed(4096)
    );
    assert_eq!(
        resolve_device_pool_mode_values(
            false,
            Some(4096),
            Some(("KAPSL_GPU_DEVICE_POOL_MODE", "fixed")),
        )
        .unwrap(),
        DevicePoolMode::Fixed(4096)
    );
}

#[test]
fn mode_conflicts_are_rejected_instead_of_silently_resizing() {
    let error = resolve_device_pool_mode_values(
        false,
        Some(4096),
        Some(("KAPSL_GPU_DEVICE_POOL_MODE", "auto")),
    )
    .unwrap_err();
    assert!(error.contains("conflicts"), "{error}");

    let error =
        resolve_device_pool_mode_values(false, None, Some(("KAPSL_GPU_DEVICE_POOL_MODE", "fixed")))
            .unwrap_err();
    assert!(error.contains("requires"), "{error}");

    let error = resolve_device_pool_mode_values(
        false,
        Some(4096),
        Some(("KAPSL_GPU_DEVICE_POOL_MODE_0", "off")),
    )
    .unwrap_err();
    assert!(error.contains("conflicts"), "{error}");
}

#[test]
fn explicit_mode_is_case_insensitive_and_invalid_values_fail() {
    assert_eq!(
        resolve_device_pool_mode_values(
            false,
            None,
            Some(("KAPSL_GPU_DEVICE_POOL_MODE", " AuTo ")),
        )
        .unwrap(),
        DevicePoolMode::Auto { explicit: true }
    );
    assert_eq!(
        resolve_device_pool_mode_values(false, None, Some(("KAPSL_GPU_DEVICE_POOL_MODE", "off")),)
            .unwrap(),
        DevicePoolMode::Off
    );
    assert!(resolve_device_pool_mode_values(
        false,
        None,
        Some(("KAPSL_GPU_DEVICE_POOL_MODE", "elastic")),
    )
    .unwrap_err()
    .contains("expected auto, fixed, or off"));
}

#[test]
fn unpooled_reserve_parser_accepts_zero_and_binary_suffixes() {
    assert_eq!(parse_nonnegative_cuda_bytes("0"), Some(0));
    assert_eq!(
        parse_nonnegative_cuda_bytes("2g"),
        Some(2 * 1024 * 1024 * 1024)
    );
    assert_eq!(parse_nonnegative_cuda_bytes("8Gi"), None);
}

#[test]
fn bootstrap_deduplicates_stable_external_allocations() {
    let mut bootstrap = DeviceMemoryBootstrapPlan::default();
    bootstrap.mark_pool_consumer(2);
    bootstrap.add_external_allocation(2, "weights:model", 100);
    bootstrap.add_external_allocation(2, "weights:model", 80);
    bootstrap.add_external_allocation(2, "weights:other", 50);
    bootstrap.add_pooled_allocation(2, "onnx:model", 400);
    bootstrap.add_pooled_allocation(2, "onnx:model", 300);

    let demand = bootstrap.demand(2);
    assert!(demand.wants_pool);
    assert_eq!(demand.planned_external_bytes(), 150);
    assert_eq!(demand.minimum_pool_bytes(), 400);
}

#[test]
fn dynamic_auto_pool_growth_is_demand_driven_and_never_shrinks() {
    const MIB: usize = 1024 * 1024;
    assert!(auto_pool_requires_rematerialization(
        512 * MIB,
        5 * 1024 * MIB
    ));
    assert!(!auto_pool_requires_rematerialization(
        5 * 1024 * MIB,
        512 * MIB
    ));
    assert!(!auto_pool_requires_rematerialization(
        5 * 1024 * MIB,
        5 * 1024 * MIB
    ));
}

#[test]
fn partial_report_retains_unreported_reservations() {
    // Weights reported, scratch omitted, nothing else of that class: keep.
    assert_eq!(
        reservation_outcome(None, true, false),
        ReservationOutcome::Retain
    );
}

#[test]
fn reported_reservation_reconciles_to_the_reported_bytes() {
    assert_eq!(
        reservation_outcome(Some(7), true, false),
        ReservationOutcome::Reconcile(7)
    );
    // A reported zero still reconciles (and so shrinks) the row.
    assert_eq!(
        reservation_outcome(Some(0), true, true),
        ReservationOutcome::Reconcile(0)
    );
}

#[test]
fn empty_report_releases_every_reservation_as_before() {
    // The "no telemetry" signal: legacy behaviour is unchanged.
    assert_eq!(
        reservation_outcome(None, false, false),
        ReservationOutcome::Release
    );
}

#[test]
fn renamed_allocation_of_the_same_class_releases_the_planned_one() {
    // Planned `gguf-kv:<key>` vs reported `gguf:active-kv`: the report
    // carries a KV allocation under another id, so the planned row would
    // otherwise be charged on top of the reported one.
    assert_eq!(
        reservation_outcome(None, true, true),
        ReservationOutcome::Release
    );
    assert_eq!(
        classify_external_allocation("gguf-kv:/m.gguf"),
        classify_external_allocation("gguf:active-kv")
    );
    assert_ne!(
        classify_external_allocation("gguf-scratch:/m.gguf"),
        classify_external_allocation("gguf:active-kv")
    );
}

#[test]
fn retained_unreported_reservation_is_not_double_counted_as_residual() {
    const MIB: usize = 1024 * 1024;
    // The load grew device usage by 1,000 MiB: 400 weights reported, 600
    // transient workspace admitted but not reported. Keeping the workspace
    // reservation means it must come out of the residual, or the same
    // bytes would be charged twice (once planned, once as runtime-observed).
    let reported = 400 * MIB;
    let retained_unreported = 600 * MIB;
    assert_eq!(
        untracked_observed_bytes(1_000 * MIB, reported + retained_unreported, 0),
        0
    );
    // Genuine overhead beyond both is still attributed.
    assert_eq!(
        untracked_observed_bytes(1_360 * MIB, reported + retained_unreported, 0),
        360 * MIB
    );
}

#[test]
fn automatic_safe_budget_clamps_to_cap_and_live_free_memory() {
    const GIB: usize = 1024 * 1024 * 1024;
    let (budget, reserve) = auto_safe_budget_from_inputs(24 * GIB, Some(16 * GIB), 12 * GIB);
    assert_eq!(reserve, 16 * GIB / 10);
    assert_eq!(budget, 12 * GIB - reserve);

    let (budget, reserve) = auto_safe_budget_from_inputs(4 * GIB, None, 256 * 1024 * 1024);
    assert_eq!(reserve, 512 * 1024 * 1024);
    assert_eq!(budget, 0);
}

#[test]
fn load_sampling_does_not_double_charge_runtime_allocations() {
    // The physical sample includes backend weights, a runtime-owned shared
    // KV pool provisioned during load, and a small unreported overhead.
    assert_eq!(untracked_observed_bytes(10_400, 1_650, 8_250), 500);
    assert_eq!(untracked_observed_bytes(10_400, 1_650, 0), 8_750);

    // Conservative accounting saturates instead of underflowing when the
    // reported and separately-authorized rows cover the full sample.
    assert_eq!(untracked_observed_bytes(100, 80, 30), 0);
}

#[test]
fn pool_owner_metric_labels_are_stable_and_include_model_identity() {
    assert_eq!(
        pool_owner_metric_label(PoolOwner::new(
            ONNX_POOL_BACKEND,
            11,
            2,
            PoolAllocationClass::TransientWorkspace
        )),
        "onnx:11:2:transient-workspace"
    );
    assert_eq!(
        pool_owner_metric_label(PoolOwner::new(
            LLAMA_CPP_POOL_BACKEND,
            42,
            3,
            PoolAllocationClass::KvCache
        )),
        "llama-cpp:42:3:kv-cache"
    );
    assert_eq!(
        pool_owner_metric_label(PoolOwner::unattributed(
            MOCK_POOL_BACKEND,
            PoolAllocationClass::ExternallyOwned
        )),
        "mock-pack:unattributed:externally-owned"
    );
}

#[test]
fn arena_region_preserves_mixed_and_unattributed_logical_owners() {
    let owners = [
        PoolOwner::new(
            ONNX_POOL_BACKEND,
            1,
            2,
            PoolAllocationClass::TransientWorkspace,
        ),
        PoolOwner::new(LLAMA_CPP_POOL_BACKEND, 3, 4, PoolAllocationClass::KvCache),
        PoolOwner::unattributed(MOCK_POOL_BACKEND, PoolAllocationClass::BlockTable),
    ];
    let usage = arena_region_usage(kapsl_hal::gpu_arena::GpuDevicePoolSnapshot {
        capacity_bytes: 4096,
        allocated_bytes: 768,
        live_allocation_count: 3,
        free_bytes: 3328,
        free_range_count: 2,
        largest_free_range_bytes: 2048,
        fragmentation_ratio: 1.0 - 2048.0 / 3328.0,
        owners: owners
            .into_iter()
            .map(|owner| kapsl_hal::gpu_arena::PoolOwnerSnapshot {
                owner,
                usage_bytes: 256,
                guaranteed_bytes: 0,
                max_bytes: 4096,
                admitted: true,
                allocatable_bytes: 2048,
            })
            .collect(),
    });
    assert_eq!(usage.committed_bytes, 4096);
    assert_eq!(usage.logical_allocated_bytes, Some(768));
    assert_eq!(usage.reusable_bytes, Some(3328));
    assert_eq!(usage.largest_free_range_bytes, Some(2048));
    assert_eq!(usage.virtual_reserved_bytes, 0);
    assert_eq!(usage.owners[0].owner, Some(MemoryOwner::new(1, 2)));
    assert_eq!(usage.owners[0].backend, "onnx");
    assert_eq!(usage.owners[1].owner, Some(MemoryOwner::new(3, 4)));
    assert_eq!(usage.owners[1].class, MemoryAllocationClass::KvCache);
    assert_eq!(usage.owners[2].owner, None);
    assert_eq!(usage.owners[2].backend, "mock-pack");
    assert_eq!(usage.owners[2].class, MemoryAllocationClass::BlockTable);
}

#[test]
fn pool_snapshot_maps_every_live_and_owner_metric() {
    let metrics = pool_snapshot_metrics(kapsl_hal::gpu_arena::GpuDevicePoolSnapshot {
        capacity_bytes: 1_000,
        allocated_bytes: 400,
        live_allocation_count: 3,
        free_bytes: 600,
        free_range_count: 2,
        largest_free_range_bytes: 500,
        fragmentation_ratio: 1.0 / 6.0,
        owners: vec![kapsl_hal::gpu_arena::PoolOwnerSnapshot {
            owner: PoolOwner::new(LLAMA_CPP_POOL_BACKEND, 9, 4, PoolAllocationClass::KvCache),
            usage_bytes: 400,
            guaranteed_bytes: 300,
            max_bytes: 800,
            admitted: true,
            allocatable_bytes: 400,
        }],
    });

    assert_eq!(metrics.allocated_bytes, 400);
    assert_eq!(metrics.live_allocations, 3);
    assert_eq!(metrics.free_bytes, 600);
    assert_eq!(metrics.free_ranges, 2);
    assert_eq!(metrics.largest_free_range_bytes, 500);
    assert_eq!(metrics.fragmentation_ratio, 1.0 / 6.0);
    assert_eq!(metrics.owners.len(), 1);
    assert_eq!(metrics.owners[0].owner, "llama-cpp:9:4:kv-cache");
    assert_eq!(metrics.owners[0].usage_bytes, 400);
    assert_eq!(metrics.owners[0].guaranteed_bytes, 300);
    assert_eq!(metrics.owners[0].max_bytes, 800);
    assert!(metrics.owners[0].admitted);
    assert_eq!(metrics.owners[0].allocatable_bytes, 400);
}

#[test]
fn a_pool_refusal_names_the_need_the_pool_and_the_ledger() {
    // The check-i numbers: a 600 MB ONNX model at 4 sessions against a
    // 256 MiB pool on a budget cut to 1463812096 bytes.
    let message = PoolRefusal {
        capacity_bytes: 268_435_456,
        free_bytes: 268_435_456,
        budget_bytes: Some(1_463_812_096),
        available_bytes: Some(155_189_248),
    }
    .refuse(0, 2_400_000_000, "the pool has admitted workloads");
    // The harness-parsed text comes first and is unchanged.
    assert!(
        message.starts_with(&pool_floor_refusal(
            0,
            268_435_456,
            2_400_000_000,
            "the pool has admitted workloads"
        )),
        "{message}"
    );
    for part in [
        "268435456 of 268435456 bytes free",
        "plans 2400000000 pooled bytes",
        "budget is 1463812096 bytes with 155189248 bytes available",
    ] {
        assert!(message.contains(part), "message lacks `{part}`: {message}");
    }
    // Without a ledger snapshot the ledger clause is left out.
    let no_ledger = PoolRefusal {
        capacity_bytes: 2,
        free_bytes: 0,
        budget_bytes: None,
        available_bytes: None,
    }
    .refuse(1, 1, "the pool still has live allocations");
    assert!(!no_ledger.contains("ledger"), "{no_ledger}");
}

#[test]
fn the_pool_floor_refusal_text_is_the_one_the_harness_parses() {
    // GPU run 4 and run 5 logged exactly this text for YOLOX under a tight budget.
    assert_eq!(
            pool_floor_refusal(0, 268_435_456, 1_088_552_216, "the pool has admitted workloads"),
            "automatic CUDA pool on device 0 is 268435456 bytes but the dynamic load requires at least 1088552216 bytes; \
             the pool has admitted workloads and cannot be rematerialized"
        );
    assert_eq!(
            pool_floor_refusal(1, 1, 2, "the pool still has live allocations"),
            "automatic CUDA pool on device 1 is 1 bytes but the dynamic load requires at least 2 bytes; \
             the pool still has live allocations and cannot be rematerialized"
        );
}

#[test]
fn a_pack_quota_list_gives_each_pack_its_bytes() {
    const NAME: &str = "KAPSL_GPU_PACK_MAX_BYTES";
    let list = " onnx=2G, llama-cpp = 512m ,vendor.backend-1=4096,";
    assert_eq!(pack_bytes_in(list, NAME, "onnx", false), Ok(Some(2 << 30)));
    assert_eq!(
        pack_bytes_in(list, NAME, "llama-cpp", false),
        Ok(Some(512 << 20))
    );
    assert_eq!(
        pack_bytes_in(list, NAME, "vendor.backend-1", false),
        Ok(Some(4096))
    );
    assert_eq!(pack_bytes_in(list, NAME, "sglang", false), Ok(None));
    assert_eq!(pack_bytes_in("", NAME, "onnx", false), Ok(None));
    // A pack named twice gets its first entry, and a name is taken as it is
    // written.
    assert_eq!(
        pack_bytes_in("onnx=1G,llama-cpp=3G,onnx=2G", NAME, "onnx", false),
        Ok(Some(1 << 30))
    );
    assert_eq!(pack_bytes_in("ONNX=1G", NAME, "onnx", false), Ok(None));

    // A mistake anywhere in the list is refused, whichever pack is asked for.
    for list in [
        "onnx",
        "=1G",
        "onnx=",
        "onnx=lots",
        "onnx=1G,llama-cpp",
        "onnx=0",
    ] {
        let error = pack_bytes_in(list, NAME, "sglang", false).unwrap_err();
        assert!(error.starts_with("invalid entry `"), "{list}: {error}");
        assert!(error.contains(NAME), "{error}");
    }

    // A guarantee may be zero, which turns the default guarantee off.
    const GUARANTEED: &str = "KAPSL_GPU_PACK_GUARANTEED_BYTES";
    assert_eq!(
        pack_bytes_in("onnx=0", GUARANTEED, "onnx", true),
        Ok(Some(0))
    );
    assert_eq!(
        pack_bytes_in("onnx=0g", GUARANTEED, "onnx", true),
        Ok(Some(0))
    );
    assert_eq!(
        pack_bytes_in("onnx=64m", GUARANTEED, "onnx", true),
        Ok(Some(64 << 20))
    );
    assert!(pack_bytes_in("onnx=-1", GUARANTEED, "onnx", true).is_err());
}
