use super::*;

#[test]
fn reservations_grow_without_replacing_live_blocks() {
    let mut book = ReservationBook::new(2, 4, 2);
    assert_eq!(book.growth_blocks(0, 1).unwrap(), 2);
    book.commit_growth(0, 0, 1, vec![10, 20]).unwrap();
    assert_eq!(book.growth_blocks(0, 3).unwrap(), 4);
    book.commit_growth(0, 0, 3, vec![11, 12, 21, 22]).unwrap();

    assert_eq!(&book.table()[0..3], &[10, 11, 12]);
    assert_eq!(&book.table()[4..7], &[20, 21, 22]);
    assert!(book.growth_blocks(0, 2).is_err());
}

#[test]
fn sequence_slots_are_disjoint_and_release_clears_one_slot() {
    let mut book = ReservationBook::new(2, 3, 2);
    book.commit_growth(0, 0, 1, vec![1, 2]).unwrap();
    book.commit_growth(1, 1, 2, vec![3, 4, 5, 6]).unwrap();
    assert_eq!(&book.table()[6..8], &[3, 4]);
    assert_eq!(&book.table()[9..11], &[5, 6]);
    assert_eq!(book.slot_of(1), Some(1));

    let released = book.release(0);
    assert_eq!(released, vec![1, 2]);
    assert_eq!(&book.table()[0..6], &[0; 6]);
    assert_eq!(&book.table()[6..8], &[3, 4]);
    assert_eq!(book.slot_of(0), None);
}

#[test]
fn failed_or_cross_owned_growth_cannot_mutate_the_table() {
    let mut book = ReservationBook::new(1, 2, 2);
    book.commit_growth(7, 0, 1, vec![42]).unwrap();
    let before = book.table().to_vec();
    assert!(book.commit_growth(8, 0, 1, vec![43]).is_err());
    assert!(book.commit_growth(7, 0, 2, Vec::new()).is_err());
    assert!(book.commit_growth(7, 1, 1, Vec::new()).is_err());
    assert_eq!(book.table(), before);
}

#[test]
fn a_pool_held_block_table_follows_an_empty_block_zero() {
    // 4 sequences x 32 layers x 512 blocks x 4 bytes = 256 KiB of table
    // in 64 KiB blocks, after block 0.
    let layout = PoolTableLayout::new(4 * 32 * 512 * 4, 64 * 1024);
    assert_eq!(layout.reserved_blocks(), 5);
    assert!(layout.check(&[0, 1, 2, 3, 4]).is_ok());

    // A table smaller than a block still takes one, and a partly used
    // block is taken whole.
    assert_eq!(PoolTableLayout::new(1, 4096).reserved_blocks(), 2);
    assert_eq!(PoolTableLayout::new(4097, 4096).reserved_blocks(), 3);

    // Anything but the lowest blocks in order is not one run of memory
    // starting at block 1.
    for blocks in [&[0u32, 1, 2, 3][..], &[1, 2, 3, 4, 5], &[0, 1, 2, 4, 3]] {
        let error = layout.check(blocks).unwrap_err();
        assert!(error.contains("first 5 blocks"), "{error}");
    }
}

#[test]
fn failed_upload_growth_can_be_rolled_back_without_losing_live_blocks() {
    let mut book = ReservationBook::new(2, 4, 1);
    book.commit_growth(5, 0, 1, vec![10, 20]).unwrap();
    book.commit_growth(5, 0, 3, vec![11, 12, 21, 22]).unwrap();

    assert_eq!(book.rollback_growth(5, 0, 1), vec![11, 12, 21, 22]);
    assert_eq!(book.logical_blocks(5), 1);
    assert_eq!(&book.table()[0..4], &[10, 0, 0, 0]);
    assert_eq!(&book.table()[4..8], &[20, 0, 0, 0]);
}

#[test]
fn a_geometry_is_checked_before_a_pool_is_made() {
    let geometry = |key: u32, value: u32, element: u32, layers: u32| {
        KvPoolGeometry::checked(0, 64, 16, layers, 8, key, value, element, 32, 4)
    };
    let fine = geometry(128, 128, 2, 2).unwrap();
    assert_eq!(fine.sequence_stride(), Some(64));
    assert_eq!(fine.head_dim, 128);
    assert!(geometry(128, 64, 2, 2)
        .unwrap_err()
        .contains("equal K/V head dimensions"));
    assert!(geometry(128, 128, 4, 2)
        .unwrap_err()
        .contains("f16 elements"));
    assert!(geometry(128, 128, 2, 0)
        .unwrap_err()
        .contains("zero dimension"));
}

/// The pool label of the llama.cpp pack, whose KV these hosts hold.
#[cfg(feature = "gpu-device-pool")]
const LLAMA_CPP_POOL_BACKEND: kapsl_hal::pool_backend::PoolBackend =
    kapsl_hal::pool_backend::PoolBackend::from_static("llama-cpp");

/// The v0.3.0 stable gate: ORT model 0 is admitted on the automatic pool,
/// then GGUF model 1's pack instance is built. Construction precedes the
/// model's load admission, so building the host must not need it; the KV
/// lease, taken from the model load, still does.
#[cfg(feature = "gpu-device-pool")]
#[test]
fn a_pool_host_is_built_before_its_load_admission() {
    use kapsl_engine_core::runtime::memory::gpu_pool::fixture::{
        pool_with_admission_arena, GATE_ORT_GUARANTEED_BYTES, GATE_POOL_BYTES,
    };
    use kapsl_engine_core::runtime::memory::ONNX_POOL_BACKEND;
    use kapsl_hal::gpu_arena::{PoolAllocationClass, PoolOwner};

    let (regions, _arena, admissions) = pool_with_admission_arena(0, GATE_POOL_BYTES);
    admissions.admit(
        PoolOwner::new(
            ONNX_POOL_BACKEND,
            0,
            0,
            PoolAllocationClass::PersistentWeights,
        ),
        GATE_ORT_GUARANTEED_BYTES,
    );
    let host = KvPoolHost::arena(&regions, LLAMA_CPP_POOL_BACKEND, 0, 1, 0)
        .expect("the GGUF pack instance is constructed before its load admission");
    let refused = host
        .lease_arena()
        .err()
        .expect("the KV lease needs admission");
    assert!(refused.contains("admitted"), "{refused}");

    // What load admission (DeviceMemoryManager::admit_pool) does next.
    admissions.admit(
        PoolOwner::new(
            LLAMA_CPP_POOL_BACKEND,
            1,
            0,
            PoolAllocationClass::PersistentWeights,
        ),
        GATE_POOL_BYTES / 4,
    );
    let lease = host
        .lease_arena()
        .expect("an admitted model's KV pool leases the arena");
    let table = lease
        .allocate(
            PoolOwner::new(
                LLAMA_CPP_POOL_BACKEND,
                1,
                0,
                PoolAllocationClass::BlockTable,
            ),
            4096,
            std::mem::align_of::<u32>(),
        )
        .expect("block table");
    unsafe { table.release_after_fence().unwrap() };
}

/// Two GGUF models on the pack: each is built before admission and each
/// leases only on its own admission, never on the other's.
#[cfg(feature = "gpu-device-pool")]
#[test]
fn pool_hosts_lease_only_on_their_own_admission() {
    use kapsl_engine_core::runtime::memory::gpu_pool::fixture::{
        pool_with_admission_arena, GATE_POOL_BYTES,
    };
    use kapsl_hal::gpu_arena::{PoolAllocationClass, PoolOwner};

    let (regions, _arena, admissions) = pool_with_admission_arena(0, GATE_POOL_BYTES);
    let first = KvPoolHost::arena(&regions, LLAMA_CPP_POOL_BACKEND, 0, 1, 0).unwrap();
    let second = KvPoolHost::arena(&regions, LLAMA_CPP_POOL_BACKEND, 0, 2, 0).unwrap();
    admissions.admit(
        PoolOwner::new(
            LLAMA_CPP_POOL_BACKEND,
            2,
            0,
            PoolAllocationClass::PersistentWeights,
        ),
        GATE_POOL_BYTES / 4,
    );
    assert!(second.lease_arena().is_ok());
    assert!(first.lease_arena().is_err());
    admissions.admit(
        PoolOwner::new(
            LLAMA_CPP_POOL_BACKEND,
            1,
            0,
            PoolAllocationClass::PersistentWeights,
        ),
        GATE_POOL_BYTES / 4,
    );
    assert!(first.lease_arena().is_ok());
}

#[cfg(feature = "gpu-device-pool")]
#[test]
fn a_pool_host_refuses_a_device_without_a_runtime_pool() {
    use kapsl_engine_core::runtime::memory::gpu_pool::fixture::{
        pool_with_admission_arena, GATE_POOL_BYTES,
    };

    let (regions, arena, _admissions) = pool_with_admission_arena(0, GATE_POOL_BYTES);
    assert!(regions.retire_arena(&arena).unwrap());
    let error = KvPoolHost::arena(&regions, LLAMA_CPP_POOL_BACKEND, 0, 1, 0)
        .err()
        .expect("no pool, no shared-pool pack");
    assert!(
        error.contains("requires the runtime-owned pool for device 0"),
        "{error}"
    );
}

/// A model with `live_resize` keeps its KV and its block table in its own
/// elastic pool, so its host is built on a device that has no arena, and
/// it never leases one.
#[cfg(feature = "gpu-device-pool")]
#[test]
fn an_elastic_pool_host_needs_no_runtime_pool_on_the_device() {
    use kapsl_engine_core::runtime::memory::gpu_pool::fixture::{
        pool_with_admission_arena, GATE_POOL_BYTES,
    };
    use kapsl_engine_core::runtime::memory::ElasticKvPolicy;
    use kapsl_engine_core::runtime::resources::RuntimeResources;
    use std::sync::Arc;

    let (regions, arena, _admissions) = pool_with_admission_arena(0, GATE_POOL_BYTES);
    assert!(regions.retire_arena(&arena).unwrap());
    let resources = RuntimeResources::new(
        &kapsl_hal::device::DeviceInfo {
            cpu_cores: 1,
            total_memory: 1 << 30,
            os_type: "test".to_string(),
            os_release: "test".to_string(),
            has_cuda: false,
            has_metal: false,
            has_rocm: false,
            has_directml: false,
            devices: Vec::new(),
        },
        crate::SignedBackendPacks::shared(),
    )
    .unwrap();
    let host = KvPoolHost::elastic(
        &regions,
        Arc::clone(resources.elastic_kv()),
        ElasticKvPolicy::default(),
        0,
        1,
        0,
    );
    let refused = host.lease_arena().err().expect("no arena lease");
    assert!(refused.contains("its own elastic pool"), "{refused}");
}
