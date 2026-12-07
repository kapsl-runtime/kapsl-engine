//! The host-side cross-check of KV cache sizing: headroom, alignment,
//! reduced concurrency and what it refuses.

use crate::runtime::managed::{
    checked_round_up, size_managed_vllm_kv_cache, ManagedVllmKvCacheGeometry,
    ManagedVllmKvCacheGroupGeometry, ManagedVllmKvCachePolicy,
};

fn simple_kv_geometry() -> ManagedVllmKvCacheGeometry {
    ManagedVllmKvCacheGeometry {
        groups: vec![ManagedVllmKvCacheGroupGeometry {
            group_id: "group.0".to_string(),
            block_size_tokens: 16,
            bytes_per_block: 100,
            block_alignment: 1,
            prefix_retention_blocks: 0,
        }],
        allocation_alignment_bytes: 1,
        fixed_overhead_bytes: 0,
    }
}

#[test]
fn checked_kv_sizing_applies_block_headroom_and_byte_alignment() {
    let geometry = ManagedVllmKvCacheGeometry {
        groups: vec![ManagedVllmKvCacheGroupGeometry {
            group_id: "group.0".to_string(),
            block_size_tokens: 16,
            bytes_per_block: 1024,
            block_alignment: 4,
            prefix_retention_blocks: 0,
        }],
        allocation_alignment_bytes: 4096,
        fixed_overhead_bytes: 0,
    };
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 25,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };

    let sizing = size_managed_vllm_kv_cache(&policy, &geometry, 33, 99, usize::MAX).unwrap();

    assert_eq!(sizing.minimum_required_bytes, 4096);
    assert_eq!(sizing.requested_bytes, 8192);
    assert_eq!(sizing.granted_bytes, 8192);
    assert_eq!(sizing.effective_target_concurrency, 2);
    assert_eq!(sizing.groups[0].sequence_blocks, 3);
    assert_eq!(sizing.groups[0].granted_blocks, 8);
}

#[test]
fn checked_kv_sizing_rejects_hybrid_groups_without_the_certified_planner() {
    let geometry = ManagedVllmKvCacheGeometry {
        groups: vec![
            ManagedVllmKvCacheGroupGeometry {
                group_id: "full".to_string(),
                block_size_tokens: 16,
                bytes_per_block: 100,
                block_alignment: 2,
                prefix_retention_blocks: 2,
            },
            ManagedVllmKvCacheGroupGeometry {
                group_id: "sliding".to_string(),
                block_size_tokens: 32,
                bytes_per_block: 200,
                block_alignment: 1,
                prefix_retention_blocks: 1,
            },
        ],
        allocation_alignment_bytes: 256,
        fixed_overhead_bytes: 64,
    };
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 50,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };

    let error = size_managed_vllm_kv_cache(&policy, &geometry, 33, 1, usize::MAX).unwrap_err();
    assert!(error.contains("hybrid geometry requires the certified connector planner"));
}

#[test]
fn checked_kv_sizing_reduces_only_to_whole_sequence_concurrency() {
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(4),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };

    let sizing = size_managed_vllm_kv_cache(&policy, &simple_kv_geometry(), 32, 1, 450).unwrap();

    assert_eq!(sizing.requested_bytes, 800);
    assert_eq!(sizing.granted_bytes, 400);
    assert_eq!(sizing.target_concurrency, 4);
    assert_eq!(sizing.effective_target_concurrency, 2);
    assert!(!sizing.headroom_reduced);
}

#[test]
fn strict_kv_sizing_rejects_any_target_reduction() {
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(4),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: None,
        strict: true,
    };

    let error = size_managed_vllm_kv_cache(&policy, &simple_kv_geometry(), 32, 1, 450).unwrap_err();
    assert!(error.contains("strict"));
}

#[test]
fn strict_kv_sizing_sheds_headroom_before_reducing_concurrency() {
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 100,
        min_bytes: None,
        max_bytes: None,
        strict: true,
    };

    let sizing = size_managed_vllm_kv_cache(&policy, &simple_kv_geometry(), 32, 1, 450).unwrap();

    assert_eq!(sizing.requested_bytes, 800);
    assert_eq!(sizing.granted_bytes, 400);
    assert_eq!(sizing.effective_target_concurrency, 2);
    assert!(sizing.headroom_reduced);
}

#[test]
fn strict_kv_sizing_sheds_optional_prefix_before_reducing_concurrency() {
    let mut geometry = simple_kv_geometry();
    geometry.groups[0].prefix_retention_blocks = 2;
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: Some(400),
        strict: true,
    };

    let sizing = size_managed_vllm_kv_cache(&policy, &geometry, 32, 1, usize::MAX).unwrap();

    assert_eq!(sizing.requested_bytes, 600);
    assert_eq!(sizing.granted_bytes, 400);
    assert_eq!(sizing.effective_target_concurrency, 2);
}

#[test]
fn optional_headroom_is_shed_before_one_sequence_context_capacity() {
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 100,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };

    let sizing = size_managed_vllm_kv_cache(&policy, &simple_kv_geometry(), 32, 1, 250).unwrap();

    assert_eq!(sizing.minimum_required_bytes, 200);
    assert_eq!(sizing.requested_bytes, 800);
    assert_eq!(sizing.granted_bytes, 200);
    assert_eq!(sizing.effective_target_concurrency, 1);
    assert!(sizing.headroom_reduced);
}

#[test]
fn min_floor_is_aligned_and_max_cap_reduces_concurrency() {
    let mut geometry = simple_kv_geometry();
    geometry.groups[0].bytes_per_block = 128;
    geometry.allocation_alignment_bytes = 64;
    let floor_policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(1),
        headroom_percent: 0,
        min_bytes: Some(500),
        max_bytes: None,
        strict: false,
    };
    let floor = size_managed_vllm_kv_cache(&floor_policy, &geometry, 16, 1, usize::MAX).unwrap();
    assert_eq!(floor.minimum_required_bytes, 128);
    assert_eq!(floor.granted_bytes, 512);
    assert_eq!(floor.groups[0].granted_blocks, 4);
    assert_eq!(floor.unassigned_bytes, 0);

    let cap_policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(4),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: Some(450),
        strict: false,
    };
    let capped =
        size_managed_vllm_kv_cache(&cap_policy, &simple_kv_geometry(), 32, 1, usize::MAX).unwrap();
    assert_eq!(capped.granted_bytes, 400);
    assert_eq!(capped.effective_target_concurrency, 2);
}

#[test]
fn min_max_and_available_bytes_cannot_violate_one_sequence_minimum() {
    let cases = [
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(1),
            headroom_percent: 0,
            min_bytes: Some(199),
            max_bytes: None,
            strict: false,
        },
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(1),
            headroom_percent: 0,
            min_bytes: None,
            max_bytes: Some(199),
            strict: false,
        },
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(1),
            headroom_percent: 0,
            min_bytes: Some(300),
            max_bytes: Some(250),
            strict: false,
        },
    ];
    for policy in cases {
        assert!(
            size_managed_vllm_kv_cache(&policy, &simple_kv_geometry(), 32, 1, usize::MAX,).is_err()
        );
    }

    let normal = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(1),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };
    assert!(size_managed_vllm_kv_cache(&normal, &simple_kv_geometry(), 32, 1, 199,).is_err());
}

#[test]
fn fixed_kv_sizing_rounds_down_to_whole_blocks_and_requires_minimum_and_authority_fit() {
    let mut geometry = simple_kv_geometry();
    geometry.groups[0].bytes_per_block = 128;
    geometry.allocation_alignment_bytes = 64;

    let valid = size_managed_vllm_kv_cache(
        &ManagedVllmKvCachePolicy::Fixed { bytes: 512 },
        &geometry,
        16,
        1,
        1024,
    )
    .unwrap();
    assert_eq!(valid.minimum_required_bytes, 128);
    assert_eq!(valid.granted_bytes, 512);

    // 500 bytes hold three whole 128-byte blocks.
    let rounded = size_managed_vllm_kv_cache(
        &ManagedVllmKvCachePolicy::Fixed { bytes: 500 },
        &geometry,
        16,
        1,
        1024,
    )
    .unwrap();
    assert_eq!(rounded.requested_bytes, 500);
    assert_eq!(rounded.granted_bytes, 384);
    assert_eq!(rounded.groups[0].granted_blocks, 3);

    for (bytes, available) in [(64, 1024), (512, 511)] {
        assert!(size_managed_vllm_kv_cache(
            &ManagedVllmKvCachePolicy::Fixed { bytes },
            &geometry,
            16,
            1,
            available,
        )
        .is_err());
    }

    // 100-byte blocks only align to 64 bytes in runs of 16, and 512 bytes
    // hold no whole run.
    let mut incompatible_stride = simple_kv_geometry();
    incompatible_stride.allocation_alignment_bytes = 64;
    assert!(size_managed_vllm_kv_cache(
        &ManagedVllmKvCachePolicy::Fixed { bytes: 512 },
        &incompatible_stride,
        16,
        1,
        1024,
    )
    .unwrap_err()
    .contains("one-sequence minimum"));
}

#[test]
fn checked_kv_sizing_rejects_invalid_geometry_policy_and_overflow() {
    let auto = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(1),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };
    let mut geometry = simple_kv_geometry();
    geometry.groups.push(geometry.groups[0].clone());
    assert!(size_managed_vllm_kv_cache(&auto, &geometry, 16, 1, usize::MAX).is_err());

    let mut geometry = simple_kv_geometry();
    geometry.groups[0].block_alignment = 0;
    assert!(size_managed_vllm_kv_cache(&auto, &geometry, 16, 1, usize::MAX).is_err());

    let overflow = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };
    assert!(size_managed_vllm_kv_cache(
        &overflow,
        &ManagedVllmKvCacheGeometry {
            groups: vec![ManagedVllmKvCacheGroupGeometry {
                group_id: "overflow".to_string(),
                block_size_tokens: 1,
                bytes_per_block: 1,
                block_alignment: 1,
                prefix_retention_blocks: 0,
            }],
            allocation_alignment_bytes: 1,
            fixed_overhead_bytes: 0,
        },
        usize::MAX,
        1,
        usize::MAX,
    )
    .unwrap_err()
    .contains("overflow"));
    assert!(checked_round_up(usize::MAX, 2, "test").is_err());

    let invalid_policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: None,
        headroom_percent: 101,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };
    assert!(
        size_managed_vllm_kv_cache(&invalid_policy, &simple_kv_geometry(), 16, 0, usize::MAX,)
            .is_err()
    );
    assert!(size_managed_vllm_kv_cache(
        &ManagedVllmKvCachePolicy::LegacyFraction {
            gpu_memory_utilization: 0.5,
        },
        &simple_kv_geometry(),
        16,
        1,
        usize::MAX,
    )
    .is_err());
}
