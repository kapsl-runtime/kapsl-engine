//! Sizing the KV cache from its geometry: block counts, alignment and the
//! checked arithmetic behind them.

use crate::runtime::managed::{ManagedVllmKvCachePolicy, MAX_KV_HEADROOM_PERCENT};
use std::collections::HashSet;

/// One standard, non-hybrid cache group used only by the Rust diagnostic
/// cross-check. Hybrid/shared-pool geometry remains authoritative in the
/// certified connector planner because its groups alias one physical stride.
/// `prefix_retention_blocks` is a bounded operator policy, not a fraction of
/// device memory.
#[allow(dead_code)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ManagedVllmKvCacheGroupGeometry {
    pub(super) group_id: String,
    pub(super) block_size_tokens: usize,
    pub(super) bytes_per_block: usize,
    pub(super) block_alignment: usize,
    pub(super) prefix_retention_blocks: usize,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ManagedVllmKvCacheGeometry {
    pub(super) groups: Vec<ManagedVllmKvCacheGroupGeometry>,
    pub(super) allocation_alignment_bytes: usize,
    pub(super) fixed_overhead_bytes: usize,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ManagedVllmKvCacheGroupSizing {
    group_id: String,
    pub(super) sequence_blocks: usize,
    pub(super) granted_blocks: usize,
    granted_bytes: usize,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ManagedVllmKvCacheSizing {
    pub(super) requested_bytes: usize,
    pub(super) granted_bytes: usize,
    pub(super) minimum_required_bytes: usize,
    pub(super) target_concurrency: usize,
    pub(super) effective_target_concurrency: usize,
    pub(super) headroom_reduced: bool,
    pub(super) unassigned_bytes: usize,
    pub(super) groups: Vec<ManagedVllmKvCacheGroupSizing>,
}

#[derive(Clone, Debug)]
struct CalculatedKvCacheSizing {
    bytes: usize,
    groups: Vec<ManagedVllmKvCacheGroupSizing>,
}

/// Resolve an exact initial cache request from certified geometry. This is
/// deliberately host-only for now: the managed process continues using its
/// compatibility fraction until planner output is certified and a
/// `MemoryAuthority` grant can be transferred into connector registration.
#[allow(dead_code)]
pub(super) fn size_managed_vllm_kv_cache(
    policy: &ManagedVllmKvCachePolicy,
    geometry: &ManagedVllmKvCacheGeometry,
    max_model_len: usize,
    resolved_target_concurrency: usize,
    available_bytes: usize,
) -> Result<ManagedVllmKvCacheSizing, String> {
    validate_kv_cache_geometry(geometry)?;
    if max_model_len == 0 {
        return Err("managed vLLM KV sizing requires a positive max_model_len".to_string());
    }

    let minimum = calculate_kv_cache_sizing(geometry, max_model_len, 1, 0, false)?;
    match policy {
        ManagedVllmKvCachePolicy::LegacyFraction { .. } => Err(
            "legacy_fraction is a vLLM-local policy and does not produce an exact KV byte plan"
                .to_string(),
        ),
        ManagedVllmKvCachePolicy::Fixed { bytes } => {
            if *bytes == 0 {
                return Err("fixed managed vLLM KV bytes must be positive".to_string());
            }
            let group = &geometry.groups[0];
            let block_alignment = effective_kv_block_alignment(geometry, group)?;
            // The configured size is rounded down to whole aligned blocks, as
            // the launch path does: nobody can write a multiple of a block
            // size they do not know.
            let granted_blocks =
                kv_blocks_for_byte_cap(*bytes, group.bytes_per_block, block_alignment);
            let granted_bytes = granted_blocks
                .checked_mul(group.bytes_per_block)
                .ok_or_else(|| "fixed managed vLLM KV bytes overflowed".to_string())?;
            if granted_bytes < minimum.bytes {
                return Err(format!(
                    "fixed managed vLLM KV bytes {} hold {} bytes of whole blocks, below the one-sequence minimum {}",
                    bytes, granted_bytes, minimum.bytes
                ));
            }
            if granted_bytes > available_bytes {
                return Err(format!(
                    "fixed managed vLLM KV bytes {} exceed available authority bytes {}",
                    granted_bytes, available_bytes
                ));
            }
            Ok(ManagedVllmKvCacheSizing {
                requested_bytes: *bytes,
                granted_bytes,
                minimum_required_bytes: minimum.bytes,
                target_concurrency: 1,
                effective_target_concurrency: 1,
                headroom_reduced: false,
                unassigned_bytes: 0,
                groups: vec![ManagedVllmKvCacheGroupSizing {
                    group_id: group.group_id.clone(),
                    sequence_blocks: minimum.groups[0].sequence_blocks,
                    granted_blocks,
                    granted_bytes,
                }],
            })
        }
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency,
            headroom_percent,
            min_bytes,
            max_bytes,
            strict,
        } => {
            if *headroom_percent > MAX_KV_HEADROOM_PERCENT {
                return Err(format!(
                    "managed vLLM KV headroom_percent must be between 0 and {MAX_KV_HEADROOM_PERCENT}"
                ));
            }
            let target_concurrency = target_concurrency.unwrap_or(resolved_target_concurrency);
            if target_concurrency == 0 {
                return Err(
                    "managed vLLM KV target concurrency must be a positive integer".to_string(),
                );
            }
            if min_bytes.is_some_and(|bytes| bytes == 0)
                || max_bytes.is_some_and(|bytes| bytes == 0)
            {
                return Err("managed vLLM KV min/max bytes must be positive".to_string());
            }
            if min_bytes
                .zip(*max_bytes)
                .is_some_and(|(min, max)| min > max)
            {
                return Err("managed vLLM KV min_bytes must not exceed max_bytes".to_string());
            }
            if min_bytes.is_some_and(|bytes| bytes < minimum.bytes) {
                return Err(format!(
                    "managed vLLM KV min_bytes is below the one-sequence minimum {}",
                    minimum.bytes
                ));
            }
            if max_bytes.is_some_and(|bytes| bytes < minimum.bytes) {
                return Err(format!(
                    "managed vLLM KV max_bytes is below the one-sequence minimum {}",
                    minimum.bytes
                ));
            }

            let group = &geometry.groups[0];
            let block_alignment = effective_kv_block_alignment(geometry, group)?;
            let floor_blocks = kv_blocks_for_byte_floor(
                min_bytes.unwrap_or(minimum.bytes),
                group.bytes_per_block,
                block_alignment,
                "managed vLLM KV min_bytes",
            )?;
            let minimum_floor = floor_blocks
                .checked_mul(group.bytes_per_block)
                .ok_or_else(|| "managed vLLM KV min_bytes overflowed".to_string())?;
            if max_bytes.is_some_and(|bytes| bytes < minimum_floor) {
                return Err(format!(
                    "managed vLLM KV max_bytes is below the aligned minimum floor {minimum_floor}"
                ));
            }
            let authority_cap = available_bytes.min(max_bytes.unwrap_or(usize::MAX));
            let cap_blocks =
                kv_blocks_for_byte_cap(authority_cap, group.bytes_per_block, block_alignment);
            if cap_blocks < floor_blocks {
                return Err(format!(
                    "managed vLLM KV minimum {} does not fit available capped authority bytes {}",
                    minimum_floor, authority_cap
                ));
            }

            let requested = calculate_kv_cache_sizing(
                geometry,
                max_model_len,
                target_concurrency,
                *headroom_percent,
                true,
            )?;
            let requested_blocks = requested.groups[0].granted_blocks.max(floor_blocks);
            let requested_bytes = requested_blocks
                .checked_mul(group.bytes_per_block)
                .ok_or_else(|| "managed vLLM KV requested bytes overflowed".to_string())?;
            let granted_blocks = requested_blocks.min(cap_blocks);
            let granted_bytes = granted_blocks
                .checked_mul(group.bytes_per_block)
                .ok_or_else(|| "managed vLLM KV granted bytes overflowed".to_string())?;

            let fixed_blocks = fixed_kv_overhead_blocks(geometry, group)?;
            let sequence_blocks = requested.groups[0].sequence_blocks;
            // Prefix retention and headroom are optional allowances. A cap
            // may shed either without reducing the number of whole
            // max-length sequences that the remaining pool can serve.
            let usable_blocks = granted_blocks.saturating_sub(fixed_blocks);
            let effective_target_concurrency =
                target_concurrency.min(usable_blocks / sequence_blocks);
            if effective_target_concurrency == 0 {
                return Err(
                    "resolved managed vLLM KV grant cannot hold one maximum-length sequence"
                        .to_string(),
                );
            }
            if *strict && effective_target_concurrency < target_concurrency {
                return Err(format!(
                    "strict managed vLLM KV target concurrency {target_concurrency} requires more than the {granted_bytes}-byte exact grant"
                ));
            }
            Ok(ManagedVllmKvCacheSizing {
                requested_bytes,
                granted_bytes,
                minimum_required_bytes: minimum.bytes,
                target_concurrency,
                effective_target_concurrency,
                headroom_reduced: *headroom_percent > 0 && granted_blocks < requested_blocks,
                unassigned_bytes: 0,
                groups: vec![ManagedVllmKvCacheGroupSizing {
                    group_id: group.group_id.clone(),
                    sequence_blocks,
                    granted_blocks,
                    granted_bytes,
                }],
            })
        }
    }
}

fn validate_kv_cache_geometry(geometry: &ManagedVllmKvCacheGeometry) -> Result<(), String> {
    if geometry.groups.len() != 1 {
        return Err(
            "managed vLLM Rust KV diagnostic supports exactly one standard cache group; hybrid geometry requires the certified connector planner"
                .to_string(),
        );
    }
    if geometry.allocation_alignment_bytes == 0 {
        return Err("managed vLLM KV allocation_alignment_bytes must be positive".to_string());
    }
    let mut group_ids = HashSet::new();
    for group in &geometry.groups {
        if group.group_id.trim().is_empty() || !group_ids.insert(group.group_id.as_str()) {
            return Err("managed vLLM KV group IDs must be non-empty and unique".to_string());
        }
        if group.block_size_tokens == 0 || group.bytes_per_block == 0 || group.block_alignment == 0
        {
            return Err(format!(
                "managed vLLM KV group '{}' geometry values must be positive",
                group.group_id
            ));
        }
        if !geometry
            .fixed_overhead_bytes
            .is_multiple_of(group.bytes_per_block)
        {
            return Err(format!(
                "managed vLLM KV fixed overhead {} is not representable by the {}-byte packed block stride",
                geometry.fixed_overhead_bytes, group.bytes_per_block
            ));
        }
        let _ = effective_kv_block_alignment(geometry, group)?;
    }
    Ok(())
}

fn calculate_kv_cache_sizing(
    geometry: &ManagedVllmKvCacheGeometry,
    max_model_len: usize,
    concurrency: usize,
    headroom_percent: usize,
    include_optional_prefix: bool,
) -> Result<CalculatedKvCacheSizing, String> {
    let group = &geometry.groups[0];
    let sequence_blocks = checked_ceil_div(
        max_model_len,
        group.block_size_tokens,
        "managed vLLM sequence block calculation",
    )?;
    let mut workload_blocks = sequence_blocks.checked_mul(concurrency).ok_or_else(|| {
        format!(
            "managed vLLM KV block count overflow for group '{}'",
            group.group_id
        )
    })?;
    if include_optional_prefix {
        workload_blocks = workload_blocks
            .checked_add(group.prefix_retention_blocks)
            .ok_or_else(|| {
                format!(
                    "managed vLLM KV prefix block count overflow for group '{}'",
                    group.group_id
                )
            })?;
    }
    let headroom = checked_percent_ceil(workload_blocks, headroom_percent, &group.group_id)?;
    let fixed_blocks = fixed_kv_overhead_blocks(geometry, group)?;
    let blocks = fixed_blocks
        .checked_add(workload_blocks)
        .and_then(|blocks| blocks.checked_add(headroom))
        .ok_or_else(|| {
            format!(
                "managed vLLM KV total block count overflow for group '{}'",
                group.group_id
            )
        })?;
    // Match the certified Python planner: add bounded headroom first, then
    // apply the one final block/alocation alignment quantum.
    let blocks = checked_round_up(
        blocks,
        effective_kv_block_alignment(geometry, group)?,
        &format!(
            "managed vLLM KV final block alignment for group '{}'",
            group.group_id
        ),
    )?;
    let bytes = blocks.checked_mul(group.bytes_per_block).ok_or_else(|| {
        format!(
            "managed vLLM KV byte count overflow for group '{}'",
            group.group_id
        )
    })?;
    Ok(CalculatedKvCacheSizing {
        bytes,
        groups: vec![ManagedVllmKvCacheGroupSizing {
            group_id: group.group_id.clone(),
            sequence_blocks,
            granted_blocks: blocks,
            granted_bytes: bytes,
        }],
    })
}

fn fixed_kv_overhead_blocks(
    geometry: &ManagedVllmKvCacheGeometry,
    group: &ManagedVllmKvCacheGroupGeometry,
) -> Result<usize, String> {
    if !geometry
        .fixed_overhead_bytes
        .is_multiple_of(group.bytes_per_block)
    {
        return Err(format!(
            "managed vLLM KV fixed overhead {} is not representable by the {}-byte packed block stride",
            geometry.fixed_overhead_bytes, group.bytes_per_block
        ));
    }
    Ok(geometry.fixed_overhead_bytes / group.bytes_per_block)
}

fn effective_kv_block_alignment(
    geometry: &ManagedVllmKvCacheGeometry,
    group: &ManagedVllmKvCacheGroupGeometry,
) -> Result<usize, String> {
    let allocation_quantum = geometry.allocation_alignment_bytes
        / greatest_common_divisor(geometry.allocation_alignment_bytes, group.bytes_per_block);
    checked_least_common_multiple(group.block_alignment, allocation_quantum).ok_or_else(|| {
        format!(
            "managed vLLM KV alignment overflow for group '{}'",
            group.group_id
        )
    })
}

fn kv_blocks_for_byte_floor(
    bytes: usize,
    bytes_per_block: usize,
    block_alignment: usize,
    context: &str,
) -> Result<usize, String> {
    checked_round_up(
        checked_ceil_div(bytes, bytes_per_block, context)?,
        block_alignment,
        context,
    )
}

fn kv_blocks_for_byte_cap(bytes: usize, bytes_per_block: usize, block_alignment: usize) -> usize {
    (bytes / bytes_per_block) / block_alignment * block_alignment
}

fn greatest_common_divisor(mut left: usize, mut right: usize) -> usize {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

fn checked_least_common_multiple(left: usize, right: usize) -> Option<usize> {
    left.checked_div(greatest_common_divisor(left, right))?
        .checked_mul(right)
}

fn checked_ceil_div(value: usize, divisor: usize, context: &str) -> Result<usize, String> {
    if divisor == 0 {
        return Err(format!("{context} has a zero divisor"));
    }
    let quotient = value / divisor;
    quotient
        .checked_add(usize::from(!value.is_multiple_of(divisor)))
        .ok_or_else(|| format!("{context} overflowed"))
}

pub(super) fn checked_round_up(
    value: usize,
    alignment: usize,
    context: &str,
) -> Result<usize, String> {
    if alignment == 0 {
        return Err(format!("{context} has zero alignment"));
    }
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - remainder)
            .ok_or_else(|| format!("{context} overflowed"))
    }
}

fn checked_percent_ceil(value: usize, percent: usize, group_id: &str) -> Result<usize, String> {
    let numerator = (value as u128)
        .checked_mul(percent as u128)
        .ok_or_else(|| format!("managed vLLM KV headroom overflow for group '{group_id}'"))?;
    let rounded = numerator
        .checked_add(99)
        .ok_or_else(|| format!("managed vLLM KV headroom overflow for group '{group_id}'"))?
        / 100;
    usize::try_from(rounded)
        .map_err(|_| format!("managed vLLM KV headroom overflow for group '{group_id}'"))
}
