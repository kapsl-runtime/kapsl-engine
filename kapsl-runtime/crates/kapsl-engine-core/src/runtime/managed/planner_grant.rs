//! KV grant candidates derived from a plan, and the checked arithmetic
//! they use.

use crate::runtime::kv::ProvisionalKvCandidate;
use crate::runtime::managed::{
    ManagedVllmPlannerPolicy, ManagedVllmPlannerRankGeometry, ManagedVllmPlannerRankSizing,
};

/// The one grant a fixed-size pool accepts: its configured bytes rounded down
/// to whole blocks of this model's geometry.
///
/// A fixed size is written in bytes by someone who cannot know the block size
/// (458,752 bytes for Qwen2.5-1.5B), so a round size such as 2 GiB is almost
/// never a whole number of blocks. The planner has already refused a size
/// that cannot hold one `max_model_len` sequence.
pub(super) fn managed_vllm_fixed_grant_candidate(
    rank: &ManagedVllmPlannerRankGeometry,
    sizing: &ManagedVllmPlannerRankSizing,
    policy: &ManagedVllmPlannerPolicy,
) -> Result<ProvisionalKvCandidate, String> {
    let bytes = policy
        .max_bytes
        .ok_or_else(|| "fixed managed vLLM KV policy carries no byte size".to_string())?;
    if rank.pool_bytes_per_block == 0 || rank.required_blocks_per_sequence == 0 {
        return Err("managed vLLM planner geometry has an empty KV block".to_string());
    }
    let block_count = bytes / rank.pool_bytes_per_block;
    if block_count < sizing.minimum_blocks {
        return Err(format!(
            "fixed managed vLLM KV bytes {bytes} cannot hold one max_model_len sequence, which needs {} bytes",
            sizing.minimum_bytes
        ));
    }
    let effective_target_concurrency = policy.target_concurrency.min(
        block_count.saturating_sub(rank.fixed_overhead_blocks) / rank.required_blocks_per_sequence,
    );
    Ok(ProvisionalKvCandidate {
        block_count,
        bytes_per_block: rank.pool_bytes_per_block,
        effective_target_concurrency,
    })
}

pub(super) fn managed_vllm_grant_candidates(
    rank: &ManagedVllmPlannerRankGeometry,
    sizing: &ManagedVllmPlannerRankSizing,
    policy: &ManagedVllmPlannerPolicy,
) -> Result<Vec<ProvisionalKvCandidate>, String> {
    let mut candidates = std::collections::BTreeMap::<u64, u64>::new();
    let mut add_candidate = |blocks: u64| -> Result<(), String> {
        if blocks < sizing.minimum_blocks
            || blocks > sizing.desired_blocks
            || !blocks.is_multiple_of(policy.alignment_blocks)
        {
            return Ok(());
        }
        let effective = policy.target_concurrency.min(
            blocks.saturating_sub(rank.fixed_overhead_blocks) / rank.required_blocks_per_sequence,
        );
        if effective == 0 || (policy.strict_concurrency && effective < policy.target_concurrency) {
            return Ok(());
        }
        candidates
            .entry(blocks)
            .and_modify(|current| *current = (*current).max(effective))
            .or_insert(effective);
        Ok(())
    };
    add_candidate(sizing.desired_blocks)?;
    let floor = policy
        .min_bytes
        .map(|bytes| {
            checked_u64_round_up(
                checked_u64_ceil_div(bytes, rank.pool_bytes_per_block, "candidate min bytes")?,
                policy.alignment_blocks,
                "candidate min alignment",
            )
        })
        .transpose()?
        .unwrap_or(sizing.minimum_blocks);
    let start = if policy.strict_concurrency {
        policy.target_concurrency
    } else {
        sizing.effective_target_concurrency
    };
    for concurrency in (1..=start).rev() {
        let workload = checked_u64_mul(
            rank.required_blocks_per_sequence,
            concurrency,
            "candidate workload blocks",
        )?;
        let bare = checked_u64_round_up(
            checked_u64_add(
                rank.fixed_overhead_blocks,
                workload,
                "candidate bare blocks",
            )?,
            policy.alignment_blocks,
            "candidate bare alignment",
        )?
        .max(floor);
        let optional_base = checked_u64_add(workload, policy.prefix_blocks, "candidate prefix")?;
        let optional_headroom = checked_u64_ceil_div(
            checked_u64_mul(optional_base, policy.headroom_percent, "candidate headroom")?,
            100,
            "candidate headroom",
        )?;
        let full = checked_u64_round_up(
            checked_u64_add(
                checked_u64_add(rank.fixed_overhead_blocks, optional_base, "candidate base")?,
                optional_headroom,
                "candidate full blocks",
            )?,
            policy.alignment_blocks,
            "candidate full alignment",
        )?
        .max(floor)
        .min(sizing.desired_blocks);
        add_candidate(full)?;
        add_candidate(bare)?;
    }
    let candidates = candidates
        .into_iter()
        .rev()
        .map(
            |(block_count, effective_target_concurrency)| ProvisionalKvCandidate {
                block_count,
                bytes_per_block: rank.pool_bytes_per_block,
                effective_target_concurrency,
            },
        )
        .collect::<Vec<_>>();
    if candidates.is_empty()
        || candidates[0].block_count != sizing.desired_blocks
        || candidates
            .last()
            .is_none_or(|candidate| candidate.effective_target_concurrency == 0)
    {
        return Err("managed vLLM planner produced no valid exact grant candidates".to_string());
    }
    Ok(candidates)
}

pub(super) fn checked_u64_add(left: u64, right: u64, context: &str) -> Result<u64, String> {
    left.checked_add(right)
        .ok_or_else(|| format!("{context} overflowed uint64"))
}

pub(super) fn checked_u64_mul(left: u64, right: u64, context: &str) -> Result<u64, String> {
    left.checked_mul(right)
        .ok_or_else(|| format!("{context} overflowed uint64"))
}

pub(super) fn checked_u64_ceil_div(value: u64, divisor: u64, context: &str) -> Result<u64, String> {
    if divisor == 0 {
        return Err(format!("{context} has a zero divisor"));
    }
    (value / divisor)
        .checked_add(u64::from(!value.is_multiple_of(divisor)))
        .ok_or_else(|| format!("{context} overflowed uint64"))
}

pub(super) fn checked_u64_round_up(
    value: u64,
    alignment: u64,
    context: &str,
) -> Result<u64, String> {
    checked_u64_mul(
        checked_u64_ceil_div(value, alignment, context)?,
        alignment,
        context,
    )
}
