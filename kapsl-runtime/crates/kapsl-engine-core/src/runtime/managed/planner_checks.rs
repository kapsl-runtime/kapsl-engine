//! Checks on the planner's answer: geometry, rank sizing and the geometry
//! digest.

use crate::runtime::managed::{
    checked_u64_add, checked_u64_ceil_div, checked_u64_mul, checked_u64_round_up,
    ManagedVllmPlannerGeometry, ManagedVllmPlannerIdentity, ManagedVllmPlannerInvocation,
    ManagedVllmPlannerPolicy, ManagedVllmPlannerRankGeometry, ManagedVllmPlannerRankSizing,
    ManagedVllmPlannerSizing, MANAGED_VLLM_ADAPTER_ID, MANAGED_VLLM_ADAPTER_VERSION,
    MANAGED_VLLM_BACKEND_VERSION, MANAGED_VLLM_ELASTIC_PROFILE_ID,
    MANAGED_VLLM_PLANNER_SCHEMA_VERSION, MANAGED_VLLM_PROFILE_ID,
};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

pub(super) fn validate_managed_vllm_planner_geometry(
    geometry: &ManagedVllmPlannerGeometry,
    sizing: &ManagedVllmPlannerSizing,
    invocation: &ManagedVllmPlannerInvocation,
    policy: &ManagedVllmPlannerPolicy,
) -> Result<(), String> {
    let expected_tp = u64::try_from(invocation.tensor_parallel_size)
        .map_err(|_| "managed vLLM tensor parallel size exceeds uint64".to_string())?;
    let expected_max_len = u64::try_from(invocation.max_model_len)
        .map_err(|_| "managed vLLM max_model_len exceeds uint64".to_string())?;
    let expected_profile = if invocation.live_resize.is_some() {
        MANAGED_VLLM_ELASTIC_PROFILE_ID
    } else {
        MANAGED_VLLM_PROFILE_ID
    };
    if geometry.identity
        != (ManagedVllmPlannerIdentity {
            adapter_id: MANAGED_VLLM_ADAPTER_ID.to_string(),
            adapter_version: MANAGED_VLLM_ADAPTER_VERSION.to_string(),
            backend_version: MANAGED_VLLM_BACKEND_VERSION.to_string(),
            profile_id: expected_profile.to_string(),
            layout_version: 1,
        })
        || geometry.model_fingerprint != invocation.model_fingerprint
        || geometry.max_model_len != expected_max_len
        || geometry.tensor_parallel_size != expected_tp
        || geometry.attention_backend != "FLASH_ATTN"
        || geometry.layout_id.trim().is_empty()
        || (invocation.live_resize.is_some() && !geometry.layout_id.eq_ignore_ascii_case("BLNHC"))
        || geometry.ranks.len() != invocation.tensor_parallel_size
        || sizing.ranks.len() != invocation.tensor_parallel_size
    {
        return Err(
            "managed vLLM planner identity/model/profile/world does not match the launch"
                .to_string(),
        );
    }
    let mut total_stride = 0_u64;
    let mut total_desired = 0_u64;
    let mut total_maximum = 0_u64;
    let first_rank = geometry
        .ranks
        .first()
        .ok_or_else(|| "managed vLLM planner returned no rank geometry".to_string())?;
    for (index, (rank, rank_sizing)) in geometry.ranks.iter().zip(&sizing.ranks).enumerate() {
        let expected_device = u64::try_from(invocation.device_ids[index])
            .map_err(|_| "managed vLLM device ID exceeds uint64".to_string())?;
        if rank.rank != index as u64
            || rank.device_id != expected_device
            || rank_sizing.rank != index as u64
            || rank_sizing.device_id != expected_device
            || rank.pool_bytes_per_block == 0
            || rank.fixed_overhead_blocks == 0
            || rank.required_blocks_per_sequence == 0
            || rank.cache_groups.is_empty()
            || rank_sizing.bytes_per_block != rank.pool_bytes_per_block
            || rank_sizing.sequence_blocks != rank.required_blocks_per_sequence
            || rank_sizing.desired_bytes
                != checked_u64_mul(
                    rank_sizing.desired_blocks,
                    rank.pool_bytes_per_block,
                    "planner desired bytes",
                )?
            || rank_sizing.minimum_bytes
                != checked_u64_mul(
                    rank_sizing.minimum_blocks,
                    rank.pool_bytes_per_block,
                    "planner minimum bytes",
                )?
            || rank_sizing.maximum_bytes
                != checked_u64_mul(
                    rank_sizing.maximum_blocks,
                    rank.pool_bytes_per_block,
                    "planner maximum bytes",
                )?
            || rank_sizing.maximum_blocks < rank_sizing.desired_blocks
        {
            return Err(format!(
                "managed vLLM planner rank {index} has inconsistent placement or sizing"
            ));
        }
        validate_managed_vllm_rank_sizing(rank, rank_sizing, policy)?;
        let mut group_ids = HashSet::new();
        let mut layers = HashSet::new();
        let mut required_blocks = 0_u64;
        let mut maximum_group_stride = 0_u64;
        for (group_index, group) in rank.cache_groups.iter().enumerate() {
            if group.group_id != format!("vllm.group.{group_index}")
                || !group_ids.insert(group.group_id.as_str())
                || group.layers.is_empty()
                || group
                    .layers
                    .iter()
                    .any(|layer| layer.trim().is_empty() || !layers.insert(layer.as_str()))
                || group.block_size_tokens == 0
                || group.bytes_per_group_block == 0
                || group.bytes_per_group_block > rank.pool_bytes_per_block
                || group.required_blocks_per_sequence == 0
                || group.kv_heads == 0
                || group.key_head_dim == 0
                || group.value_head_dim == 0
                || group.element_type.name.trim().is_empty()
                || group.element_type.bits == 0
                || group.element_type.bytes == 0
                || group.element_type.bits != group.element_type.bytes.saturating_mul(8)
                || !matches!(
                    group.policy.kind.as_str(),
                    "full_attention" | "sliding_window"
                )
                || (group.policy.kind == "full_attention"
                    && (group.policy.window_tokens.is_some()
                        || group.policy.extra_retained_tokens.is_some()))
                || (group.policy.kind == "sliding_window"
                    && (group.policy.window_tokens.is_none_or(|window| window == 0)
                        || group.policy.extra_retained_tokens.is_none()))
            {
                return Err(format!(
                    "managed vLLM planner cache group {group_index} is not a certified packed geometry"
                ));
            }
            required_blocks = checked_u64_add(
                required_blocks,
                group.required_blocks_per_sequence,
                "planner per-sequence group blocks",
            )?;
            maximum_group_stride = maximum_group_stride.max(group.bytes_per_group_block);
        }
        if required_blocks != rank.required_blocks_per_sequence
            || maximum_group_stride != rank.pool_bytes_per_block
        {
            return Err(format!(
                "managed vLLM planner rank {index} group accounting does not match the packed pool"
            ));
        }
        if index != 0
            && (rank.pool_bytes_per_block != first_rank.pool_bytes_per_block
                || rank.fixed_overhead_blocks != first_rank.fixed_overhead_blocks
                || rank.required_blocks_per_sequence != first_rank.required_blocks_per_sequence
                || rank.cache_groups != first_rank.cache_groups
                || rank_sizing.desired_blocks != sizing.ranks[0].desired_blocks
                || rank_sizing.minimum_blocks != sizing.ranks[0].minimum_blocks
                || rank_sizing.maximum_blocks != sizing.ranks[0].maximum_blocks)
        {
            return Err(
                "managed vLLM planner tensor-parallel ranks have divergent cache geometry"
                    .to_string(),
            );
        }
        total_stride = checked_u64_add(
            total_stride,
            rank.pool_bytes_per_block,
            "planner total block stride",
        )?;
        total_desired = checked_u64_add(
            total_desired,
            rank_sizing.desired_bytes,
            "planner total desired bytes",
        )?;
        total_maximum = checked_u64_add(
            total_maximum,
            rank_sizing.maximum_bytes,
            "planner total maximum bytes",
        )?;
    }
    if geometry.total_pool_bytes_per_block != total_stride
        || sizing.total_desired_bytes != total_desired
        || sizing.total_maximum_bytes != total_maximum
    {
        return Err("managed vLLM planner aggregate bytes are inconsistent".to_string());
    }
    Ok(())
}

fn validate_managed_vllm_rank_sizing(
    rank: &ManagedVllmPlannerRankGeometry,
    sizing: &ManagedVllmPlannerRankSizing,
    policy: &ManagedVllmPlannerPolicy,
) -> Result<(), String> {
    if policy.target_concurrency == 0
        || policy.alignment_blocks == 0
        || policy.headroom_percent > 100
    {
        return Err("managed vLLM planner policy contains invalid bounds".to_string());
    }
    let minimum = checked_u64_round_up(
        checked_u64_add(
            rank.fixed_overhead_blocks,
            rank.required_blocks_per_sequence,
            "planner minimum blocks",
        )?,
        policy.alignment_blocks,
        "planner minimum alignment",
    )?;
    let workload = checked_u64_mul(
        rank.required_blocks_per_sequence,
        policy.target_concurrency,
        "planner workload blocks",
    )?;
    let workload_with_prefix =
        checked_u64_add(workload, policy.prefix_blocks, "planner prefix blocks")?;
    let headroom = checked_u64_ceil_div(
        checked_u64_mul(
            workload_with_prefix,
            policy.headroom_percent,
            "planner headroom",
        )?,
        100,
        "planner headroom",
    )?;
    let base = checked_u64_add(
        rank.fixed_overhead_blocks,
        workload_with_prefix,
        "planner base blocks",
    )?;
    let mut desired = checked_u64_round_up(
        checked_u64_add(base, headroom, "planner desired blocks")?,
        policy.alignment_blocks,
        "planner desired alignment",
    )?;
    let floor = policy
        .min_bytes
        .map(|bytes| {
            checked_u64_round_up(
                checked_u64_ceil_div(bytes, rank.pool_bytes_per_block, "planner min bytes")?,
                policy.alignment_blocks,
                "planner min byte alignment",
            )
        })
        .transpose()?;
    if let Some(floor) = floor {
        desired = desired.max(floor);
    }
    if let Some(max_bytes) = policy.max_bytes {
        let cap = (max_bytes / rank.pool_bytes_per_block / policy.alignment_blocks)
            * policy.alignment_blocks;
        if cap < minimum || floor.is_some_and(|floor| cap < floor) {
            return Err("managed vLLM planner byte cap violates its minimum".to_string());
        }
        desired = desired.min(cap);
    }
    let mut maximum = desired;
    if let Some(maximum_concurrency) = policy.maximum_concurrency {
        let maximum_workload = checked_u64_add(
            checked_u64_mul(
                rank.required_blocks_per_sequence,
                maximum_concurrency,
                "planner maximum workload",
            )?,
            policy.prefix_blocks,
            "planner maximum prefix blocks",
        )?;
        let maximum_headroom = checked_u64_ceil_div(
            checked_u64_mul(
                maximum_workload,
                policy.headroom_percent,
                "planner maximum headroom",
            )?,
            100,
            "planner maximum headroom",
        )?;
        maximum = checked_u64_round_up(
            checked_u64_add(
                checked_u64_add(
                    rank.fixed_overhead_blocks,
                    maximum_workload,
                    "planner maximum blocks",
                )?,
                maximum_headroom,
                "planner maximum blocks",
            )?,
            policy.alignment_blocks,
            "planner maximum alignment",
        )?;
        if let Some(max_bytes) = policy.max_bytes {
            let cap = (max_bytes / rank.pool_bytes_per_block / policy.alignment_blocks)
                * policy.alignment_blocks;
            maximum = maximum.min(cap);
        }
        if maximum < desired {
            return Err(
                "managed vLLM planner maximum concurrency cannot contain initial capacity"
                    .to_string(),
            );
        }
    }
    let effective = policy.target_concurrency.min(
        desired.saturating_sub(rank.fixed_overhead_blocks) / rank.required_blocks_per_sequence,
    );
    if sizing.minimum_blocks != minimum
        || sizing.base_blocks != base
        || sizing.headroom_blocks != headroom
        || sizing.desired_blocks != desired
        || sizing.maximum_blocks != maximum
        || sizing.effective_target_concurrency != effective
        || sizing.concurrency_reduced != (effective < policy.target_concurrency)
        || effective == 0
        || (policy.strict_concurrency && effective < policy.target_concurrency)
    {
        return Err("managed vLLM planner rank arithmetic failed the Rust cross-check".to_string());
    }
    Ok(())
}

pub(super) fn managed_vllm_geometry_digest(geometry: &serde_json::Value) -> Result<String, String> {
    let payload = serde_json::json!({
        "schema_version": MANAGED_VLLM_PLANNER_SCHEMA_VERSION,
        "geometry": geometry,
    });
    let mut canonical = String::new();
    write_canonical_json(&payload, &mut canonical)?;
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

fn write_canonical_json(value: &serde_json::Value, output: &mut String) -> Result<(), String> {
    match value {
        serde_json::Value::Null => output.push_str("null"),
        serde_json::Value::Bool(value) => output.push_str(if *value { "true" } else { "false" }),
        serde_json::Value::Number(value) => output.push_str(&value.to_string()),
        serde_json::Value::String(value) => output.push_str(
            &serde_json::to_string(value)
                .map_err(|error| format!("canonicalize planner string: {error}"))?,
        ),
        serde_json::Value::Array(values) => {
            output.push('[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                write_canonical_json(value, output)?;
            }
            output.push(']');
        }
        serde_json::Value::Object(values) => {
            output.push('{');
            let mut entries = values.iter().collect::<Vec<_>>();
            entries.sort_unstable_by_key(|(left, _)| *left);
            for (index, (key, value)) in entries.into_iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                output.push_str(
                    &serde_json::to_string(key)
                        .map_err(|error| format!("canonicalize planner key: {error}"))?,
                );
                output.push(':');
                write_canonical_json(value, output)?;
            }
            output.push('}');
        }
    }
    Ok(())
}
