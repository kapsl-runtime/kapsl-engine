//! The planner's wire types: what the engine asks the connector's planner
//! and what it answers.

use crate::runtime::kv::ProvisionalKvGrantRequest;
use crate::runtime::managed::{
    ManagedVllmConnectorCapabilities, ManagedVllmKvCachePolicy, ManagedVllmLiveResizeSettings,
};
use serde::Deserialize;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Clone, Debug)]
pub(super) struct ManagedVllmPlannerInvocation {
    pub(super) model_root: PathBuf,
    pub(super) model_fingerprint: String,
    pub(super) participant_base: String,
    pub(super) device_ids: Vec<usize>,
    pub(super) tensor_parallel_size: usize,
    pub(super) max_model_len: usize,
    pub(super) resolved_target_concurrency: usize,
    pub(super) policy: ManagedVllmKvCachePolicy,
    pub(super) live_resize: Option<ManagedVllmLiveResizeSettings>,
    pub(super) connector_capabilities: ManagedVllmConnectorCapabilities,
    pub(super) timeout: Duration,
    pub(super) cuda_visible_devices: String,
    pub(super) output_path: PathBuf,
    pub(super) log_path: PathBuf,
}

#[derive(Clone, Debug)]
pub(super) struct ManagedVllmExactPlanTemplate {
    pub(super) grant_request: ProvisionalKvGrantRequest,
    pub(super) requested_bytes_per_rank: u64,
    pub(super) minimum_bytes_per_rank: u64,
    pub(super) target_concurrency: u64,
    pub(super) maximum_bytes_per_rank: u64,
    pub(super) maximum_block_count: u64,
    pub(super) live_resize: bool,
    pub(super) fixed_overhead_blocks: u64,
    pub(super) sequence_blocks: u64,
    pub(super) maximum_concurrency: Option<u64>,
    pub(super) maximum_byte_cap: Option<u64>,
    pub(super) strict_concurrency: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ManagedVllmPlannerEnvelope {
    pub(super) schema_version: u64,
    pub(super) status: String,
    pub(super) supported: bool,
    pub(super) geometry_digest: String,
    pub(super) geometry: serde_json::Value,
    pub(super) policy: ManagedVllmPlannerPolicy,
    pub(super) sizing: ManagedVllmPlannerSizing,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct ManagedVllmPlannerPolicy {
    pub(super) target_concurrency: u64,
    #[serde(default)]
    pub(super) maximum_concurrency: Option<u64>,
    pub(super) headroom_percent: u64,
    pub(super) prefix_blocks: u64,
    pub(super) alignment_blocks: u64,
    #[serde(default)]
    pub(super) min_bytes: Option<u64>,
    #[serde(default)]
    pub(super) max_bytes: Option<u64>,
    pub(super) strict_concurrency: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ManagedVllmPlannerSizing {
    pub(super) ranks: Vec<ManagedVllmPlannerRankSizing>,
    pub(super) total_desired_bytes: u64,
    pub(super) total_maximum_bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct ManagedVllmPlannerRankSizing {
    pub(super) rank: u64,
    pub(super) device_id: u64,
    pub(super) bytes_per_block: u64,
    pub(super) sequence_blocks: u64,
    pub(super) minimum_blocks: u64,
    pub(super) minimum_bytes: u64,
    pub(super) base_blocks: u64,
    pub(super) headroom_blocks: u64,
    pub(super) desired_blocks: u64,
    pub(super) desired_bytes: u64,
    pub(super) maximum_blocks: u64,
    pub(super) maximum_bytes: u64,
    pub(super) effective_target_concurrency: u64,
    pub(super) concurrency_reduced: bool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct ManagedVllmPlannerGeometry {
    pub(super) identity: ManagedVllmPlannerIdentity,
    pub(super) model_fingerprint: String,
    pub(super) max_model_len: u64,
    pub(super) tensor_parallel_size: u64,
    pub(super) attention_backend: String,
    pub(super) layout_id: String,
    pub(super) total_pool_bytes_per_block: u64,
    pub(super) ranks: Vec<ManagedVllmPlannerRankGeometry>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct ManagedVllmPlannerIdentity {
    pub(super) adapter_id: String,
    pub(super) adapter_version: String,
    pub(super) backend_version: String,
    pub(super) profile_id: String,
    pub(super) layout_version: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct ManagedVllmPlannerRankGeometry {
    pub(super) rank: u64,
    pub(super) device_id: u64,
    pub(super) pool_bytes_per_block: u64,
    pub(super) fixed_overhead_blocks: u64,
    pub(super) required_blocks_per_sequence: u64,
    pub(super) cache_groups: Vec<ManagedVllmPlannerCacheGroup>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct ManagedVllmPlannerCacheGroup {
    pub(super) group_id: String,
    pub(super) layers: Vec<String>,
    pub(super) block_size_tokens: u64,
    pub(super) bytes_per_group_block: u64,
    pub(super) required_blocks_per_sequence: u64,
    pub(super) kv_heads: u64,
    pub(super) key_head_dim: u64,
    pub(super) value_head_dim: u64,
    pub(super) element_type: ManagedVllmPlannerElementType,
    pub(super) policy: ManagedVllmPlannerCachePolicy,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct ManagedVllmPlannerElementType {
    pub(super) name: String,
    pub(super) bits: u64,
    pub(super) bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct ManagedVllmPlannerCachePolicy {
    pub(super) kind: String,
    #[serde(default)]
    pub(super) window_tokens: Option<u64>,
    #[serde(default)]
    pub(super) extra_retained_tokens: Option<u64>,
}
