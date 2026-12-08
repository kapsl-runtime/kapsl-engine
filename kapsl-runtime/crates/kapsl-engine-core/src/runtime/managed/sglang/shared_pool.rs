//! The elastic tier: a shared KV pool the runtime owns, its
//! provisioning grant, and growing or shrinking it under supervision.

use crate::runtime::kv::{
    ExternalKvCoordinator, ProvisionalKvCandidate, ProvisionalKvGrantRequest,
};
use crate::runtime::managed::kv_sizing::PoolReading;
use crate::runtime::managed::server::{
    managed_kv_participant_config, ManagedKvStatus, ManagedServerDeployment,
};
use crate::runtime::managed::sglang::{
    SglangKvGeometry, SglangLiveResizePolicy, KV_ELEMENT_BYTES, KV_PADDING_TOKENS,
    MANAGED_SGLANG_ADAPTER_ID, MANAGED_SGLANG_ADAPTER_VERSION, MANAGED_SGLANG_BACKEND_VERSION,
    MANAGED_SGLANG_SHARED_POOL_PROFILE_ID, SGLANG_CAPACITY_GROUP_ID, SGLANG_CAPACITY_POOL_ID,
};
use kapsl_kv_abi::{KvAdapterProfile, KvMemoryDomain, KV_MAX_POOL_STRIPES};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Minimum and maximum pool in blocks (one token each) for `alignment`, the
/// fewest blocks whose bytes in one stripe fill whole CUDA VMM granules.
///
/// The minimum holds one full context plus SGLang's padding page: SGLang fixes
/// its longest request from the pool it starts with, so the pool must never
/// shrink below that. The maximum is the pool SGLang reserves address space
/// for; `--max-total-tokens` is one less, since the padding page is not
/// schedulable.
pub(super) fn shared_pool_bounds(
    alignment: u64,
    context_length: u64,
    pool_tokens: u64,
) -> Result<(u64, u64), String> {
    if alignment == 0 {
        return Err("the CUDA VMM block alignment is zero".to_string());
    }
    let round_up = |blocks: u64| {
        blocks
            .checked_add(alignment - 1)
            .map(|blocks| blocks / alignment * alignment)
    };
    let minimum = context_length
        .checked_add(KV_PADDING_TOKENS)
        .and_then(round_up)
        .ok_or_else(|| "the managed SGLang minimum KV pool overflowed".to_string())?;
    let maximum = pool_tokens
        .checked_add(KV_PADDING_TOKENS)
        .map(|blocks| blocks.max(minimum))
        .and_then(round_up)
        .filter(|maximum| maximum - 1 <= u64::from(u32::MAX))
        .ok_or_else(|| {
            "the managed SGLang maximum KV pool exceeds SGLang's token limit; lower metadata.serving.sglang.max_total_tokens or context_length".to_string()
        })?;
    Ok((minimum, maximum))
}

/// Digest of what the grant certifies, bound into the provisioning proof.
fn shared_pool_geometry_digest(geometry: &SglangKvGeometry, minimum: u64, maximum: u64) -> String {
    let canonical = format!(
        "{MANAGED_SGLANG_SHARED_POOL_PROFILE_ID};layers={};kv_heads={};head_dim={};element_bytes={KV_ELEMENT_BYTES};page_tokens=1;stripes={};row_bytes={};minimum_blocks={minimum};maximum_blocks={maximum}",
        geometry.layers,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.stripe_count(),
        geometry.row_bytes,
    );
    format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()))
}

/// Everything one replica needs to run the elastic shared-pool tier.
pub(super) struct SglangSharedPool {
    pub(super) deployment: Arc<ManagedServerDeployment>,
    pub(super) participant_base: String,
    pub(super) model_fingerprint: String,
    pub(super) device_id: u32,
    pub(super) geometry: SglangKvGeometry,
    /// Longest request, and with it the smallest pool.
    pub(super) context_length: u64,
    /// Tokens the pool may grow to.
    pub(super) pool_tokens: u64,
    pub(super) target_concurrency: u64,
    /// How long a reserved grant waits for the child to register.
    pub(super) grant_ttl: Duration,
    pub(super) policy: SglangLiveResizePolicy,
    /// When utilization last dropped to the shrink threshold.
    pub(super) low_since: Mutex<Option<Instant>>,
}

/// What one start of the server is launched with.
pub(super) struct SglangSharedLaunch {
    pub(super) participant_config: String,
    pub(super) max_total_tokens: u64,
}

impl SglangSharedPool {
    fn memory_domains(&self) -> BTreeSet<KvMemoryDomain> {
        BTreeSet::from([KvMemoryDomain::Cuda {
            device_id: self.device_id,
        }])
    }

    /// The grant request for one start, sized by `alignment`.
    pub(super) fn grant_request(
        &self,
        alignment: u64,
    ) -> Result<ProvisionalKvGrantRequest, String> {
        let (minimum, maximum) =
            shared_pool_bounds(alignment, self.context_length, self.pool_tokens)?;
        let stripe_count = u32::try_from(self.geometry.stripe_count())
            .ok()
            .filter(|stripes| *stripes <= KV_MAX_POOL_STRIPES)
            .ok_or_else(|| {
                format!(
                    "a model with {} layers has more K and V buffers than the {KV_MAX_POOL_STRIPES} stripes one pool can carry",
                    self.geometry.layers
                )
            })?;
        Ok(ProvisionalKvGrantRequest {
            participant_base: self.participant_base.clone(),
            backend: "sglang".to_string(),
            model_fingerprint: self.model_fingerprint.clone(),
            geometry_digest: shared_pool_geometry_digest(&self.geometry, minimum, maximum),
            adapter_profile: KvAdapterProfile {
                adapter_id: MANAGED_SGLANG_ADAPTER_ID.to_string(),
                adapter_version: MANAGED_SGLANG_ADAPTER_VERSION.to_string(),
                backend_version: MANAGED_SGLANG_BACKEND_VERSION.to_string(),
                profile_id: MANAGED_SGLANG_SHARED_POOL_PROFILE_ID.to_string(),
            },
            capacity_pool_id: SGLANG_CAPACITY_POOL_ID.to_string(),
            group_ids: BTreeSet::from([SGLANG_CAPACITY_GROUP_ID.to_string()]),
            memory_domains: self.memory_domains(),
            // The pool starts at its minimum: the headroom above it is mapped
            // by growth, as separate segments the pool can shrink back from.
            candidates: vec![ProvisionalKvCandidate {
                block_count: minimum,
                bytes_per_block: self.geometry.bytes_per_token,
                effective_target_concurrency: self.target_concurrency,
            }],
            maximum_block_count: Some(maximum),
            stripe_count: Some(stripe_count),
            ttl: self.grant_ttl,
        })
    }

    /// Reserve the provisioning grant for one start, and the configuration
    /// that hands it to the child. Each start needs a fresh grant: a grant is
    /// single-use, and retiring the previous process cancels an unused one.
    pub(super) fn launch(&self) -> Result<SglangSharedLaunch, String> {
        let coordinator = self.deployment.coordinator()?;
        let alignment = coordinator.managed_vllm_live_resize_alignment_blocks(
            &self.memory_domains(),
            self.geometry.row_bytes,
        )?;
        let request = self.grant_request(alignment)?;
        let maximum = request
            .maximum_block_count
            .expect("a shared-pool grant is elastic");
        let grant = coordinator.reserve_provisional_kv_grant(&request)?;
        let config = (|| {
            let mut config = managed_kv_participant_config(
                &self.deployment.control_endpoint,
                &self.participant_base,
                &self.model_fingerprint,
                kapsl_kv_abi::KvParticipantMode::SharedPool,
                &[self.device_id as usize],
                self.deployment.lease_ttl_ms,
            )?;
            config.live_resize = true;
            config.provisioning_grant = Some(grant.proof.clone());
            config
                .validate()
                .map_err(|error| format!("managed SGLang participant config: {error}"))?;
            serde_json::to_string(&config)
                .map_err(|error| format!("serialize managed SGLang participant config: {error}"))
        })();
        let participant_config = match config {
            Ok(config) => config,
            Err(error) => {
                coordinator.cancel_provisional_kv_grants(&self.participant_base);
                return Err(error);
            }
        };
        log::info!(
            "[sglang-memory] participant={} device={} stripes={} bytes_per_token={} minimum_tokens={} maximum_tokens={} alignment_tokens={}",
            self.participant_base,
            self.device_id,
            self.geometry.stripe_count(),
            self.geometry.bytes_per_token,
            grant.selected_candidate.block_count,
            maximum,
            alignment,
        );
        Ok(SglangSharedLaunch {
            participant_config,
            max_total_tokens: maximum - 1,
        })
    }

    pub(super) fn kv_status(
        &self,
        coordinator: &ExternalKvCoordinator,
        participant_base: &str,
    ) -> Result<Option<ManagedKvStatus>, String> {
        let Some(snapshot) = coordinator.managed_shared_kv_snapshot(participant_base)? else {
            return Ok(None);
        };
        if !snapshot.active {
            return Ok(None);
        }
        Ok(Some(ManagedKvStatus {
            revision: snapshot.participant_epoch,
            capacity_bytes: snapshot.mapped_bytes,
            leased_bytes: snapshot.leased_bytes,
            active_leases: snapshot.active_leases,
        }))
    }

    /// One pass of the resize policy. Returns the blocks to ask reclaim for
    /// when every growth target was turned away while a reservation waits.
    pub(super) fn supervise(
        &self,
        coordinator: &ExternalKvCoordinator,
        participant_base: &str,
    ) -> Result<Option<u64>, String> {
        if !coordinator
            .managed_shared_kv_snapshot(participant_base)?
            .is_some_and(|snapshot| snapshot.active)
        {
            return Ok(None);
        }
        let Some(resize) = coordinator.managed_vllm_resize_snapshot(participant_base)? else {
            return Ok(None);
        };
        if let Some(failure) = resize.failure {
            return Err(format!("coordinator fenced the pending resize: {failure}"));
        }
        let mut low_since = self.low_since.lock();
        if resize.pending_generation.is_some() {
            *low_since = None;
            return Ok(None);
        }
        let devices = coordinator.managed_vllm_kv_snapshot(participant_base)?;
        if devices.is_empty() || devices.iter().any(|device| device.allocated_blocks == 0) {
            return Ok(None);
        }
        // SGLang's pool counts tokens, so a block here is one token.
        let active = devices
            .iter()
            .map(|device| device.active_blocks)
            .max()
            .unwrap_or_default();
        let utilization_percent = active
            .saturating_mul(100)
            .div_ceil(resize.current_block_count.max(1));
        let reading = PoolReading {
            current: resize.current_block_count,
            floor: resize.minimum_block_count,
            maximum: resize.maximum_block_count,
            alignment: resize.resize_alignment_blocks,
            active,
            unmet: resize.unmet_demand_blocks,
            sequence_blocks: self.context_length,
        };
        let policy = &self.policy;
        // A reservation the pool turned away is demand that leased
        // utilization does not show. Grow for it without waiting for the
        // threshold.
        let targets = if (utilization_percent >= policy.grow_utilization_percent
            || resize.unmet_demand_blocks != 0)
            && resize.current_block_count < resize.maximum_block_count
        {
            *low_since = None;
            reading.growth_targets()
        } else if utilization_percent <= policy.shrink_utilization_percent {
            let since = *low_since.get_or_insert_with(Instant::now);
            if since.elapsed() >= policy.shrink_idle
                && resize.current_block_count > resize.minimum_block_count
            {
                let target = reading.shrink_target(
                    policy.grow_utilization_percent,
                    policy.shrink_utilization_percent,
                );
                if target.is_none() {
                    // The pool holds no more than it should keep; start a
                    // fresh idle window.
                    *low_since = None;
                }
                target.into_iter().collect()
            } else {
                Vec::new()
            }
        } else {
            *low_since = None;
            Vec::new()
        };
        let mut refused_target = None;
        for target in targets {
            // SGLang places a request's tokens anywhere in the mapped pool
            // and cannot drain a tail while it runs, so a shrink is admitted
            // only while the server holds no lease. One that is not admitted
            // is retried on the next pass.
            match coordinator.request_managed_vllm_resize(participant_base, target, false) {
                Ok(generation) => {
                    *low_since = None;
                    log::info!(
                        "[sglang-supervisor] requested live KV resize participant={participant_base} generation={generation} from_tokens={} target_tokens={target} active_tokens={active} unmet_demand_tokens={}",
                        resize.current_block_count,
                        resize.unmet_demand_blocks,
                    );
                    return Ok(None);
                }
                Err(error) if error.contains("resize was not admitted") => {
                    log::debug!(
                        "[sglang-supervisor] deferred live KV resize participant={participant_base} target_tokens={target}: {error}"
                    );
                    refused_target = Some(target);
                }
                Err(error) => return Err(error),
            }
        }
        // Every target was turned away. A growth among them is memory the
        // GPU lacks, which reclaim may free from other models.
        Ok(reading.reclaim_growth(refused_target))
    }
}
