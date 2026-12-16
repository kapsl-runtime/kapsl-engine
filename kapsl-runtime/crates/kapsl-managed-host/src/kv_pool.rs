//! A managed backend's KV pool as the reclaim planner sees it: whether it
//! can be trimmed now, how far, and the trim itself. Every managed backend
//! resizes through the engine's one KV coordinator.

use kapsl_engine_core::runtime::kv::{
    ExternalKvCoordinator, ManagedVllmKvDeviceSnapshot, ManagedVllmKvResizeSnapshot,
};
use kapsl_engine_core::runtime::memory::KvTrimCandidate;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Shrink a managed KV pool to `target_block_count` without draining, and
/// wait until its pages are unmapped and their charge is released. Returns
/// the block count reached. Shared by every managed backend, since they all
/// resize through one coordinator.
pub(crate) async fn trim_kv_pool(
    coordinator: Arc<ExternalKvCoordinator>,
    participant_id: &str,
    target_block_count: u64,
    timeout: Duration,
) -> Result<u64, String> {
    let request_coordinator = coordinator.clone();
    let participant = participant_id.to_string();
    let generation = tokio::task::spawn_blocking(move || {
        request_coordinator.request_managed_vllm_resize(&participant, target_block_count, false)
    })
    .await
    .map_err(|error| format!("KV trim task failed: {error}"))??;
    let deadline = Instant::now() + timeout;
    loop {
        let snapshot = coordinator
            .managed_vllm_resize_snapshot(participant_id)?
            .ok_or_else(|| format!("KV participant '{participant_id}' is gone"))?;
        if let Some(failure) = snapshot.failure {
            return Err(format!("KV trim generation {generation} failed: {failure}"));
        }
        if snapshot.pending_generation != Some(generation) {
            return Ok(snapshot.current_block_count);
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "KV trim generation {generation} did not finish within {}s",
                timeout.as_secs()
            ));
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Bytes that `blocks` KV blocks take on each device of a pool.
pub(crate) fn kv_block_bytes(
    devices: &[ManagedVllmKvDeviceSnapshot],
    blocks: u64,
) -> Vec<(kapsl_engine_core::runtime::memory::MemoryDomain, usize)> {
    devices
        .iter()
        .filter(|device| device.allocated_blocks > 0)
        .map(|device| {
            let bytes = u128::from(device.backing_bytes) * u128::from(blocks)
                / u128::from(device.allocated_blocks);
            (
                kapsl_engine_core::runtime::memory::MemoryDomain::Cuda {
                    device_id: device.device_id as usize,
                },
                usize::try_from(bytes).unwrap_or(usize::MAX),
            )
        })
        .filter(|(_, bytes)| *bytes > 0)
        .collect()
}

/// Whether a pool can be trimmed now, and how far: to the floor rounded up
/// to the resize alignment, as the coordinator requires. The planner trims
/// it no further than the need calls for.
pub(crate) fn kv_trim_candidate(
    participant_id: &str,
    resize: &ManagedVllmKvResizeSnapshot,
    devices: &[ManagedVllmKvDeviceSnapshot],
) -> Option<KvTrimCandidate> {
    if resize.pending_generation.is_some() || resize.failure.is_some() || devices.is_empty() {
        return None;
    }
    if devices.iter().any(|device| {
        device.active_sequences != 0 || !device.participant_active || device.allocated_blocks == 0
    }) {
        return None;
    }
    let alignment = resize.resize_alignment_blocks.max(1);
    let target = resize
        .minimum_block_count
        .div_ceil(alignment)
        .checked_mul(alignment)?;
    if target >= resize.current_block_count {
        return None;
    }
    let bytes = kv_block_bytes(devices, resize.current_block_count - target);
    (!bytes.is_empty()).then(|| KvTrimCandidate {
        participant_id: participant_id.to_string(),
        current_block_count: resize.current_block_count,
        target_block_count: target,
        alignment_blocks: alignment,
        grew_ago: resize.since_last_growth,
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv_snapshot(backing_bytes: u64) -> ManagedVllmKvDeviceSnapshot {
        ManagedVllmKvDeviceSnapshot {
            device_id: 0,
            total_blocks: 320,
            allocated_blocks: backing_bytes / 196_608,
            backing_bytes,
            participant_active: true,
            ..Default::default()
        }
    }

    fn resize_shape(minimum: u64, current: u64, alignment: u64) -> ManagedVllmKvResizeSnapshot {
        ManagedVllmKvResizeSnapshot {
            minimum_block_count: minimum,
            current_block_count: current,
            maximum_block_count: 320,
            resize_alignment_blocks: alignment,
            ..Default::default()
        }
    }

    #[test]
    fn an_idle_pool_is_trimmed_to_its_aligned_floor() {
        // 100 blocks mapped at 196 608 bytes each; floor 30, alignment 16.
        let devices = [kv_snapshot(100 * 196_608)];
        let candidate =
            kv_trim_candidate("p", &resize_shape(30, 100, 16), &devices).expect("trimmable");
        assert_eq!(candidate.target_block_count, 32);
        assert_eq!(candidate.alignment_blocks, 16);
        assert_eq!(candidate.grew_ago, None);
        assert_eq!(
            candidate.bytes,
            [(
                kapsl_engine_core::runtime::memory::MemoryDomain::Cuda { device_id: 0 },
                68 * 196_608
            )]
        );
    }

    #[test]
    fn a_pool_in_use_resizing_or_at_its_floor_is_not_trimmed() {
        let shape = resize_shape(30, 100, 16);
        let busy = [ManagedVllmKvDeviceSnapshot {
            active_sequences: 1,
            ..kv_snapshot(100 * 196_608)
        }];
        assert!(kv_trim_candidate("p", &shape, &busy).is_none());

        let idle = [kv_snapshot(100 * 196_608)];
        let resizing = ManagedVllmKvResizeSnapshot {
            pending_generation: Some(4),
            ..shape.clone()
        };
        assert!(kv_trim_candidate("p", &resizing, &idle).is_none());
        // 32 mapped is already the aligned floor.
        assert!(kv_trim_candidate("p", &resize_shape(30, 32, 16), &idle).is_none());
        assert!(kv_trim_candidate("p", &shape, &[]).is_none());
    }

    #[test]
    fn a_trim_candidate_says_when_its_pool_last_grew() {
        let grew = ManagedVllmKvResizeSnapshot {
            since_last_growth: Some(Duration::from_secs(2)),
            ..resize_shape(30, 100, 16)
        };
        let candidate =
            kv_trim_candidate("p", &grew, &[kv_snapshot(100 * 196_608)]).expect("trimmable");
        assert_eq!(candidate.grew_ago, Some(Duration::from_secs(2)));
    }
}
