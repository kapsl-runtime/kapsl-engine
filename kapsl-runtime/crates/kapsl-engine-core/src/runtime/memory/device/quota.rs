//! Pool quotas per workload: configured values, default guarantees and
//! why an admission is refused.

use crate::runtime::env::{
    GPU_DEVICE_POOL_BYTES_ENV, GPU_PACK_GUARANTEED_BYTES_ENV, GPU_PACK_MAX_BYTES_ENV,
};
use crate::runtime::memory::device::{configured_pack_bytes, GGUF_POOL_BACKEND, ONNX_POOL_BACKEND};
use kapsl_hal::gpu_arena::{GpuDevicePoolSnapshot, PoolBackend, PoolOwner};
use kapsl_hal::gpu_arena_region::GpuArenaRegion;

/// The pool quota an operator configured for a workload's backend.
pub(super) struct ConfiguredQuota {
    /// `None` when the operator set no guarantee; admission then picks the
    /// default, which depends on what the pool can still protect.
    pub(super) guaranteed: Option<usize>,
    pub(super) max: usize,
    /// The setting that controls the guarantee, for messages.
    pub(super) guarantee_setting: String,
}

pub(super) fn configured_quota(
    pool: &GpuArenaRegion,
    owner: PoolOwner,
    device_id: usize,
) -> Result<ConfiguredQuota, String> {
    let backend = owner.backend();
    let capacity = pool.capacity_bytes();
    let (max, _) = quota_bound(GPU_PACK_MAX_BYTES_ENV, backend, device_id)?;
    let max = max.unwrap_or(capacity);
    // Explicit per-owner settings retain full control (including zero).
    let (guaranteed, guarantee_setting) =
        quota_bound(GPU_PACK_GUARANTEED_BYTES_ENV, backend, device_id)?;
    if guaranteed.is_some_and(|guaranteed| guaranteed > max) || max > capacity {
        return Err(format!(
            "invalid quota for {owner:?} on device {device_id}: guaranteed={}, max={max}, pool_capacity={capacity}",
            guaranteed.map_or_else(|| "default".to_string(), |bytes| bytes.to_string())
        ));
    }
    Ok(ConfiguredQuota {
        guaranteed,
        max,
        guarantee_setting,
    })
}

/// Whether the operator gave the models of a backend a share of the device
/// pool, so that they are meant to draw from it. A setting that cannot be
/// read counts too: admission to the pool reports it.
pub(crate) fn pack_quota_is_set(backend: PoolBackend, device_id: usize) -> bool {
    [GPU_PACK_GUARANTEED_BYTES_ENV, GPU_PACK_MAX_BYTES_ENV]
        .into_iter()
        .any(|setting| !matches!(quota_bound(setting, backend, device_id), Ok((None, _))))
}

/// The pack ids the quota settings name a workload by. A backend pack's
/// workload is named by its pack id. The workloads of the routes that
/// predate backend packs are named by their group; llama.cpp's is also
/// named by the id of the llama.cpp pack.
pub(super) fn quota_names(backend: PoolBackend) -> Vec<&'static str> {
    let mut names = vec![backend.name()];
    if backend == GGUF_POOL_BACKEND {
        names.push("llama-cpp");
    }
    names
}

/// One bound of a workload's quota, from the list setting `pack_setting`,
/// and how to write that setting for the workload, for messages.
///
/// Kapsl 0.3.2 set quotas per backend group with
/// `KAPSL_GPU_{ONNX,GGUF,NATIVE}_{GUARANTEED,MAX}_BYTES`; 0.3.3 still read
/// them, with a warning, and 0.3.4 does not.
fn quota_bound(
    pack_setting: &str,
    backend: PoolBackend,
    device_id: usize,
) -> Result<(Option<usize>, String), String> {
    let names = quota_names(backend);
    // A guarantee of zero turns the default off; a maximum of zero is a
    // mistake.
    let zero_allowed = pack_setting == GPU_PACK_GUARANTEED_BYTES_ENV;
    let bytes = configured_pack_bytes(pack_setting, &names, device_id, zero_allowed)?;
    let setting = match bytes {
        Some(_) => format!("{pack_setting} ({}=...)", names[0]),
        None => format!("{pack_setting} ({}=<bytes>)", names[0]),
    };
    Ok((bytes, setting))
}

/// The share of a pool a workload is guaranteed when its operator set none:
/// the bytes its load `planned` on the device, at most a quarter of the pool
/// and its maximum. A load that plans no pool bytes gets the quarter.
///
/// A workload is one model replica. Until 0.3.4 each one was guaranteed a
/// quarter of the pool whatever it planned, so four models reserved the
/// whole pool and a fifth could allocate nothing (#538).
pub(super) fn default_guarantee_share(capacity: usize, max: usize, planned: usize) -> usize {
    let quarter = (capacity / 4).min(max);
    if planned == 0 {
        quarter
    } else {
        planned.min(quarter)
    }
}

/// The guarantee of a workload whose operator set none: its share of the
/// pool ([`default_guarantee_share`]), or as much of that share as the pool
/// can still protect.
///
/// The pool refuses a guarantee that does not fit beside the unused guarantees
/// of the workloads already admitted. With the full share that turned away a
/// new workload as soon as a resident had grown past its own quarter, however
/// much of the pool was free (#250). A default is not worth a refused load, so
/// it shrinks to what is left. A guarantee the operator set is never changed.
pub(super) fn default_guarantee(
    capacity: usize,
    max: usize,
    planned: usize,
    snapshot: &GpuDevicePoolSnapshot,
    owner: PoolOwner,
) -> usize {
    default_guarantee_share(capacity, max, planned).min(unprotected_free_bytes(snapshot, owner))
}

/// The unused part of every other admitted workload's guarantee: bytes that
/// are free in the pool but that only that workload may take. Each workload is
/// named by one of its owners.
pub(super) fn guarantees_held_for_others(
    snapshot: &GpuDevicePoolSnapshot,
    owner: PoolOwner,
) -> Vec<(PoolOwner, usize)> {
    let workload = owner.workload();
    // A workload appears once per allocation class it uses. Its guarantee is
    // repeated on each entry, and its usage is the sum of them.
    let mut workloads: Vec<(PoolOwner, usize, usize)> = Vec::new();
    for entry in &snapshot.owners {
        let other = entry.owner.workload();
        if !entry.admitted || other == workload {
            continue;
        }
        match workloads
            .iter_mut()
            .find(|(named, ..)| named.workload() == other)
        {
            Some((_, _, usage)) => *usage = usage.saturating_add(entry.usage_bytes),
            None => workloads.push((entry.owner, entry.guaranteed_bytes, entry.usage_bytes)),
        }
    }
    workloads
        .into_iter()
        .map(|(named, guaranteed, usage)| (named, guaranteed.saturating_sub(usage)))
        .filter(|(_, held)| *held > 0)
        .collect()
}

/// Free pool bytes that no other admitted workload holds a guarantee on.
pub(super) fn unprotected_free_bytes(snapshot: &GpuDevicePoolSnapshot, owner: PoolOwner) -> usize {
    let held = guarantees_held_for_others(snapshot, owner)
        .iter()
        .fold(0usize, |total, (_, held)| total.saturating_add(*held));
    snapshot.free_bytes.saturating_sub(held)
}

pub(super) fn pool_workload_label(owner: PoolOwner) -> String {
    let backend = owner.backend();
    let backend = if backend == ONNX_POOL_BACKEND {
        "ONNX"
    } else if backend == GGUF_POOL_BACKEND {
        "GGUF"
    } else {
        backend.name()
    };
    match (owner.model_id(), owner.replica_id()) {
        (Some(model_id), Some(replica_id)) => {
            format!("{backend} model {model_id} replica {replica_id}")
        }
        _ => format!("{backend} (unattributed)"),
    }
}

/// Why the pool would not protect a workload's guarantee, with the numbers
/// that decide it: the free bytes, and who the rest of them are held for.
pub(super) fn pool_admission_refusal(
    owner: PoolOwner,
    device_id: usize,
    guaranteed: usize,
    guarantee_setting: &str,
    snapshot: &GpuDevicePoolSnapshot,
) -> String {
    let held = guarantees_held_for_others(snapshot, owner);
    let held_bytes = held
        .iter()
        .fold(0usize, |total, (_, held)| total.saturating_add(*held));
    let holders = if held.is_empty() {
        String::new()
    } else {
        let holders: Vec<_> = held
            .iter()
            .map(|(other, held)| format!("{} holds {held}", pool_workload_label(*other)))
            .collect();
        format!(": {}", holders.join(", "))
    };
    format!(
        "device-pool admission for {} on CUDA device {device_id} was refused: its guarantee of {guaranteed} bytes does not fit in the {} bytes of the pool that are free and not held for another workload (pool capacity {}, free {}, held for unused guarantees {held_bytes}{holders}). Lower {guarantee_setting} or the other workloads' guarantees, or give the pool more memory ({GPU_DEVICE_POOL_BYTES_ENV})",
        pool_workload_label(owner),
        snapshot.free_bytes.saturating_sub(held_bytes),
        snapshot.capacity_bytes,
        snapshot.free_bytes,
    )
}
