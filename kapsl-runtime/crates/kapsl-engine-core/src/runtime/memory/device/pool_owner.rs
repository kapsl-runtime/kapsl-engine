//! Mapping memory owners and classes to pool owners, pool classes and
//! metric labels.

use crate::runtime::memory::{MemoryAllocationClass, MemoryOwner};
use kapsl_core::EngineKind;
use kapsl_hal::gpu_arena::{PoolAllocationClass, PoolBackend, PoolOwner};

pub(super) fn pool_owner_for(kind: EngineKind, owner: MemoryOwner) -> PoolOwner {
    if kind.is_gguf() {
        PoolOwner::gguf(
            owner.model_id,
            owner.replica_id,
            PoolAllocationClass::PersistentWeights,
        )
    } else if kind == EngineKind::Native {
        PoolOwner::native(
            owner.model_id,
            owner.replica_id,
            PoolAllocationClass::PersistentWeights,
        )
    } else {
        PoolOwner::onnx(
            owner.model_id,
            owner.replica_id,
            PoolAllocationClass::PersistentWeights,
        )
    }
}

pub(super) fn pool_class(class: MemoryAllocationClass) -> PoolAllocationClass {
    match class {
        MemoryAllocationClass::PersistentWeights | MemoryAllocationClass::ModelSession => {
            PoolAllocationClass::PersistentWeights
        }
        MemoryAllocationClass::KvCache => PoolAllocationClass::KvCache,
        MemoryAllocationClass::TransientWorkspace => PoolAllocationClass::TransientWorkspace,
        MemoryAllocationClass::BlockTable => PoolAllocationClass::BlockTable,
        MemoryAllocationClass::RequestTransient => PoolAllocationClass::RequestTransient,
        // Runtime overhead is attribution only and is never admitted through an
        // adapter; the closest pool class keeps the match total.
        MemoryAllocationClass::ExternallyOwned | MemoryAllocationClass::RuntimeOverhead => {
            PoolAllocationClass::ExternallyOwned
        }
    }
}

pub(super) fn memory_class(class: PoolAllocationClass) -> MemoryAllocationClass {
    match class {
        PoolAllocationClass::PersistentWeights => MemoryAllocationClass::PersistentWeights,
        PoolAllocationClass::KvCache => MemoryAllocationClass::KvCache,
        PoolAllocationClass::TransientWorkspace => MemoryAllocationClass::TransientWorkspace,
        PoolAllocationClass::BlockTable => MemoryAllocationClass::BlockTable,
        PoolAllocationClass::RequestTransient => MemoryAllocationClass::RequestTransient,
        PoolAllocationClass::ExternallyOwned => MemoryAllocationClass::ExternallyOwned,
    }
}

pub(super) fn pool_owner_metric_label(owner: PoolOwner) -> String {
    let backend = match owner.backend() {
        PoolBackend::Onnx => "onnx",
        PoolBackend::Gguf => "gguf",
        PoolBackend::Native => "native",
    };
    let class = match owner.class() {
        PoolAllocationClass::PersistentWeights => "persistent-weights",
        PoolAllocationClass::KvCache => "kv-cache",
        PoolAllocationClass::TransientWorkspace => "transient-workspace",
        PoolAllocationClass::BlockTable => "block-table",
        PoolAllocationClass::RequestTransient => "request-transient",
        PoolAllocationClass::ExternallyOwned => "externally-owned",
    };
    match (owner.model_id(), owner.replica_id()) {
        (Some(model_id), Some(replica_id)) => {
            format!("{backend}:{model_id}:{replica_id}:{class}")
        }
        _ => format!("{backend}:unattributed:{class}"),
    }
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

pub(super) fn pool_snapshot_metrics(
    snapshot: kapsl_hal::gpu_arena::GpuDevicePoolSnapshot,
) -> kapsl_monitor::metrics::GpuDevicePoolMetrics {
    let owners = snapshot
        .owners
        .into_iter()
        .map(|owner| kapsl_monitor::metrics::GpuDevicePoolOwnerMetrics {
            owner: pool_owner_metric_label(owner.owner),
            usage_bytes: usize_to_u64(owner.usage_bytes),
            guaranteed_bytes: usize_to_u64(owner.guaranteed_bytes),
            max_bytes: usize_to_u64(owner.max_bytes),
            admitted: owner.admitted,
            allocatable_bytes: usize_to_u64(owner.allocatable_bytes),
        })
        .collect();
    kapsl_monitor::metrics::GpuDevicePoolMetrics {
        allocated_bytes: usize_to_u64(snapshot.allocated_bytes),
        live_allocations: usize_to_u64(snapshot.live_allocation_count),
        free_bytes: usize_to_u64(snapshot.free_bytes),
        free_ranges: usize_to_u64(snapshot.free_range_count),
        largest_free_range_bytes: usize_to_u64(snapshot.largest_free_range_bytes),
        fragmentation_ratio: snapshot.fragmentation_ratio,
        owners,
    }
}
