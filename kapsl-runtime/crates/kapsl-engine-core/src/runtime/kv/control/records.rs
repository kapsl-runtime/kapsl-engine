//! What the coordinator remembers about a participant, a pool resize and
//! an external lease.

use crate::runtime::kv::control::{
    ManagedKvGrantSnapshot, SharedPoolLeaseAllocation, SharedPoolSet,
};
use crate::runtime::memory::{MemoryLease, MemoryOwner};
use kapsl_kv_abi::{
    KvContractError, KvLease, KvParticipantRegistration, KvPoolResizeOperation, KvPoolResizeStage,
    KvRegistrationReceipt, KvReserveRequest, KvSharedPoolAttachment,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(super) struct ParticipantRecord {
    pub(super) registration: KvParticipantRegistration,
    pub(super) owner: MemoryOwner,
    pub(super) receipt: KvRegistrationReceipt,
    pub(super) shared_pools: Option<Arc<SharedPoolSet>>,
    pub(super) shared_activation: Option<SharedPoolActivation>,
    pub(super) resize: Option<SharedPoolResizeRecord>,
    /// The provisional grant the participant registered with, if any.
    pub(super) grant: Option<ManagedKvGrantSnapshot>,
    /// Blocks the latest reservation needed that an elastic pool could not
    /// supply, and when. Live resize grows the pool on this signal: leased
    /// utilization alone never shows a request the pool turned away.
    pub(super) unmet_demand: Option<(u64, Instant)>,
    /// When the pool last started growing. Reclaim leaves a pool that grew a
    /// moment ago to the model it grew for.
    pub(super) last_growth: Option<Instant>,
}

pub(super) struct ParticipantSnapshot {
    pub(super) registration: KvParticipantRegistration,
    pub(super) owner: MemoryOwner,
    pub(super) shared_pools: Option<Arc<SharedPoolSet>>,
    pub(super) active: bool,
}

pub(super) struct SharedPoolActivation {
    pub(super) attachments: BTreeMap<String, KvSharedPoolAttachment>,
    pub(super) active: bool,
}

pub(super) struct SharedPoolResizeRecord {
    pub(super) generation: u64,
    pub(super) from_block_count: u64,
    pub(super) target_block_count: u64,
    /// A shrink whose scheduler drains the tail. It may wait for requests,
    /// and is cancelled rather than fenced while the tail drains.
    pub(super) drain: bool,
    pub(super) stage: KvPoolResizeStage,
    pub(super) physical_operations: Vec<KvPoolResizeOperation>,
    pub(super) worker_acks: BTreeSet<String>,
    pub(super) scheduler_acks: BTreeSet<String>,
    pub(super) deadline: Instant,
    pub(super) failure: Option<String>,
}

impl SharedPoolResizeRecord {
    /// A draining shrink before its scheduler acknowledged the retirement.
    pub(super) fn cancellable(&self) -> bool {
        self.drain && self.stage == KvPoolResizeStage::RetireScheduler && self.failure.is_none()
    }
}

pub(super) fn densify_worker_resize_handle_indices(
    operations: &mut [KvPoolResizeOperation],
) -> Result<(), KvContractError> {
    let mut next_handle_index = 0u32;
    for operation in operations {
        // Offsets are stripe-relative in a striped pool (KV ABI 1.6), so they
        // repeat across stripes; order by stripe first.
        operation
            .segments
            .sort_by_key(|segment| (segment.stripe, segment.offset_bytes));
        for segment in &mut operation.segments {
            segment.handle_index = next_handle_index;
            next_handle_index =
                next_handle_index
                    .checked_add(1)
                    .ok_or_else(|| KvContractError::Internal {
                        message: "resize response handle index overflowed".to_string(),
                    })?;
        }
    }
    Ok(())
}

pub(super) struct ExternalLeaseRecord {
    pub(super) public: KvLease,
    pub(super) request: KvReserveRequest,
    pub(super) participant_id: String,
    pub(super) ttl: Duration,
    pub(super) expires_at: Instant,
    pub(super) memory: Option<MemoryLease>,
    pub(super) shared_pools: Option<Arc<SharedPoolSet>>,
    pub(super) shared_allocation: Option<SharedPoolLeaseAllocation>,
}
