//! Shared KV pools: the backing and provisioner contracts, the allocator
//! state, and the set of pools one coordinator owns.

use crate::runtime::memory::{MemoryLease, MemoryOwner};
use kapsl_kv_abi::{
    KvContractError, KvMemoryDomain, KvParticipantRegistration, KvRegistrationReceipt,
    KvSharedPoolAllocationMode, KvSharedPoolDescriptor, KvVmmSegmentDescriptor,
};
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet, HashMap};
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

/// Physical data-plane storage retained for the lifetime of a provisioned
/// shared pool. Implementations clear every newly assigned block before its
/// handle is published to a participant.
pub(crate) trait SharedPoolBacking: Send + Sync {
    fn zero_blocks(
        &self,
        binding: &KvSharedPoolDescriptor,
        block_indices: &[u64],
    ) -> Result<(), KvContractError>;

    /// Release every physical transport allocation after all importers have
    /// been fenced. Failure must leave enough internal state for a later
    /// supervised retry; the owning authority lease remains charged meanwhile.
    fn release_after_fence(&self) -> Result<(), KvContractError> {
        Ok(())
    }

    fn grow_binding(
        &self,
        _binding: &KvSharedPoolDescriptor,
        _target_block_count: u64,
        _resize_generation: u64,
    ) -> Result<Vec<KvVmmSegmentDescriptor>, KvContractError> {
        Err(KvContractError::unsupported("grow_shared_pool_backing"))
    }

    fn shrink_segments(
        &self,
        _binding: &KvSharedPoolDescriptor,
        _target_block_count: u64,
    ) -> Result<Vec<KvVmmSegmentDescriptor>, KvContractError> {
        Err(KvContractError::unsupported("inspect_shared_pool_shrink"))
    }

    /// Resolve a requested shrink to a physical segment boundary. CUDA VMM
    /// allocation handles cannot be partially released, so the result may be
    /// smaller than the requested block count while remaining above the
    /// certified minimum.
    fn shrink_target_boundary(
        &self,
        _binding: &KvSharedPoolDescriptor,
        requested_block_count: u64,
    ) -> Result<u64, KvContractError> {
        Ok(requested_block_count)
    }

    fn release_binding_tail(
        &self,
        _binding: &KvSharedPoolDescriptor,
        _target_block_count: u64,
    ) -> Result<(), KvContractError> {
        Err(KvContractError::unsupported("release_shared_pool_tail"))
    }

    #[cfg(unix)]
    fn export_vmm_segments(
        &self,
        _segments: &[KvVmmSegmentDescriptor],
    ) -> Result<Vec<OwnedFd>, KvContractError> {
        Err(KvContractError::unsupported("export_cuda_vmm_segments"))
    }
}

pub(crate) struct ProvisionedSharedPools {
    pub(crate) descriptors: Vec<KvSharedPoolDescriptor>,
    pub(crate) backing: Arc<dyn SharedPoolBacking>,
    /// Exact authority charge retained alongside the physical backing. A
    /// provisional grant moves its existing lease here without release or
    /// reacquisition; legacy registrations create it inside the provisioner.
    pub(crate) memory_lease: Option<MemoryLease>,
}

impl Drop for ProvisionedSharedPools {
    fn drop(&mut self) {
        let Some(mut lease) = self.memory_lease.take() else {
            return;
        };
        // A provisioned result has not reached a participant until validated
        // and transferred into SharedPoolSet. Its imported-user set is empty.
        if let Err(error) = self.backing.release_after_fence() {
            lease.commit_capacity();
            log::error!(
                "[kv-control] rejected setup retained backing and authority grant: {error}"
            );
            std::mem::forget((self.backing.clone(), lease));
        }
    }
}

/// Transport-specific provider boundary. A CUDA IPC implementation must
/// allocate an isolated exportable allocation per participant; exporting the
/// runtime's process-wide CUDA pool would violate model/session isolation. The
/// returned backing must retain the corresponding `MemoryAuthority` lease for
/// its full lifetime so physical capacity is charged once at pool creation,
/// rather than once per logical request block.
pub(crate) trait SharedPoolProvisioner: Send + Sync {
    /// `minimum_block_count` and `stripe_count` come from the provisioning
    /// grant. A participant cannot choose its stripe count: the runtime
    /// planned it from the model before launch (KV ABI 1.6), and a striped
    /// registration without one is refused.
    fn provision(
        &self,
        registration: &KvParticipantRegistration,
        owner: MemoryOwner,
        participant_epoch: u64,
        precharged: Option<MemoryLease>,
        minimum_block_count: Option<u64>,
        stripe_count: Option<u32>,
    ) -> Result<ProvisionedSharedPools, KvContractError>;

    /// Block alignment of a live CUDA VMM pool on these domains. Pass the
    /// bytes one block occupies in one stripe: the whole block for an
    /// unstriped pool, `bytes_per_block / stripe_count` for a striped one,
    /// because every stripe must start and end on an allocation granule.
    fn live_resize_alignment_blocks(
        &self,
        _memory_domains: &BTreeSet<KvMemoryDomain>,
        _bytes_per_block: u64,
    ) -> Result<u64, KvContractError> {
        Err(KvContractError::unsupported(
            "query_live_shared_pool_alignment",
        ))
    }
}

#[derive(Clone)]
pub(super) struct SharedGroupDefinition {
    pub(super) capacity_pool_id: String,
    pub(super) allocation_granularity_tokens: u32,
}

pub(super) struct SharedPoolAllocatorState {
    pub(super) free_by_pool: HashMap<String, Vec<u64>>,
    pub(super) quarantined_by_pool: HashMap<String, BTreeSet<u64>>,
    pub(super) mapped_blocks_by_pool: HashMap<String, u64>,
    /// The tail of a shrink that has been admitted but not committed.
    pub(super) retiring_by_pool: HashMap<String, RetiringTail>,
    /// Leases that hold logical indices at or beyond a shrink's boundary.
    pub(super) displaced_by_pool: HashMap<String, DisplacedLeases>,
}

/// Indices a pending shrink took out of use. New reservations cannot get
/// them; they are dropped when the shrink commits and freed if it is
/// cancelled.
pub(super) struct RetiringTail {
    pub(super) target_block_count: u64,
    pub(super) withheld: Vec<u64>,
}

/// Leases whose logical indices lie in a shrinking or already shrunk tail.
///
/// A participant-managed pool places blocks itself, so Kapsl's indices only
/// count capacity and a lease may hold any of them. When a shrink retires a
/// tail some lease still holds, the lease keeps its index, and an index below
/// the new boundary stands in for it: it is neither free nor leased, so the
/// pool below the boundary still adds up. When the lease returns the tail
/// index, the stand-in is freed instead; a growth that brings the index back
/// below the boundary frees the stand-in as well.
#[derive(Default)]
pub(super) struct DisplacedLeases {
    pub(super) held: BTreeSet<u64>,
    pub(super) stand_ins: BTreeSet<u64>,
}

impl SharedPoolAllocatorState {
    /// The index a lease returning `block` gives back to the pool: its own,
    /// or the stand-in of an index in a retiring or retired tail. A retiring
    /// tail index is withheld with the rest of its tail, so a cancelled
    /// shrink gets it back.
    pub(super) fn undisplace(&mut self, pool_id: &str, block: u64) -> u64 {
        let Some(displaced) = self.displaced_by_pool.get_mut(pool_id) else {
            return block;
        };
        if !displaced.held.remove(&block) {
            return block;
        }
        let mapped = self
            .mapped_blocks_by_pool
            .get(pool_id)
            .copied()
            .unwrap_or_default();
        // A displaced index below the mapped boundary belongs to a shrink
        // that has not committed yet.
        if block < mapped {
            if let Some(retiring) = self.retiring_by_pool.get_mut(pool_id) {
                retiring.withheld.push(block);
            }
        }
        displaced
            .stand_ins
            .pop_first()
            .expect("every displaced lease has a stand-in")
    }

    pub(super) fn block_usage(&self, pool_id: &str) -> PoolBlockUsage {
        let count = |blocks: usize| blocks as u64;
        let mapped_blocks = self
            .mapped_blocks_by_pool
            .get(pool_id)
            .copied()
            .unwrap_or_default();
        let free_blocks = self
            .free_by_pool
            .get(pool_id)
            .map_or(0, |blocks| count(blocks.len()));
        let quarantined_blocks = self
            .quarantined_by_pool
            .get(pool_id)
            .map_or(0, |blocks| count(blocks.len()));
        let withheld_blocks = self
            .retiring_by_pool
            .get(pool_id)
            .map_or(0, |retiring| count(retiring.withheld.len()));
        let (stand_in_blocks, displaced_beyond) =
            self.displaced_by_pool
                .get(pool_id)
                .map_or((0, 0), |displaced| {
                    (
                        count(displaced.stand_ins.len()),
                        count(displaced.held.range(mapped_blocks..).count()),
                    )
                });
        // Leased blocks: every mapped index that is not free, quarantined,
        // withheld by a pending shrink or standing in for a displaced lease,
        // plus the displaced leases beyond the mapped boundary.
        let active_blocks = mapped_blocks
            .saturating_add(displaced_beyond)
            .saturating_sub(
                free_blocks
                    .saturating_add(quarantined_blocks)
                    .saturating_add(withheld_blocks)
                    .saturating_add(stand_in_blocks),
            );
        PoolBlockUsage {
            mapped_blocks,
            active_blocks,
            idle_blocks: mapped_blocks
                .saturating_sub(active_blocks.saturating_add(quarantined_blocks)),
            quarantined_blocks,
        }
    }
}

/// How one pool's blocks are used. Displaced leases beyond the mapped
/// boundary count as active, so `active_blocks` can exceed what is mapped
/// until they return their indices.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct PoolBlockUsage {
    pub(super) mapped_blocks: u64,
    pub(super) active_blocks: u64,
    pub(super) idle_blocks: u64,
    pub(super) quarantined_blocks: u64,
}

pub(super) type ElasticPoolShape<'a> = (&'a str, &'a [KvSharedPoolDescriptor], u64, u64, u64, u64);

pub(super) struct SharedPoolLeaseAllocation {
    pub(super) blocks_by_pool: BTreeMap<String, Vec<u64>>,
    pub(super) requires_release_fence: bool,
}

pub(super) struct SharedPoolSet {
    pub(super) owner: MemoryOwner,
    pub(super) groups: HashMap<String, SharedGroupDefinition>,
    pub(super) bindings_by_pool: HashMap<String, Vec<KvSharedPoolDescriptor>>,
    pub(super) allocation_modes: HashMap<String, KvSharedPoolAllocationMode>,
    pub(super) state: Mutex<SharedPoolAllocatorState>,
    pub(super) backing: Arc<dyn SharedPoolBacking>,
    pub(super) memory_lease: Option<Mutex<MemoryLease>>,
    backing_released: std::sync::atomic::AtomicBool,
}

impl Drop for SharedPoolSet {
    fn drop(&mut self) {
        if !self.backing_released.load(Ordering::Acquire) {
            if let Some(lease) = self.memory_lease.take() {
                // Destroying the coordinator is not proof that a remote CUDA
                // context has stopped. Keep the charge with the backing.
                log::error!("[kv-control] shared pool dropped without fenced retirement; backing and grant retained");
                std::mem::forget((self.backing.clone(), lease));
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ManagedVllmKvDeviceSnapshot {
    pub(crate) device_id: u32,
    pub(crate) total_blocks: u64,
    pub(crate) allocated_blocks: u64,
    pub(crate) active_blocks: u64,
    pub(crate) idle_blocks: u64,
    pub(crate) quarantined_blocks: u64,
    pub(crate) backing_bytes: u64,
    pub(crate) logical_leased_bytes: u64,
    pub(crate) quarantine_bytes: u64,
    pub(crate) active_sequences: u64,
    pub(crate) participant_active: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ManagedVllmKvResizeSnapshot {
    pub(crate) minimum_block_count: u64,
    pub(crate) current_block_count: u64,
    pub(crate) maximum_block_count: u64,
    pub(crate) resize_alignment_blocks: u64,
    pub(crate) pending_generation: Option<u64>,
    pub(crate) pending_target_block_count: Option<u64>,
    pub(crate) failure: Option<String>,
    /// Blocks a recent reservation needed that the mapped pool could not
    /// supply. Zero when every recent reservation fitted.
    pub(crate) unmet_demand_blocks: u64,
    /// The pending resize is a shrink whose tail is still draining, and Kapsl
    /// may cancel it (see `cancel_managed_vllm_shrink`).
    pub(crate) pending_shrink_cancellable: bool,
    /// Time since Kapsl last started growing the pool. `None` when it has
    /// not grown since the participant registered.
    pub(crate) since_last_growth: Option<Duration>,
}

impl SharedPoolSet {
    pub(super) fn new(
        registration: &KvParticipantRegistration,
        receipt: &KvRegistrationReceipt,
        owner: MemoryOwner,
        mut provisioned: ProvisionedSharedPools,
    ) -> Result<Arc<Self>, KvContractError> {
        receipt.validate_for(registration)?;
        if provisioned.descriptors != receipt.shared_pools {
            return Err(KvContractError::Internal {
                message: "shared-pool provisioner receipt changed during registration".to_string(),
            });
        }

        let groups = registration
            .capacity_model
            .groups
            .iter()
            .map(|group| {
                (
                    group.group_id.clone(),
                    SharedGroupDefinition {
                        capacity_pool_id: group.pool_id.clone(),
                        allocation_granularity_tokens: group.allocation_granularity_tokens,
                    },
                )
            })
            .collect::<HashMap<_, _>>();

        let mut bindings_by_pool = HashMap::<String, Vec<KvSharedPoolDescriptor>>::new();
        for descriptor in std::mem::take(&mut provisioned.descriptors) {
            bindings_by_pool
                .entry(descriptor.capacity_pool_id.clone())
                .or_default()
                .push(descriptor);
        }

        let mut allocation_modes = HashMap::new();
        let mut free_by_pool = HashMap::new();
        let mut quarantined_by_pool = HashMap::new();
        let mut mapped_blocks_by_pool = HashMap::new();
        for (capacity_pool_id, bindings) in &bindings_by_pool {
            let block_count = bindings
                .first()
                .expect("receipt validation requires a non-empty binding set")
                .block_count;
            if bindings
                .iter()
                .any(|binding| binding.block_count != block_count)
            {
                return Err(KvContractError::invalid_capabilities(format!(
                    "replicas of shared pool '{capacity_pool_id}' must expose the same block count"
                )));
            }
            let allocation_mode = bindings[0].allocation_mode;
            if bindings
                .iter()
                .any(|binding| binding.allocation_mode != allocation_mode)
            {
                return Err(KvContractError::invalid_capabilities(format!(
                    "replicas of shared pool '{capacity_pool_id}' must use the same allocation mode"
                )));
            }
            allocation_modes.insert(capacity_pool_id.clone(), allocation_mode);
            let mapped_block_count = match bindings[0].elastic.as_ref() {
                Some(elastic) => {
                    if bindings.iter().any(|binding| {
                        binding.elastic.as_ref().is_none_or(|candidate| {
                            candidate.minimum_block_count != elastic.minimum_block_count
                                || candidate.mapped_block_count != elastic.mapped_block_count
                                || candidate.maximum_block_count != elastic.maximum_block_count
                                || candidate.resize_alignment_blocks
                                    != elastic.resize_alignment_blocks
                                || candidate.stripe_count != elastic.stripe_count
                        })
                    }) {
                        return Err(KvContractError::invalid_capabilities(format!(
                            "replicas of elastic shared pool '{capacity_pool_id}' must expose identical mapped, maximum, and stripe geometry"
                        )));
                    }
                    elastic.mapped_block_count
                }
                None => {
                    if bindings.iter().any(|binding| binding.elastic.is_some()) {
                        return Err(KvContractError::invalid_capabilities(format!(
                            "shared pool '{capacity_pool_id}' cannot mix fixed and elastic bindings"
                        )));
                    }
                    block_count
                }
            };
            let mapped_block_count = usize::try_from(mapped_block_count).map_err(|_| {
                KvContractError::invalid_capabilities(format!(
                    "shared pool '{capacity_pool_id}' mapped block count does not fit this runtime"
                ))
            })?;
            free_by_pool.insert(
                capacity_pool_id.clone(),
                (0..mapped_block_count as u64).rev().collect(),
            );
            quarantined_by_pool.insert(capacity_pool_id.clone(), BTreeSet::new());
            mapped_blocks_by_pool.insert(capacity_pool_id.clone(), mapped_block_count as u64);
        }

        let memory_lease = provisioned.memory_lease.take().map(|mut lease| {
            lease.commit_capacity();
            Mutex::new(lease)
        });
        Ok(Arc::new(Self {
            owner,
            groups,
            bindings_by_pool,
            allocation_modes,
            state: Mutex::new(SharedPoolAllocatorState {
                free_by_pool,
                quarantined_by_pool,
                mapped_blocks_by_pool,
                retiring_by_pool: HashMap::new(),
                displaced_by_pool: HashMap::new(),
            }),
            backing: provisioned.backing.clone(),
            memory_lease,
            backing_released: std::sync::atomic::AtomicBool::new(false),
        }))
    }

    pub(super) fn release_backing_after_fence(&self) -> Result<(), KvContractError> {
        self.backing.release_after_fence()?;
        self.backing_released.store(true, Ordering::Release);
        Ok(())
    }
}
