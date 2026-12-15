//! Blocks of a shared pool: reserving, releasing, quarantining and
//! counting them.

use crate::runtime::kv::control::{
    ManagedVllmKvDeviceSnapshot, PoolBlockUsage, SharedPoolLeaseAllocation, SharedPoolSet,
};
use kapsl_kv_abi::{
    KvBlockHandle, KvContractError, KvGroupLease, KvGroupReservation, KvMemoryDomain,
    KvSharedPoolAllocationMode,
};
use std::collections::BTreeMap;
#[cfg(test)]
use std::collections::BTreeSet;

impl SharedPoolSet {
    /// Whether every pool the reservation draws on has the free blocks for it.
    pub(super) fn has_free_blocks_for(&self, reservations: &[KvGroupReservation]) -> bool {
        let mut needed_by_pool = BTreeMap::<&str, u64>::new();
        for reservation in reservations {
            let Some(group) = self.groups.get(&reservation.group_id) else {
                return false;
            };
            let blocks = u64::from(reservation.token_capacity)
                .div_ceil(u64::from(group.allocation_granularity_tokens))
                .max(u64::from(reservation.minimum_blocks.unwrap_or(0)));
            needed_by_pool
                .entry(group.capacity_pool_id.as_str())
                .and_modify(|current| *current = (*current).max(blocks))
                .or_insert(blocks);
        }
        let state = self.state.lock();
        needed_by_pool.into_iter().all(|(pool_id, needed)| {
            let available = state.free_by_pool.get(pool_id).map_or(0, Vec::len);
            usize::try_from(needed).is_ok_and(|needed| needed <= available)
        })
    }

    /// Largest number of blocks one reservation takes from a single pool.
    pub(super) fn reservation_blocks(&self, reservations: &[KvGroupReservation]) -> u64 {
        reservations
            .iter()
            .filter_map(|reservation| {
                let group = self.groups.get(&reservation.group_id)?;
                Some(
                    u64::from(reservation.token_capacity)
                        .div_ceil(u64::from(group.allocation_granularity_tokens))
                        .max(u64::from(reservation.minimum_blocks.unwrap_or(0))),
                )
            })
            .max()
            .unwrap_or_default()
    }

    pub(super) fn reserve(
        &self,
        reservations: &[KvGroupReservation],
    ) -> Result<(Vec<KvGroupLease>, SharedPoolLeaseAllocation), KvContractError> {
        let mut group_blocks = Vec::with_capacity(reservations.len());
        let mut needed_by_pool = BTreeMap::<String, u64>::new();
        for reservation in reservations {
            let group = self.groups.get(&reservation.group_id).ok_or_else(|| {
                KvContractError::invalid_request(format!(
                    "reservation references unprovisioned shared group '{}'",
                    reservation.group_id
                ))
            })?;
            let granularity = u64::from(group.allocation_granularity_tokens);
            let blocks = u64::from(reservation.token_capacity)
                .div_ceil(granularity)
                .max(u64::from(reservation.minimum_blocks.unwrap_or(0)));
            group_blocks.push((reservation, group, blocks));
            needed_by_pool
                .entry(group.capacity_pool_id.clone())
                .and_modify(|current| *current = (*current).max(blocks))
                .or_insert(blocks);
        }

        let blocks_by_pool = {
            let mut state = self.state.lock();
            for (pool_id, needed) in &needed_by_pool {
                let available = state
                    .free_by_pool
                    .get(pool_id)
                    .map(Vec::len)
                    .unwrap_or_default();
                if usize::try_from(*needed).map_or(true, |needed| needed > available) {
                    return Err(KvContractError::CapacityExhausted {
                        message: format!(
                            "shared pool '{pool_id}' has {available} free blocks but needs {needed}"
                        ),
                    });
                }
            }
            let mut allocated = BTreeMap::new();
            for (pool_id, needed) in needed_by_pool {
                let free = state
                    .free_by_pool
                    .get_mut(&pool_id)
                    .expect("validated shared pool must have a free list");
                let needed = usize::try_from(needed).expect("capacity checked above");
                let blocks = (0..needed)
                    .map(|_| free.pop().expect("capacity checked above"))
                    .collect::<Vec<_>>();
                allocated.insert(pool_id, blocks);
            }
            allocated
        };

        for (pool_id, blocks) in &blocks_by_pool {
            if self.allocation_modes.get(pool_id)
                != Some(&KvSharedPoolAllocationMode::RuntimeLeased)
            {
                continue;
            }
            let bindings = self
                .bindings_by_pool
                .get(pool_id)
                .expect("validated shared pool must have physical bindings");
            for binding in bindings {
                if let Err(error) = self.backing.zero_blocks(binding, blocks) {
                    self.return_blocks(&blocks_by_pool);
                    return Err(error);
                }
            }
        }

        let public_groups = group_blocks
            .into_iter()
            .map(|(reservation, group, needed)| {
                let blocks = blocks_by_pool
                    .get(&group.capacity_pool_id)
                    .expect("shared pool was allocated");
                let bindings = self
                    .bindings_by_pool
                    .get(&group.capacity_pool_id)
                    .expect("validated shared pool must have physical bindings");
                let mut handles = Vec::new();
                if self.allocation_modes.get(&group.capacity_pool_id)
                    == Some(&KvSharedPoolAllocationMode::RuntimeLeased)
                {
                    for block_index in blocks.iter().take(needed as usize) {
                        for binding in bindings {
                            handles.push(KvBlockHandle::RuntimePool {
                                pool_id: binding.binding_id.clone(),
                                block_index: *block_index,
                                generation: binding.generation,
                            });
                        }
                    }
                }
                KvGroupLease {
                    group_id: reservation.group_id.clone(),
                    token_capacity: reservation.token_capacity,
                    blocks: handles,
                }
            })
            .collect();

        let requires_release_fence = blocks_by_pool.keys().any(|pool_id| {
            self.allocation_modes.get(pool_id) == Some(&KvSharedPoolAllocationMode::RuntimeLeased)
        });
        Ok((
            public_groups,
            SharedPoolLeaseAllocation {
                blocks_by_pool,
                requires_release_fence,
            },
        ))
    }

    pub(super) fn release(&self, allocation: SharedPoolLeaseAllocation) {
        self.return_blocks(&allocation.blocks_by_pool);
    }

    pub(super) fn quarantine(&self, allocation: SharedPoolLeaseAllocation) {
        let mut state = self.state.lock();
        for (pool_id, blocks) in allocation.blocks_by_pool {
            for block in blocks {
                let block = state.undisplace(&pool_id, block);
                state
                    .quarantined_by_pool
                    .get_mut(&pool_id)
                    .expect("validated shared pool must have a quarantine set")
                    .insert(block);
            }
        }
    }

    fn return_blocks(&self, blocks_by_pool: &BTreeMap<String, Vec<u64>>) {
        let mut state = self.state.lock();
        for (pool_id, blocks) in blocks_by_pool {
            for block in blocks {
                let block = state.undisplace(pool_id, *block);
                state
                    .free_by_pool
                    .get_mut(pool_id)
                    .expect("validated shared pool must have a free list")
                    .push(block);
            }
        }
    }

    pub(super) fn managed_device_snapshots(
        &self,
        active_sequences: u64,
        participant_active: bool,
    ) -> Vec<ManagedVllmKvDeviceSnapshot> {
        let allocator = self.state.lock();
        let mut devices = BTreeMap::<u32, ManagedVllmKvDeviceSnapshot>::new();
        for (pool_id, bindings) in &self.bindings_by_pool {
            let PoolBlockUsage {
                mapped_blocks,
                active_blocks,
                idle_blocks,
                quarantined_blocks,
            } = allocator.block_usage(pool_id);
            for binding in bindings {
                let KvMemoryDomain::Cuda { device_id } = &binding.memory_domain else {
                    continue;
                };
                let snapshot =
                    devices
                        .entry(*device_id)
                        .or_insert_with(|| ManagedVllmKvDeviceSnapshot {
                            device_id: *device_id,
                            active_sequences,
                            participant_active,
                            ..Default::default()
                        });
                snapshot.total_blocks = snapshot.total_blocks.saturating_add(binding.block_count);
                snapshot.allocated_blocks = snapshot.allocated_blocks.saturating_add(mapped_blocks);
                snapshot.active_blocks = snapshot.active_blocks.saturating_add(active_blocks);
                snapshot.idle_blocks = snapshot.idle_blocks.saturating_add(idle_blocks);
                snapshot.quarantined_blocks = snapshot
                    .quarantined_blocks
                    .saturating_add(quarantined_blocks);
                snapshot.backing_bytes = snapshot
                    .backing_bytes
                    .saturating_add(mapped_blocks.saturating_mul(binding.bytes_per_block));
                snapshot.logical_leased_bytes = snapshot
                    .logical_leased_bytes
                    .saturating_add(active_blocks.saturating_mul(binding.bytes_per_block));
                snapshot.quarantine_bytes = snapshot
                    .quarantine_bytes
                    .saturating_add(quarantined_blocks.saturating_mul(binding.bytes_per_block));
            }
        }
        devices.into_values().collect()
    }

    #[cfg(test)]
    pub(super) fn available_blocks(&self, pool_id: &str) -> usize {
        self.state
            .lock()
            .free_by_pool
            .get(pool_id)
            .map(Vec::len)
            .unwrap_or_default()
    }

    #[cfg(test)]
    pub(super) fn block_usage(&self, pool_id: &str) -> PoolBlockUsage {
        self.state.lock().block_usage(pool_id)
    }

    #[cfg(test)]
    pub(super) fn quarantined_blocks(&self, pool_id: &str) -> usize {
        self.state
            .lock()
            .quarantined_by_pool
            .get(pool_id)
            .map(BTreeSet::len)
            .unwrap_or_default()
    }
}
