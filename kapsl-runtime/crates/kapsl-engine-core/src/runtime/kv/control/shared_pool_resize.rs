//! Growing and shrinking a shared pool: preparing, withholding the tail,
//! cancelling and committing.

use crate::runtime::kv::control::{
    runtime_memory_domain, ElasticPoolShape, RetiringTail, SharedPoolAllocatorState, SharedPoolSet,
};
use crate::runtime::memory::{MemoryAllocationClass, MemoryClaim, MemoryPlan};
use kapsl_kv_abi::{
    KvContractError, KvPoolResizeOperation, KvPoolResizeStage, KvSharedPoolAllocationMode,
    KvSharedPoolDescriptor,
};
use std::collections::BTreeSet;

impl SharedPoolSet {
    pub(super) fn elastic_shape(&self) -> Result<ElasticPoolShape<'_>, KvContractError> {
        if self.bindings_by_pool.len() != 1 {
            return Err(KvContractError::invalid_capabilities(
                "live resize currently requires exactly one aliased capacity pool",
            ));
        }
        let (pool_id, bindings) = self
            .bindings_by_pool
            .iter()
            .next()
            .expect("one elastic pool was required");
        let elastic = bindings
            .first()
            .and_then(|binding| binding.elastic.as_ref())
            .ok_or_else(|| KvContractError::unsupported("resize_fixed_shared_pool"))?;
        let current = self
            .state
            .lock()
            .mapped_blocks_by_pool
            .get(pool_id)
            .copied()
            .ok_or_else(|| KvContractError::Internal {
                message: "elastic shared pool has no mapped-capacity state".to_string(),
            })?;
        Ok((
            pool_id,
            bindings,
            elastic.minimum_block_count,
            current,
            elastic.maximum_block_count,
            elastic.resize_alignment_blocks,
        ))
    }

    fn resize_memory_plan(
        &self,
        bindings: &[KvSharedPoolDescriptor],
        from_block_count: u64,
        target_block_count: u64,
    ) -> Result<MemoryPlan, KvContractError> {
        let changed_blocks = from_block_count.abs_diff(target_block_count);
        let mut plan = MemoryPlan::new();
        for binding in bindings {
            let bytes = changed_blocks
                .checked_mul(binding.bytes_per_block)
                .and_then(|bytes| usize::try_from(bytes).ok())
                .ok_or_else(|| {
                    KvContractError::invalid_request("elastic KV resize byte size overflows")
                })?;
            plan.push(MemoryClaim::external(
                runtime_memory_domain(&binding.memory_domain)?,
                self.owner,
                MemoryAllocationClass::KvCache,
                format!("resize:{}", binding.binding_id),
                bytes,
            ));
        }
        Ok(plan)
    }

    pub(super) fn prepare_grow(
        &self,
        target_block_count: u64,
        resize_generation: u64,
    ) -> Result<Vec<KvPoolResizeOperation>, KvContractError> {
        let (_pool_id, bindings, _minimum, current, maximum, alignment) = self.elastic_shape()?;
        if target_block_count <= current
            || target_block_count > maximum
            || !target_block_count.is_multiple_of(alignment)
        {
            return Err(KvContractError::invalid_request(
                "elastic KV growth target is outside or misaligned with certified capacity",
            ));
        }
        let plan = self.resize_memory_plan(bindings, current, target_block_count)?;
        let lease = self
            .memory_lease
            .as_ref()
            .ok_or_else(|| KvContractError::Internal {
                message: "elastic shared pool has no retained MemoryAuthority lease".to_string(),
            })?;
        lease
            .lock()
            .grow(&plan)
            .map_err(|message| KvContractError::CapacityExhausted { message })?;

        let mut next_handle_index = 0u32;
        let mut operations = Vec::with_capacity(bindings.len());
        let mut grown_bindings = Vec::with_capacity(bindings.len());
        let rollback = |error: KvContractError,
                        grown_bindings: &[&KvSharedPoolDescriptor]|
         -> KvContractError {
            let mut rollback_failure = None;
            for grown in grown_bindings.iter().rev() {
                if let Err(release_error) = self.backing.release_binding_tail(grown, current) {
                    rollback_failure = Some(release_error);
                    break;
                }
            }
            if rollback_failure.is_none() {
                if let Err(memory_error) = lease.lock().shrink_after_external_release(&plan) {
                    rollback_failure = Some(KvContractError::Internal {
                        message: format!(
                            "could not roll back failed elastic KV authority growth: {memory_error}"
                        ),
                    });
                }
            }
            match rollback_failure {
                Some(rollback_error) => KvContractError::Internal {
                    message: format!(
                        "elastic KV growth failed ({error}) and rollback retained the charge/backing ({rollback_error})"
                    ),
                },
                None => error,
            }
        };
        for binding in bindings {
            let mut segments =
                match self
                    .backing
                    .grow_binding(binding, target_block_count, resize_generation)
                {
                    Ok(segments) => segments,
                    Err(error) => {
                        // A CUDA failure can occur after a physical handle was
                        // created or mapped. Ask the backing to return this
                        // binding to the old boundary as well; only then may
                        // the authority charge be shrunk. Backings retain any
                        // ambiguous tail so this rollback fails closed.
                        grown_bindings.push(binding);
                        return Err(rollback(error, &grown_bindings));
                    }
                };
            grown_bindings.push(binding);
            for segment in &mut segments {
                segment.handle_index = match next_handle_index.checked_add(1) {
                    Some(next) => {
                        let current_handle = next_handle_index;
                        next_handle_index = next;
                        current_handle
                    }
                    None => {
                        return Err(rollback(
                            KvContractError::Internal {
                                message: "elastic KV resize handle index overflowed".to_string(),
                            },
                            &grown_bindings,
                        ));
                    }
                };
            }
            let elastic = binding.elastic.as_ref().expect("elastic shape checked");
            let operation = KvPoolResizeOperation {
                participant_epoch: binding.generation,
                resize_generation,
                binding_id: binding.binding_id.clone(),
                stage: KvPoolResizeStage::MapWorkers,
                from_block_count: current,
                target_block_count,
                bytes_per_block: binding.bytes_per_block,
                allocation_granularity_bytes: elastic.allocation_granularity_bytes,
                stripe_count: elastic.stripe_count,
                segments,
            };
            if let Err(error) = operation.validate() {
                return Err(rollback(error, &grown_bindings));
            }
            operations.push(operation);
        }
        Ok(operations)
    }

    pub(super) fn prepare_shrink(
        &self,
        target_block_count: u64,
        resize_generation: u64,
    ) -> Result<Vec<KvPoolResizeOperation>, KvContractError> {
        let (pool_id, bindings, minimum, current, _maximum, alignment) = self.elastic_shape()?;
        if target_block_count < minimum
            || target_block_count >= current
            || !target_block_count.is_multiple_of(alignment)
        {
            return Err(KvContractError::invalid_request(
                "elastic KV shrink target is outside or misaligned with mapped capacity",
            ));
        }
        let mut next_handle_index = 0u32;
        let mut operations = Vec::with_capacity(bindings.len());
        for binding in bindings {
            let mut segments = self.backing.shrink_segments(binding, target_block_count)?;
            for segment in &mut segments {
                segment.handle_index = next_handle_index;
                next_handle_index =
                    next_handle_index
                        .checked_add(1)
                        .ok_or_else(|| KvContractError::Internal {
                            message: "elastic KV resize handle index overflowed".to_string(),
                        })?;
            }
            let elastic = binding.elastic.as_ref().expect("elastic shape checked");
            let operation = KvPoolResizeOperation {
                participant_epoch: binding.generation,
                resize_generation,
                binding_id: binding.binding_id.clone(),
                stage: KvPoolResizeStage::UnmapWorkers,
                from_block_count: current,
                target_block_count,
                bytes_per_block: binding.bytes_per_block,
                allocation_granularity_bytes: elastic.allocation_granularity_bytes,
                stripe_count: elastic.stripe_count,
                segments,
            };
            operation.validate()?;
            operations.push(operation);
        }
        self.withhold_tail(pool_id, target_block_count, current)?;
        Ok(operations)
    }

    /// Take a shrink's tail out of use until the shrink commits or is
    /// cancelled.
    ///
    /// Free tail indices are withheld from new reservations. A runtime-leased
    /// pool hands its indices to participants as physical blocks, so its tail
    /// must be entirely free. In a participant-managed pool indices only count
    /// capacity: a lease or quarantine entry in the tail gets a stand-in index
    /// below the boundary (see [`DisplacedLeases`]), and the shrink is refused
    /// only when the pool below the boundary has too few free indices for
    /// that, i.e. when what is leased does not fit the target.
    fn withhold_tail(
        &self,
        pool_id: &str,
        target_block_count: u64,
        current: u64,
    ) -> Result<(), KvContractError> {
        let runtime_leased =
            self.allocation_modes.get(pool_id) == Some(&KvSharedPoolAllocationMode::RuntimeLeased);
        let mut state = self.state.lock();
        let SharedPoolAllocatorState {
            free_by_pool,
            quarantined_by_pool,
            retiring_by_pool,
            displaced_by_pool,
            ..
        } = &mut *state;
        if retiring_by_pool.contains_key(pool_id) {
            return Err(KvContractError::Internal {
                message: "elastic KV pool already has a shrink in progress".to_string(),
            });
        }
        let free = free_by_pool
            .get_mut(pool_id)
            .expect("validated elastic pool has a free list");
        let quarantined = quarantined_by_pool
            .get_mut(pool_id)
            .expect("validated elastic pool has a quarantine set");
        let displaced = displaced_by_pool.entry(pool_id.to_string()).or_default();
        let tail = target_block_count..current;
        let free_tail = free
            .iter()
            .copied()
            .filter(|block| tail.contains(block))
            .collect::<BTreeSet<_>>();
        let quarantined_tail = quarantined.range(tail.clone()).copied().collect::<Vec<_>>();
        let stand_ins_tail = displaced
            .stand_ins
            .range(tail.clone())
            .copied()
            .collect::<Vec<_>>();
        let held_tail = tail
            .clone()
            .filter(|block| {
                !free_tail.contains(block)
                    && !quarantined.contains(block)
                    && !displaced.stand_ins.contains(block)
            })
            .collect::<Vec<_>>();
        if runtime_leased && (!held_tail.is_empty() || !quarantined_tail.is_empty()) {
            return Err(KvContractError::invalid_request(
                "elastic KV shrink can retire only an entirely free, non-quarantined tail",
            ));
        }
        let needed = quarantined_tail.len() + stand_ins_tail.len() + held_tail.len();
        let free_below = free.len() - free_tail.len();
        if needed > free_below {
            return Err(KvContractError::CapacityExhausted {
                message: format!(
                    "elastic KV shrink to {target_block_count} blocks leaves {free_below} free blocks for {} leased and {} quarantined blocks in its tail",
                    held_tail.len() + stand_ins_tail.len(),
                    quarantined_tail.len(),
                ),
            });
        }

        free.retain(|block| !free_tail.contains(block));
        let mut withheld = free_tail.into_iter().collect::<Vec<_>>();
        let mut take_free = || free.pop().expect("free indices were counted above");
        for block in quarantined_tail {
            quarantined.remove(&block);
            quarantined.insert(take_free());
            withheld.push(block);
        }
        for block in stand_ins_tail {
            displaced.stand_ins.remove(&block);
            displaced.stand_ins.insert(take_free());
            withheld.push(block);
        }
        for block in held_tail {
            displaced.held.insert(block);
            displaced.stand_ins.insert(take_free());
        }
        retiring_by_pool.insert(
            pool_id.to_string(),
            RetiringTail {
                target_block_count,
                withheld,
            },
        );
        Ok(())
    }

    /// Give a cancelled shrink's tail back. Nothing was unmapped, so every
    /// tail index is usable again and the leases in it need no stand-ins.
    pub(super) fn cancel_shrink(&self, target_block_count: u64) -> Result<(), KvContractError> {
        let (pool_id, _bindings, _minimum, current, _maximum, _alignment) = self.elastic_shape()?;
        let mut state = self.state.lock();
        let SharedPoolAllocatorState {
            free_by_pool,
            retiring_by_pool,
            displaced_by_pool,
            ..
        } = &mut *state;
        let retiring = match retiring_by_pool.remove(pool_id) {
            Some(retiring) if retiring.target_block_count == target_block_count => retiring,
            other => {
                if let Some(other) = other {
                    retiring_by_pool.insert(pool_id.to_string(), other);
                }
                return Err(KvContractError::Internal {
                    message: "cancelled elastic KV shrink does not match the pool's shrink"
                        .to_string(),
                });
            }
        };
        let free = free_by_pool
            .get_mut(pool_id)
            .expect("validated elastic pool has a free list");
        free.extend(retiring.withheld);
        if let Some(displaced) = displaced_by_pool.get_mut(pool_id) {
            let restored = displaced.held.range(..current).copied().collect::<Vec<_>>();
            for block in restored {
                displaced.held.remove(&block);
                free.push(
                    displaced
                        .stand_ins
                        .pop_first()
                        .expect("every displaced lease has a stand-in"),
                );
            }
        }
        Ok(())
    }

    pub(super) fn normalize_shrink_target(
        &self,
        requested_block_count: u64,
    ) -> Result<u64, KvContractError> {
        let (_pool_id, bindings, minimum, current, _maximum, alignment) = self.elastic_shape()?;
        if requested_block_count < minimum
            || requested_block_count >= current
            || !requested_block_count.is_multiple_of(alignment)
        {
            return Err(KvContractError::invalid_request(
                "elastic KV shrink target is outside or misaligned with mapped capacity",
            ));
        }
        let mut resolved = None;
        for binding in bindings {
            let candidate = self
                .backing
                .shrink_target_boundary(binding, requested_block_count)?;
            if candidate < minimum
                || candidate > requested_block_count
                || candidate >= current
                || !candidate.is_multiple_of(alignment)
            {
                return Err(KvContractError::Internal {
                    message: "shared-pool backing returned an invalid shrink boundary".to_string(),
                });
            }
            match resolved {
                None => resolved = Some(candidate),
                Some(previous) if previous == candidate => {}
                Some(_) => {
                    return Err(KvContractError::invalid_capabilities(
                        "elastic replicas do not share the same physical segment boundaries",
                    ));
                }
            }
        }
        resolved.ok_or_else(|| KvContractError::Internal {
            message: "elastic shared pool has no bindings".to_string(),
        })
    }

    pub(super) fn worker_operations(
        operations: &[KvPoolResizeOperation],
        stage: KvPoolResizeStage,
    ) -> Vec<KvPoolResizeOperation> {
        operations
            .iter()
            .cloned()
            .map(|mut operation| {
                operation.stage = stage;
                operation
            })
            .collect()
    }

    pub(super) fn scheduler_operations(
        operations: &[KvPoolResizeOperation],
        stage: KvPoolResizeStage,
    ) -> Vec<KvPoolResizeOperation> {
        operations
            .iter()
            .cloned()
            .map(|mut operation| {
                operation.stage = stage;
                operation.segments.clear();
                operation
            })
            .collect()
    }

    pub(super) fn commit_grow(
        &self,
        from_block_count: u64,
        target_block_count: u64,
    ) -> Result<(), KvContractError> {
        let (pool_id, _bindings, _minimum, current, _maximum, _alignment) = self.elastic_shape()?;
        if current != from_block_count {
            return Err(KvContractError::Internal {
                message: "elastic KV mapped capacity changed during growth".to_string(),
            });
        }
        let mut state = self.state.lock();
        let SharedPoolAllocatorState {
            free_by_pool,
            mapped_blocks_by_pool,
            displaced_by_pool,
            ..
        } = &mut *state;
        let free = free_by_pool
            .get_mut(pool_id)
            .expect("validated elastic pool has a free list");
        let mut displaced = displaced_by_pool.get_mut(pool_id);
        for block in (from_block_count..target_block_count).rev() {
            let freed = match displaced.as_deref_mut() {
                // A lease still holds this index: it is in range again, and
                // the index that stood in for it is free.
                Some(displaced) if displaced.held.contains(&block) => {
                    displaced.held.remove(&block);
                    displaced
                        .stand_ins
                        .pop_first()
                        .expect("every displaced lease has a stand-in")
                }
                _ => block,
            };
            free.push(freed);
        }
        *mapped_blocks_by_pool
            .get_mut(pool_id)
            .expect("validated elastic pool has mapped state") = target_block_count;
        drop(state);
        self.memory_lease
            .as_ref()
            .expect("elastic shared pool retains its authority lease")
            .lock()
            .commit_capacity();
        Ok(())
    }

    pub(super) fn commit_shrink(
        &self,
        from_block_count: u64,
        target_block_count: u64,
    ) -> Result<(), KvContractError> {
        let (pool_id, bindings, _minimum, current, _maximum, _alignment) = self.elastic_shape()?;
        if current != from_block_count {
            return Err(KvContractError::Internal {
                message: "elastic KV mapped capacity changed during shrink".to_string(),
            });
        }
        for binding in bindings {
            self.backing
                .release_binding_tail(binding, target_block_count)?;
        }
        {
            let mut state = self.state.lock();
            // The withheld tail indices leave with the tail. Displaced leases
            // keep their stand-ins until they return their indices.
            state.retiring_by_pool.remove(pool_id);
            state
                .free_by_pool
                .get_mut(pool_id)
                .expect("validated elastic pool has a free list")
                .retain(|block| *block < target_block_count);
            *state
                .mapped_blocks_by_pool
                .get_mut(pool_id)
                .expect("validated elastic pool has mapped state") = target_block_count;
        }
        let plan = self.resize_memory_plan(bindings, from_block_count, target_block_count)?;
        self.memory_lease
            .as_ref()
            .expect("elastic shared pool retains its authority lease")
            .lock()
            .shrink_after_external_release(&plan)
            .map_err(|message| KvContractError::Internal {
                message: format!(
                    "released elastic KV backing but could not return MemoryAuthority bytes: {message}"
                ),
            })?;
        Ok(())
    }
}
