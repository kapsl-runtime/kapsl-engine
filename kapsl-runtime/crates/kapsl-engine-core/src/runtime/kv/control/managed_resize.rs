//! Live resize of a managed vLLM pool: snapshots, unmet demand, and
//! requesting or cancelling a resize.

use crate::runtime::kv::control::{
    managed_participant_id_locked, participant_matches_managed_base, CoordinatorState,
    ExternalKvCoordinator, ManagedKvGrantSnapshot, ManagedVllmKvDeviceSnapshot,
    ManagedVllmKvResizeSnapshot, SharedPoolResizeRecord, RESIZE_ACK_TIMEOUT, RESIZE_DRAIN_TIMEOUT,
    UNMET_KV_DEMAND_TTL,
};
use kapsl_kv_abi::{
    KvContractError, KvFeature, KvGroupReservation, KvMemoryDomain, KvPoolResizeStage,
};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
use std::time::Instant;

impl ExternalKvCoordinator {
    /// Return a bounded per-device view of physical, logical, idle, and
    /// quarantined capacity for one supervised managed-vLLM namespace.
    /// Metrics are sampled after cloning the pool reference, so collection
    /// never holds coordinator state while waiting on allocator state.
    pub fn managed_vllm_kv_snapshot(
        &self,
        participant_base: &str,
    ) -> Result<Vec<ManagedVllmKvDeviceSnapshot>, String> {
        let (pools, active, active_sequences) = {
            let state = self.state.lock();
            let mut matches = state.participants.iter().filter(|(participant_id, _)| {
                participant_matches_managed_base(participant_id, participant_base)
            });
            let Some((participant_id, participant)) = matches.next() else {
                return Ok(Vec::new());
            };
            if matches.next().is_some() {
                return Err(format!(
                    "multiple live KV participants match managed base '{participant_base}'"
                ));
            }
            let pools = participant.shared_pools.clone().ok_or_else(|| {
                format!(
                    "managed KV participant base '{participant_base}' has no shared-pool backing"
                )
            })?;
            let active = participant
                .shared_activation
                .as_ref()
                .is_some_and(|activation| activation.active);
            let active_sequences = state
                .sequences
                .keys()
                .filter(|(candidate, _)| candidate == participant_id.as_str())
                .count() as u64;
            (pools, active, active_sequences)
        };
        Ok(pools.managed_device_snapshots(active_sequences, active))
    }

    /// What the engine granted the KV pool of one supervised managed
    /// namespace. `None` until its participant registers, and for one that
    /// registered without a provisional grant.
    pub fn managed_kv_grant_snapshot(
        &self,
        participant_base: &str,
    ) -> Result<Option<ManagedKvGrantSnapshot>, String> {
        let state = self.state.lock();
        let Some(participant_id) = managed_participant_id_locked(&state, participant_base)? else {
            return Ok(None);
        };
        Ok(state
            .participants
            .get(&participant_id)
            .and_then(|participant| participant.grant.clone()))
    }

    pub fn managed_vllm_resize_snapshot(
        &self,
        participant_base: &str,
    ) -> Result<Option<ManagedVllmKvResizeSnapshot>, String> {
        let (
            pools,
            pending_generation,
            pending_target,
            failure,
            unmet_demand_blocks,
            pending_shrink_cancellable,
            since_last_growth,
        ) = {
            let state = self.state.lock();
            let Some(participant_id) = managed_participant_id_locked(&state, participant_base)?
            else {
                return Ok(None);
            };
            let participant = state
                .participants
                .get(&participant_id)
                .expect("managed participant ID came from coordinator state");
            if !participant
                .registration
                .capabilities
                .features
                .contains(&KvFeature::LivePoolResize)
            {
                return Ok(None);
            }
            let pools = participant.shared_pools.clone().ok_or_else(|| {
                format!("managed KV participant '{participant_id}' has no shared-pool backing")
            })?;
            let (pending_generation, pending_target, failure) = participant
                .resize
                .as_ref()
                .map(|resize| {
                    (
                        Some(resize.generation),
                        Some(resize.target_block_count),
                        resize.failure.clone(),
                    )
                })
                .unwrap_or((None, None, None));
            let pending_shrink_cancellable = participant
                .resize
                .as_ref()
                .is_some_and(SharedPoolResizeRecord::cancellable);
            let unmet_demand_blocks = participant
                .unmet_demand
                .filter(|(_, recorded)| recorded.elapsed() <= UNMET_KV_DEMAND_TTL)
                .map_or(0, |(blocks, _)| blocks);
            let since_last_growth = participant.last_growth.map(|started| started.elapsed());
            (
                pools,
                pending_generation,
                pending_target,
                failure,
                unmet_demand_blocks,
                pending_shrink_cancellable,
                since_last_growth,
            )
        };
        let (_pool_id, _bindings, minimum, current, maximum, alignment) =
            pools.elastic_shape().map_err(|error| error.to_string())?;
        Ok(Some(ManagedVllmKvResizeSnapshot {
            minimum_block_count: minimum,
            current_block_count: current,
            maximum_block_count: maximum,
            resize_alignment_blocks: alignment,
            pending_generation,
            pending_target_block_count: pending_target,
            failure,
            unmet_demand_blocks,
            pending_shrink_cancellable,
            since_last_growth,
        }))
    }

    /// Resolves when a reservation next fails for lack of mapped capacity.
    ///
    /// A notification that arrives while nobody waits is dropped. That is
    /// fine: a connector repeats a waiting reservation many times a second.
    pub async fn wait_for_unmet_kv_demand(&self) {
        self.unmet_kv_demand.notified().await;
    }

    /// Remember that an elastic pool turned a reservation away.
    ///
    /// Demand counts only while nothing is already answering it. A connector
    /// keeps repeating its reservation while a growth is being mapped, and
    /// the last refusal can be reported just after that growth landed; either
    /// would otherwise start a second growth the request no longer needs.
    pub(super) fn record_unmet_demand(
        &self,
        participant_id: &str,
        reservations: &[KvGroupReservation],
    ) {
        {
            let mut state = self.state.lock();
            let Some(participant) = state.participants.get_mut(participant_id) else {
                return;
            };
            if !participant
                .registration
                .capabilities
                .features
                .contains(&KvFeature::LivePoolResize)
            {
                return;
            }
            let growing = participant
                .resize
                .as_ref()
                .is_some_and(|resize| resize.target_block_count > resize.from_block_count);
            let Some(pools) = participant.shared_pools.as_ref() else {
                return;
            };
            if growing || pools.has_free_blocks_for(reservations) {
                return;
            }
            participant.unmet_demand =
                Some((pools.reservation_blocks(reservations), Instant::now()));
        }
        self.unmet_kv_demand.notify_waiters();
    }

    /// Begin one ordered live CUDA VMM resize. Growth precharges authority and
    /// maps/zeros physical pages before workers are notified. Shrink first
    /// takes the tail out of Kapsl's own accounting; physical release is
    /// deferred until scheduler and worker acknowledgements complete.
    ///
    /// `drain_tail` says the participant's scheduler drains a tail that
    /// running requests still use (the connector declares it). Such a shrink
    /// is admitted while leases are held, as long as they fit the target,
    /// and it is cancelled, not fenced, if the tail has not drained by
    /// [`RESIZE_DRAIN_TIMEOUT`]. Without it a shrink waits for a moment in
    /// which the participant holds no lease.
    pub fn request_managed_vllm_resize(
        &self,
        participant_base: &str,
        target_block_count: u64,
        drain_tail: bool,
    ) -> Result<u64, String> {
        let mut state = self.state.lock();
        let participant_id =
            managed_participant_id_locked(&state, participant_base)?.ok_or_else(|| {
                format!("managed KV participant '{participant_base}' is not registered")
            })?;
        let (pools, current, maximum, existing) = {
            let participant = state
                .participants
                .get(&participant_id)
                .expect("managed participant ID came from coordinator state");
            if !participant
                .registration
                .capabilities
                .features
                .contains(&KvFeature::LivePoolResize)
            {
                return Err(format!(
                    "managed KV participant '{participant_id}' did not certify live pool resizing"
                ));
            }
            if !participant
                .shared_activation
                .as_ref()
                .is_some_and(|activation| activation.active)
            {
                return Err(format!(
                    "managed KV participant '{participant_id}' is not active"
                ));
            }
            let pools = participant.shared_pools.clone().ok_or_else(|| {
                format!("managed KV participant '{participant_id}' has no shared-pool backing")
            })?;
            let (_pool_id, _bindings, _minimum, current, maximum, _alignment) =
                pools.elastic_shape().map_err(|error| error.to_string())?;
            (
                pools,
                current,
                maximum,
                participant
                    .resize
                    .as_ref()
                    .map(|resize| (resize.generation, resize.target_block_count)),
            )
        };
        if let Some((generation, existing_target)) = existing {
            return if existing_target == target_block_count {
                Ok(generation)
            } else {
                Err(format!(
                    "managed KV participant '{participant_id}' already has resize generation {generation} targeting {existing_target} blocks"
                ))
            };
        }
        let target_block_count = if target_block_count < current {
            // The backend places request blocks itself and cycles through
            // every mapped block, so while a sequence runs its blocks can lie
            // anywhere, including the tail. Without draining, the tail is
            // known to be free only while the participant holds no lease; the
            // check shares the state lock with `reserve`, so no sequence can
            // start in between.
            let active_sequences = state
                .sequences
                .keys()
                .filter(|(candidate, _)| *candidate == participant_id)
                .count();
            if active_sequences != 0 && !drain_tail {
                return Err(format!(
                    "managed KV resize was not admitted: participant '{participant_id}' holds {active_sequences} active sequence lease(s), so its tail blocks may be in use"
                ));
            }
            pools
                .normalize_shrink_target(target_block_count)
                .map_err(|error| format!("managed KV resize was not admitted: {error}"))?
        } else {
            target_block_count
        };
        if target_block_count == current || target_block_count > maximum {
            return Err(format!(
                "managed KV resize target {target_block_count} must differ from mapped capacity {current} and not exceed maximum {maximum}"
            ));
        }
        let generation = self.next_resize_generation.fetch_add(1, Ordering::Relaxed);
        if generation == 0 {
            return Err("managed KV resize generation space exhausted".to_string());
        }
        let prepared = if target_block_count > current {
            pools.prepare_grow(target_block_count, generation)
        } else {
            pools.prepare_shrink(target_block_count, generation)
        };
        let physical_operations = match prepared {
            Ok(operations) => operations,
            Err(error) => {
                if target_block_count < current
                    || matches!(error, KvContractError::CapacityExhausted { .. })
                {
                    return Err(format!("managed KV resize was not admitted: {error}"));
                }
                Self::fence_managed_readiness_locked(&mut state, &participant_id);
                if let Some(activation) = state
                    .participants
                    .get_mut(&participant_id)
                    .and_then(|participant| participant.shared_activation.as_mut())
                {
                    activation.active = false;
                }
                return Err(format!(
                    "failed to prepare managed KV resize; participant was fenced: {error}"
                ));
            }
        };
        let shrinking = target_block_count < current;
        let stage = if shrinking {
            KvPoolResizeStage::RetireScheduler
        } else {
            KvPoolResizeStage::MapWorkers
        };
        let drain = shrinking && drain_tail;
        state
            .participants
            .get_mut(&participant_id)
            .expect("managed participant remained registered under coordinator lock")
            .resize = Some(SharedPoolResizeRecord {
            generation,
            from_block_count: current,
            target_block_count,
            drain,
            stage,
            physical_operations,
            worker_acks: BTreeSet::new(),
            scheduler_acks: BTreeSet::new(),
            deadline: Instant::now()
                + if drain {
                    RESIZE_DRAIN_TIMEOUT
                } else {
                    RESIZE_ACK_TIMEOUT
                },
            failure: None,
        });
        if target_block_count > current {
            let participant = state
                .participants
                .get_mut(&participant_id)
                .expect("managed participant remained registered under coordinator lock");
            // This growth answers the demand seen so far. A reservation that
            // still does not fit afterwards records it again.
            participant.unmet_demand = None;
            participant.last_growth = Some(Instant::now());
        }
        log::info!(
            "[kv-control] started live KV resize for participant '{}' generation={} blocks={}->{} stage={:?} drain={}",
            participant_id,
            generation,
            current,
            target_block_count,
            stage,
            drain,
        );
        Ok(generation)
    }

    /// Cancel a shrink whose tail is still draining, e.g. because demand now
    /// calls for growth. Returns the cancelled generation, or `None` when
    /// there is no such shrink. Only a draining shrink can be cancelled: its
    /// scheduler gives the tail back once it sees the cancellation, and no
    /// worker has unmapped anything yet.
    pub fn cancel_managed_vllm_shrink(
        &self,
        participant_base: &str,
        reason: &str,
    ) -> Result<Option<u64>, String> {
        let mut state = self.state.lock();
        let Some(participant_id) = managed_participant_id_locked(&state, participant_base)? else {
            return Ok(None);
        };
        Self::cancel_draining_shrink_locked(&mut state, &participant_id, reason)
            .map_err(|error| error.to_string())
    }

    pub(super) fn cancel_draining_shrink_locked(
        state: &mut CoordinatorState,
        participant_id: &str,
        reason: &str,
    ) -> Result<Option<u64>, KvContractError> {
        let Some(participant) = state.participants.get_mut(participant_id) else {
            return Ok(None);
        };
        let Some((generation, from, target)) = participant
            .resize
            .as_ref()
            .filter(|resize| resize.cancellable())
            .map(|resize| {
                (
                    resize.generation,
                    resize.from_block_count,
                    resize.target_block_count,
                )
            })
        else {
            return Ok(None);
        };
        participant
            .shared_pools
            .as_ref()
            .ok_or_else(|| KvContractError::Internal {
                message: "elastic participant has no shared-pool backing".to_string(),
            })?
            .cancel_shrink(target)?;
        participant.resize = None;
        // The tail is usable again, which answers the demand seen so far just
        // as a growth would. A reservation that still does not fit records it
        // again.
        participant.unmet_demand = None;
        log::warn!(
            "[kv-control] cancelled live KV shrink for participant '{}' generation={} blocks={}->{}: {}",
            participant_id,
            generation,
            from,
            target,
            reason,
        );
        Ok(Some(generation))
    }

    pub fn managed_vllm_live_resize_alignment_blocks(
        &self,
        memory_domains: &BTreeSet<KvMemoryDomain>,
        bytes_per_block: u64,
    ) -> Result<u64, String> {
        self.shared_pool_provisioner
            .as_ref()
            .ok_or_else(|| "no shared-pool provisioner is installed".to_string())?
            .live_resize_alignment_blocks(memory_domains, bytes_per_block)
            .map_err(|error| error.to_string())
    }
}
