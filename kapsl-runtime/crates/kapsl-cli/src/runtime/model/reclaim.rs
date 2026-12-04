//! Releasing memory when it is short.
//!
//! The planner in `runtime/memory/reclaim.rs` decides what to release. This
//! module gathers its inputs from the live runtime and carries the plan out
//! for three triggers:
//!
//! - a model load refused for memory (the start API, idle reload);
//! - a managed vLLM KV pool that could not grow for lack of room;
//! - opt-in pressure: the GPU above the high watermark, or a process outside
//!   Kapsl squeezing it (`--reclaim-on-pressure`).
//!
//! A model unloaded here is marked like an idle-unloaded one, so with
//! `--idle-reload` the next request for it loads it again.

use super::*;

/// How long a KV trim may take before it is given up.
const KV_TRIM_TIMEOUT: Duration = Duration::from_secs(30);
/// How often the opt-in pressure check runs.
const PRESSURE_CHECK_INTERVAL: Duration = Duration::from_secs(5);
/// Quiet time after a pressure release, so its effect shows before the next.
const PRESSURE_RECLAIM_COOLDOWN: Duration = Duration::from_secs(30);
/// Quiet time per model after a release for its refused KV growth.
const KV_GROWTH_RECLAIM_COOLDOWN: Duration = Duration::from_secs(10);
/// Device use, in percent of its budget, at which pressure starts a release.
const PRESSURE_HIGH_WATERMARK_PERCENT: usize = 92;
/// Device use, in percent of its budget, that a pressure release aims for.
const PRESSURE_LOW_WATERMARK_PERCENT: usize = 85;
/// Rounds of reclaim-then-retry for one refused load.
pub(crate) const MAX_ADMISSION_RECLAIM_ROUNDS: usize = 4;

/// One step of a plan that ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReclaimOutcome {
    pub(crate) step: ReclaimStep,
    /// Drop in use of the step's domains, measured after it ran.
    pub(crate) released_bytes: usize,
}

/// What reclaim did for a refused load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdmissionReclaim {
    /// Memory was released; retry the load.
    Released,
    /// The ledger shows enough room already; a retry may succeed.
    NothingShort,
    /// Nothing that may be released covers the shortfall, so nothing was.
    CannotCover,
    /// The request is larger than the whole budget.
    NotReclaimable,
}

/// Every loaded model as the planner sees it, from one snapshot.
pub(crate) fn reclaim_models(
    models: &ModelManager,
    resources: &RuntimeResources,
    snapshot: &MemorySnapshot,
    now: Instant,
) -> Vec<ReclaimModel> {
    let weights = resources.priority().model_weights();
    let kv_owners = resources
        .external_kv_owners()
        .into_iter()
        .map(|(model_id, replica_id, owner)| (owner, (model_id, replica_id)))
        .collect::<HashMap<_, _>>();
    let mut held = HashMap::<(u32, u32), Vec<(MemoryDomain, usize)>>::new();
    for row in &snapshot.rows {
        let key = if row.owner.is_external_kv() {
            match kv_owners.get(&row.owner) {
                Some(key) => *key,
                None => continue,
            }
        } else if row.owner.is_runtime() {
            continue;
        } else {
            (row.owner.model_id, row.owner.replica_id)
        };
        add_domain_bytes(held.entry(key).or_default(), &row.domain, row.used_bytes());
    }

    let typical_reload = models
        .typical_load_duration()
        .unwrap_or(DEFAULT_RELOAD_ESTIMATE);
    let managed_vllm = resources.managed_vllm();
    let mut result = Vec::new();
    for (model_id, pool) in models.pools() {
        // Weights come from loaded engines; a model without one has nothing
        // the planner can release through the lifecycle.
        let Some(&priority_weight) = weights.get(&model_id) else {
            continue;
        };
        let idle_for = models
            .activity(model_id)
            .and_then(|activity| activity.idle_for(now));
        let (high, low) = pool.get_queue_depth();
        let mut trims = managed_vllm
            .as_ref()
            .map(|deployment| deployment.kv_trim_candidates(model_id))
            .unwrap_or_default();
        let replicas = models
            .registry()
            .list_replicas(model_id)
            .into_iter()
            .filter(|replica| replica.status == ModelStatus::Active)
            .map(|replica| ReclaimReplica {
                replica_id: replica.replica_id,
                unique_id: replica.id,
                bytes: held
                    .remove(&(model_id, replica.replica_id))
                    .unwrap_or_default(),
                kv_trim: trims
                    .iter()
                    .position(|(replica_id, _)| *replica_id == replica.replica_id)
                    .map(|index| trims.swap_remove(index).1),
            })
            .collect::<Vec<_>>();
        if replicas.is_empty() {
            continue;
        }
        result.push(ReclaimModel {
            model_id,
            priority_weight,
            idle_for,
            queued: high.saturating_add(low) != 0,
            reload: models
                .last_load_duration(model_id)
                .unwrap_or(typical_reload),
            replicas,
        });
    }
    result.sort_by_key(|model| model.model_id);
    result
}

/// Bytes still missing for `requested` per domain, against what the ledger
/// would grant now. Empty when everything fits.
fn missing_bytes(
    requested: &[(MemoryDomain, usize)],
    snapshot: &MemorySnapshot,
    grantable: &impl Fn(&MemoryDomain, usize) -> usize,
) -> Vec<(MemoryDomain, usize)> {
    let mut missing = Vec::new();
    for (domain, bytes) in requested {
        let available = snapshot
            .domain(domain)
            .or_else(|| {
                // Pinned and mapped host memory come out of the host budget.
                domains_share_capacity(domain, &MemoryDomain::Host)
                    .then(|| snapshot.domain(&MemoryDomain::Host))
                    .flatten()
            })
            .map_or(0, |item| grantable(&item.domain, item.available_bytes));
        add_domain_bytes(&mut missing, domain, bytes.saturating_sub(available));
    }
    missing
}

/// Bytes to release on each device that is above the high watermark, or on
/// every device above the low one while a co-tenant squeezes the GPU, to
/// bring it down to the low watermark.
fn pressure_need(
    snapshot: &MemorySnapshot,
    grantable: &impl Fn(&MemoryDomain, usize) -> usize,
) -> Vec<(MemoryDomain, usize)> {
    let mut need = Vec::new();
    for domain in &snapshot.domains {
        if !matches!(domain.domain, MemoryDomain::Cuda { .. }) || domain.budget_bytes == 0 {
            continue;
        }
        let budget = domain.budget_bytes;
        let used = budget.saturating_sub(grantable(&domain.domain, domain.available_bytes));
        let high = budget / 100 * PRESSURE_HIGH_WATERMARK_PERCENT;
        let low = budget / 100 * PRESSURE_LOW_WATERMARK_PERCENT;
        if used >= high || snapshot.foreign_pressure_active {
            add_domain_bytes(&mut need, &domain.domain, used.saturating_sub(low));
        }
    }
    need
}

fn domain_used_bytes(snapshot: &MemorySnapshot, domains: &[(MemoryDomain, usize)]) -> usize {
    domains
        .iter()
        .filter_map(|(domain, _)| snapshot.domain(domain))
        .map(MemoryDomainSnapshot::used_bytes)
        .fold(0usize, usize::saturating_add)
}

fn describe(step: &ReclaimStep) -> String {
    match &step.action {
        ReclaimAction::TrimKv {
            replica_id,
            target_block_count,
            ..
        } => format!("trimmed replica {replica_id}'s KV pool to {target_block_count} blocks"),
        ReclaimAction::RemoveReplica { replica_id, .. } => {
            format!("removed replica {replica_id}")
        }
        ReclaimAction::StopModel => "stopped the model".to_string(),
    }
}

/// Run one step. Each victim is checked again under its lifecycle lock; a
/// model that became busy, or that a load, stop, swap, or scale holds, is
/// skipped rather than waited for.
async fn run_step(
    step: &ReclaimStep,
    models: &ModelManager,
    resources: &RuntimeResources,
) -> Result<(), String> {
    let model_id = step.model_id;
    match &step.action {
        ReclaimAction::TrimKv {
            participant_id,
            target_block_count,
            ..
        } => {
            let deployment = resources
                .managed_vllm()
                .ok_or_else(|| "no managed vLLM deployment".to_string())?;
            deployment
                .trim_kv(participant_id, *target_block_count, KV_TRIM_TIMEOUT)
                .await
                .map(|_| ())
        }
        ReclaimAction::RemoveReplica {
            replica_id,
            unique_id,
        } => {
            let _lifecycle = models
                .try_lock_lifecycle(model_id)
                .ok_or_else(|| "a lifecycle operation is running".to_string())?;
            let pool = models
                .pool(model_id)
                .ok_or_else(|| "it is no longer loaded".to_string())?;
            let (high, low) = pool.get_queue_depth();
            drop(pool);
            if high.saturating_add(low) != 0 {
                return Err("requests are queued".to_string());
            }
            if models
                .activity(model_id)
                .and_then(|activity| activity.idle_for(Instant::now()))
                .is_none()
            {
                return Err("a request is in flight".to_string());
            }
            scale_down_model(model_id, *replica_id, *unique_id, models)
                .await
                .map_err(|error| error.to_string())
        }
        ReclaimAction::StopModel => {
            let _lifecycle = models
                .try_lock_lifecycle(model_id)
                .ok_or_else(|| "a lifecycle operation is running".to_string())?;
            let (Some(pool), Some(activity)) = (models.pool(model_id), models.activity(model_id))
            else {
                return Err("it is no longer loaded".to_string());
            };
            let (high, low) = pool.get_queue_depth();
            drop(pool);
            if high.saturating_add(low) != 0 {
                return Err("requests are queued".to_string());
            }
            // Closes the model to new requests in the same step that proves
            // none is in flight.
            if !activity.try_claim_idle(Duration::ZERO, Instant::now()) {
                return Err("a request is in flight".to_string());
            }
            models.begin_idle_unload(model_id);
            match stop_model_and_replicas(model_id, models, resources) {
                Ok(_) => Ok(()),
                Err(error) => {
                    models.cancel_idle_unload(model_id);
                    activity.release_idle_claim();
                    Err(error)
                }
            }
        }
    }
}

/// Carry out `plan` in order and stop once `satisfied` holds for a fresh
/// snapshot. Steps that cannot run are skipped and logged.
pub(crate) async fn execute_reclaim_plan(
    plan: &ReclaimPlan,
    reason: &str,
    models: &ModelManager,
    resources: &RuntimeResources,
    satisfied: impl Fn(&MemorySnapshot) -> bool,
) -> Vec<ReclaimOutcome> {
    let mut outcomes = Vec::new();
    for step in &plan.steps {
        let before = resources.memory().snapshot();
        if satisfied(&before) {
            break;
        }
        let used_before = domain_used_bytes(&before, &step.bytes);
        if let Err(error) = run_step(step, models, resources).await {
            log::info!(
                "[memory-reclaim] skipped {} for model {} ({reason}): {error}",
                step.level,
                step.model_id,
            );
            continue;
        }
        // An unloaded engine is dropped when its scheduler's queue drains,
        // shortly after the stop returns. Wait briefly for its charge to go,
        // so the next check and the caller's retry see the room.
        let mut used_after = domain_used_bytes(&resources.memory().snapshot(), &step.bytes);
        for _ in 0..20 {
            if used_after < used_before {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
            used_after = domain_used_bytes(&resources.memory().snapshot(), &step.bytes);
        }
        let released_bytes = used_before.saturating_sub(used_after);
        log::warn!(
            "[memory-reclaim] {} for {reason}: model {} (weight {}) {}; released {} bytes",
            step.level,
            step.model_id,
            step.priority_weight,
            describe(step),
            released_bytes,
        );
        outcomes.push(ReclaimOutcome {
            step: step.clone(),
            released_bytes,
        });
    }
    outcomes
}

/// Free memory for a refused load, if what may be released covers it. Only
/// a plan that covers the whole shortfall runs: stopping models for a load
/// that would still not fit helps nobody.
pub(crate) async fn reclaim_for_admission(
    failure: &MemoryAdmissionFailure,
    models: &ModelManager,
    resources: &RuntimeResources,
) -> AdmissionReclaim {
    if !failure.is_reclaimable() {
        return AdmissionReclaim::NotReclaimable;
    }
    let _reclamation = resources.priority().lock_reclamation().await;
    let memory = resources.memory();
    let grantable = |domain: &MemoryDomain, available: usize| -> usize {
        memory.grantable_bytes(domain, available)
    };
    let snapshot = memory.snapshot();
    let requested = failure.requested_bytes().to_vec();
    let need = missing_bytes(&requested, &snapshot, &grantable);
    if need.is_empty() {
        return AdmissionReclaim::NothingShort;
    }
    let trigger = ReclaimTrigger::Demand {
        model_id: failure.owner().model_id,
        priority_weight: failure.priority_weight(),
    };
    let inputs = reclaim_models(models, resources, &snapshot, Instant::now());
    let plan = plan_reclaim(&inputs, &need, trigger, &models.reclaim_config().policy());
    if !plan.covers_need() {
        log::info!(
            "[memory-reclaim] cannot make room for model {} (weight {}): {:?} still missing after everything it may take",
            failure.owner().model_id,
            failure.priority_weight(),
            plan.shortfall,
        );
        return AdmissionReclaim::CannotCover;
    }
    let reason = format!("loading model {}", failure.owner().model_id);
    let outcomes = execute_reclaim_plan(&plan, &reason, models, resources, |snapshot| {
        missing_bytes(&requested, snapshot, &grantable).is_empty()
    })
    .await;
    if outcomes.is_empty() {
        AdmissionReclaim::CannotCover
    } else {
        AdmissionReclaim::Released
    }
}

/// Free memory for a KV pool that could not grow. The supervisor grows it
/// on its next attempt.
pub(crate) async fn reclaim_for_kv_growth(
    demand: &KvGrowthDemand,
    models: &ModelManager,
    resources: &RuntimeResources,
) -> Vec<ReclaimOutcome> {
    let Some(&priority_weight) = resources.priority().model_weights().get(&demand.model_id) else {
        return Vec::new();
    };
    let _reclamation = resources.priority().lock_reclamation().await;
    let memory = resources.memory();
    let grantable = |domain: &MemoryDomain, available: usize| -> usize {
        memory.grantable_bytes(domain, available)
    };
    let snapshot = memory.snapshot();
    let need = missing_bytes(&demand.bytes, &snapshot, &grantable);
    if need.is_empty() {
        return Vec::new();
    }
    let trigger = ReclaimTrigger::Demand {
        model_id: demand.model_id,
        priority_weight,
    };
    let inputs = reclaim_models(models, resources, &snapshot, Instant::now());
    let plan = plan_reclaim(&inputs, &need, trigger, &models.reclaim_config().policy());
    if !plan.covers_need() {
        log::debug!(
            "[memory-reclaim] KV growth of model {} needs {:?}; nothing it may take covers it",
            demand.model_id,
            need,
        );
        return Vec::new();
    }
    let reason = format!("KV growth of model {}", demand.model_id);
    let bytes = demand.bytes.clone();
    execute_reclaim_plan(&plan, &reason, models, resources, |snapshot| {
        missing_bytes(&bytes, snapshot, &grantable).is_empty()
    })
    .await
}

/// Release memory on devices under pressure. Unlike a demand, a partial
/// plan still runs: any memory given back helps whatever is squeezing the
/// GPU.
pub(crate) async fn reclaim_for_pressure(
    models: &ModelManager,
    resources: &RuntimeResources,
) -> Vec<ReclaimOutcome> {
    let _reclamation = resources.priority().lock_reclamation().await;
    let memory = resources.memory();
    let grantable = |domain: &MemoryDomain, available: usize| -> usize {
        memory.grantable_bytes(domain, available)
    };
    let snapshot = memory.snapshot();
    let need = pressure_need(&snapshot, &grantable);
    if need.is_empty() {
        return Vec::new();
    }
    let inputs = reclaim_models(models, resources, &snapshot, Instant::now());
    let plan = plan_reclaim(
        &inputs,
        &need,
        ReclaimTrigger::Pressure,
        &models.reclaim_config().policy(),
    );
    if plan.steps.is_empty() {
        return Vec::new();
    }
    execute_reclaim_plan(&plan, "memory pressure", models, resources, |snapshot| {
        pressure_need(snapshot, &grantable).is_empty()
    })
    .await
}

pub(crate) struct MemoryReclaimTaskConfig {
    pub(crate) model_runtime: Arc<ModelRuntime>,
    pub(crate) kv_growth: tokio::sync::mpsc::Receiver<KvGrowthDemand>,
}

/// Serve refused KV growth, and with `--reclaim-on-pressure` check pressure
/// every few seconds. Ends when neither has anything left to do.
pub(crate) fn spawn_memory_reclaim_task(
    config: MemoryReclaimTaskConfig,
) -> tokio::task::JoinHandle<()> {
    let MemoryReclaimTaskConfig {
        model_runtime,
        mut kv_growth,
    } = config;
    tokio::spawn(async move {
        let on_pressure = model_runtime.models().reclaim_config().on_pressure;
        let mut pressure_tick = tokio::time::interval(PRESSURE_CHECK_INTERVAL);
        pressure_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut growth_open = true;
        let mut last_growth_reclaim = HashMap::<u32, Instant>::new();
        let mut last_pressure_reclaim: Option<Instant> = None;
        while growth_open || on_pressure {
            tokio::select! {
                demand = kv_growth.recv(), if growth_open => {
                    let Some(demand) = demand else {
                        growth_open = false;
                        continue;
                    };
                    let now = Instant::now();
                    if last_growth_reclaim
                        .get(&demand.model_id)
                        .is_some_and(|last| now.duration_since(*last) < KV_GROWTH_RECLAIM_COOLDOWN)
                    {
                        continue;
                    }
                    let outcomes = model_runtime.reclaim_for_kv_growth(&demand).await;
                    if !outcomes.is_empty() {
                        last_growth_reclaim.insert(demand.model_id, Instant::now());
                    }
                }
                _ = pressure_tick.tick(), if on_pressure => {
                    if last_pressure_reclaim
                        .is_some_and(|last| last.elapsed() < PRESSURE_RECLAIM_COOLDOWN)
                    {
                        continue;
                    }
                    if !model_runtime.reclaim_for_pressure().await.is_empty() {
                        last_pressure_reclaim = Some(Instant::now());
                    }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;

    fn cuda_domain(budget: usize, available: usize) -> MemoryDomainSnapshot {
        MemoryDomainSnapshot {
            domain: MemoryDomain::Cuda { device_id: 0 },
            budget_bytes: budget,
            planned_bytes: 0,
            reserved_bytes: 0,
            committed_bytes: 0,
            observed_bytes: budget - available,
            available_bytes: available,
        }
    }

    fn as_is(_domain: &MemoryDomain, available: usize) -> usize {
        available
    }

    #[test]
    fn missing_bytes_is_what_the_request_lacks_after_the_free_room() {
        let snapshot = MemorySnapshot {
            domains: vec![cuda_domain(24 * GIB, 3 * GIB)],
            ..MemorySnapshot::default()
        };
        let cuda = MemoryDomain::Cuda { device_id: 0 };
        assert_eq!(
            missing_bytes(&[(cuda.clone(), 5 * GIB)], &snapshot, &as_is),
            [(cuda.clone(), 2 * GIB)]
        );
        assert!(missing_bytes(&[(cuda.clone(), 3 * GIB)], &snapshot, &as_is).is_empty());
        // The stricter grant (idle pool backing) counts, not the authority.
        assert_eq!(
            missing_bytes(
                &[(cuda.clone(), 3 * GIB)],
                &snapshot,
                &|_, available| available / 3
            ),
            [(cuda, 2 * GIB)]
        );
    }

    #[test]
    fn pressure_starts_at_the_high_watermark_and_aims_for_the_low_one() {
        let budget = 100 * GIB;
        let cuda = MemoryDomain::Cuda { device_id: 0 };
        let at = |used_gib: usize, foreign: bool| MemorySnapshot {
            domains: vec![cuda_domain(budget, budget - used_gib * GIB)],
            foreign_pressure_active: foreign,
            ..MemorySnapshot::default()
        };
        assert!(pressure_need(&at(91, false), &as_is).is_empty());
        assert_eq!(
            pressure_need(&at(95, false), &as_is),
            [(cuda.clone(), 10 * GIB)]
        );
        // A co-tenant squeezing the GPU starts it earlier.
        assert_eq!(
            pressure_need(&at(90, true), &as_is),
            [(cuda.clone(), 5 * GIB)]
        );
        assert!(pressure_need(&at(80, true), &as_is).is_empty());
    }
}
