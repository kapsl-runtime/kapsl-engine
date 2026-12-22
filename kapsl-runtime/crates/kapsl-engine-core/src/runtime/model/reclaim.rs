//! Releasing memory when it is short.
//!
//! The planner in `runtime/memory/reclaim.rs` decides what to release. This
//! module gathers its inputs from the live runtime and carries the plan out
//! for three triggers:
//!
//! - a model load refused for memory (the start API, idle reload, and a
//!   model that starts with the runtime, which takes idle KV memory only);
//! - a KV pool (a managed pack's, or an in-process backend's elastic
//!   pool) that could not grow for lack of room;
//! - opt-in pressure: the GPU above the high watermark, or a process outside
//!   Kapsl squeezing it (`--reclaim-on-pressure`).
//!
//! An idle model unloaded here is marked like an idle-unloaded one, so with
//! `--idle-reload` the next request for it loads it again.
//!
//! The load of a model may also take the memory of a model of a lower
//! priority weight that is serving (`--preempt-grace-seconds`). That model
//! is drained: closed to new requests, its running requests given the grace
//! period and then cancelled, and stopped. It is marked preempted, its
//! requests are refused with that reason, and it is loaded again once the
//! memory it held is free.

use crate::notice::RepeatingNotice;
use crate::runtime::memory::{
    add_domain_bytes, domains_share_capacity, plan_reclaim, KvGrowthDemand, MemoryAdmissionFailure,
    MemoryDomain, MemoryDomainSnapshot, MemoryHolder, MemorySnapshot, ReclaimAction, ReclaimModel,
    ReclaimPlan, ReclaimReplica, ReclaimStep, ReclaimTrigger, DEFAULT_RELOAD_ESTIMATE,
};
use crate::runtime::model::activity::ModelActivity;
use crate::runtime::model::lifecycle::idle_model_and_replicas;
use crate::runtime::model::manager::{ModelManager, Preempted};
use crate::runtime::model::scaling::scale_down_model;
use crate::runtime::model::ModelRuntime;
use crate::runtime::resources::RuntimeResources;
use kapsl_core::ModelStatus;
use kapsl_scheduler::ReplicaScheduler;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long a KV trim may take before it is given up.
const KV_TRIM_TIMEOUT: Duration = Duration::from_secs(30);
/// How often the opt-in pressure check runs.
const PRESSURE_CHECK_INTERVAL: Duration = Duration::from_secs(5);
/// How often elastic KV pools are asked for the tails they left unused.
const ELASTIC_KV_IDLE_CHECK_INTERVAL: Duration = Duration::from_secs(5);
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
/// Longest wait for a step's release to show in the ledger. An unloaded
/// engine's leases drop once its scheduler queue drains, and sampled device
/// use refreshes every 2 seconds.
const RELEASE_SETTLE_TIMEOUT: Duration = Duration::from_secs(5);
/// How often the ledger is read while a release settles.
const RELEASE_SETTLE_POLL: Duration = Duration::from_millis(50);
/// How long cancelled requests get to end before a drained model is stopped
/// under them.
const DRAIN_CANCEL_TIMEOUT: Duration = Duration::from_secs(10);
/// How often the models stopped for a higher weight are looked at, to load
/// those whose memory is free again.
const PREEMPTED_RELOAD_INTERVAL: Duration = Duration::from_secs(15);

/// One step of a plan that ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReclaimOutcome {
    pub(crate) step: ReclaimStep,
    /// Drop in use of the step's domains, measured after it ran.
    pub(crate) released_bytes: usize,
}

/// What a refused load may take from the models that are loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoadReclaim {
    /// Idle KV memory first, then idle models by priority weight.
    KvThenModels,
    /// Idle KV memory only. For a model that starts with the runtime: the
    /// operator asked for every one of them, so none is stopped for another.
    KvOnly,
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

/// Why nothing was released for a KV pool that could not grow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NoGrowthRoom {
    /// No loaded model has this ID: it was unloaded since its pool asked.
    UnknownModel,
    /// The memory budget has the room the pool was refused.
    NothingShort { asked: Vec<(MemoryDomain, usize)> },
    /// Nothing that may be released covers what is missing.
    CannotCover {
        missing: Vec<(MemoryDomain, usize)>,
        shortfall: Vec<(MemoryDomain, usize)>,
    },
    /// The plan covered it, and none of its steps released anything.
    NothingReleased,
}

impl fmt::Display for NoGrowthRoom {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownModel => write!(formatter, "no loaded model has this ID"),
            Self::NothingShort { asked } => write!(
                formatter,
                "the memory budget has the {asked:?} it asked for, so nothing is taken from \
                 another model"
            ),
            Self::CannotCover { missing, shortfall } => write!(
                formatter,
                "{missing:?} is missing, and {shortfall:?} of it is still missing after \
                 everything it may take from other models"
            ),
            Self::NothingReleased => {
                write!(formatter, "the models asked for memory released nothing")
            }
        }
    }
}

/// Every loaded model as the planner sees it, from one snapshot.
pub fn reclaim_models(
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
    let pack_hosts = resources.pack_hosts();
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
        let mut trims = Vec::new();
        for host in &pack_hosts {
            trims.extend(host.kv_trim_candidates(model_id));
        }
        trims.extend(resources.elastic_kv().trim_candidates(model_id, now));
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
        let item = snapshot.domain(domain).or_else(|| {
            // Pinned and mapped host memory come out of the host budget.
            domains_share_capacity(domain, &MemoryDomain::Host)
                .then(|| snapshot.domain(&MemoryDomain::Host))
                .flatten()
        });
        let (available, over_budget) = item.map_or((0, 0), |item| {
            (
                grantable(&item.domain, item.available_bytes),
                item.used_bytes().saturating_sub(item.budget_bytes),
            )
        });
        // A budget a co-tenant squeezed below what Kapsl holds shows no room;
        // the overshoot must be released too before the request fits.
        add_domain_bytes(
            &mut missing,
            domain,
            bytes.saturating_add(over_budget).saturating_sub(available),
        );
    }
    missing
}

/// Per device, the bytes by which admitting `requested` would carry its use
/// above the pressure high watermark (the same one a pressure release starts
/// at). Empty when every device stays at or below it.
pub(crate) fn watermark_overshoot(
    requested: &[(MemoryDomain, usize)],
    snapshot: &MemorySnapshot,
    grantable: &impl Fn(&MemoryDomain, usize) -> usize,
) -> Vec<(MemoryDomain, usize)> {
    let mut over = Vec::new();
    for (domain, bytes) in requested {
        let Some(item) = snapshot.domain(domain) else {
            continue;
        };
        if !matches!(item.domain, MemoryDomain::Cuda { .. }) || item.budget_bytes == 0 {
            continue;
        }
        let high = watermark_bytes(item.budget_bytes, PRESSURE_HIGH_WATERMARK_PERCENT);
        let used = pressure_used_bytes(item, grantable);
        let beyond = used.saturating_add(*bytes).saturating_sub(high);
        if beyond > 0 {
            add_domain_bytes(&mut over, domain, beyond);
        }
    }
    over
}

/// What a refused load still lacks: what the ledger would not grant and,
/// with `watermark`, what would carry a device above the pressure high
/// watermark, whichever is more per domain.
fn admission_need(
    requested: &[(MemoryDomain, usize)],
    snapshot: &MemorySnapshot,
    grantable: &impl Fn(&MemoryDomain, usize) -> usize,
    watermark: bool,
) -> Vec<(MemoryDomain, usize)> {
    let mut need = missing_bytes(requested, snapshot, grantable);
    if !watermark {
        return need;
    }
    for (domain, over) in watermark_overshoot(requested, snapshot, grantable) {
        match need.iter_mut().find(|(needed, _)| *needed == domain) {
            Some((_, bytes)) => *bytes = (*bytes).max(over),
            None => need.push((domain, over)),
        }
    }
    need
}

/// Whether the memory budget has room for `bytes` now.
pub(crate) fn has_room_for(resources: &RuntimeResources, bytes: &[(MemoryDomain, usize)]) -> bool {
    let memory = resources.memory();
    let grantable = |domain: &MemoryDomain, available: usize| -> usize {
        memory.grantable_bytes(domain, available)
    };
    missing_bytes(bytes, &memory.snapshot(), &grantable).is_empty()
}

/// Everything the replicas of `model_id` hold now, per domain.
fn held_bytes(
    model_id: u32,
    models: &ModelManager,
    resources: &RuntimeResources,
) -> Vec<(MemoryDomain, usize)> {
    let snapshot = resources.memory().snapshot();
    let mut held = Vec::new();
    for model in reclaim_models(models, resources, &snapshot, Instant::now()) {
        if model.model_id != model_id {
            continue;
        }
        for (domain, bytes) in model.replicas.iter().flat_map(|replica| &replica.bytes) {
            add_domain_bytes(&mut held, domain, *bytes);
        }
    }
    held
}

/// The models that hold memory where a refused load is still short, each
/// with its weight and whether it is serving: what stands in the way of a
/// load that cannot fit.
fn memory_holders(
    inputs: &[ReclaimModel],
    shortfall: &[(MemoryDomain, usize)],
    model_id: u32,
) -> Vec<MemoryHolder> {
    let mut holders = Vec::new();
    for model in inputs.iter().filter(|model| model.model_id != model_id) {
        let mut held = Vec::new();
        for (domain, bytes) in model.replicas.iter().flat_map(|replica| &replica.bytes) {
            if shortfall
                .iter()
                .any(|(short, _)| domains_share_capacity(domain, short))
            {
                add_domain_bytes(&mut held, domain, *bytes);
            }
        }
        holders.extend(held.into_iter().map(|(domain, bytes)| MemoryHolder {
            model_id: model.model_id,
            priority_weight: model.priority_weight,
            busy: model.idle_for.is_none() || model.queued,
            domain,
            bytes,
        }));
    }
    holders
}

fn describe_holders(holders: &[MemoryHolder]) -> String {
    if holders.is_empty() {
        return "no other model holds memory there".to_string();
    }
    holders
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

/// What a device holds as pressure counts it. The room-based figure includes
/// the stricter ledger grant, but it stops at the budget, so a budget
/// squeezed below Kapsl's use needs the ledger's own use to show the
/// overshoot.
fn pressure_used_bytes(
    domain: &MemoryDomainSnapshot,
    grantable: &impl Fn(&MemoryDomain, usize) -> usize,
) -> usize {
    domain.used_bytes().max(
        domain
            .budget_bytes
            .saturating_sub(grantable(&domain.domain, domain.available_bytes)),
    )
}

fn watermark_bytes(budget: usize, percent: usize) -> usize {
    budget / 100 * percent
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
        let used = pressure_used_bytes(domain, grantable);
        let high = watermark_bytes(budget, PRESSURE_HIGH_WATERMARK_PERCENT);
        let low = watermark_bytes(budget, PRESSURE_LOW_WATERMARK_PERCENT);
        if used >= high || snapshot.foreign_pressure_active {
            add_domain_bytes(&mut need, &domain.domain, used.saturating_sub(low));
        }
    }
    need
}

/// Whether every device a pressure release started for is back at or below
/// the low watermark. Stopping as soon as a device drops under the high one
/// would leave it just below the trigger, to start again on the next rise.
fn pressure_relieved(
    snapshot: &MemorySnapshot,
    devices: &[MemoryDomain],
    grantable: &impl Fn(&MemoryDomain, usize) -> usize,
) -> bool {
    devices.iter().all(|device| {
        snapshot.domain(device).is_none_or(|domain| {
            pressure_used_bytes(domain, grantable)
                <= watermark_bytes(domain.budget_bytes, PRESSURE_LOW_WATERMARK_PERCENT)
        })
    })
}

fn domain_used_bytes(snapshot: &MemorySnapshot, domains: &[(MemoryDomain, usize)]) -> usize {
    domains
        .iter()
        .filter_map(|(domain, _)| snapshot.domain(domain))
        .map(MemoryDomainSnapshot::used_bytes)
        .fold(0usize, usize::saturating_add)
}

/// What a step did. `kv_blocks_reached` is the size a trim left the pool at,
/// which can be below the step's target: the pool gives up whole segments.
fn describe(step: &ReclaimStep, kv_blocks_reached: Option<u64>) -> String {
    match &step.action {
        ReclaimAction::TrimKv {
            replica_id,
            target_block_count,
            ..
        } => format!(
            "trimmed replica {replica_id}'s KV pool to {} blocks",
            kv_blocks_reached.unwrap_or(*target_block_count)
        ),
        ReclaimAction::RemoveReplica { replica_id, .. } => {
            format!("removed replica {replica_id}")
        }
        ReclaimAction::StopModel => "stopped the model".to_string(),
        ReclaimAction::DrainModel { for_model } => {
            format!("was drained and stopped for model {for_model}")
        }
    }
}

/// Run one step. Each victim is checked again under its lifecycle lock; a
/// model that became busy, or that a load, stop, swap, or scale holds, is
/// skipped rather than waited for. Only a drain waits: for the requests of
/// the model it stops. A KV trim returns the block count it left the pool
/// at.
/// What a step that stops a model must still find true when it runs, which
/// can be a while after the plan was made: a KV trim may take 30 seconds.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StopRules {
    /// The model has had no request in flight or arriving for this long.
    pub(crate) idle_floor: Duration,
    /// The model a stop is for: the one whose load or KV growth asked for
    /// the memory, or `None` for pressure with no model loading. Without
    /// `--idle-reload` nothing loads a stopped model on a request, and a
    /// model that is neither loaded nor marked is a 404; so every model
    /// reclaim stops is marked preempted, by this model if there is one: its
    /// requests are told to retry, and the runtime loads it again once its
    /// memory is free. With `--idle-reload` the stop keeps the idle-unload
    /// marking and the next request reloads it.
    pub(crate) requester: Option<u32>,
}

async fn run_step(
    step: &ReclaimStep,
    models: &ModelManager,
    resources: &RuntimeResources,
    rules: StopRules,
) -> Result<Option<u64>, String> {
    let model_id = step.model_id;
    match &step.action {
        ReclaimAction::TrimKv {
            participant_id,
            target_block_count,
            ..
        } => {
            // An in-process backend's elastic pool unmaps the tail itself.
            if let Some(pool) = resources.elastic_kv().find(participant_id) {
                let target_block_count = *target_block_count;
                return tokio::task::spawn_blocking(move || {
                    pool.trim_to_blocks(target_block_count)
                })
                .await
                .map_err(|error| format!("the elastic KV trim did not finish: {error}"))?
                .map(Some);
            }
            // Otherwise the trim goes to the pack host whose replica
            // registered the participant.
            let host = resources
                .pack_hosts()
                .into_iter()
                .find(|host| host.has_kv_participant(participant_id))
                .ok_or_else(|| {
                    format!("no live managed replica holds KV participant '{participant_id}'")
                })?;
            host.trim_kv(participant_id, *target_block_count, KV_TRIM_TIMEOUT)
                .await
                .map(Some)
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
                .is_none_or(|idle| idle < rules.idle_floor)
            {
                return Err("a request is in flight or arrived a moment ago".to_string());
            }
            scale_down_model(model_id, *replica_id, *unique_id, models)
                .await
                .map(|_| None)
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
            // none is in flight and none arrived within the floor.
            if !activity.try_claim_idle(rules.idle_floor, Instant::now()) {
                return Err("a request is in flight or arrived a moment ago".to_string());
            }
            let preempt = !models.idle_reload_configured();
            if preempt {
                models.begin_preemption(
                    model_id,
                    Preempted {
                        by_model: rules.requester,
                        held: held_bytes(model_id, models, resources),
                    },
                );
            } else {
                models.begin_idle_unload(model_id);
            }
            match idle_model_and_replicas(model_id, models, resources) {
                Ok(_) => Ok(None),
                Err(error) => {
                    if preempt {
                        models.cancel_preemption(model_id);
                    } else {
                        models.cancel_idle_unload(model_id);
                    }
                    activity.release_idle_claim();
                    Err(error)
                }
            }
        }
        ReclaimAction::DrainModel { for_model } => {
            let Some(grace) = models.reclaim_config().preempt_grace else {
                return Err("models that are serving are not stopped for another".to_string());
            };
            let _lifecycle = models
                .try_lock_lifecycle(model_id)
                .ok_or_else(|| "a lifecycle operation is running".to_string())?;
            let Some(activity) = models.activity(model_id) else {
                return Err("it is no longer loaded".to_string());
            };
            let mut drain = Drain {
                models,
                activity: Arc::clone(&activity),
                model_id,
                stopped: false,
            };
            // From here its requests are refused with the reason, and the
            // ones that run have the grace period to finish.
            models.begin_preemption(
                model_id,
                Preempted {
                    by_model: Some(*for_model),
                    held: held_bytes(model_id, models, resources),
                },
            );
            activity.close_to_new_requests();
            log::warn!(
                "[memory-reclaim] draining model {model_id} (weight {}) for model {for_model}: \
                 {} request(s) in flight have {:.0}s to finish",
                step.priority_weight,
                activity.in_flight(),
                grace.as_secs_f64(),
            );
            if !activity.wait_until_quiet(grace).await {
                let cancelled = activity.cancel_in_flight();
                let quiet = activity.wait_until_quiet(DRAIN_CANCEL_TIMEOUT).await;
                log::warn!(
                    "[memory-reclaim] model {model_id}: cancelled {cancelled} request(s) that \
                     ran past the grace period{}",
                    if quiet {
                        ""
                    } else {
                        "; some have not ended and the model is stopped under them"
                    },
                );
            }
            idle_model_and_replicas(model_id, models, resources)?;
            drain.stopped = true;
            Ok(None)
        }
    }
}

/// A drain that has closed its model. Unless it ends in the stop, the model
/// is opened again when this is dropped: the stop failed, or the reclaim
/// itself was dropped while it waited for the requests.
struct Drain<'a> {
    models: &'a ModelManager,
    activity: Arc<ModelActivity>,
    model_id: u32,
    stopped: bool,
}

impl Drop for Drain<'_> {
    fn drop(&mut self) {
        if !self.stopped {
            // Open first: in between, a request is told to retry rather
            // than that the model is not loaded.
            self.activity.release_idle_claim();
            self.models.cancel_preemption(self.model_id);
        }
    }
}

/// Whether a step that took `used_before` down to `used_after` released
/// enough of the `expected` bytes to stop waiting: nine tenths, because the
/// planner's figure comes from rows that may not all leave at once.
fn release_settled(used_before: usize, used_after: usize, expected: usize) -> bool {
    used_before.saturating_sub(used_after) >= expected / 10 * 9
}

/// Read the use of `domains` until most of `expected` has gone or
/// [`RELEASE_SETTLE_TIMEOUT`] passes, and return the last reading.
async fn wait_for_release(
    resources: &RuntimeResources,
    domains: &[(MemoryDomain, usize)],
    used_before: usize,
    expected: usize,
) -> usize {
    let deadline = Instant::now() + RELEASE_SETTLE_TIMEOUT;
    let mut used_after = domain_used_bytes(&resources.memory().snapshot(), domains);
    while !release_settled(used_before, used_after, expected) && Instant::now() < deadline {
        tokio::time::sleep(RELEASE_SETTLE_POLL).await;
        used_after = domain_used_bytes(&resources.memory().snapshot(), domains);
    }
    used_after
}

/// Carry out `plan` in order and stop once `satisfied` holds for a fresh
/// snapshot. Steps that cannot run are skipped and logged.
pub(crate) async fn execute_reclaim_plan(
    plan: &ReclaimPlan,
    reason: &str,
    models: &ModelManager,
    resources: &RuntimeResources,
    rules: StopRules,
    satisfied: impl Fn(&MemorySnapshot) -> bool,
) -> Vec<ReclaimOutcome> {
    let mut outcomes = Vec::new();
    for step in &plan.steps {
        let before = resources.memory().snapshot();
        if satisfied(&before) {
            break;
        }
        let used_before = domain_used_bytes(&before, &step.bytes);
        let kv_blocks_reached = match run_step(step, models, resources, rules).await {
            Ok(reached) => reached,
            Err(error) => {
                log::info!(
                    "[memory-reclaim] skipped {} for model {} ({reason}): {error}",
                    step.level,
                    step.model_id,
                );
                continue;
            }
        };
        // An unloaded engine is dropped when its scheduler's queue drains,
        // shortly after the stop returns, and its leases go one by one (the
        // KV pool first, the weights later). Wait for most of what the plan
        // expects to go, so the next check and the caller's retry see the
        // room instead of only the first lease.
        let expected = step
            .bytes
            .iter()
            .map(|(_, bytes)| *bytes)
            .fold(0usize, usize::saturating_add);
        let used_after = wait_for_release(resources, &step.bytes, used_before, expected).await;
        let released_bytes = used_before.saturating_sub(used_after);
        log::warn!(
            "[memory-reclaim] {} for {reason}: model {} (weight {}) {}; released {} bytes",
            step.level,
            step.model_id,
            step.priority_weight,
            describe(step, kv_blocks_reached),
            released_bytes,
        );
        outcomes.push(ReclaimOutcome {
            step: step.clone(),
            released_bytes,
        });
    }
    outcomes
}

/// Free memory for a refused load, if what `scope` lets it take covers it.
/// Only a plan that covers the whole shortfall runs: stopping models for a
/// load that would still not fit helps nobody.
pub(crate) async fn reclaim_for_load(
    failure: &MemoryAdmissionFailure,
    scope: LoadReclaim,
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
    let watermark = resources.priority().pressure_admission();
    let need = admission_need(&requested, &snapshot, &grantable, watermark);
    if need.is_empty() {
        return AdmissionReclaim::NothingShort;
    }
    let (model_id, priority_weight) = (failure.owner().model_id, failure.priority_weight());
    let trigger = match scope {
        LoadReclaim::KvThenModels => ReclaimTrigger::Demand {
            model_id,
            priority_weight,
        },
        LoadReclaim::KvOnly => ReclaimTrigger::StartupLoad {
            model_id,
            priority_weight,
        },
    };
    let inputs = reclaim_models(models, resources, &snapshot, Instant::now());
    let plan = plan_reclaim(&inputs, &need, trigger, &models.reclaim_config().policy());
    if !plan.covers_need() {
        let holders = memory_holders(&inputs, &plan.shortfall, model_id);
        log::info!(
            "[memory-reclaim] cannot make room for model {} (weight {}): {:?} still missing after everything it may take; {}",
            failure.owner().model_id,
            failure.priority_weight(),
            plan.shortfall,
            describe_holders(&holders),
        );
        // The refusal the caller reports says who is in the way.
        failure.note_holders(holders);
        return AdmissionReclaim::CannotCover;
    }
    let reason = format!("loading model {}", failure.owner().model_id);
    let outcomes = execute_reclaim_plan(
        &plan,
        &reason,
        models,
        resources,
        StopRules {
            requester: Some(model_id),
            ..StopRules::default()
        },
        |snapshot| admission_need(&requested, snapshot, &grantable, watermark).is_empty(),
    )
    .await;
    if outcomes.is_empty() {
        AdmissionReclaim::CannotCover
    } else {
        AdmissionReclaim::Released
    }
}

/// Free memory for a KV pool that could not grow. The supervisor grows it
/// on its next attempt. An idle pool of another model gives only the blocks
/// the growth needs, and not at all, to a model of its own weight, in the
/// moments after it grew itself. An error says why nothing was released.
pub(crate) async fn reclaim_for_kv_growth(
    demand: &KvGrowthDemand,
    models: &ModelManager,
    resources: &RuntimeResources,
) -> Result<Vec<ReclaimOutcome>, NoGrowthRoom> {
    let Some(&priority_weight) = resources.priority().model_weights().get(&demand.model_id) else {
        return Err(NoGrowthRoom::UnknownModel);
    };
    let _reclamation = resources.priority().lock_reclamation().await;
    let memory = resources.memory();
    let grantable = |domain: &MemoryDomain, available: usize| -> usize {
        memory.grantable_bytes(domain, available)
    };
    let snapshot = memory.snapshot();
    let need = missing_bytes(&demand.bytes, &snapshot, &grantable);
    if need.is_empty() {
        return Err(NoGrowthRoom::NothingShort {
            asked: demand.bytes.clone(),
        });
    }
    let trigger = ReclaimTrigger::KvGrowth {
        model_id: demand.model_id,
        priority_weight,
    };
    let inputs = reclaim_models(models, resources, &snapshot, Instant::now());
    let plan = plan_reclaim(&inputs, &need, trigger, &models.reclaim_config().policy());
    if !plan.covers_need() {
        return Err(NoGrowthRoom::CannotCover {
            missing: need,
            shortfall: plan.shortfall,
        });
    }
    let reason = format!("KV growth of model {}", demand.model_id);
    let bytes = demand.bytes.clone();
    let outcomes = execute_reclaim_plan(
        &plan,
        &reason,
        models,
        resources,
        StopRules {
            requester: Some(demand.model_id),
            ..StopRules::default()
        },
        |snapshot| missing_bytes(&bytes, snapshot, &grantable).is_empty(),
    )
    .await;
    if outcomes.is_empty() {
        Err(NoGrowthRoom::NothingReleased)
    } else {
        Ok(outcomes)
    }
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
    let config = models.reclaim_config();
    let loading = loading_requester(resources);
    let mut plan = plan_reclaim(
        &inputs,
        &need,
        ReclaimTrigger::Pressure {
            requester_weight: loading.map(|(_, weight)| weight),
        },
        &config.policy(),
    );
    // While a model loads, stopping a model that does not free what the
    // need calls for costs service and leaves the pressure. A release that
    // covers the need runs whole; otherwise only KV slack is taken. The load
    // is not stopped: it was admitted before this ran, and nothing here
    // cancels an admitted load.
    if loading.is_some() && !plan.covers_need() {
        plan.steps
            .retain(|step| matches!(step.action, ReclaimAction::TrimKv { .. }));
    }
    if plan.steps.is_empty() {
        return Vec::new();
    }
    let devices = need
        .iter()
        .map(|(domain, _)| domain.clone())
        .collect::<Vec<_>>();
    let rules = StopRules {
        idle_floor: config.pressure_idle_floor,
        requester: loading.map(|(model_id, _)| model_id),
    };
    execute_reclaim_plan(
        &plan,
        "memory pressure",
        models,
        resources,
        rules,
        |snapshot| pressure_relieved(snapshot, &devices, &grantable),
    )
    .await
}

/// The model whose load is in progress, with its weight: the lowest weight
/// if several load. A load registers its weight before it asks for memory
/// and marks the registration as finished when the engine is up (or drops
/// it when the load fails); a model that was stopped keeps no such mark, so
/// it is not mistaken for one that loads while its engine winds down.
pub(crate) fn loading_requester(resources: &RuntimeResources) -> Option<(u32, u32)> {
    resources
        .priority()
        .loading_weights()
        .into_iter()
        .min_by_key(|(model_id, weight)| (*weight, *model_id))
}

pub struct MemoryReclaimTaskConfig {
    pub model_runtime: Arc<ModelRuntime>,
    pub kv_growth: tokio::sync::mpsc::Receiver<KvGrowthDemand>,
}

/// Serve refused KV growth, return the idle tails of elastic KV pools, load
/// again the models that were stopped for a higher weight, and with
/// `--reclaim-on-pressure` check pressure every few seconds. Ends when
/// neither growth nor pressure has anything left to do.
pub fn spawn_memory_reclaim_task(config: MemoryReclaimTaskConfig) -> tokio::task::JoinHandle<()> {
    let MemoryReclaimTaskConfig {
        model_runtime,
        mut kv_growth,
    } = config;
    tokio::spawn(async move {
        let on_pressure = model_runtime.models().reclaim_config().on_pressure;
        if on_pressure && !crate::runtime::resources::cotenancy_guard_enabled() {
            log::info!(
                "[memory-reclaim] pressure releases watch Kapsl's own use only; set \
                 KAPSL_COTENANCY_GUARD=1 to also react to GPU memory held by processes outside Kapsl"
            );
        }
        let mut pressure_tick = tokio::time::interval(PRESSURE_CHECK_INTERVAL);
        pressure_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut elastic_kv_tick = tokio::time::interval(ELASTIC_KV_IDLE_CHECK_INTERVAL);
        elastic_kv_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut preempted_tick = tokio::time::interval(PREEMPTED_RELOAD_INTERVAL);
        preempted_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // A load can take minutes, so it runs beside this loop, one pass at
        // a time.
        let mut preempted_reload: Option<tokio::task::JoinHandle<()>> = None;
        let mut growth_open = true;
        let mut last_growth_reclaim = HashMap::<u32, Instant>::new();
        // A pool that cannot grow asks again many times a second.
        let mut no_growth_room = HashMap::<u32, RepeatingNotice<_>>::new();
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
                    match model_runtime.reclaim_for_kv_growth(&demand).await {
                        Ok(_) => {
                            last_growth_reclaim.insert(demand.model_id, Instant::now());
                            no_growth_room.remove(&demand.model_id);
                        }
                        Err(reason) => {
                            let notice = no_growth_room.entry(demand.model_id).or_default();
                            if notice.is_due(std::mem::discriminant(&reason)) {
                                log::info!(
                                    "[memory-reclaim] the KV pool of model {} stays too small \
                                     for a waiting request: {reason}",
                                    demand.model_id,
                                );
                            }
                        }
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
                _ = elastic_kv_tick.tick() => {
                    model_runtime.release_idle_elastic_kv().await;
                }
                _ = preempted_tick.tick() => {
                    if preempted_reload
                        .as_ref()
                        .is_none_or(tokio::task::JoinHandle::is_finished)
                        && !model_runtime.models().preempted_models().is_empty()
                    {
                        let model_runtime = Arc::clone(&model_runtime);
                        preempted_reload = Some(tokio::spawn(async move {
                            model_runtime.reload_preempted_models().await;
                        }));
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
    fn a_load_that_cannot_fit_names_who_holds_the_memory() {
        let cuda = |device_id| MemoryDomain::Cuda { device_id };
        let model =
            |model_id, priority_weight, idle: Option<u64>, device_id, gib: usize| ReclaimModel {
                model_id,
                priority_weight,
                idle_for: idle.map(Duration::from_secs),
                queued: false,
                reload: Duration::from_secs(30),
                replicas: vec![ReclaimReplica {
                    replica_id: 0,
                    unique_id: model_id,
                    bytes: vec![(cuda(device_id), gib * GIB)],
                    kv_trim: None,
                }],
            };
        let inputs = [
            model(1, 1, Some(60), 1, 4),
            model(2, 5, None, 0, 9),
            model(3, 7, Some(60), 0, 6),
            model(9, 5, Some(60), 0, 2),
        ];
        // Model 1 is on another GPU, and model 9 is the one that asks.
        let holders = memory_holders(&inputs, &[(cuda(0), GIB)], 9);
        assert_eq!(
            holders[0],
            MemoryHolder {
                model_id: 2,
                priority_weight: 5,
                busy: true,
                domain: cuda(0),
                bytes: 9 * GIB,
            }
        );
        assert_eq!(
            describe_holders(&holders),
            "model 2, weight 5, busy, holds 9.0 GiB on cuda:0; \
             model 3, weight 7, idle, holds 6.0 GiB on cuda:0"
        );
        let on_host = memory_holders(&inputs, &[(MemoryDomain::Host, GIB)], 9);
        assert_eq!(
            describe_holders(&on_host),
            "no other model holds memory there"
        );
    }

    #[test]
    fn admission_counts_the_pressure_high_watermark() {
        let budget = 48 * GIB;
        let cuda = MemoryDomain::Cuda { device_id: 0 };
        // 28 GiB in use of a 48 GiB budget, as in the report: a second 18 GiB
        // model fits the ledger (46 of 48) and passes the watermark (92
        // percent, 44.16 GiB) by almost 2 GiB.
        let snapshot = MemorySnapshot {
            domains: vec![cuda_domain(budget, budget - 28 * GIB)],
            ..MemorySnapshot::default()
        };
        let requested = [(cuda.clone(), 18 * GIB)];
        assert!(missing_bytes(&requested, &snapshot, &as_is).is_empty());
        let over = watermark_overshoot(&requested, &snapshot, &as_is);
        assert_eq!(
            over,
            [(
                cuda.clone(),
                46 * GIB - watermark_bytes(budget, PRESSURE_HIGH_WATERMARK_PERCENT)
            )]
        );
        assert_eq!(admission_need(&requested, &snapshot, &as_is, true), over);
        // Off, admission is the ledger alone.
        assert!(admission_need(&requested, &snapshot, &as_is, false).is_empty());
        // A load that stays under the watermark is not touched.
        let small = [(cuda, 10 * GIB)];
        assert!(watermark_overshoot(&small, &snapshot, &as_is).is_empty());
    }

    #[test]
    fn the_watermark_need_is_the_larger_of_it_and_the_ledgers() {
        let budget = 100 * GIB;
        let cuda = MemoryDomain::Cuda { device_id: 0 };
        // 90 GiB used: a 20 GiB load lacks 10 GiB at the ledger and 18 GiB
        // against the 92 GiB watermark.
        let snapshot = MemorySnapshot {
            domains: vec![cuda_domain(budget, 10 * GIB)],
            ..MemorySnapshot::default()
        };
        let requested = [(cuda.clone(), 20 * GIB)];
        assert_eq!(
            admission_need(&requested, &snapshot, &as_is, true),
            [(cuda, 18 * GIB)]
        );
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

    /// A device whose budget a co-tenant squeezed to `budget` while Kapsl
    /// holds `used`: the snapshot shows no room left.
    fn squeezed_domain(budget: usize, used: usize) -> MemoryDomainSnapshot {
        MemoryDomainSnapshot {
            observed_bytes: used,
            available_bytes: budget.saturating_sub(used),
            ..cuda_domain(budget, 0)
        }
    }

    #[test]
    fn pressure_counts_use_beyond_a_squeezed_budget() {
        let cuda = MemoryDomain::Cuda { device_id: 0 };
        // Run 2 of the GPU check: 7.5 GiB held, ceiling squeezed to 0.4 GiB.
        // The room-based figure stops at the budget and asked for 60 MiB.
        let snapshot = MemorySnapshot {
            domains: vec![squeezed_domain(400 << 20, 7680 << 20)],
            foreign_pressure_active: true,
            ..MemorySnapshot::default()
        };
        assert_eq!(
            pressure_need(&snapshot, &as_is),
            [(cuda, (7680 << 20) - (400 << 20) / 100 * 85)]
        );
    }

    #[test]
    fn a_pressure_release_continues_to_the_low_watermark() {
        let budget = 100 * GIB;
        let cuda = MemoryDomain::Cuda { device_id: 0 };
        let at = |used_gib: usize| MemorySnapshot {
            domains: vec![cuda_domain(budget, budget - used_gib * GIB)],
            ..MemorySnapshot::default()
        };
        let devices = [cuda];
        // Below the high watermark is not yet relieved: the trigger would fire
        // again at the next small rise.
        assert!(pressure_need(&at(90), &as_is).is_empty());
        assert!(!pressure_relieved(&at(90), &devices, &as_is));
        assert!(pressure_relieved(&at(85), &devices, &as_is));
        assert!(pressure_relieved(&at(60), &devices, &as_is));
        // A device the snapshot no longer lists has nothing left to release.
        assert!(pressure_relieved(
            &MemorySnapshot::default(),
            &devices,
            &as_is
        ));
        // Use beyond a squeezed budget is not relieved by a zero room figure.
        let squeezed = MemorySnapshot {
            domains: vec![squeezed_domain(4 * GIB, 6 * GIB)],
            foreign_pressure_active: true,
            ..MemorySnapshot::default()
        };
        assert!(!pressure_relieved(&squeezed, &devices, &as_is));
    }

    #[test]
    fn missing_bytes_includes_use_beyond_a_squeezed_budget() {
        let cuda = MemoryDomain::Cuda { device_id: 0 };
        let snapshot = MemorySnapshot {
            domains: vec![squeezed_domain(10 * GIB, 12 * GIB)],
            ..MemorySnapshot::default()
        };
        // 1 GiB requested, 2 GiB over budget already: 3 GiB must go.
        assert_eq!(
            missing_bytes(&[(cuda.clone(), GIB)], &snapshot, &as_is),
            [(cuda, 3 * GIB)]
        );
    }

    /// A trim step for an in-process backend's elastic pool goes to that
    /// pool, found by the name it gave the planner.
    #[tokio::test]
    async fn a_kv_trim_step_reaches_an_elastic_pool() {
        use crate::runtime::memory::ReleaseLevel;
        use crate::runtime::model::NoBackendPacks;
        use kapsl_core::ModelRegistry;
        use kapsl_hal::device::DeviceInfo;

        const MIB: usize = 1 << 20;
        let resources = RuntimeResources::new(
            &DeviceInfo {
                cpu_cores: 1,
                // In KiB: 16 GiB.
                total_memory: 16 * 1024 * 1024,
                os_type: "test".to_string(),
                os_release: "test".to_string(),
                has_cuda: false,
                has_metal: false,
                has_rocm: false,
                has_directml: false,
                devices: Vec::new(),
            },
            NoBackendPacks::shared(),
        )
        .unwrap();
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));
        let pool = resources.elastic_kv().create_for_test(7, 3, 256, 4);
        // Five blocks do not fit the 4 MiB floor, so the pool maps a step.
        // Freed again, the whole step is an unused tail.
        let blocks = pool.allocate(5).unwrap();
        pool.free(&blocks);
        let now = Instant::now();
        let (replica_id, candidate) = resources
            .elastic_kv()
            .trim_candidates(7, now)
            .pop()
            .unwrap();
        assert_eq!(
            (
                replica_id,
                candidate.current_block_count,
                candidate.target_block_count
            ),
            (3, 68, 4)
        );

        let trim = |participant_id: &str| ReclaimStep {
            model_id: 7,
            priority_weight: 1,
            level: ReleaseLevel::Kv,
            action: ReclaimAction::TrimKv {
                replica_id,
                participant_id: participant_id.to_string(),
                target_block_count: candidate.target_block_count,
            },
            bytes: candidate.bytes.clone(),
        };
        assert_eq!(
            run_step(
                &trim(&candidate.participant_id),
                &models,
                &resources,
                StopRules::default()
            )
            .await,
            Ok(Some(4))
        );
        assert_eq!(pool.mapped_bytes(), 4 * MIB);
        assert!(resources.elastic_kv().trim_candidates(7, now).is_empty());

        // A name that no pool and no managed deployment knows is refused.
        let unknown = run_step(
            &trim("elastic-kv:gone"),
            &models,
            &resources,
            StopRules::default(),
        )
        .await;
        assert!(unknown.unwrap_err().contains("elastic-kv:gone"));
        // SAFETY: the test backing maps nothing.
        unsafe { pool.release_after_fence() }.unwrap();
    }

    /// The KV pool of a replica a pack host runs is offered to the planner,
    /// and a trim step for it goes back to that host.
    #[tokio::test]
    async fn a_pack_hosts_kv_pool_is_offered_and_trimmed_through_the_host() {
        use crate::runtime::memory::{KvTrimCandidate, MemoryOwner, ReleaseLevel};
        use crate::runtime::model::NoBackendPacks;
        use crate::runtime::resources::ScriptedPackHost;
        use kapsl_core::{ModelInfo, ModelRegistry};
        use kapsl_hal::device::DeviceInfo;
        use kapsl_scheduler::{ReplicaPool, Scheduler};

        let resources = RuntimeResources::new(
            &DeviceInfo {
                cpu_cores: 1,
                // In KiB: 16 GiB.
                total_memory: 16 * 1024 * 1024,
                os_type: "test".to_string(),
                os_release: "test".to_string(),
                has_cuda: false,
                has_metal: false,
                has_rocm: false,
                has_directml: false,
                devices: Vec::new(),
            },
            NoBackendPacks::shared(),
        )
        .unwrap();
        let candidate = KvTrimCandidate {
            participant_id: "adapter:7:0".to_string(),
            current_block_count: 64,
            target_block_count: 16,
            alignment_blocks: 4,
            grew_ago: None,
            bytes: vec![(MemoryDomain::Cuda { device_id: 0 }, 3 * GIB)],
        };
        let host = Arc::new(ScriptedPackHost {
            trim_candidates: vec![(7, 0, candidate.clone()), (8, 0, candidate.clone())],
            ..ScriptedPackHost::default()
        });
        resources.install_pack_host(host.clone()).unwrap();

        let registry = Arc::new(ModelRegistry::new());
        registry.register(ModelInfo::new(
            7,
            "model".to_string(),
            "1".to_string(),
            "safetensors".to_string(),
            "example".to_string(),
            "basic".to_string(),
            "/tmp/model.aimod".to_string(),
        ));
        let models = ModelManager::new(registry);
        let pool: Arc<ReplicaPool<Scheduler>> = Arc::new(ReplicaPool::new());
        models.install_loaded(7, "/tmp/model.aimod".into(), pool, Vec::new());
        let _priority = resources.priority().register(MemoryOwner::new(7, 0), 1);

        let seen = reclaim_models(
            &models,
            &resources,
            &resources.memory().snapshot(),
            Instant::now(),
        );
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].model_id, 7);
        assert_eq!(seen[0].replicas[0].kv_trim, Some(candidate.clone()));

        let step = ReclaimStep {
            model_id: 7,
            priority_weight: 1,
            level: ReleaseLevel::Kv,
            action: ReclaimAction::TrimKv {
                replica_id: 0,
                participant_id: candidate.participant_id.clone(),
                target_block_count: 32,
            },
            bytes: candidate.bytes.clone(),
        };
        assert_eq!(
            run_step(&step, &models, &resources, StopRules::default()).await,
            Ok(Some(32))
        );
        assert_eq!(host.calls(), ["trim adapter:7:0 to 32"]);
    }

    #[test]
    fn a_release_settles_once_most_of_the_planned_bytes_are_gone() {
        // Only the KV lease (30 MiB of a 1.8 GiB unload) has gone.
        assert!(!release_settled(8 * GIB, 8 * GIB - (30 << 20), 1800 << 20));
        assert!(release_settled(8 * GIB, 8 * GIB - (1700 << 20), 1800 << 20));
        assert!(release_settled(8 * GIB, 8 * GIB, 0));
        // Use that rose meanwhile is not a release.
        assert!(!release_settled(8 * GIB, 9 * GIB, GIB));
    }
}
