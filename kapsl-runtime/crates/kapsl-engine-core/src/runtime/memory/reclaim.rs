//! Release levels and the reclaim planner.
//!
//! When memory is short, the planner decides which replicas give it up and
//! how much of each is released. It is pure policy over values the caller
//! gathers (ledger bytes, activity, priority weights, KV pool shapes); model
//! lifecycle code carries the plan out. See
//! `docs/MEMORY_RELEASE_LEVELS_DESIGN.md`.

use crate::runtime::memory::MemoryDomain;
use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::time::Duration;

/// How much of one replica is released, from least to most. Each level frees
/// everything the level before it frees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReleaseLevel {
    /// KV blocks no sequence holds, as many as the need calls for and down
    /// to the pool's floor at most. The replica keeps serving.
    Kv,
    /// All GPU memory of the replica; weights kept in host RAM. No backend
    /// supports it yet.
    #[allow(dead_code)]
    Offload,
    /// Same as `Offload` without the host copy. No backend supports it yet.
    #[allow(dead_code)]
    Discard,
    /// The whole replica stops; the model stays registered.
    Unload,
    /// The runtime's pool on a GPU, returned once every owner there is
    /// unloaded. Never chosen; it follows from `Unload`.
    #[allow(dead_code)]
    Device,
}

impl ReleaseLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Kv => "kv",
            Self::Offload => "offload",
            Self::Discard => "discard",
            Self::Unload => "unload",
            Self::Device => "device",
        }
    }
}

impl fmt::Display for ReleaseLevel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Why memory is being reclaimed. It decides which models may give it up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReclaimTrigger {
    /// A model's load or replica was refused for memory.
    Demand { model_id: u32, priority_weight: u32 },
    /// A model that starts with the runtime was refused for memory. It may
    /// take the KV memory a `Demand` may, and it stops no model: the
    /// operator asked for every model that starts with the runtime.
    StartupLoad { model_id: u32, priority_weight: u32 },
    /// A model's KV pool could not grow for lack of room. It may take what a
    /// `Demand` may, except KV from a pool of its own weight that grew a
    /// moment ago (see [`ReclaimPolicy::kv_growth_guard`]).
    KvGrowth { model_id: u32, priority_weight: u32 },
    /// The GPU is above the high watermark, or a process outside Kapsl is
    /// squeezing it. `after_load` is the model loaded a moment before, which
    /// pressure is put down to: then pressure takes only what that model's
    /// load could have taken, and the last model it stops is that one.
    Pressure { after_load: Option<PressureCause> },
}

impl ReclaimTrigger {
    /// What a model this trigger stops was stopped for.
    fn stopped_for(self) -> StoppedFor {
        match self {
            Self::Demand { model_id, .. }
            | Self::StartupLoad { model_id, .. }
            | Self::KvGrowth { model_id, .. } => StoppedFor::Model(model_id),
            Self::Pressure { .. } => StoppedFor::Pressure,
        }
    }
}

/// The load that pressure is put down to: the newest, finished a moment
/// before the device went over the high watermark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PressureCause {
    pub(crate) model_id: u32,
    pub(crate) priority_weight: u32,
}

/// What a model was stopped to make room for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoppedFor {
    /// The load, a replica or the KV growth of this model.
    Model(u32),
    /// Memory pressure on its device.
    Pressure,
}

/// Operator settings the planner applies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReclaimPolicy {
    /// A model with the requester's own weight may be unloaded for a demand
    /// once it has been idle this long. `None`: only lower weights may be.
    pub(crate) equal_weight_idle_floor: Option<Duration>,
    /// Whether pressure may unload models, not only trim KV.
    pub(crate) pressure_may_unload: bool,
    /// Idle time after which a model is half as likely to be needed soon.
    pub(crate) reuse_half_life: Duration,
    /// How long a KV pool that grew is left alone by the KV growth of
    /// another model of the same weight.
    pub(crate) kv_growth_guard: Duration,
    /// Whether the load of a model may drain and stop a model of a lower
    /// weight that is serving requests.
    pub(crate) drain_busy: bool,
}

impl ReclaimPolicy {
    /// How long a model must have served no request before pressure may
    /// unload it: the idle floor, none when the floor is turned off. A
    /// model between two requests is not idle.
    fn pressure_idle_floor(&self) -> Duration {
        self.equal_weight_idle_floor.unwrap_or(Duration::ZERO)
    }
}

impl Default for ReclaimPolicy {
    fn default() -> Self {
        Self {
            equal_weight_idle_floor: Some(DEFAULT_RECLAIM_IDLE_FLOOR),
            pressure_may_unload: false,
            reuse_half_life: DEFAULT_REUSE_HALF_LIFE,
            kv_growth_guard: DEFAULT_KV_GROWTH_GUARD,
            drain_busy: false,
        }
    }
}

/// Default for `--reclaim-idle-floor-seconds`.
pub const DEFAULT_RECLAIM_IDLE_FLOOR: Duration = Duration::from_secs(300);
/// Default for `--preempt-grace-seconds`: how long the requests of a model
/// that is stopped for a higher weight may still run.
pub const DEFAULT_PREEMPT_GRACE: Duration = Duration::from_secs(30);
/// Default idle half-life of the chance that a model is needed again.
pub(crate) const DEFAULT_REUSE_HALF_LIFE: Duration = Duration::from_secs(300);
/// Reload time assumed for a model whose load was never measured, when no
/// load on this host was measured either.
pub(crate) const DEFAULT_RELOAD_ESTIMATE: Duration = Duration::from_secs(30);
/// Default time a KV pool keeps what it grew to against the KV growth of an
/// equal-weight model. Two busy models of one weight each hold no sequence
/// for an instant between requests; without this they trim each other in
/// those instants and the same blocks change hands every few seconds.
pub(crate) const DEFAULT_KV_GROWTH_GUARD: Duration = Duration::from_secs(30);

/// A managed replica's KV pool could not grow because the GPU had no room.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvGrowthDemand {
    pub model_id: u32,
    /// Bytes the refused growth needed, per domain.
    pub bytes: Vec<(MemoryDomain, usize)>,
}

/// A KV pool that can be trimmed now: the participant holds no sequence, so
/// every block above the floor is free. The planner takes as much of that
/// range as the need calls for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvTrimCandidate {
    pub participant_id: String,
    pub current_block_count: u64,
    /// The lowest block count the pool may be trimmed to.
    pub target_block_count: u64,
    /// A trim target must be a multiple of this.
    pub alignment_blocks: u64,
    /// Time since the pool last grew; `None` when it has not grown.
    pub grew_ago: Option<Duration>,
    /// Bytes a trim to `target_block_count` releases, per domain.
    pub bytes: Vec<(MemoryDomain, usize)>,
}

/// One replica as the planner sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReclaimReplica {
    pub replica_id: u32,
    /// Registry ID of the replica (the model ID for the primary).
    pub unique_id: u32,
    /// Everything the replica holds per domain, its KV pool included. This
    /// is what unloading it frees.
    pub bytes: Vec<(MemoryDomain, usize)>,
    pub kv_trim: Option<KvTrimCandidate>,
}

/// One loaded model as the planner sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReclaimModel {
    pub model_id: u32,
    pub priority_weight: u32,
    /// Time since its last request; `None` while a request is in flight.
    pub idle_for: Option<Duration>,
    /// Requests are waiting in its queue.
    pub queued: bool,
    /// Expected time to load it again.
    pub reload: Duration,
    pub replicas: Vec<ReclaimReplica>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ReclaimAction {
    TrimKv {
        replica_id: u32,
        participant_id: String,
        target_block_count: u64,
    },
    RemoveReplica {
        replica_id: u32,
        unique_id: u32,
    },
    /// Stop the primary and every replica still running. The model is
    /// loaded again once the memory is free.
    StopModel {
        stopped_for: StoppedFor,
    },
    /// The same for a model that is serving: close it to new requests, give
    /// the running ones the grace period, cancel what is left, then stop it.
    /// `for_model` is the model whose load takes the room.
    DrainModel {
        for_model: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReclaimStep {
    pub(crate) model_id: u32,
    pub(crate) priority_weight: u32,
    pub(crate) level: ReleaseLevel,
    pub(crate) action: ReclaimAction,
    /// Bytes this step is expected to free per domain, beyond earlier steps.
    pub(crate) bytes: Vec<(MemoryDomain, usize)>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ReclaimPlan {
    pub(crate) steps: Vec<ReclaimStep>,
    /// Need the steps do not cover, per domain. Empty when they cover it.
    pub(crate) shortfall: Vec<(MemoryDomain, usize)>,
}

impl ReclaimPlan {
    pub(crate) fn covers_need(&self) -> bool {
        self.shortfall.is_empty()
    }
}

/// Host, pinned host, and mapped host memory come out of one budget.
pub(crate) fn domains_share_capacity(left: &MemoryDomain, right: &MemoryDomain) -> bool {
    let host = |domain: &MemoryDomain| {
        matches!(
            domain,
            MemoryDomain::Host | MemoryDomain::HostPinned { .. } | MemoryDomain::HostMapped { .. }
        )
    };
    (host(left) && host(right)) || left == right
}

/// Add `bytes` to the entry for `domain`.
pub(crate) fn add_domain_bytes(
    totals: &mut Vec<(MemoryDomain, usize)>,
    domain: &MemoryDomain,
    bytes: usize,
) {
    if bytes == 0 {
        return;
    }
    match totals.iter_mut().find(|(candidate, _)| candidate == domain) {
        Some((_, total)) => *total = total.saturating_add(bytes),
        None => totals.push((domain.clone(), bytes)),
    }
}

/// `left` minus `right`, per domain, never below zero.
fn subtract_domain_bytes(
    left: &[(MemoryDomain, usize)],
    right: &[(MemoryDomain, usize)],
) -> Vec<(MemoryDomain, usize)> {
    left.iter()
        .map(|(domain, bytes)| {
            let taken = right
                .iter()
                .filter(|(candidate, _)| candidate == domain)
                .map(|(_, bytes)| *bytes)
                .fold(0usize, usize::saturating_add);
            (domain.clone(), bytes.saturating_sub(taken))
        })
        .filter(|(_, bytes)| *bytes > 0)
        .collect()
}

/// How many of `freed` bytes count against the remaining need.
fn useful_bytes(freed: &[(MemoryDomain, usize)], need: &[(MemoryDomain, usize)]) -> usize {
    freed
        .iter()
        .map(|(domain, bytes)| {
            let wanted = need
                .iter()
                .filter(|(needed, _)| domains_share_capacity(domain, needed))
                .map(|(_, bytes)| *bytes)
                .fold(0usize, usize::saturating_add);
            (*bytes).min(wanted)
        })
        .fold(0usize, usize::saturating_add)
}

/// Count `freed` against `need`, dropping entries that reach zero.
fn cover_need(need: &mut Vec<(MemoryDomain, usize)>, freed: &[(MemoryDomain, usize)]) {
    for (domain, bytes) in freed {
        let mut left = *bytes;
        for (needed, remaining) in need.iter_mut() {
            if left == 0 {
                break;
            }
            if domains_share_capacity(domain, needed) {
                let taken = left.min(*remaining);
                *remaining -= taken;
                left -= taken;
            }
        }
    }
    need.retain(|(_, remaining)| *remaining > 0);
}

fn may_trim(model: &ReclaimModel, trigger: ReclaimTrigger) -> bool {
    match trigger {
        ReclaimTrigger::Demand {
            model_id,
            priority_weight,
        }
        | ReclaimTrigger::StartupLoad {
            model_id,
            priority_weight,
        }
        | ReclaimTrigger::KvGrowth {
            model_id,
            priority_weight,
        } => model.model_id != model_id && model.priority_weight <= priority_weight,
        // After a load, pressure takes only from what that load could have:
        // its own slack and that of weights not above it.
        ReclaimTrigger::Pressure { after_load } => {
            after_load.is_none_or(|cause| model.priority_weight <= cause.priority_weight)
        }
    }
}

/// Whether this pool grew too recently for `trigger` to take KV from it.
/// Only the KV growth of a model of the same weight is held back. A higher
/// weight, a model load, and pressure take the slack as before.
fn held_after_growth(
    model: &ReclaimModel,
    trim: &KvTrimCandidate,
    trigger: ReclaimTrigger,
    policy: &ReclaimPolicy,
) -> bool {
    matches!(
        trigger,
        ReclaimTrigger::KvGrowth { priority_weight, .. }
            if model.priority_weight == priority_weight
    ) && trim
        .grew_ago
        .is_some_and(|ago| ago < policy.kv_growth_guard)
}

/// The part of a trim offer that covers what is still needed: the block
/// count to trim to, and the bytes that releases per domain. It is the whole
/// offer when the need is larger.
///
/// The target is rounded down to the pool's alignment, so the trim releases
/// at least the need. The coordinator may round it down further, to the end
/// of a mapped segment.
fn trim_for_need(
    trim: &KvTrimCandidate,
    need: &[(MemoryDomain, usize)],
) -> (u64, Vec<(MemoryDomain, usize)>) {
    let offered_blocks = trim
        .current_block_count
        .saturating_sub(trim.target_block_count);
    if offered_blocks == 0 {
        return (trim.target_block_count, trim.bytes.clone());
    }
    // Every device of the pool shrinks by the same block count, so the
    // device that needs the most blocks decides.
    let needed_blocks = trim
        .bytes
        .iter()
        .filter(|(_, offered_bytes)| *offered_bytes > 0)
        .map(|(domain, offered_bytes)| {
            let wanted = need
                .iter()
                .filter(|(needed, _)| domains_share_capacity(domain, needed))
                .map(|(_, bytes)| *bytes)
                .fold(0usize, usize::saturating_add)
                .min(*offered_bytes);
            (wanted as u128 * u128::from(offered_blocks)).div_ceil(*offered_bytes as u128)
        })
        .max()
        .and_then(|blocks| u64::try_from(blocks).ok())
        .map_or(offered_blocks, |blocks| blocks.min(offered_blocks));
    let alignment = trim.alignment_blocks.max(1);
    let target = ((trim.current_block_count - needed_blocks) / alignment * alignment)
        .max(trim.target_block_count);
    let released_blocks = trim.current_block_count - target;
    let bytes = trim
        .bytes
        .iter()
        .map(|(domain, offered_bytes)| {
            let released =
                *offered_bytes as u128 * u128::from(released_blocks) / u128::from(offered_blocks);
            (
                domain.clone(),
                usize::try_from(released).unwrap_or(*offered_bytes),
            )
        })
        .filter(|(_, bytes)| *bytes > 0)
        .collect();
    (target, bytes)
}

fn may_unload(model: &ReclaimModel, trigger: ReclaimTrigger, policy: &ReclaimPolicy) -> bool {
    let Some(idle_for) = model.idle_for else {
        return false;
    };
    if model.queued {
        return false;
    }
    match trigger {
        ReclaimTrigger::Demand {
            model_id,
            priority_weight,
        }
        | ReclaimTrigger::KvGrowth {
            model_id,
            priority_weight,
        } => {
            model.model_id != model_id
                && (model.priority_weight < priority_weight
                    || (model.priority_weight == priority_weight
                        && policy
                            .equal_weight_idle_floor
                            .is_some_and(|floor| idle_for >= floor)))
        }
        ReclaimTrigger::StartupLoad { .. } => false,
        // Pressure unloads only a model that has served nothing for the idle
        // floor, and after a load never one of a higher weight than the
        // model loaded. That model itself is offered last, see
        // [`plan_reclaim`].
        ReclaimTrigger::Pressure { after_load } => {
            policy.pressure_may_unload
                && idle_for >= policy.pressure_idle_floor()
                && after_load.is_none_or(|cause| {
                    model.model_id != cause.model_id
                        && model.priority_weight <= cause.priority_weight
                })
        }
    }
}

/// The model whose load may drain `model` and stop it while it serves
/// requests. Only a refused load of a higher weight may; the growth of a KV
/// pool, pressure, and a model that starts with the runtime never do.
fn may_drain(model: &ReclaimModel, trigger: ReclaimTrigger, policy: &ReclaimPolicy) -> Option<u32> {
    let busy = model.idle_for.is_none() || model.queued;
    match trigger {
        ReclaimTrigger::Demand {
            model_id,
            priority_weight,
        } if policy.drain_busy
            && busy
            && model.model_id != model_id
            && model.priority_weight < priority_weight =>
        {
            Some(model_id)
        }
        _ => None,
    }
}

/// Expected delay for users if this model is unloaded: the chance it is
/// needed soon times how long it takes to load again.
fn expected_reload_cost(model: &ReclaimModel, policy: &ReclaimPolicy) -> f64 {
    let idle = model.idle_for.unwrap_or_default().as_secs_f64();
    let half_life = policy.reuse_half_life.as_secs_f64().max(1.0);
    0.5f64.powf(idle / half_life) * model.reload.as_secs_f64()
}

/// Choose what to release to free `need` bytes per domain.
///
/// Order, lowest first:
/// 1. KV slack (L1) from every model the trigger may trim; it costs no
///    service, so it goes before anything is stopped. A pool gives only the
///    blocks the need calls for, the pool with the most to give first.
/// 2. Unloads (L4) of idle models, by priority weight from lowest to
///    highest. Priority is a hard order: a higher weight is reached only
///    after every lower-weight option has been taken.
/// 3. Within one weight, by expected reload cost per useful byte.
/// 4. For pressure that follows a load: the model just loaded, when it
///    serves nothing. Its load pushed the device over, so it goes before
///    any model of a higher weight, and only after the models of its own
///    weight or lower that have been idle for the floor.
/// 5. For a refused load, and when the policy allows it: models of a lower
///    weight that are serving, drained and then stopped, in the same order.
///    An idle model the drains made unnecessary stays loaded.
///
/// Within one model, extra replicas go before the primary, highest replica
/// ID first. The returned plan holds steps even when they fall short; the
/// caller decides whether to run a partial plan.
pub(crate) fn plan_reclaim(
    models: &[ReclaimModel],
    need: &[(MemoryDomain, usize)],
    trigger: ReclaimTrigger,
    policy: &ReclaimPolicy,
) -> ReclaimPlan {
    let mut remaining = need
        .iter()
        .filter(|(_, bytes)| *bytes > 0)
        .cloned()
        .collect::<Vec<_>>();
    let mut steps = Vec::new();
    // KV bytes already counted per (model, replica), so a later unload of
    // the same replica counts only what is left.
    let mut trimmed = CountedBytes::new();

    let mut trims = models
        .iter()
        .filter(|model| may_trim(model, trigger))
        .flat_map(|model| {
            model.replicas.iter().filter_map(move |replica| {
                replica
                    .kv_trim
                    .as_ref()
                    .filter(|trim| !held_after_growth(model, trim, trigger, policy))
                    .map(|trim| (model, replica.replica_id, trim))
            })
        })
        .collect::<Vec<_>>();
    trims.sort_by_key(|(model, replica_id, trim)| {
        (
            Reverse(useful_bytes(&trim.bytes, &remaining)),
            model.model_id,
            *replica_id,
        )
    });
    for (model, replica_id, trim) in trims {
        if remaining.is_empty() {
            break;
        }
        if useful_bytes(&trim.bytes, &remaining) == 0 {
            continue;
        }
        let (target_block_count, bytes) = trim_for_need(trim, &remaining);
        cover_need(&mut remaining, &bytes);
        trimmed.insert((model.model_id, replica_id), bytes.clone());
        steps.push(ReclaimStep {
            model_id: model.model_id,
            priority_weight: model.priority_weight,
            level: ReleaseLevel::Kv,
            action: ReclaimAction::TrimKv {
                replica_id,
                participant_id: trim.participant_id.clone(),
                target_block_count,
            },
            bytes,
        });
    }

    // Each model offers its extra replicas, highest ID first, then itself.
    let stopped_for = trigger.stopped_for();
    let idle = models
        .iter()
        .filter(|model| may_unload(model, trigger, policy))
        .map(|model| {
            let mut replicas = model
                .replicas
                .iter()
                .filter(|replica| replica.replica_id != 0)
                .collect::<Vec<_>>();
            replicas.sort_by_key(|replica| Reverse(replica.replica_id));
            UnloadQueue {
                model,
                replicas: VecDeque::from(replicas),
                whole: ReclaimAction::StopModel { stopped_for },
                done: false,
            }
        })
        .collect::<Vec<_>>();
    take_unloads(idle, &mut remaining, &mut trimmed, &mut steps, policy);

    if let ReclaimTrigger::Pressure {
        after_load: Some(cause),
    } = trigger
    {
        if policy.pressure_may_unload && !remaining.is_empty() {
            let newest = models
                .iter()
                .filter(|model| {
                    model.model_id == cause.model_id && model.idle_for.is_some() && !model.queued
                })
                .map(|model| UnloadQueue {
                    model,
                    replicas: VecDeque::new(),
                    whole: ReclaimAction::StopModel { stopped_for },
                    done: false,
                })
                .collect::<Vec<_>>();
            take_unloads(newest, &mut remaining, &mut trimmed, &mut steps, policy);
        }
    }

    // Models that are serving come last, and only as a whole: requests are
    // counted per model, so one replica cannot be drained by itself.
    if !remaining.is_empty() {
        let busy = models
            .iter()
            .filter_map(|model| {
                may_drain(model, trigger, policy).map(|for_model| UnloadQueue {
                    model,
                    replicas: VecDeque::new(),
                    whole: ReclaimAction::DrainModel { for_model },
                    done: false,
                })
            })
            .collect::<Vec<_>>();
        let drains_from = steps.len();
        take_unloads(busy, &mut remaining, &mut trimmed, &mut steps, policy);
        if remaining.is_empty() && steps.len() > drains_from {
            spare_idle_models(&mut steps, need);
        }
    }

    ReclaimPlan {
        steps,
        shortfall: remaining,
    }
}

/// One model in a tier of unloads: its extra replicas, offered one at a
/// time, and then the model as a whole.
struct UnloadQueue<'a> {
    model: &'a ReclaimModel,
    /// Extra replicas not yet taken, the next one in front.
    replicas: VecDeque<&'a ReclaimReplica>,
    /// The action that takes the whole model.
    whole: ReclaimAction,
    /// The model was taken, or it has nothing useful left to give.
    done: bool,
}

/// Bytes a plan already counts per (model, replica), so a later step for the
/// same replica counts only what is left.
type CountedBytes = HashMap<(u32, u32), Vec<(MemoryDomain, usize)>>;

/// What unloading `replica` frees beyond the bytes already counted for it.
fn unload_bytes(
    model: &ReclaimModel,
    replica: &ReclaimReplica,
    counted: &CountedBytes,
) -> Vec<(MemoryDomain, usize)> {
    counted
        .get(&(model.model_id, replica.replica_id))
        .map_or_else(
            || replica.bytes.clone(),
            |already| subtract_domain_bytes(&replica.bytes, already),
        )
}

/// Take unloads from `queues`, the best by [`UnloadOption::cmp_rank`] each
/// time, until the need is covered or nothing useful is left.
fn take_unloads(
    mut queues: Vec<UnloadQueue<'_>>,
    remaining: &mut Vec<(MemoryDomain, usize)>,
    counted: &mut CountedBytes,
    steps: &mut Vec<ReclaimStep>,
    policy: &ReclaimPolicy,
) {
    while !remaining.is_empty() {
        let mut best: Option<UnloadOption<'_>> = None;
        for (index, queue) in queues.iter_mut().enumerate() {
            if queue.done {
                continue;
            }
            let model = queue.model;
            // Skip extra replicas that free nothing useful; they keep running.
            while queue
                .replicas
                .front()
                .is_some_and(|replica| useful_bytes(&replica.bytes, &remaining[..]) == 0)
            {
                queue.replicas.pop_front();
            }
            let (bytes, action) = match queue.replicas.front() {
                Some(replica) => (
                    unload_bytes(model, replica, counted),
                    ReclaimAction::RemoveReplica {
                        replica_id: replica.replica_id,
                        unique_id: replica.unique_id,
                    },
                ),
                None => {
                    // Taking the model takes every replica not yet taken.
                    let mut bytes = Vec::new();
                    for replica in &model.replicas {
                        for (domain, held) in unload_bytes(model, replica, counted) {
                            add_domain_bytes(&mut bytes, &domain, held);
                        }
                    }
                    (bytes, queue.whole.clone())
                }
            };
            let useful = useful_bytes(&bytes, &remaining[..]);
            if useful == 0 {
                if queue.replicas.is_empty() {
                    queue.done = true;
                }
                continue;
            }
            let option = UnloadOption {
                index,
                model,
                cost_per_byte: expected_reload_cost(model, policy) / useful as f64,
                useful,
                bytes,
                action,
            };
            if best
                .as_ref()
                .is_none_or(|current| option.cmp_rank(current) == CmpOrdering::Less)
            {
                best = Some(option);
            }
        }
        let Some(UnloadOption {
            index,
            model,
            bytes,
            action,
            ..
        }) = best
        else {
            break;
        };
        let queue = &mut queues[index];
        match &action {
            ReclaimAction::RemoveReplica { replica_id, .. } => {
                queue.replicas.pop_front();
                // Counted now, so taking the model later does not count this
                // replica twice.
                counted.insert((model.model_id, *replica_id), bytes.clone());
            }
            _ => queue.done = true,
        }
        cover_need(remaining, &bytes);
        steps.push(ReclaimStep {
            model_id: model.model_id,
            priority_weight: model.priority_weight,
            level: ReleaseLevel::Unload,
            action,
            bytes,
        });
    }
}

/// Whether a step unloads a model, or one of its replicas, that is idle.
fn unloads_idle(step: &ReclaimStep) -> bool {
    matches!(
        step.action,
        ReclaimAction::RemoveReplica { .. } | ReclaimAction::StopModel { .. }
    )
}

/// Drop the unloads of idle models that the drains made unnecessary.
///
/// Idle models are taken first, because stopping one fails no request. When
/// they do not cover the need, a busy model is drained too, and what it
/// frees may be enough for some of the idle models to stay loaded. The one
/// taken last is the most costly to reload, so it is the first to stay.
fn spare_idle_models(steps: &mut Vec<ReclaimStep>, need: &[(MemoryDomain, usize)]) {
    let mut taken = Vec::new();
    for step in steps.iter().rev().filter(|step| unloads_idle(step)) {
        if !taken.contains(&step.model_id) {
            taken.push(step.model_id);
        }
    }
    for model_id in taken {
        let unloads_it = |step: &ReclaimStep| step.model_id == model_id && unloads_idle(step);
        let mut left = need.to_vec();
        for step in steps.iter().filter(|step| !unloads_it(step)) {
            cover_need(&mut left, &step.bytes);
        }
        if left.is_empty() {
            steps.retain(|step| !unloads_it(step));
        }
    }
}

/// The next unload one model offers, while the planner compares models.
struct UnloadOption<'a> {
    /// Position of the model in the planner's queue list.
    index: usize,
    model: &'a ReclaimModel,
    cost_per_byte: f64,
    useful: usize,
    bytes: Vec<(MemoryDomain, usize)>,
    action: ReclaimAction,
}

impl UnloadOption<'_> {
    /// Weight first, then expected cost per useful byte, then more useful
    /// bytes, then longer idle, then lower model ID.
    fn cmp_rank(&self, other: &Self) -> CmpOrdering {
        self.model
            .priority_weight
            .cmp(&other.model.priority_weight)
            .then_with(|| self.cost_per_byte.total_cmp(&other.cost_per_byte))
            .then_with(|| other.useful.cmp(&self.useful))
            .then_with(|| other.model.idle_for.cmp(&self.model.idle_for))
            .then_with(|| self.model.model_id.cmp(&other.model.model_id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;
    const CUDA0: MemoryDomain = MemoryDomain::Cuda { device_id: 0 };
    const CUDA1: MemoryDomain = MemoryDomain::Cuda { device_id: 1 };

    fn secs(seconds: u64) -> Duration {
        Duration::from_secs(seconds)
    }

    fn replica(replica_id: u32, gib: usize) -> ReclaimReplica {
        ReclaimReplica {
            replica_id,
            unique_id: if replica_id == 0 {
                0
            } else {
                1000 + replica_id
            },
            bytes: vec![(CUDA0, gib * GIB)],
            kv_trim: None,
        }
    }

    fn model(model_id: u32, priority_weight: u32, idle: Option<u64>, gib: usize) -> ReclaimModel {
        ReclaimModel {
            model_id,
            priority_weight,
            idle_for: idle.map(secs),
            queued: false,
            reload: secs(30),
            replicas: vec![ReclaimReplica {
                unique_id: model_id,
                ..replica(0, gib)
            }],
        }
    }

    fn with_trim(mut model: ReclaimModel, gib: usize) -> ReclaimModel {
        model.replicas[0].kv_trim = Some(KvTrimCandidate {
            participant_id: format!("kapsl-m-{}-0", model.model_id),
            current_block_count: 100,
            target_block_count: 10,
            alignment_blocks: 1,
            grew_ago: None,
            bytes: vec![(CUDA0, gib * GIB)],
        });
        model
    }

    /// Bytes of one 16-token KV block of the 1.5B models in issue #326.
    const BLOCK: usize = 458_752;

    /// A pool like the ones in issue #326: 4,384 blocks mapped, a floor of
    /// 288, 32-block alignment.
    fn with_pool(mut model: ReclaimModel, grew_ago: Option<u64>) -> ReclaimModel {
        model.replicas[0].kv_trim = Some(KvTrimCandidate {
            participant_id: format!("kapsl-m-{}-0", model.model_id),
            current_block_count: 4_384,
            target_block_count: 288,
            alignment_blocks: 32,
            grew_ago: grew_ago.map(secs),
            bytes: vec![(CUDA0, 4_096 * BLOCK)],
        });
        model
    }

    fn kv_growth(model_id: u32, priority_weight: u32) -> ReclaimTrigger {
        ReclaimTrigger::KvGrowth {
            model_id,
            priority_weight,
        }
    }

    fn trim_targets(plan: &ReclaimPlan) -> Vec<(u32, u64)> {
        plan.steps
            .iter()
            .filter_map(|step| match &step.action {
                ReclaimAction::TrimKv {
                    target_block_count, ..
                } => Some((step.model_id, *target_block_count)),
                _ => None,
            })
            .collect()
    }

    /// Pressure that no recent load explains.
    const PRESSURE: ReclaimTrigger = ReclaimTrigger::Pressure { after_load: None };

    /// Pressure that follows the load of `model_id`.
    fn after_load(model_id: u32, priority_weight: u32) -> ReclaimTrigger {
        ReclaimTrigger::Pressure {
            after_load: Some(PressureCause {
                model_id,
                priority_weight,
            }),
        }
    }

    fn demand(model_id: u32, priority_weight: u32) -> ReclaimTrigger {
        ReclaimTrigger::Demand {
            model_id,
            priority_weight,
        }
    }

    fn need(gib: usize) -> Vec<(MemoryDomain, usize)> {
        vec![(CUDA0, gib * GIB)]
    }

    fn actions(plan: &ReclaimPlan) -> Vec<(u32, ReleaseLevel)> {
        plan.steps
            .iter()
            .map(|step| (step.model_id, step.level))
            .collect()
    }

    #[test]
    fn kv_slack_goes_before_any_unload() {
        let models = [
            model(1, 1, Some(3600), 10),
            with_trim(model(2, 1, Some(10), 8), 4),
        ];
        let plan = plan_reclaim(&models, &need(3), demand(9, 5), &ReclaimPolicy::default());
        assert!(plan.covers_need());
        assert_eq!(actions(&plan), [(2, ReleaseLevel::Kv)]);
    }

    #[test]
    fn a_startup_load_takes_kv_slack_and_stops_no_model() {
        let startup = ReclaimTrigger::StartupLoad {
            model_id: 9,
            priority_weight: 5,
        };
        let models = [
            model(1, 1, Some(3600), 10),
            with_trim(model(2, 1, Some(10), 8), 4),
        ];
        let plan = plan_reclaim(&models, &need(3), startup, &ReclaimPolicy::default());
        assert!(plan.covers_need());
        assert_eq!(actions(&plan), [(2, ReleaseLevel::Kv)]);

        // Past the slack a demand unloads the idle lower-weight model. A
        // startup load leaves it and stays short.
        let plan = plan_reclaim(&models, &need(6), startup, &ReclaimPolicy::default());
        assert_eq!(actions(&plan), [(2, ReleaseLevel::Kv)]);
        assert_eq!(plan.shortfall, need(2));
        let plan = plan_reclaim(&models, &need(6), demand(9, 5), &ReclaimPolicy::default());
        assert!(plan.covers_need());
        assert!(actions(&plan).contains(&(1, ReleaseLevel::Unload)));

        // Like a demand, it takes nothing from a higher weight.
        let heavier = [with_trim(model(1, 7, Some(7200), 8), 4)];
        let plan = plan_reclaim(&heavier, &need(2), startup, &ReclaimPolicy::default());
        assert!(plan.steps.is_empty());
    }

    #[test]
    fn a_lower_weight_is_unloaded_before_a_higher_one_however_long_idle() {
        let models = [model(1, 5, Some(7200), 8), model(2, 1, Some(60), 8)];
        let plan = plan_reclaim(&models, &need(4), demand(9, 10), &ReclaimPolicy::default());
        assert_eq!(actions(&plan), [(2, ReleaseLevel::Unload)]);

        // Pressure too, with the idle floor off so both may go.
        let pressure = ReclaimPolicy {
            pressure_may_unload: true,
            equal_weight_idle_floor: None,
            ..ReclaimPolicy::default()
        };
        let plan = plan_reclaim(&models, &need(4), PRESSURE, &pressure);
        assert_eq!(actions(&plan), [(2, ReleaseLevel::Unload)]);
        // Both, lowest weight first, when one is not enough.
        let plan = plan_reclaim(&models, &need(12), PRESSURE, &pressure);
        assert_eq!(
            actions(&plan),
            [(2, ReleaseLevel::Unload), (1, ReleaseLevel::Unload)]
        );
    }

    #[test]
    fn a_demand_never_takes_from_a_higher_weight_or_from_its_own_model() {
        let models = [
            with_trim(model(1, 7, Some(7200), 8), 4),
            with_trim(model(9, 1, Some(7200), 8), 4),
        ];
        let plan = plan_reclaim(&models, &need(2), demand(9, 1), &ReclaimPolicy::default());
        assert!(plan.steps.is_empty());
        assert_eq!(plan.shortfall, need(2));
    }

    #[test]
    fn an_equal_weight_is_unloaded_only_after_the_idle_floor() {
        let policy = ReclaimPolicy::default();
        let recent = [model(1, 1, Some(100), 8)];
        assert!(plan_reclaim(&recent, &need(4), demand(9, 1), &policy)
            .steps
            .is_empty());
        let idle = [model(1, 1, Some(400), 8)];
        assert_eq!(
            actions(&plan_reclaim(&idle, &need(4), demand(9, 1), &policy)),
            [(1, ReleaseLevel::Unload)]
        );
        let lower_only = ReclaimPolicy {
            equal_weight_idle_floor: None,
            ..policy
        };
        assert!(plan_reclaim(&idle, &need(4), demand(9, 1), &lower_only)
            .steps
            .is_empty());
    }

    #[test]
    fn a_busy_or_queued_model_offers_only_its_kv_slack() {
        let busy = with_trim(model(1, 1, None, 8), 2);
        let queued = ReclaimModel {
            queued: true,
            ..with_trim(model(2, 1, Some(7200), 8), 2)
        };
        let plan = plan_reclaim(
            &[busy, queued],
            &need(6),
            demand(9, 5),
            &ReclaimPolicy::default(),
        );
        assert_eq!(
            actions(&plan),
            [(1, ReleaseLevel::Kv), (2, ReleaseLevel::Kv)]
        );
        assert_eq!(plan.shortfall, need(2));
        assert!(!plan.covers_need());
    }

    fn draining() -> ReclaimPolicy {
        ReclaimPolicy {
            drain_busy: true,
            ..ReclaimPolicy::default()
        }
    }

    fn drains(plan: &ReclaimPlan) -> Vec<(u32, u32)> {
        plan.steps
            .iter()
            .filter_map(|step| match step.action {
                ReclaimAction::DrainModel { for_model } => Some((step.model_id, for_model)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_busy_lower_weight_model_is_drained_after_everything_idle() {
        let models = [model(1, 1, Some(60), 4), with_trim(model(2, 1, None, 8), 2)];
        let plan = plan_reclaim(&models, &need(9), demand(9, 5), &draining());
        assert!(plan.covers_need());
        assert_eq!(
            actions(&plan),
            [
                (2, ReleaseLevel::Kv),
                (1, ReleaseLevel::Unload),
                (2, ReleaseLevel::Unload)
            ]
        );
        assert_eq!(drains(&plan), [(2, 9)]);
        // The drain counts what the trim left.
        assert_eq!(plan.steps[2].bytes, need(6));

        // Turned off, the busy model keeps everything but its KV slack.
        let plan = plan_reclaim(&models, &need(9), demand(9, 5), &ReclaimPolicy::default());
        assert!(drains(&plan).is_empty());
        assert_eq!(plan.shortfall, need(3));
    }

    #[test]
    fn only_the_load_of_a_higher_weight_drains_a_busy_model() {
        let busy = [model(1, 5, None, 8)];
        let queued = [ReclaimModel {
            queued: true,
            ..model(1, 1, Some(7200), 8)
        }];
        // The same weight never drains, however the other model is doing.
        let plan = plan_reclaim(&busy, &need(4), demand(9, 5), &draining());
        assert!(plan.steps.is_empty());
        // Nor does the model that asks drain itself.
        let plan = plan_reclaim(&busy, &need(4), demand(1, 9), &draining());
        assert!(plan.steps.is_empty());
        // A higher weight does, and a model with requests queued is busy.
        let plan = plan_reclaim(&busy, &need(4), demand(9, 6), &draining());
        assert_eq!(drains(&plan), [(1, 9)]);
        let plan = plan_reclaim(&queued, &need(4), demand(9, 6), &draining());
        assert_eq!(drains(&plan), [(1, 9)]);

        // KV growth, pressure, and a model that starts with the runtime
        // leave a busy model alone.
        let pressure = ReclaimPolicy {
            pressure_may_unload: true,
            ..draining()
        };
        let startup = ReclaimTrigger::StartupLoad {
            model_id: 9,
            priority_weight: 9,
        };
        for (trigger, policy) in [
            (kv_growth(9, 9), draining()),
            (PRESSURE, pressure.clone()),
            (after_load(9, 9), pressure),
            (startup, draining()),
        ] {
            let plan = plan_reclaim(&busy, &need(4), trigger, &policy);
            assert!(plan.steps.is_empty(), "{trigger:?}");
            assert_eq!(plan.shortfall, need(4));
        }
    }

    #[test]
    fn busy_models_are_drained_lowest_weight_first_and_whole() {
        let mut two_replicas = model(1, 2, None, 6);
        two_replicas.replicas.push(replica(1, 6));
        let models = [two_replicas, model(2, 1, None, 4)];

        let plan = plan_reclaim(&models, &need(3), demand(9, 5), &draining());
        assert!(plan.covers_need());
        assert_eq!(drains(&plan), [(2, 9)]);

        // The next weight goes as one model, its extra replica with it.
        let plan = plan_reclaim(&models, &need(10), demand(9, 5), &draining());
        assert!(plan.covers_need());
        assert_eq!(drains(&plan), [(2, 9), (1, 9)]);
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[1].bytes, need(12));

        // Short of the need, the plan says so and the caller runs none of it.
        let plan = plan_reclaim(&models, &need(20), demand(9, 5), &draining());
        assert_eq!(plan.shortfall, need(4));
    }

    #[test]
    fn an_idle_model_stays_when_the_drains_make_the_room_without_it() {
        let models = [
            model(1, 1, Some(3600), 4),
            model(2, 1, Some(60), 3),
            model(3, 1, None, 12),
        ];
        // Both idle models are too small together, so the busy one goes,
        // and by itself it frees enough.
        let plan = plan_reclaim(&models, &need(10), demand(9, 5), &draining());
        assert!(plan.covers_need());
        assert_eq!(actions(&plan), [(3, ReleaseLevel::Unload)]);
        assert_eq!(drains(&plan), [(3, 9)]);

        // A need above what the busy model holds takes one idle model too:
        // the one idle longer, which is the less likely to be needed again.
        let plan = plan_reclaim(&models, &need(15), demand(9, 5), &draining());
        assert!(plan.covers_need());
        assert_eq!(
            actions(&plan),
            [(1, ReleaseLevel::Unload), (3, ReleaseLevel::Unload)]
        );
    }

    #[test]
    fn pressure_unloads_only_when_allowed() {
        let models = [with_trim(model(1, 1, Some(7200), 8), 2)];
        let plan = plan_reclaim(&models, &need(6), PRESSURE, &ReclaimPolicy::default());
        assert_eq!(actions(&plan), [(1, ReleaseLevel::Kv)]);
    }

    #[test]
    fn pressure_unloads_only_models_idle_for_the_floor() {
        let pressure = ReclaimPolicy {
            pressure_may_unload: true,
            ..ReclaimPolicy::default()
        };
        // A minute between two requests is not idle: only the model idle for
        // ten minutes goes, and the rest of the need stays short.
        let models = [model(1, 4, Some(60), 8), model(2, 1, Some(600), 8)];
        let plan = plan_reclaim(&models, &need(12), PRESSURE, &pressure);
        assert_eq!(actions(&plan), [(2, ReleaseLevel::Unload)]);
        assert_eq!(plan.shortfall, need(4));
        assert_eq!(
            plan.steps[0].action,
            ReclaimAction::StopModel {
                stopped_for: StoppedFor::Pressure
            }
        );
        // With the floor turned off, any idle model may go, lowest weight
        // first.
        let no_floor = ReclaimPolicy {
            equal_weight_idle_floor: None,
            ..pressure
        };
        let plan = plan_reclaim(&models, &need(12), PRESSURE, &no_floor);
        assert_eq!(
            actions(&plan),
            [(2, ReleaseLevel::Unload), (1, ReleaseLevel::Unload)]
        );
    }

    #[test]
    fn pressure_after_a_load_spares_higher_weights_and_stops_the_new_model_last() {
        let pressure = ReclaimPolicy {
            pressure_may_unload: true,
            ..ReclaimPolicy::default()
        };
        // Issue #572: a weight-1 model (9) was just loaded beside a weight-4
        // one. However long the weight 4 has been idle, the new model goes.
        let models = [model(1, 4, Some(3600), 8), model(9, 1, Some(2), 8)];
        let plan = plan_reclaim(&models, &need(4), after_load(9, 1), &pressure);
        assert_eq!(actions(&plan), [(9, ReleaseLevel::Unload)]);
        assert_eq!(
            plan.steps[0].action,
            ReclaimAction::StopModel {
                stopped_for: StoppedFor::Pressure
            }
        );

        // A model of its weight idle for the floor goes before it.
        let models = [
            model(1, 4, Some(3600), 8),
            model(2, 1, Some(600), 8),
            model(9, 1, Some(2), 8),
        ];
        let plan = plan_reclaim(&models, &need(4), after_load(9, 1), &pressure);
        assert_eq!(actions(&plan), [(2, ReleaseLevel::Unload)]);
        let plan = plan_reclaim(&models, &need(12), after_load(9, 1), &pressure);
        assert_eq!(
            actions(&plan),
            [(2, ReleaseLevel::Unload), (9, ReleaseLevel::Unload)]
        );

        // The new model is not stopped while it serves, and nothing else is.
        let serving = [model(1, 4, Some(3600), 8), model(9, 1, None, 8)];
        let plan = plan_reclaim(&serving, &need(4), after_load(9, 1), &pressure);
        assert!(plan.steps.is_empty());
        assert_eq!(plan.shortfall, need(4));

        // The KV slack of a higher weight is left alone too.
        let models = [
            with_trim(model(1, 4, None, 8), 2),
            with_trim(model(9, 1, None, 8), 2),
        ];
        let plan = plan_reclaim(&models, &need(1), after_load(9, 1), &pressure);
        assert_eq!(actions(&plan), [(9, ReleaseLevel::Kv)]);
    }

    #[test]
    fn extra_replicas_go_before_the_primary_highest_first() {
        let mut three = model(1, 1, Some(7200), 4);
        three.replicas.push(replica(1, 4));
        three.replicas.push(replica(2, 4));
        let models = [three];
        let policy = ReclaimPolicy::default();

        let plan = plan_reclaim(&models, &need(6), demand(9, 5), &policy);
        assert_eq!(
            plan.steps
                .iter()
                .map(|step| step.action.clone())
                .collect::<Vec<_>>(),
            [
                ReclaimAction::RemoveReplica {
                    replica_id: 2,
                    unique_id: 1002
                },
                ReclaimAction::RemoveReplica {
                    replica_id: 1,
                    unique_id: 1001
                },
            ]
        );

        let plan = plan_reclaim(&models, &need(10), demand(9, 5), &policy);
        assert_eq!(plan.steps.len(), 3);
        assert_eq!(
            plan.steps[2].action,
            ReclaimAction::StopModel {
                stopped_for: StoppedFor::Model(9)
            }
        );
        // Stopping the primary frees only what the removals left.
        assert_eq!(plan.steps[2].bytes, need(4));
        assert!(plan.covers_need());
    }

    #[test]
    fn within_one_weight_the_cheaper_expected_reload_goes_first() {
        // Same weight and size: the one idle for an hour is unlikely to be
        // needed soon, so it goes before the one used a minute ago.
        let models = [model(1, 1, Some(60), 8), model(2, 1, Some(3600), 8)];
        let plan = plan_reclaim(&models, &need(4), demand(9, 5), &ReclaimPolicy::default());
        assert_eq!(actions(&plan), [(2, ReleaseLevel::Unload)]);

        // Same idle time: the one that reloads in 5 s goes before 60 s.
        let slow = ReclaimModel {
            reload: secs(60),
            ..model(1, 1, Some(60), 8)
        };
        let fast = ReclaimModel {
            reload: secs(5),
            ..model(2, 1, Some(60), 8)
        };
        let plan = plan_reclaim(
            &[slow, fast],
            &need(4),
            demand(9, 5),
            &ReclaimPolicy::default(),
        );
        assert_eq!(actions(&plan), [(2, ReleaseLevel::Unload)]);
    }

    #[test]
    fn an_unload_after_a_trim_counts_only_what_is_left() {
        let models = [with_trim(model(1, 1, Some(7200), 10), 2)];
        let plan = plan_reclaim(&models, &need(5), demand(9, 5), &ReclaimPolicy::default());
        assert_eq!(
            actions(&plan),
            [(1, ReleaseLevel::Kv), (1, ReleaseLevel::Unload)]
        );
        assert_eq!(plan.steps[1].bytes, need(8));
    }

    #[test]
    fn bytes_on_another_device_do_not_count_but_host_kinds_share_one_budget() {
        let mut other_device = model(1, 1, Some(7200), 0);
        other_device.replicas[0].bytes = vec![(CUDA1, 8 * GIB)];
        let plan = plan_reclaim(
            &[other_device],
            &need(4),
            demand(9, 5),
            &ReclaimPolicy::default(),
        );
        assert!(plan.steps.is_empty());

        let mut pinned = model(1, 1, Some(7200), 0);
        pinned.replicas[0].bytes = vec![(
            MemoryDomain::HostPinned {
                provider: "cuda".to_string(),
                device_id: Some(0),
            },
            8 * GIB,
        )];
        let plan = plan_reclaim(
            &[pinned],
            &[(MemoryDomain::Host, 4 * GIB)],
            demand(9, 5),
            &ReclaimPolicy::default(),
        );
        assert!(plan.covers_need());
    }

    #[test]
    fn a_trim_releases_only_what_the_need_calls_for() {
        let models = [with_pool(model(1, 1, None, 8), None)];
        let policy = ReclaimPolicy::default();

        // One more full-length sequence for model 2: 256 blocks, not the
        // 4,096 the pool holds above its floor.
        let plan = plan_reclaim(&models, &[(CUDA0, 256 * BLOCK)], kv_growth(2, 1), &policy);
        assert!(plan.covers_need());
        assert_eq!(trim_targets(&plan), [(1, 4_128)]);
        assert_eq!(plan.steps[0].bytes, [(CUDA0, 256 * BLOCK)]);

        // A need off the alignment is rounded to it, so it is still covered:
        // 100 blocks take 128.
        let plan = plan_reclaim(&models, &[(CUDA0, 100 * BLOCK)], kv_growth(2, 1), &policy);
        assert!(plan.covers_need());
        assert_eq!(trim_targets(&plan), [(1, 4_256)]);
        assert_eq!(plan.steps[0].bytes, [(CUDA0, 128 * BLOCK)]);

        // A need larger than the offer takes the pool to its floor.
        let plan = plan_reclaim(&models, &[(CUDA0, 5_000 * BLOCK)], kv_growth(2, 1), &policy);
        assert_eq!(trim_targets(&plan), [(1, 288)]);
        assert_eq!(plan.steps[0].bytes, [(CUDA0, 4_096 * BLOCK)]);
        assert_eq!(plan.shortfall, [(CUDA0, 904 * BLOCK)]);
    }

    #[test]
    fn a_need_spread_over_pools_takes_the_rest_from_the_second_only() {
        let models = [
            with_pool(model(1, 1, None, 8), None),
            with_pool(model(3, 1, None, 8), None),
        ];
        let plan = plan_reclaim(
            &models,
            &[(CUDA0, 4_352 * BLOCK)],
            kv_growth(2, 1),
            &ReclaimPolicy::default(),
        );
        assert!(plan.covers_need());
        // All 4,096 blocks of the first, then 256 of the second.
        assert_eq!(trim_targets(&plan), [(1, 288), (3, 4_128)]);
    }

    #[test]
    fn a_pool_on_two_devices_shrinks_by_what_the_shorter_device_needs() {
        let mut two_devices = with_pool(model(1, 1, None, 8), None);
        two_devices.replicas[0]
            .kv_trim
            .as_mut()
            .expect("the pool")
            .bytes = vec![(CUDA0, 4_096 * BLOCK), (CUDA1, 4_096 * BLOCK)];
        let plan = plan_reclaim(
            &[two_devices],
            &[(CUDA0, 64 * BLOCK), (CUDA1, 320 * BLOCK)],
            kv_growth(2, 1),
            &ReclaimPolicy::default(),
        );
        assert!(plan.covers_need());
        assert_eq!(trim_targets(&plan), [(1, 4_064)]);
        assert_eq!(
            plan.steps[0].bytes,
            [(CUDA0, 320 * BLOCK), (CUDA1, 320 * BLOCK)]
        );
    }

    #[test]
    fn kv_growth_leaves_an_equal_weight_pool_that_just_grew() {
        let policy = ReclaimPolicy::default();
        let need = [(CUDA0, 256 * BLOCK)];

        // Issue #326: model 1 grew two seconds ago, for KV that reclaim had
        // just taken from model 2. Model 2 may not take it straight back.
        let just_grew = [with_pool(model(1, 1, None, 8), Some(2))];
        let plan = plan_reclaim(&just_grew, &need, kv_growth(2, 1), &policy);
        assert!(plan.steps.is_empty());
        assert_eq!(plan.shortfall, need);

        // Once the guard has passed it may, and then only what it needs.
        let settled = [with_pool(model(1, 1, None, 8), Some(31))];
        let plan = plan_reclaim(&settled, &need, kv_growth(2, 1), &policy);
        assert_eq!(trim_targets(&plan), [(1, 4_128)]);

        // The guard is for equals. A higher weight takes the slack at once.
        let plan = plan_reclaim(&just_grew, &need, kv_growth(2, 5), &policy);
        assert_eq!(trim_targets(&plan), [(1, 4_128)]);

        // So do a model load and pressure.
        let plan = plan_reclaim(&just_grew, &need, demand(2, 1), &policy);
        assert_eq!(trim_targets(&plan), [(1, 4_128)]);
        let plan = plan_reclaim(&just_grew, &need, PRESSURE, &policy);
        assert_eq!(trim_targets(&plan), [(1, 4_128)]);
    }

    #[test]
    fn kv_growth_follows_the_weight_and_idle_rules_of_a_demand() {
        let policy = ReclaimPolicy::default();
        // Never from a higher weight or from its own model.
        let models = [
            with_trim(model(1, 7, Some(7200), 8), 4),
            with_trim(model(9, 1, Some(7200), 8), 4),
        ];
        assert!(plan_reclaim(&models, &need(2), kv_growth(9, 1), &policy)
            .steps
            .is_empty());
        // An equal weight is unloaded only after the idle floor.
        let recent = [model(1, 1, Some(100), 8)];
        assert!(plan_reclaim(&recent, &need(4), kv_growth(9, 1), &policy)
            .steps
            .is_empty());
        let idle = [model(1, 1, Some(400), 8)];
        assert_eq!(
            actions(&plan_reclaim(&idle, &need(4), kv_growth(9, 1), &policy)),
            [(1, ReleaseLevel::Unload)]
        );
    }

    #[test]
    fn no_need_plans_nothing() {
        let models = [with_trim(model(1, 1, Some(7200), 8), 2)];
        let plan = plan_reclaim(&models, &[], demand(9, 5), &ReclaimPolicy::default());
        assert!(plan.steps.is_empty() && plan.covers_need());
    }
}
