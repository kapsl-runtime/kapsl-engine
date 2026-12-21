//! Elastic memory of the model a pack replica serves.
//!
//! A managed backend that declares `elastic_memory` plans and loads each
//! elastic allocation at its smallest step. While the model serves, the
//! engine reads what the allocations hold and what their work could use, and
//! replaces the model's grant: with a larger one after it reserved the bytes,
//! with a smaller one once an allocation stayed underused. The engine decides
//! when.
//!
//! The model's own lease pays for the model's plan. What a grant allows above
//! the plan is charged to one [`ElasticMemoryLease`] per allocation. Those
//! bytes are reserved before the adapter hears of them, and they are free
//! again only after the adapter answered that it let go of them, or after its
//! process is proven gone.
//!
//! The host knows no backend. It sizes an allocation with what the adapter's
//! memory demand says about it.

use crate::DEFAULT_KV_SHRINK_IDLE_SECONDS;
use kapsl_engine_api::{MemoryDomain as BackendMemoryDomain, MemoryReport};
use kapsl_engine_core::notice::RepeatingNotice;
use kapsl_engine_core::runtime::memory::{
    ElasticMemoryLease, KvTrimCandidate, MemoryAuthority, MemoryDomain, MemoryOwner,
};
use kapsl_managed_abi::ElasticAllocation;
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The reclaim planner asks for a trim in blocks. An elastic allocation has
/// none, so the planner sees it in blocks of this size.
const TRIM_BLOCK_BYTES: usize = 1024 * 1024;

/// How long the adapter is asked for no resize after it refused one. Its next
/// demand says the same, so it would refuse again at every look.
const REFUSED_PAUSE: Duration = Duration::from_secs(10);

/// What a resize needs of the adapter.
pub(super) trait ElasticControl {
    /// What the elastic allocations of the loaded model hold and could use.
    fn memory_demand(&self) -> Result<Vec<ElasticAllocation>, String>;

    /// Replace the model's grant with `limits`. The answer is the memory the
    /// adapter holds then.
    fn resize_memory(&self, limits: MemoryReport) -> Result<MemoryReport, ControlFailure>;
}

/// Why the adapter does not serve under the grant it was sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ControlFailure {
    /// The adapter cannot follow the grant, or never got it. It holds what it
    /// held before, under the grant it had.
    Refused(String),
    /// No answer came, or none that says what the adapter holds now.
    Lost(String),
}

/// When the engine resizes an elastic allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ElasticPolicy {
    /// An allocation shrinks once its work could have done with less for this
    /// long.
    pub(crate) shrink_idle: Duration,
    /// How long the adapter is asked for no resize after it refused one.
    pub(crate) refused_pause: Duration,
}

impl Default for ElasticPolicy {
    fn default() -> Self {
        Self {
            shrink_idle: Duration::from_secs(DEFAULT_KV_SHRINK_IDLE_SECONDS),
            refused_pause: REFUSED_PAUSE,
        }
    }
}

/// What keeps an allocation that should grow from growing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Obstacle {
    /// No room for work that waits.
    NoRoom,
    /// No room for work that could have used more.
    NoSpareRoom,
    /// The adapter refused the grant.
    Declined,
}

/// What a resize step did. Nothing is set when there was nothing to do.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Step {
    /// The adapter serves under a new grant.
    pub(super) resized: Option<Resized>,
    /// A device had no room for an allocation to grow.
    pub(super) refused: Option<GrowthRefused>,
    /// Why the adapter did not follow a new grant. It holds what it held.
    pub(super) declined: Option<String>,
}

/// The bytes a new grant added to the model's charge and took off it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Resized {
    pub(super) grown_bytes: usize,
    pub(super) shrunk_bytes: usize,
}

/// A growth a device had no room for.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct GrowthRefused {
    /// What the waiting work needs at least, by device. Empty when no work
    /// waits and an allocation could only have used more.
    pub(super) missing: Vec<(MemoryDomain, usize)>,
    pub(super) reason: String,
}

/// One elastic allocation as the engine granted it.
struct Granted {
    /// Pays for what the grant allows above the model's plan.
    lease: ElasticMemoryLease,
    /// The allocation's row in the adapter's memory reports.
    allocation_id: String,
    domain: BackendMemoryDomain,
    /// What the model's plan holds for the allocation. The model's own lease
    /// pays for it.
    planned: usize,
    steps: Vec<usize>,
    /// The step of the model's grant.
    granted: usize,
    /// At the last reading: the smallest step that serves the waiting work,
    /// and the step the recent work could have used.
    required: usize,
    wanted: usize,
    /// Since when the work could have done with less than the grant, and the
    /// most it could have used since.
    underused: Option<(Instant, usize)>,
    grew_at: Option<Instant>,
}

impl Granted {
    fn names(&self, allocation_id: &str, domain: &BackendMemoryDomain) -> bool {
        self.allocation_id == allocation_id && &self.domain == domain
    }

    /// What a grant of `step` costs above the model's plan.
    fn extra(&self, step: usize) -> usize {
        step.saturating_sub(self.planned)
    }

    /// Reserve the largest step that the recent work could have used and the
    /// device has room for, down to the step the waiting work needs. Returns
    /// the step and the bytes reserved for it.
    fn reserve_growth(&mut self) -> Result<(usize, usize), String> {
        let floor = self.required.max(self.granted);
        let mut refusal = String::new();
        for index in (0..self.steps.len()).rev() {
            let step = self.steps[index];
            if step > self.wanted {
                continue;
            }
            if step <= self.granted || step < floor {
                break;
            }
            let bytes = self.extra(step) - self.extra(self.granted);
            match self.lease.reserve(bytes) {
                Ok(()) => return Ok((step, bytes)),
                Err(reason) => refusal = reason,
            }
        }
        Err(refusal)
    }

    /// The step to shrink to, or the step of the grant: an allocation
    /// shrinks once its work could have done with less for `idle`.
    fn shrink_target(&self, idle: Duration, now: Instant) -> usize {
        match self.underused {
            Some((since, most)) if now.saturating_duration_since(since) >= idle => most,
            _ => self.granted,
        }
    }
}

fn blocks(bytes: usize) -> u64 {
    u64::try_from(bytes.div_ceil(TRIM_BLOCK_BYTES)).unwrap_or(u64::MAX)
}

/// What is charged above the model's plan for one elastic allocation.
struct Charge {
    /// The name the reclaim planner knows the allocation by.
    trim_id: String,
    allocation_id: String,
    domain: BackendMemoryDomain,
    planned: usize,
    bytes: usize,
}

/// What the elastic leases of a replica pay for, kept where a reader does
/// not wait for a resize that is under way: the adapter may take a while to
/// answer one.
#[derive(Clone, Default)]
pub(super) struct ElasticCharges(Arc<Mutex<Vec<Charge>>>);

impl ElasticCharges {
    /// `report`, the adapter's live memory, without the bytes the elastic
    /// leases pay for. The runtime reconciles the model's own lease with the
    /// result, and would charge those bytes a second time.
    pub(super) fn without_extra(&self, mut report: MemoryReport) -> MemoryReport {
        let charges = self.0.lock();
        for row in &mut report.allocations {
            let Some(charge) = charges.iter().find(|charge| {
                charge.allocation_id == row.allocation_id && charge.domain == row.domain
            }) else {
                continue;
            };
            // The adapter may hold less than its grant allows.
            let own = row.bytes.min(charge.planned);
            row.bytes = row.bytes.saturating_sub(charge.bytes).max(own);
        }
        drop(charges);
        report
    }

    /// Whether the reclaim planner knows one of the allocations as
    /// `participant_id`.
    pub(super) fn owns(&self, participant_id: &str) -> bool {
        self.0
            .lock()
            .iter()
            .any(|charge| charge.trim_id == participant_id)
    }
}

/// The elastic allocations of one replica's model, and what is charged for
/// them above the model's plan.
pub(super) struct ElasticMemory {
    authority: Arc<MemoryAuthority>,
    owner: MemoryOwner,
    /// The reclaim planner knows the allocations by names below this one.
    participant_base: String,
    policy: ElasticPolicy,
    allocations: Vec<Granted>,
    /// The adapter refused a grant and is sent none before this.
    paused_until: Option<Instant>,
    /// Why nobody knows any more what the adapter holds.
    lost: Option<String>,
    /// What the leases pay for, as of the last change.
    charges: ElasticCharges,
    /// Which obstacle to a growth was logged last.
    pub(super) obstacle: RepeatingNotice<Obstacle>,
}

impl ElasticMemory {
    pub(super) fn new(
        authority: Arc<MemoryAuthority>,
        owner: MemoryOwner,
        participant_base: impl Into<String>,
        policy: ElasticPolicy,
    ) -> Self {
        Self {
            authority,
            owner,
            participant_base: participant_base.into(),
            policy,
            allocations: Vec::new(),
            paused_until: None,
            lost: None,
            charges: ElasticCharges::default(),
            obstacle: RepeatingNotice::default(),
        }
    }

    /// What the leases pay for, for the replica's reports.
    pub(super) fn charges(&self) -> ElasticCharges {
        self.charges.clone()
    }

    /// Show the reports what is charged now.
    fn publish(&self) {
        *self.charges.0.lock() = self
            .allocations
            .iter()
            .map(|granted| Charge {
                trim_id: self.trim_id(&granted.allocation_id),
                allocation_id: granted.allocation_id.clone(),
                domain: granted.domain.clone(),
                planned: granted.planned,
                bytes: granted.lease.bytes(),
            })
            .collect();
    }

    /// Why the adapter has to be replaced: it gave no usable answer to a new
    /// grant, so what it holds is not known. Every charge stays until its
    /// process is proven gone.
    pub(super) fn lost(&self) -> Option<&str> {
        self.lost.as_deref()
    }

    /// Forget every allocation and free what is charged for them. Only for a
    /// model whose adapter is proven gone, or answered that it unloaded the
    /// model: a model that is loaded again starts at its smallest steps.
    pub(super) fn reset(&mut self) {
        self.allocations.clear();
        self.paused_until = None;
        self.lost = None;
        self.obstacle = RepeatingNotice::default();
        self.publish();
    }

    /// Bytes charged above the model's plan, over all allocations.
    #[cfg(test)]
    pub(super) fn charged_bytes(&self) -> usize {
        self.allocations
            .iter()
            .map(|granted| granted.lease.bytes())
            .sum()
    }

    /// Whether an allocation is below its largest step, so the model can
    /// still grow in place.
    pub(super) fn has_headroom(&self) -> bool {
        self.lost.is_none()
            && self
                .allocations
                .iter()
                .any(|granted| Some(&granted.granted) < granted.steps.last())
    }

    /// The name the reclaim planner knows an allocation by.
    fn trim_id(&self, allocation_id: &str) -> String {
        format!("{}/memory/{allocation_id}", self.participant_base)
    }

    /// A newly seen allocation, at the step the adapter loaded it with.
    /// `planned` is the plan the runtime admitted the model with.
    fn admit(&self, row: &ElasticAllocation, planned: &MemoryReport) -> Result<Granted, String> {
        let id = &row.allocation_id;
        let Some(plan) = planned
            .allocations
            .iter()
            .find(|plan| &plan.allocation_id == id && plan.domain == row.domain)
        else {
            return Err(format!(
                "its adapter names the elastic allocation {id}, which the model's memory plan \
                 does not have"
            ));
        };
        if row.held > plan.bytes {
            return Err(format!(
                "its adapter holds {} bytes in the elastic allocation {id} before any growth \
                 was granted, and the model's memory plan has {} for it",
                row.held, plan.bytes
            ));
        }
        Ok(Granted {
            lease: ElasticMemoryLease::for_allocation(&self.authority, self.owner, plan),
            allocation_id: id.clone(),
            domain: row.domain.clone(),
            planned: plan.bytes,
            steps: row.steps.clone(),
            granted: row.held,
            required: row.required,
            wanted: row.wanted,
            underused: None,
            grew_at: None,
        })
    }

    /// Take in what the adapter says about its elastic allocations.
    fn read(
        &mut self,
        demand: &[ElasticAllocation],
        planned: &MemoryReport,
        now: Instant,
    ) -> Result<(), String> {
        if let Some(gone) = self.allocations.iter().find(|granted| {
            !demand
                .iter()
                .any(|row| granted.names(&row.allocation_id, &row.domain))
        }) {
            return Err(format!(
                "its adapter no longer names the elastic allocation {}, which it holds",
                gone.allocation_id
            ));
        }
        for row in demand {
            let known = self
                .allocations
                .iter()
                .position(|granted| granted.names(&row.allocation_id, &row.domain));
            let index = match known {
                Some(index) => index,
                None => {
                    let granted = self.admit(row, planned)?;
                    self.allocations.push(granted);
                    self.allocations.len() - 1
                }
            };
            let granted = &mut self.allocations[index];
            if granted.steps != row.steps {
                return Err(format!(
                    "the steps of the elastic allocation {} changed while the model is loaded",
                    row.allocation_id
                ));
            }
            let allowed = granted.granted.max(granted.planned);
            if row.held > allowed {
                return Err(format!(
                    "its adapter holds {} bytes in the elastic allocation {}, and its grant \
                     allows {allowed}",
                    row.held, row.allocation_id
                ));
            }
            granted.required = row.required;
            granted.wanted = row.wanted;
            granted.underused = if row.wanted < granted.granted {
                let (since, most) = granted.underused.unwrap_or((now, row.wanted));
                Some((since, most.max(row.wanted)))
            } else {
                None
            };
        }
        self.publish();
        Ok(())
    }

    /// Read the adapter's memory demand and replace the model's grant when
    /// an allocation should grow or shrink.
    ///
    /// An error is a demand that cannot be used, or an adapter that gave no
    /// usable answer to a new grant; [`Self::lost`] tells the two apart.
    pub(super) fn step(
        &mut self,
        control: &dyn ElasticControl,
        planned: &MemoryReport,
        now: Instant,
    ) -> Result<Step, String> {
        if let Some(lost) = &self.lost {
            return Err(lost.clone());
        }
        let demand = control.memory_demand()?;
        self.read(&demand, planned, now)?;
        let mut step = Step::default();
        if self.paused_until.is_some_and(|until| now < until) {
            return Ok(step);
        }
        self.paused_until = None;

        let mut targets = Vec::with_capacity(self.allocations.len());
        let mut reserved = Vec::with_capacity(self.allocations.len());
        for granted in &mut self.allocations {
            let (target, bytes) = if granted.wanted > granted.granted {
                match granted.reserve_growth() {
                    Ok(grown) => grown,
                    Err(reason) => {
                        let refused = step.refused.get_or_insert_with(|| GrowthRefused {
                            missing: Vec::new(),
                            reason,
                        });
                        if granted.required > granted.granted {
                            refused.missing.push((
                                granted.lease.domain().clone(),
                                granted.extra(granted.required) - granted.extra(granted.granted),
                            ));
                        }
                        (granted.granted, 0)
                    }
                }
            } else {
                (granted.shrink_target(self.policy.shrink_idle, now), 0)
            };
            targets.push(target);
            reserved.push(bytes);
        }
        let unchanged = self
            .allocations
            .iter()
            .zip(&targets)
            .all(|(granted, target)| granted.granted == *target);
        if unchanged {
            return Ok(step);
        }
        // A report that comes while the adapter grows is read without the
        // bytes reserved for the growth.
        self.publish();
        match self.send(control, planned, &targets, &reserved, now)? {
            Ok(resized) => step.resized = Some(resized),
            Err(reason) => {
                self.paused_until = Some(now + self.policy.refused_pause);
                step.declined = Some(reason);
            }
        }
        Ok(step)
    }

    /// Ask the adapter to serve under a grant with every allocation at its
    /// step in `targets`. `reserved` holds the bytes reserved for each
    /// growth.
    ///
    /// The inner error is the adapter's reason for staying where it was; the
    /// reservations are free again then. The outer error is an adapter that
    /// gave no usable answer: every charge stays.
    fn send(
        &mut self,
        control: &dyn ElasticControl,
        planned: &MemoryReport,
        targets: &[usize],
        reserved: &[usize],
        now: Instant,
    ) -> Result<Result<Resized, String>, String> {
        let mut limits = planned.clone();
        for (granted, target) in self.allocations.iter().zip(targets) {
            let row = limits
                .allocations
                .iter_mut()
                .find(|row| granted.names(&row.allocation_id, &row.domain));
            if let Some(row) = row {
                row.bytes = row.bytes.max(*target);
            }
        }
        match control.resize_memory(limits) {
            Ok(_) => {}
            Err(ControlFailure::Refused(reason)) => {
                for (granted, bytes) in self.allocations.iter_mut().zip(reserved) {
                    if let Err(error) = granted.lease.release(*bytes) {
                        log::error!(
                            "a refused growth of the elastic allocation {} stays charged: {error}",
                            granted.allocation_id
                        );
                    }
                }
                self.publish();
                return Ok(Err(reason));
            }
            Err(ControlFailure::Lost(reason)) => {
                self.lost = Some(reason.clone());
                return Err(reason);
            }
        }
        let mut resized = Resized::default();
        for ((granted, target), bytes) in self.allocations.iter_mut().zip(targets).zip(reserved) {
            if *target > granted.granted {
                granted.lease.confirm();
                granted.grew_at = Some(now);
                resized.grown_bytes += *bytes;
            } else if *target < granted.granted {
                let freed = granted.extra(granted.granted) - granted.extra(*target);
                granted.lease.release(freed)?;
                resized.shrunk_bytes += freed;
            } else {
                continue;
            }
            granted.granted = *target;
            granted.underused = None;
        }
        self.publish();
        Ok(Ok(resized))
    }

    /// The allocation that can give the most memory back right now, as the
    /// reclaim planner sees a KV pool: in blocks, with the floor it may be
    /// trimmed to. An allocation qualifies when its grant is above the step
    /// the waiting work needed at the last reading.
    pub(super) fn trim_candidate(&self, now: Instant) -> Option<KvTrimCandidate> {
        if self.lost.is_some() {
            return None;
        }
        let spare = |granted: &Granted| {
            if granted.required < granted.granted {
                granted.extra(granted.granted) - granted.extra(granted.required)
            } else {
                0
            }
        };
        let granted = self
            .allocations
            .iter()
            .max_by_key(|granted| spare(*granted))?;
        let bytes = spare(granted);
        if bytes == 0 {
            return None;
        }
        Some(KvTrimCandidate {
            participant_id: self.trim_id(&granted.allocation_id),
            current_block_count: blocks(granted.granted),
            target_block_count: blocks(granted.required),
            alignment_blocks: 1,
            grew_ago: granted.grew_at.map(|at| now.saturating_duration_since(at)),
            bytes: vec![(granted.lease.domain().clone(), bytes)],
        })
    }

    /// Shrink the allocation the reclaim planner knows as `participant_id`
    /// to the smallest step of at least `target_block_count` blocks, and
    /// return the block count reached. The adapter answers once the memory
    /// is free. A trim takes nothing from waiting work: it fails when the
    /// work needs the memory again.
    pub(super) fn trim(
        &mut self,
        control: &dyn ElasticControl,
        planned: &MemoryReport,
        participant_id: &str,
        target_block_count: u64,
        now: Instant,
    ) -> Result<u64, String> {
        if let Some(lost) = &self.lost {
            return Err(lost.clone());
        }
        // What the work needs now, not what it needed at the last look.
        let demand = control.memory_demand()?;
        self.read(&demand, planned, now)?;
        let index = self
            .allocations
            .iter()
            .position(|granted| self.trim_id(&granted.allocation_id) == participant_id)
            .ok_or_else(|| format!("no elastic allocation is known as '{participant_id}'"))?;
        let granted = &self.allocations[index];
        let target = granted
            .steps
            .iter()
            .copied()
            .find(|step| blocks(*step) >= target_block_count && *step >= granted.required)
            .unwrap_or(granted.granted);
        if target >= granted.granted {
            return Err(format!(
                "the elastic allocation {} has nothing to give back above {target_block_count} \
                 block(s): it holds {} bytes, and its waiting work needs {}",
                granted.allocation_id, granted.granted, granted.required
            ));
        }
        let targets: Vec<usize> = self
            .allocations
            .iter()
            .enumerate()
            .map(|(at, granted)| if at == index { target } else { granted.granted })
            .collect();
        let reserved = vec![0; targets.len()];
        self.send(control, planned, &targets, &reserved, now)?
            .map(|_| blocks(target))
    }
}

#[cfg(test)]
mod tests;
