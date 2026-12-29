//! The authority's internal accounting state, and how fresh the GPU
//! observations behind CUDA admission are.

use crate::runtime::memory::{MemoryDomain, MemoryRowKey};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct MemoryAccountingBytes {
    pub(super) planned: usize,
    pub(super) reserved: usize,
    pub(super) committed: usize,
    pub(super) observed: usize,
}

#[derive(Default)]
pub(super) struct AuthorityAccounting {
    pub(super) leases: HashMap<u64, HashMap<MemoryRowKey, MemoryAccountingBytes>>,
    /// The leases of memory that models take for their runs and give back
    /// ([`MemoryLease::mark_working_memory`](super::MemoryLease::mark_working_memory)).
    pub(super) working_memory: HashSet<u64>,
    pub(super) observed_domains: HashMap<MemoryDomain, usize>,
    /// Per-process overhead the runtime itself holds on each CUDA device
    /// (context and library workspaces), measured once after CUDA init and
    /// before any pool or model exists. Attribution only: it appears as an
    /// observed row but never changes a domain's budget or availability.
    pub(super) runtime_overhead: HashMap<usize, usize>,
    /// When the monitor started expecting GPU samples (None: no sampler runs,
    /// so observed memory is never considered stale; unit tests, CPU hosts).
    pub(super) cuda_sampling_armed_at: Option<Instant>,
    /// Last time a GPU sample was applied to the observed figures.
    pub(super) cuda_last_observed_at: Option<Instant>,
}

/// How long GPU observations may go without a refresh before admission stops
/// trusting them (the sampler runs every 2 s and backs off 30 s after a
/// failure, so this tolerates one failed probe and a slow one).
pub(crate) const CUDA_OBSERVATION_STALE_AFTER: Duration = Duration::from_secs(45);
/// After this long without any sample the observed figures are treated as
/// unknown and CUDA admission fails closed.
pub(crate) const CUDA_OBSERVATION_FAILED_AFTER: Duration = Duration::from_secs(300);

/// Freshness of the GPU observations behind CUDA admission (MEM-03/04).
///
/// The device gates use leases and the last observed bytes. A stalled or
/// failing sampler used to leave the last value in place forever, so growth by
/// anything not holding a lease (a co-tenant, a backend allocating past its
/// plan) was invisible and admission silently reduced to leases alone.
///
/// The policy applies to NEW model loads only ([`MemoryAuthority::check_cuda_load_sampling`]).
/// Snapshots, the pressure state, KV policy and request-time growth of models
/// that are already admitted keep using the unclamped numbers: a dead sampler
/// must stop new admissions, not shed traffic from running models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaSamplingState {
    /// Samples are current, or no sampler runs.
    Fresh,
    /// No sample for [`CUDA_OBSERVATION_STALE_AFTER`]: admission keeps a safety
    /// margin (10% of the budget, at least 1 GiB) on every CUDA domain.
    Stale { age: Duration },
    /// No sample for [`CUDA_OBSERVATION_FAILED_AFTER`] (or never since the
    /// sampler was armed): observed memory is unknown, so no new CUDA growth
    /// is admitted until sampling recovers.
    Failed { age: Duration },
}

impl CudaSamplingState {
    pub(crate) fn from_ages(age: Option<Duration>) -> Self {
        match age {
            None => Self::Fresh,
            Some(age) if age >= CUDA_OBSERVATION_FAILED_AFTER => Self::Failed { age },
            Some(age) if age >= CUDA_OBSERVATION_STALE_AFTER => Self::Stale { age },
            Some(_) => Self::Fresh,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Stale { .. } => "stale",
            Self::Failed { .. } => "failed",
        }
    }

    pub fn age(self) -> Option<Duration> {
        match self {
            Self::Fresh => None,
            Self::Stale { age } | Self::Failed { age } => Some(age),
        }
    }

    /// The room a CUDA domain may offer given this sampling state.
    pub(crate) fn clamp_available(self, available: usize, budget: usize) -> usize {
        match self {
            Self::Fresh => available,
            Self::Stale { .. } => {
                let margin = (budget / 10).max(1024 * 1024 * 1024).min(budget);
                available.saturating_sub(margin)
            }
            Self::Failed { .. } => 0,
        }
    }
}
