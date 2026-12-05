//! CPU thread budget for models that execute on the CPU.

use crate::runtime::config::{logical_cpu_cores, physical_cpu_cores};

/// Total CPU inference threads. Default: the physical cores this process may
/// use.
pub(crate) const CPU_THREADS_ENV: &str = "KAPSL_CPU_THREADS";
/// Threads of one CPU replica. Default: the total split between the CPU
/// replicas loaded at startup, but not below llama.cpp's own default.
pub(crate) const CPU_THREADS_PER_REPLICA_ENV: &str = "KAPSL_CPU_THREADS_PER_REPLICA";
/// Threads of each llama.cpp context, read by the GGUF backend at load.
pub(crate) const GGUF_THREADS_ENV: &str = "KAPSL_GGUF_THREADS";
/// What a llama.cpp context runs when nothing sets its thread count.
const LLAMA_CPP_DEFAULT_THREADS: usize = 4;

/// What the host offers and what the operator set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CpuThreadSettings {
    pub(crate) host_threads: usize,
    /// `KAPSL_CPU_THREADS`
    pub(crate) total: Option<usize>,
    /// `KAPSL_CPU_THREADS_PER_REPLICA`
    pub(crate) per_replica: Option<usize>,
    /// `KAPSL_GGUF_THREADS`
    pub(crate) gguf_threads: Option<usize>,
}

impl CpuThreadSettings {
    pub(crate) fn from_env() -> Self {
        Self {
            host_threads: host_cpu_threads(),
            total: positive_env_count(CPU_THREADS_ENV),
            per_replica: positive_env_count(CPU_THREADS_PER_REPLICA_ENV),
            gguf_threads: positive_env_count(GGUF_THREADS_ENV),
        }
    }
}

/// Threads the runtime gives CPU inference, split between CPU replicas.
///
/// A llama.cpp context ran 4 threads whatever the host, and the autoscaler
/// added CPU replicas while memory lasted, each with threads of its own. The
/// budget is fixed once at startup: a llama.cpp context gets a share of the
/// host's cores, and the autoscaler adds a CPU replica only while the threads
/// of the active ones leave room for it.
///
/// ONNX Runtime sessions are not sized from the budget. Limiting a session's
/// intra-op threads never raised throughput when measured, so a session keeps
/// ONNX Runtime's default unless the operator sets a count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CpuThreadBudget {
    total: usize,
    per_replica: usize,
    gguf_threads: usize,
}

impl CpuThreadBudget {
    /// Budget for `startup_cpu_replicas` models that start on the CPU.
    /// `exports_share` says whether startup publishes the per-replica share to
    /// the GGUF backend (see [`Self::gguf_threads`]).
    pub(crate) fn new(
        settings: CpuThreadSettings,
        startup_cpu_replicas: usize,
        exports_share: bool,
    ) -> Self {
        let total = settings.total.unwrap_or(settings.host_threads).max(1);
        // An equal split, but not below what a llama.cpp context ran before
        // there was a budget: with several CPU models on a small host the
        // split would otherwise slow down whichever of them is busy. The
        // shares may then add up to more than the total, as they did before.
        let equal_split = (total / startup_cpu_replicas.max(1)).max(LLAMA_CPP_DEFAULT_THREADS);
        let per_replica = settings.per_replica.unwrap_or(equal_split).clamp(1, total);
        let gguf_threads = settings.gguf_threads.unwrap_or(if exports_share {
            per_replica
        } else {
            LLAMA_CPP_DEFAULT_THREADS
        });
        Self {
            total,
            per_replica,
            gguf_threads,
        }
    }

    pub(crate) fn total(&self) -> usize {
        self.total
    }

    /// Share of one CPU replica: the threads of a llama.cpp context when
    /// startup exports it, and the threads the autoscaler counts for a CPU
    /// replica of any other backend.
    pub(crate) fn threads_per_replica(&self) -> usize {
        self.per_replica
    }

    /// Threads a llama.cpp context really runs: the operator's
    /// `KAPSL_GGUF_THREADS`, else the share when startup exports it, else
    /// llama.cpp's own default.
    pub(crate) fn gguf_threads(&self) -> usize {
        self.gguf_threads
    }

    /// Replicas of `replica_threads` threads each that still fit beside
    /// replicas already running `used_threads`.
    pub(crate) fn room_for_replicas(&self, used_threads: usize, replica_threads: usize) -> usize {
        self.total.saturating_sub(used_threads) / replica_threads.max(1)
    }
}

/// Compute threads the host offers: one per physical core, because a core's
/// second hardware thread adds nothing to llama.cpp (16 threads on 8 cores
/// measured about 11 times slower than 8), and no more than the CPUs this
/// process may run on (affinity, container quota).
fn host_cpu_threads() -> usize {
    let logical = logical_cpu_cores();
    physical_cpu_cores().map_or(logical, |physical| physical.min(logical))
}

fn positive_env_count(name: &str) -> Option<usize> {
    let raw = std::env::var(name).ok()?;
    match raw.trim().parse::<usize>() {
        Ok(count) if count > 0 => Some(count),
        _ => {
            log::warn!("Ignoring {name}={raw:?}: expected a positive thread count");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host(threads: usize) -> CpuThreadSettings {
        CpuThreadSettings {
            host_threads: threads,
            ..CpuThreadSettings::default()
        }
    }

    #[test]
    fn one_cpu_replica_gets_every_thread_and_leaves_no_room() {
        let budget = CpuThreadBudget::new(host(16), 1, true);
        assert_eq!(budget.total(), 16);
        assert_eq!(budget.threads_per_replica(), 16);
        assert_eq!(budget.gguf_threads(), 16);
        assert_eq!(budget.room_for_replicas(16, 16), 0);
    }

    #[test]
    fn startup_replicas_share_the_threads_equally() {
        let budget = CpuThreadBudget::new(host(16), 3, true);
        assert_eq!(budget.threads_per_replica(), 5);
        assert_eq!(budget.room_for_replicas(15, 5), 0);
    }

    #[test]
    fn a_host_without_startup_cpu_replicas_plans_for_one() {
        let budget = CpuThreadBudget::new(host(8), 0, true);
        assert_eq!(budget.threads_per_replica(), 8);
    }

    #[test]
    fn the_default_share_is_not_below_llama_cpps_default() {
        // Three CPU models on 8 cores: 4 threads each, not 2. The shares add
        // up to more than the total, which leaves no room to scale out.
        let budget = CpuThreadBudget::new(host(8), 3, true);
        assert_eq!(budget.threads_per_replica(), 4);
        assert_eq!(budget.gguf_threads(), 4);
        assert_eq!(budget.room_for_replicas(12, 4), 0);
        // A host with fewer threads than that default gives all it has.
        assert_eq!(
            CpuThreadBudget::new(host(2), 5, true).threads_per_replica(),
            2
        );
        // The operator may still go lower.
        let explicit = CpuThreadSettings {
            per_replica: Some(2),
            ..host(8)
        };
        assert_eq!(
            CpuThreadBudget::new(explicit, 3, true).threads_per_replica(),
            2
        );
    }

    #[test]
    fn a_smaller_share_leaves_room_to_scale_out() {
        let settings = CpuThreadSettings {
            per_replica: Some(4),
            ..host(16)
        };
        let budget = CpuThreadBudget::new(settings, 1, true);
        assert_eq!(budget.threads_per_replica(), 4);
        assert_eq!(budget.gguf_threads(), 4);
        assert_eq!(budget.room_for_replicas(4, 4), 3);
    }

    #[test]
    fn the_total_override_replaces_the_host_count() {
        let settings = CpuThreadSettings {
            total: Some(8),
            ..host(64)
        };
        let budget = CpuThreadBudget::new(settings, 2, true);
        assert_eq!(budget.total(), 8);
        assert_eq!(budget.threads_per_replica(), 4);
    }

    #[test]
    fn a_share_above_the_total_is_cut_to_the_total() {
        let oversized = CpuThreadSettings {
            per_replica: Some(32),
            ..host(4)
        };
        assert_eq!(
            CpuThreadBudget::new(oversized, 1, true).threads_per_replica(),
            4
        );
    }

    #[test]
    fn llama_cpp_threads_follow_the_operator_then_the_export_then_its_default() {
        let explicit = CpuThreadSettings {
            gguf_threads: Some(6),
            ..host(16)
        };
        assert_eq!(CpuThreadBudget::new(explicit, 1, true).gguf_threads(), 6);
        assert_eq!(CpuThreadBudget::new(host(16), 2, true).gguf_threads(), 8);
        // Nothing exported: a context loaded later runs llama.cpp's default.
        assert_eq!(CpuThreadBudget::new(host(16), 0, false).gguf_threads(), 4);
    }

    #[test]
    fn room_is_counted_in_threads() {
        let budget = CpuThreadBudget::new(host(16), 1, true);
        assert_eq!(budget.room_for_replicas(0, 4), 4);
        assert_eq!(budget.room_for_replicas(10, 4), 1);
        assert_eq!(budget.room_for_replicas(20, 4), 0);
        assert_eq!(budget.room_for_replicas(0, 0), 16);
    }
}
