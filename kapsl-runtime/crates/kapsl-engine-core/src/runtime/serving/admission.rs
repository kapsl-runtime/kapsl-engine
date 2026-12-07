//! Admission to the latency-critical queue.
//!
//! The priority rules ([`super::priority`]) say which queue a request asks
//! for. Admission then limits how many latency-critical requests one
//! identified caller may have in flight: past its budget, a request goes to
//! the throughput queue instead, so no single API key can fill the queue that
//! is served first and kept under Emergency memory pressure. Callers without
//! an identity of their own (API authentication disabled, native peers
//! without an API credential, the shared native TCP token) are one identity
//! for everyone and get no budget.

use kapsl_auth::{ApiCaller, ApiPrincipal};
use kapsl_scheduler::Priority;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

/// Latency-critical requests one identified caller may have in flight
/// unless the operator sets
/// [`LATENCY_SLOTS_PER_CALLER_ENV`](crate::runtime::env::LATENCY_SLOTS_PER_CALLER_ENV).
pub const DEFAULT_LATENCY_SLOTS_PER_CALLER: usize = 16;

/// The queue a request was admitted to.
///
/// A latency-critical admission of an identified caller holds one of that
/// caller's latency slots until its last clone is dropped: the inference
/// service keeps it for as long as the request runs, and for a stream until
/// the stream ends or the client goes away.
#[derive(Debug, Clone)]
pub struct AdmittedPriority {
    priority: Priority,
    _slot: Option<Arc<LatencySlot>>,
}

impl AdmittedPriority {
    /// The scheduler queue.
    pub fn priority(&self) -> Priority {
        self.priority
    }

    /// An admission that holds no slot, for tests of code that takes one.
    #[cfg(any(test, feature = "test-util"))]
    pub fn unbudgeted(priority: Priority) -> Self {
        Self {
            priority,
            _slot: None,
        }
    }
}

/// Latency slots in use, per identified caller.
#[derive(Debug)]
pub(crate) struct LatencyBudget {
    /// Slots per caller; 0 means no limit.
    per_caller: usize,
    in_flight: Mutex<HashMap<ApiPrincipal, usize>>,
}

impl LatencyBudget {
    pub(crate) fn new(per_caller: usize) -> Arc<Self> {
        Arc::new(Self {
            per_caller,
            in_flight: Mutex::new(HashMap::new()),
        })
    }

    /// Admit a request of `caller` that asks for `priority`: latency-critical
    /// takes one of the caller's slots, or becomes throughput when they are
    /// all in use. Throughput, callers without an identity of their own and
    /// an unlimited budget pass unchanged.
    pub(crate) fn admit(
        self: &Arc<Self>,
        caller: &ApiCaller,
        priority: Priority,
    ) -> AdmittedPriority {
        if priority != Priority::LatencyCritical || self.per_caller == 0 || !caller.is_identified()
        {
            return AdmittedPriority {
                priority,
                _slot: None,
            };
        }
        let mut in_flight = self.in_flight.lock();
        let held = in_flight.entry(caller.principal().clone()).or_insert(0);
        if *held >= self.per_caller {
            log::debug!(
                "latency-critical request demoted to throughput: its caller already has {} latency-critical requests in flight",
                *held
            );
            return AdmittedPriority {
                priority: Priority::Throughput,
                _slot: None,
            };
        }
        *held += 1;
        AdmittedPriority {
            priority,
            _slot: Some(Arc::new(LatencySlot {
                budget: self.clone(),
                principal: caller.principal().clone(),
            })),
        }
    }

    fn release(&self, principal: &ApiPrincipal) {
        let mut in_flight = self.in_flight.lock();
        if let Some(held) = in_flight.get_mut(principal) {
            *held = held.saturating_sub(1);
            if *held == 0 {
                in_flight.remove(principal);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn held(&self, principal: &ApiPrincipal) -> usize {
        self.in_flight.lock().get(principal).copied().unwrap_or(0)
    }
}

/// One latency slot of one caller, given back when dropped.
#[derive(Debug)]
struct LatencySlot {
    budget: Arc<LatencyBudget>,
    principal: ApiPrincipal,
}

impl Drop for LatencySlot {
    fn drop(&mut self) {
        self.budget.release(&self.principal);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caller(token: &str, identified: bool) -> ApiCaller {
        ApiCaller::for_tests(
            ApiPrincipal::from_authorization(Some(token)),
            identified,
            false,
        )
    }

    #[test]
    fn an_identified_caller_gets_its_slots_and_then_throughput() {
        let budget = LatencyBudget::new(2);
        let alice = caller("alice", true);
        let first = budget.admit(&alice, Priority::LatencyCritical);
        let second = budget.admit(&alice, Priority::LatencyCritical);
        let third = budget.admit(&alice, Priority::LatencyCritical);
        assert_eq!(first.priority(), Priority::LatencyCritical);
        assert_eq!(second.priority(), Priority::LatencyCritical);
        assert_eq!(third.priority(), Priority::Throughput);
        assert_eq!(budget.held(alice.principal()), 2);

        // Another caller has a budget of its own.
        let bob = caller("bob", true);
        assert_eq!(
            budget.admit(&bob, Priority::LatencyCritical).priority(),
            Priority::LatencyCritical
        );

        // A finished request gives its slot back.
        drop(first);
        assert_eq!(budget.held(alice.principal()), 1);
        let again = budget.admit(&alice, Priority::LatencyCritical);
        assert_eq!(again.priority(), Priority::LatencyCritical);
        drop((second, again));
        assert_eq!(budget.held(alice.principal()), 0);
        assert!(budget.in_flight.lock().get(alice.principal()).is_none());
    }

    #[test]
    fn clones_of_one_admission_share_its_slot() {
        let budget = LatencyBudget::new(1);
        let alice = caller("alice", true);
        let admitted = budget.admit(&alice, Priority::LatencyCritical);
        let clone = admitted.clone();
        drop(admitted);
        assert_eq!(budget.held(alice.principal()), 1);
        drop(clone);
        assert_eq!(budget.held(alice.principal()), 0);
    }

    #[test]
    fn throughput_unidentified_callers_and_no_limit_take_no_slot() {
        let alice = caller("alice", true);
        let budget = LatencyBudget::new(1);
        let _held = budget.admit(&alice, Priority::LatencyCritical);
        let throughput = budget.admit(&alice, Priority::Throughput);
        assert_eq!(throughput.priority(), Priority::Throughput);
        assert_eq!(budget.held(alice.principal()), 1);

        let local = caller("shared", false);
        for _ in 0..4 {
            assert_eq!(
                budget.admit(&local, Priority::LatencyCritical).priority(),
                Priority::LatencyCritical
            );
        }
        assert_eq!(budget.held(local.principal()), 0);

        let unlimited = LatencyBudget::new(0);
        let kept: Vec<_> = (0..64)
            .map(|_| unlimited.admit(&alice, Priority::LatencyCritical))
            .collect();
        assert!(kept
            .iter()
            .all(|admitted| admitted.priority() == Priority::LatencyCritical));
        assert_eq!(unlimited.held(alice.principal()), 0);
    }
}
