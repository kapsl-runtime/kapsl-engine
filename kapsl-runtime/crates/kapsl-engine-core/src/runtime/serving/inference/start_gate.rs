//! A gate in front of a model's backend, for load shedding (issue #575).
//!
//! Without it a request waits for its turn as long as it takes: in the
//! scheduler's queue, or inside a backend that takes the OpenAI wire, such as
//! vLLM. Under sustained overload every request is served, but late. With
//! `--max-queue-wait-seconds` (or the package's
//! `metadata.scheduler.max_queue_wait_seconds`) a model runs only as many
//! requests at once as its backend serves together, and a request that does
//! not get its turn within the wait is refused with a retry hint, which HTTP
//! sends as 503 with `Retry-After`. Off by default.

use kapsl_engine_api::EngineError;
use kapsl_scheduler::Priority;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;
// Tokio's clock, so that tests with paused time can measure waits and turns.
use tokio::time::Instant;

/// The longest retry hint a refusal gives.
const MAX_RETRY_AFTER_SECONDS: u64 = 300;
/// Weight of the newest request in the running average of service time.
const SERVICE_TIME_WEIGHT: f64 = 0.2;

/// What the operator or the package asked of a model's start gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartGateSettings {
    /// The longest a request waits for its turn before it is refused.
    pub max_wait: Duration,
    /// Requests one replica runs at once. `None`: as many as its backend
    /// says it serves together (its batching policy's `max_requests`).
    pub max_in_flight: Option<usize>,
}

/// The start gate of one loaded model. Requests take a turn with
/// [`StartGate::enter`] and give it back when their [`StartPermit`] is
/// dropped, after the response, a stream included, has ended.
pub struct StartGate {
    model_id: u32,
    max_wait: Duration,
    per_replica: usize,
    state: Mutex<GateState>,
}

#[derive(Default)]
struct GateState {
    running: usize,
    /// Turns there are now: per replica times the healthy replicas, as the
    /// last request to arrive saw them.
    capacity: usize,
    next_arrival: u64,
    /// Waiting requests by priority class, then arrival.
    waiting: BTreeMap<(u8, u64), oneshot::Sender<StartPermit>>,
    /// Running average of how long a request holds its turn, in seconds.
    service_seconds: Option<f64>,
}

impl GateState {
    fn record_service(&mut self, held: Duration) {
        let held = held.as_secs_f64();
        self.service_seconds = Some(match self.service_seconds {
            Some(average) => average + SERVICE_TIME_WEIGHT * (held - average),
            None => held,
        });
    }

    /// When a request with `ahead` requests in front of it is likely to get
    /// a turn: the rounds of turns before it, times the time a turn takes.
    /// Without a measured turn, the wait itself.
    fn retry_after_seconds(&self, ahead: usize, max_wait: Duration) -> u64 {
        let service = self.service_seconds.unwrap_or(max_wait.as_secs_f64());
        let rounds = (ahead + 1) as f64 / self.capacity.max(1) as f64;
        let seconds = (rounds * service).ceil();
        if seconds.is_finite() {
            (seconds as u64).clamp(1, MAX_RETRY_AFTER_SECONDS)
        } else {
            MAX_RETRY_AFTER_SECONDS
        }
    }
}

impl StartGate {
    /// The gate of model `model_id`, whose backend serves
    /// `backend_max_requests` requests together on one replica.
    pub fn new(
        model_id: u32,
        settings: StartGateSettings,
        backend_max_requests: usize,
    ) -> Arc<Self> {
        Arc::new(Self {
            model_id,
            max_wait: settings.max_wait,
            per_replica: settings
                .max_in_flight
                .unwrap_or(backend_max_requests)
                .max(1),
            state: Mutex::new(GateState::default()),
        })
    }

    /// Requests one replica runs at once.
    pub fn per_replica(&self) -> usize {
        self.per_replica
    }

    /// The longest a request waits for its turn.
    pub fn max_wait(&self) -> Duration {
        self.max_wait
    }

    /// Wait for a turn to start a request of `priority` while `replicas`
    /// healthy replicas serve the model. Latency-critical requests get a
    /// turn before throughput ones, and within a class the first to arrive
    /// goes first. Dropping the future gives up the place, or the turn it
    /// was just given.
    pub async fn enter(
        self: &Arc<Self>,
        priority: Priority,
        replicas: usize,
    ) -> Result<StartPermit, StartRefused> {
        let started = Instant::now();
        let (key, mut receiver) = {
            let mut state = self.state.lock();
            state.capacity = self.per_replica.saturating_mul(replicas.max(1));
            // A replica that became healthy brings turns for those waiting.
            self.hand_out(&mut state);
            if state.waiting.is_empty() && state.running < state.capacity {
                state.running += 1;
                return Ok(StartPermit::new(self));
            }
            let key = (priority.engine_metadata_value(), state.next_arrival);
            state.next_arrival += 1;
            let (sender, receiver) = oneshot::channel();
            state.waiting.insert(key, sender);
            (key, receiver)
        };
        let _place = Place { gate: self, key };
        if let Ok(Ok(permit)) = tokio::time::timeout(self.max_wait, &mut receiver).await {
            return Ok(permit);
        }
        let mut state = self.state.lock();
        if state.waiting.contains_key(&key) {
            let ahead = state.waiting.range(..key).count();
            state.waiting.remove(&key);
            return Err(StartRefused {
                model_id: self.model_id,
                waited: started.elapsed(),
                running: state.running,
                ahead,
                retry_after_seconds: state.retry_after_seconds(ahead, self.max_wait),
            });
        }
        // The turn came as the wait ran out.
        drop(state);
        receiver.try_recv().map_err(|_| StartRefused {
            model_id: self.model_id,
            waited: started.elapsed(),
            running: 0,
            ahead: 0,
            retry_after_seconds: 1,
        })
    }

    /// Give back a turn held for `held`, and hand the free turns to the
    /// requests that wait.
    fn release(self: &Arc<Self>, held: Duration) {
        let mut state = self.state.lock();
        state.record_service(held);
        state.running = state.running.saturating_sub(1);
        self.hand_out(&mut state);
    }

    /// Hand the free turns to the requests that wait, best first.
    fn hand_out(self: &Arc<Self>, state: &mut GateState) {
        while state.running < state.capacity {
            let Some((_, sender)) = state.waiting.pop_first() else {
                break;
            };
            state.running += 1;
            if let Err(mut permit) = sender.send(StartPermit::new(self)) {
                // That request has gone: the turn is not taken.
                permit.gate = None;
                state.running -= 1;
            }
        }
    }
}

/// A waiting request's place in the queue, given up when it is dropped.
struct Place<'a> {
    gate: &'a StartGate,
    key: (u8, u64),
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.gate.state.lock().waiting.remove(&self.key);
    }
}

/// A turn to run one request. Dropping it gives the turn back.
pub struct StartPermit {
    gate: Option<Arc<StartGate>>,
    since: Instant,
}

impl StartPermit {
    fn new(gate: &Arc<StartGate>) -> Self {
        Self {
            gate: Some(Arc::clone(gate)),
            since: Instant::now(),
        }
    }
}

impl Drop for StartPermit {
    fn drop(&mut self) {
        if let Some(gate) = self.gate.take() {
            gate.release(self.since.elapsed());
        }
    }
}

/// A request refused because it did not get its turn within the model's
/// wait. It travels as the source of an [`EngineError::Overloaded`], so the
/// transports can answer with its retry hint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartRefused {
    pub model_id: u32,
    /// How long the request waited.
    pub waited: Duration,
    /// Requests that were running when it was refused.
    pub running: usize,
    /// Requests that waited in front of it.
    pub ahead: usize,
    /// When a retry is likely to get a turn.
    pub retry_after_seconds: u64,
}

impl fmt::Display for StartRefused {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "model {} is busy: the request did not start within {:.1}s ({} running, {} waiting \
             ahead of it). Retry in {}s.",
            self.model_id,
            self.waited.as_secs_f64(),
            self.running,
            self.ahead,
            self.retry_after_seconds,
        )
    }
}

impl std::error::Error for StartRefused {}

impl StartRefused {
    /// The refusal as the engine error the inference methods return.
    pub fn into_engine_error(self) -> EngineError {
        EngineError::Overloaded {
            message: self.to_string(),
            source: Some(Box::new(self)),
        }
    }

    /// The refusal `error` carries, if it is one.
    pub fn of(error: &EngineError) -> Option<&StartRefused> {
        let EngineError::Overloaded {
            source: Some(source),
            ..
        } = error
        else {
            return None;
        };
        let source: &(dyn std::error::Error + Send + Sync + 'static) = source.as_ref();
        source.downcast_ref::<StartRefused>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(max_wait_secs: u64, max_in_flight: usize) -> Arc<StartGate> {
        StartGate::new(
            7,
            StartGateSettings {
                max_wait: Duration::from_secs(max_wait_secs),
                max_in_flight: Some(max_in_flight),
            },
            64,
        )
    }

    #[test]
    fn the_backend_decides_the_turns_unless_the_package_does() {
        let settings = StartGateSettings {
            max_wait: Duration::from_secs(10),
            max_in_flight: None,
        };
        assert_eq!(StartGate::new(1, settings, 16).per_replica(), 16);
        assert_eq!(StartGate::new(1, settings, 0).per_replica(), 1);
        let package = StartGateSettings {
            max_in_flight: Some(4),
            ..settings
        };
        assert_eq!(StartGate::new(1, package, 16).per_replica(), 4);
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_waits_for_a_turn_and_gets_the_one_given_back() {
        let gate = gate(10, 1);
        let first = gate
            .enter(Priority::Throughput, 1)
            .await
            .expect("free turn");
        let waiting = tokio::spawn({
            let gate = Arc::clone(&gate);
            async move { gate.enter(Priority::Throughput, 1).await }
        });
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert!(!waiting.is_finished());
        drop(first);
        let second = waiting.await.expect("task").expect("the turn given back");
        assert_eq!(gate.state.lock().running, 1);
        drop(second);
        assert_eq!(gate.state.lock().running, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_that_gets_no_turn_in_time_is_refused_with_a_hint() {
        let gate = gate(10, 2);
        let a = gate.enter(Priority::Throughput, 1).await.unwrap();
        let b = gate.enter(Priority::Throughput, 1).await.unwrap();
        // Each turn takes a little under 4 s. Timers fire on whole
        // milliseconds, so a wait can run a fraction of one over.
        tokio::time::sleep(Duration::from_millis(3900)).await;
        drop((a, b));
        let a = gate.enter(Priority::Throughput, 1).await.unwrap();
        let b = gate.enter(Priority::Throughput, 1).await.unwrap();
        // A latency-critical request arrives a second later and waits in
        // front of this one, until a second after it.
        let ahead = tokio::spawn({
            let gate = Arc::clone(&gate);
            async move {
                tokio::time::sleep(Duration::from_secs(1)).await;
                gate.enter(Priority::LatencyCritical, 1).await
            }
        });

        let refused = gate
            .enter(Priority::Throughput, 1)
            .await
            .err()
            .expect("no turn within 10 s");
        assert_eq!(refused.model_id, 7);
        assert!(
            (Duration::from_secs(10)..Duration::from_millis(10_010)).contains(&refused.waited),
            "{:?}",
            refused.waited
        );
        assert_eq!((refused.running, refused.ahead), (2, 1));
        // Two rounds of 4 s turns are in front of it at two turns a round.
        assert_eq!(refused.retry_after_seconds, 4);
        assert!(ahead.await.unwrap().is_err(), "it waited as long");
        assert!(gate.state.lock().waiting.is_empty());
        drop((a, b));
        assert_eq!(gate.state.lock().running, 0);

        let error = refused.clone().into_engine_error();
        assert!(error.is_overloaded());
        assert_eq!(StartRefused::of(&error), Some(&refused));
        assert!(error.to_string().contains("Retry in 4s"), "{error}");
        assert_eq!(
            StartRefused::of(&EngineError::overloaded("Model pool is overloaded")),
            None
        );
    }

    #[tokio::test(start_paused = true)]
    async fn latency_critical_requests_get_a_turn_first_then_arrival_order() {
        let gate = gate(60, 1);
        let held = gate.enter(Priority::Throughput, 1).await.unwrap();
        let (sender, mut order) = tokio::sync::mpsc::unbounded_channel();
        for (name, priority) in [
            ("throughput 1", Priority::Throughput),
            ("throughput 2", Priority::Throughput),
            ("latency", Priority::LatencyCritical),
        ] {
            let (gate, sender) = (Arc::clone(&gate), sender.clone());
            tokio::spawn(async move {
                let permit = gate.enter(priority, 1).await.expect("a turn");
                sender.send(name).unwrap();
                tokio::time::sleep(Duration::from_secs(1)).await;
                drop(permit);
            });
            tokio::task::yield_now().await;
        }
        drop(held);
        let mut seen = Vec::new();
        for _ in 0..3 {
            seen.push(order.recv().await.unwrap());
        }
        assert_eq!(seen, ["latency", "throughput 1", "throughput 2"]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_that_goes_away_gives_up_its_place() {
        let gate = gate(60, 1);
        let held = gate.enter(Priority::Throughput, 1).await.unwrap();
        let gone = tokio::spawn({
            let gate = Arc::clone(&gate);
            async move { gate.enter(Priority::Throughput, 1).await }
        });
        tokio::task::yield_now().await;
        assert_eq!(gate.state.lock().waiting.len(), 1);
        gone.abort();
        let _ = gone.await;
        assert!(gate.state.lock().waiting.is_empty());
        drop(held);
        assert_eq!(gate.state.lock().running, 0, "the turn is free");
        let _next = gate.enter(Priority::Throughput, 1).await.expect("free");
    }

    #[tokio::test(start_paused = true)]
    async fn more_replicas_give_more_turns() {
        let gate = gate(1, 1);
        let one = gate.enter(Priority::Throughput, 2).await.unwrap();
        let two = gate.enter(Priority::Throughput, 2).await.unwrap();
        assert!(gate.enter(Priority::Throughput, 2).await.is_err());
        drop((one, two));
    }
}
