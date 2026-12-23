//! The supervisor of one replica: it replaces an adapter that failed.
//!
//! A model that serves is looked at on every tick. Its adapter failed when
//! the process exited, when the connection to it closed, when it failed
//! several health checks in a row, or when it did not end a request it was
//! told to cancel. A failed adapter is stopped with everything it started.
//! Only when all of it is proven gone is its memory free, and only then is
//! a new adapter started and the model loaded again, inside the memory the
//! runtime admitted for it. A replica that keeps failing is given up.

use super::elastic_memory::Obstacle as MemoryObstacle;
use super::kv_resize::{self, Obstacle, Resize, ResizeWatch};
use super::replica::{ManagedReplica, ModelReports, Phase, Sampled, KV_ACTIVATION_POLL};
use super::session::{AdapterSession, CONTROL_DEADLINE};
use crate::{
    MAX_CONSECUTIVE_HEALTH_FAILURES, MAX_RESTARTS, SUPERVISOR_BACKOFF, SUPERVISOR_INTERVAL,
};
use kapsl_engine_api::{EngineError, MemoryDomain, MemoryReport};
use std::collections::VecDeque;
use std::io;
use std::path::Path;
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long the connection to a stopped adapter gets to end.
const CLOSE_WAIT: Duration = Duration::from_secs(2);

/// How a host supervises the adapters of its replicas.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Supervision {
    /// How often an adapter is looked at.
    pub(crate) interval: Duration,
    /// Failed health checks in a row before an adapter is replaced.
    pub(crate) health_failures: u8,
    /// How long an adapter has to end a request it was told to cancel.
    pub(crate) cancel_grace: Duration,
    /// The pause between stopping an adapter and starting the next one.
    pub(crate) backoff: Duration,
    /// How many restarts within `restart_window` a replica gets.
    pub(crate) max_restarts: u32,
    pub(crate) restart_window: Duration,
}

impl Default for Supervision {
    fn default() -> Self {
        Self {
            interval: SUPERVISOR_INTERVAL,
            health_failures: MAX_CONSECUTIVE_HEALTH_FAILURES,
            cancel_grace: CONTROL_DEADLINE,
            backoff: SUPERVISOR_BACKOFF,
            max_restarts: MAX_RESTARTS,
            restart_window: Duration::from_secs(600),
        }
    }
}

/// The running supervisor of a replica.
pub(super) struct Watch {
    wake: SyncSender<()>,
    thread: JoinHandle<()>,
}

impl Watch {
    pub(super) fn start(replica: &Arc<ManagedReplica>, policy: Supervision) -> io::Result<Self> {
        // One pending wake-up is enough: a tick looks at everything.
        let (wake, woken) = sync_channel(1);
        let launch = replica.launch();
        let name = format!(
            "kapsl-adapter-{}-{}-watch",
            launch.model_id, launch.replica_id
        );
        let replica = Arc::downgrade(replica);
        let thread = std::thread::Builder::new()
            .name(name)
            .spawn(move || supervise(&replica, &woken, &policy))?;
        Ok(Self { wake, thread })
    }

    /// Look at the adapter now and not at the next tick.
    pub(super) fn wake(&self) {
        let _ = self.wake.try_send(());
    }

    /// End the supervisor and wait until it has stopped what it started.
    pub(super) fn end(self) {
        drop(self.wake);
        if self.thread.join().is_err() {
            log::error!("the supervisor of an adapter panicked");
        }
    }
}

/// What a look at a replica found.
enum Look {
    Fine,
    /// The adapter failed, for this reason.
    Replace(String),
    /// The replica needs no supervisor any more.
    Done,
}

fn supervise(replica: &Weak<ManagedReplica>, woken: &Receiver<()>, policy: &Supervision) {
    let mut health_failures = 0_u8;
    let mut restarts = VecDeque::new();
    let mut resize = ResizeWatch::default();
    // A look is due one interval after the one before. Waking for KV
    // demand in between leaves that alone, so a pool that keeps turning a
    // reservation away cannot hold up the health checks.
    let mut next_look = Instant::now() + policy.interval;
    loop {
        let until_look = next_look.saturating_duration_since(Instant::now());
        let woke = match woken.recv_timeout(until_look) {
            // A look that is due comes before anything else.
            Ok(()) => !until_look.is_zero(),
            Err(RecvTimeoutError::Timeout) => false,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let Some(replica) = replica.upgrade() else {
            return;
        };
        let for_kv_demand = replica.take_kv_demand();
        if woke && for_kv_demand && replica.current().channel().closed_reason().is_none() {
            replica.resize_on_demand(&mut resize);
            continue;
        }
        match replica.look(&mut health_failures, &mut resize, policy) {
            Look::Fine => {}
            Look::Done => return,
            Look::Replace(reason) => {
                health_failures = 0;
                if !replica.replace_adapter(reason, woken, policy, &mut restarts) {
                    return;
                }
                // The new backend registers a new pool.
                resize = ResizeWatch::default();
            }
        }
        next_look = Instant::now() + policy.interval;
    }
}

/// Why `planned` does not fit into `admitted`, if it does not.
fn exceeds(planned: &MemoryReport, admitted: &MemoryReport) -> Option<String> {
    let mut seen: Vec<&MemoryDomain> = Vec::new();
    for allocation in &planned.allocations {
        let domain = &allocation.domain;
        if seen.contains(&domain) {
            continue;
        }
        seen.push(domain);
        let needs = planned.bytes_for_domain(domain);
        let admitted = admitted.bytes_for_domain(domain);
        if needs > admitted {
            return Some(format!(
                "the model now needs {needs} bytes of {domain:?} memory, and {admitted} were \
                 admitted for it"
            ));
        }
    }
    None
}

impl ManagedReplica {
    fn look(
        &self,
        health_failures: &mut u8,
        resize: &mut ResizeWatch,
        policy: &Supervision,
    ) -> Look {
        let session = {
            let state = self.state.lock();
            match state.phase {
                Phase::Running => {}
                Phase::Restarting(_) => return Look::Fine,
                Phase::Failed(_) | Phase::Stopped => return Look::Done,
            }
            // Until the model serves, a failure is the error of the caller
            // that starts or loads it.
            if state.loaded.is_none() {
                *health_failures = 0;
                return Look::Fine;
            }
            self.current()
        };
        match session.exit_status() {
            Ok(None) => {}
            Ok(Some(status)) => return Look::Replace(format!("its adapter exited ({status})")),
            Err(error) => {
                return Look::Replace(format!("its adapter's process cannot be read: {error}"))
            }
        }
        if let Some(reason) = session.channel().closed_reason() {
            return Look::Replace(format!("the connection to its adapter closed: {reason}"));
        }
        if self.ignores_cancel(policy.cancel_grace) {
            return Look::Replace(format!(
                "its adapter did not end a cancelled request within {:?}",
                policy.cancel_grace
            ));
        }
        let health = session
            .health()
            .and_then(|()| self.confirm_kv())
            .and_then(|()| self.resize_kv(resize))
            .and_then(|()| self.resize_memory(&session));
        let failure = health.clone().err();
        self.state.lock().health = Sampled::now(health);
        let Some(failure) = failure else {
            *health_failures = 0;
            return Look::Fine;
        };
        // A pool the control plane fenced does not come back on this adapter.
        if let Some(fenced) = self.kv_pool_fenced() {
            return Look::Replace(fenced);
        }
        // Nor does an adapter whose memory nobody knows any more.
        if let Some(lost) = self.elastic_memory_lost() {
            return Look::Replace(lost);
        }
        *health_failures = health_failures.saturating_add(1);
        if *health_failures < policy.health_failures {
            return Look::Fine;
        }
        Look::Replace(format!(
            "{} health checks in a row failed, the last with: {failure}",
            *health_failures
        ))
    }

    /// Find the backend of a healthy adapter ready on the KV control plane
    /// and publish that, so the replica is given requests. A backend whose
    /// KV memory was taken away is not ready, and that counts like a failed
    /// health check: the adapter is replaced when it lasts.
    fn confirm_kv(&self) -> Result<(), String> {
        let was_registered = self
            .state
            .lock()
            .kv_gate
            .is_some_and(|gate| gate.registered);
        let gate = self.kv_gate(was_registered)?;
        let mut state = self.state.lock();
        if state.loaded.is_some() {
            state.kv_gate = gate;
        }
        Ok(())
    }

    /// Read the KV pool of the replica's backend and start the resize it
    /// needs. Only a pool the engine can resize has one. A growth the
    /// devices have no room for is reported to the runtime, which may free
    /// memory for it. What keeps the pool from growing is logged.
    fn resize_kv(&self, watch: &mut ResizeWatch) -> Result<(), String> {
        let Some(kv) = &self.launch().kv else {
            return Ok(());
        };
        let Some(coordinator) = kv.coordinator() else {
            return Ok(());
        };
        let Some(policy) = &self.launch().resize_policy else {
            return Ok(());
        };
        let resized = kv_resize::step(&*coordinator, self.participant_base(), policy, watch)
            .map_err(|error| format!("the live resize of its backend's KV pool failed: {error}"))?;
        match resized {
            Resize::Nothing => {}
            Resize::Started { generation, target } => {
                watch.obstacle = Default::default();
                log::info!(
                    "resizing the KV pool of {} to {target} blocks (generation {generation})",
                    self.label()
                );
            }
            Resize::AtMaximum { maximum, unmet } => {
                if watch.obstacle.is_due(Obstacle::Maximum) {
                    log::info!(
                        "the KV pool of {} holds its maximum of {maximum} blocks, and a waiting \
                         request needs {unmet} more",
                        self.label()
                    );
                }
            }
            Resize::GrowthRefused { missing, reason } if missing.is_empty() => {
                if watch.obstacle.is_due(Obstacle::NoSpareRoom) {
                    log::info!(
                        "the KV pool of {} is filling up and has no room to grow: {reason}",
                        self.label()
                    );
                }
            }
            Resize::GrowthRefused { missing, reason } => {
                if watch.obstacle.is_due(Obstacle::NoRoom) {
                    log::info!(
                        "the KV pool of {} has no room to grow for a waiting request, so other \
                         models are asked for {missing:?}: {reason}",
                        self.label()
                    );
                }
                self.launch().growth.refused(self.model_id(), missing);
            }
        }
        Ok(())
    }

    /// Read the memory demand of the replica's adapter and replace the
    /// model's grant when an elastic allocation should grow or shrink. Only
    /// a pack with elastic memory has any. A growth the devices have no
    /// room for is reported to the runtime, which may free memory for it.
    /// What keeps an allocation from growing is logged.
    fn resize_memory(&self, session: &AdapterSession) -> Result<(), String> {
        let Some(elastic) = self.elastic() else {
            return Ok(());
        };
        let planned = self.state.lock().planned.clone().unwrap_or_default();
        let mut elastic = elastic.lock();
        let step = elastic
            .step(&self.elastic_control(session), &planned, Instant::now())
            .map_err(|error| format!("its elastic memory cannot be resized: {error}"))?;
        if let Some(resized) = step.resized {
            elastic.obstacle = Default::default();
            log::info!(
                "the elastic memory of {} grew by {} bytes and shrank by {}",
                self.label(),
                resized.grown_bytes,
                resized.shrunk_bytes
            );
        }
        if let Some(reason) = step.declined {
            if elastic.obstacle.is_due(MemoryObstacle::Declined) {
                log::info!(
                    "the adapter of {} did not follow a new memory grant and holds what it \
                     held: {reason}",
                    self.label()
                );
            }
        }
        let Some(refused) = step.refused else {
            return Ok(());
        };
        if refused.missing.is_empty() {
            if elastic.obstacle.is_due(MemoryObstacle::NoSpareRoom) {
                log::info!(
                    "the elastic memory of {} could use more and has no room to grow: {}",
                    self.label(),
                    refused.reason
                );
            }
            return Ok(());
        }
        if elastic.obstacle.is_due(MemoryObstacle::NoRoom) {
            log::info!(
                "the elastic memory of {} has no room to grow for waiting work, so other \
                 models are asked for {:?}: {}",
                self.label(),
                refused.missing,
                refused.reason
            );
        }
        drop(elastic);
        self.launch()
            .growth
            .refused(self.model_id(), refused.missing);
        Ok(())
    }

    /// Why the replica's adapter cannot go on: it gave no usable answer to a
    /// new memory grant, so nobody knows what it holds.
    fn elastic_memory_lost(&self) -> Option<String> {
        let lost = self.elastic()?.lock().lost()?.to_string();
        Some(format!(
            "its adapter did not answer a new memory grant: {lost}"
        ))
    }

    /// A reservation was turned away for lack of mapped KV memory. Grow the
    /// pool of the replica's backend now if it is the one. What this
    /// cannot do, the next look does or reports.
    fn resize_on_demand(&self, watch: &mut ResizeWatch) {
        {
            let state = self.state.lock();
            if !matches!(state.phase, Phase::Running)
                || state.loaded.is_none()
                || self.kv_withdrawn(&state).is_some()
            {
                return;
            }
        }
        if let Err(error) = self.resize_kv(watch) {
            log::debug!("{}: {error}; the next look tries again", self.label());
        }
    }

    /// Why the pool of the replica's backend cannot serve again, if the KV
    /// control plane fenced it after a resize that failed.
    fn kv_pool_fenced(&self) -> Option<String> {
        let coordinator = self.launch().kv.as_ref()?.coordinator()?;
        let failure = coordinator
            .managed_resize_snapshot(self.participant_base())
            .ok()??
            .failure?;
        Some(format!(
            "the KV control plane fenced the pool of its backend after a resize failed: {failure}"
        ))
    }

    /// Stop the failed adapter, start a new one and load the model again.
    ///
    /// Returns whether the replica serves again. `false` ends the
    /// supervisor: the replica was stopped, or it is given up.
    fn replace_adapter(
        &self,
        mut reason: String,
        woken: &Receiver<()>,
        policy: &Supervision,
        restarts: &mut VecDeque<Instant>,
    ) -> bool {
        loop {
            let (failed, model_path) = {
                let mut state = self.state.lock();
                if matches!(state.phase, Phase::Stopped) {
                    return false;
                }
                state.phase = Phase::Restarting(reason.clone());
                (self.current(), state.loaded.clone())
            };
            log::error!("{}: {reason}; stopping its process group", self.label());
            // The requests the adapter was working on fail when its
            // connection closes, and what they hold is released.
            if !failed.stop() {
                self.give_up(
                    format!(
                        "{reason}; its process group could not be proven gone, so its memory \
                         stays charged"
                    ),
                    false,
                );
                return false;
            }
            // With its group gone the adapter's connection ends, and nothing
            // of the old adapter is in flight any more.
            let closed_by = Instant::now() + CLOSE_WAIT;
            while failed.channel().closed_reason().is_none() && Instant::now() < closed_by {
                std::thread::sleep(Duration::from_millis(5));
            }
            // The old adapter holds nothing any more: what was charged for
            // its elastic memory is free, and the new adapter loads the
            // model at its smallest steps.
            self.reset_elastic_memory();
            // What the old backend registered with the KV control plane goes
            // before a new backend registers under the same name.
            if let Err(error) = self.launch().retire_kv() {
                self.give_up(
                    format!("{reason}; its KV participants could not be retired: {error}"),
                    true,
                );
                return false;
            }

            let now = Instant::now();
            while restarts
                .front()
                .is_some_and(|at| now.duration_since(*at) > policy.restart_window)
            {
                restarts.pop_front();
            }
            if restarts.len() >= policy.max_restarts as usize {
                self.give_up(
                    format!(
                        "{reason}; it was already restarted {} time(s) within {:?}",
                        restarts.len(),
                        policy.restart_window
                    ),
                    true,
                );
                return false;
            }
            restarts.push_back(now);
            if matches!(
                woken.recv_timeout(policy.backoff),
                Err(RecvTimeoutError::Disconnected)
            ) {
                return false;
            }

            log::warn!(
                "starting the adapter of {} again (restart {} of {} within {:?})",
                self.label(),
                restarts.len(),
                policy.max_restarts,
                policy.restart_window
            );
            let started = match self.launch().start() {
                Ok(session) => Arc::new(session),
                Err(error) => {
                    reason = format!("its adapter could not be started again: {error}");
                    continue;
                }
            };
            {
                let mut state = self.state.lock();
                if matches!(state.phase, Phase::Stopped) {
                    // The replica was stopped meanwhile. Nothing serves on
                    // the new adapter, so it is stopped here.
                    drop(state);
                    if !started.stop() {
                        self.state.lock().orphans.push(started);
                    }
                    return false;
                }
                // Published before the load, so that stopping the replica
                // stops this adapter too.
                self.replace_session(Arc::clone(&started));
                state.health = Sampled::never(Ok(()));
            }
            if let Some(model_path) = model_path {
                if let Err(error) = self.reload(&started, &model_path) {
                    reason = format!("its new adapter did not load the model: {error}");
                    continue;
                }
            }
            {
                let mut state = self.state.lock();
                if matches!(state.phase, Phase::Stopped) {
                    return false;
                }
                state.phase = Phase::Running;
            }
            log::info!("{} serves again", self.label());
            return true;
        }
    }

    /// Load the model into a newly started adapter. The runtime admitted the
    /// model's memory once and still holds it, so the new plan has to fit
    /// into that.
    fn reload(&self, session: &AdapterSession, model_path: &Path) -> Result<(), EngineError> {
        let admitted = self.state.lock().planned.clone().unwrap_or_default();
        let planned = session.planned_memory(model_path)?;
        if let Some(reason) = exceeds(&planned, &admitted) {
            return Err(EngineError::resource_exhausted(reason));
        }
        session.load_blocking(model_path, self.grant(session, Vec::new(), planned))?;
        let loaded_at = Instant::now();
        let kv_gate = loop {
            if let Some(gate) = self.kv_gate_of_load(loaded_at) {
                break gate.map_err(EngineError::backend)?;
            }
            std::thread::sleep(KV_ACTIVATION_POLL);
        };
        let reports = ModelReports::read(session)?;
        let mut state = self.state.lock();
        state.kv_gate = kv_gate;
        reports.store(&mut state);
        Ok(())
    }

    fn give_up(&self, reason: String, memory_is_free: bool) {
        log::error!("{} is not restarted: {reason}", self.label());
        self.launch().end_kv_launcher();
        let mut state = self.state.lock();
        if matches!(state.phase, Phase::Stopped) {
            return;
        }
        if memory_is_free {
            state.actual = Sampled::never(MemoryReport::default());
        }
        state.phase = Phase::Failed(reason);
    }
}
