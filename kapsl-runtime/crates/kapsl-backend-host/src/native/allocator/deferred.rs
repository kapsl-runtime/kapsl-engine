//! Memory a pack has freed, held back until a device fence that began after
//! the free.
//!
//! A governed free must not hand a range back while a kernel that used it can
//! still be running. The engine does not know which streams a pack used, so
//! the proof is a fence of the whole CUDA context. Run inside every free, that
//! fence made a pack that frees dozens of ranges per request wait for all the
//! work queued in the process (a streaming model next to it, for one), and it
//! ran with the ledger lock held. It also cannot run while another thread has
//! a stream in capture, so the free failed.
//!
//! Here a free returns at once and the range waits in a quarantine, stamped
//! with the count of frees up to it. One fence that begins after that stamp
//! lets go of every range stamped at or below it. The fence runs on a worker,
//! holds no lock of the ledger or of a pool, and is tried again while it meets
//! a capture. A range goes back to its pool only after such a fence, which is
//! the guarantee the per-free fence gave.

use super::DeviceAllocation;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

type Fence = Box<dyn Fn() -> Result<(), String> + Send + Sync>;

/// How long a fence that keeps meeting a capture is tried again before its
/// error is given.
const CAPTURE_RETRY_LIMIT: Duration = Duration::from_secs(5);
/// The pause between two tries of such a fence.
const CAPTURE_RETRY_PAUSE: Duration = Duration::from_millis(1);
/// The worker's pause after a fence or a release that failed.
const FAILURE_PAUSE: Duration = Duration::from_millis(100);
/// How often the worker logs what it did.
const REPORT_EVERY: Duration = Duration::from_secs(60);

/// Whether a fence failed only because a stream of the context is in capture
/// (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`, and the other capture codes).
/// Waiting for the capture to end and trying again is the answer.
pub(super) fn is_capture_conflict(error: &str) -> bool {
    error.contains("STREAM_CAPTURE")
}

#[derive(Default, Clone, Copy)]
struct Stats {
    frees: u64,
    fences: u64,
    capture_retries: u64,
    release_failures: u64,
    longest_fence: Duration,
}

#[derive(Default)]
struct State {
    /// Frees so far. A freed range is stamped with this count after its free.
    queued: u64,
    /// Every range stamped at or below this has a completed fence behind it
    /// that began after its free.
    fenced: u64,
    pending: VecDeque<(u64, Box<dyn DeviceAllocation>)>,
    worker: bool,
    closed: bool,
    stats: Stats,
}

pub(super) struct DeferredFrees {
    state: Mutex<State>,
    wake: Condvar,
    fence: Fence,
    retry_limit: Duration,
    label: String,
}

impl DeferredFrees {
    pub(super) fn new(label: String, fence: Fence) -> Arc<Self> {
        Self::with_retry_limit(label, fence, CAPTURE_RETRY_LIMIT)
    }

    pub(super) fn with_retry_limit(
        label: String,
        fence: Fence,
        retry_limit: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
            fence,
            retry_limit,
            label,
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Hold `storage` until a fence that begins after this call completes.
    /// Returns at once.
    pub(super) fn defer(self: &Arc<Self>, storage: Box<dyn DeviceAllocation>) {
        let start_worker = {
            let mut state = self.lock();
            state.queued += 1;
            state.stats.frees += 1;
            let stamp = state.queued;
            state.pending.push_back((stamp, storage));
            let start = !state.worker && !state.closed;
            state.worker |= start;
            start
        };
        self.wake.notify_one();
        if start_worker {
            let worker = Arc::clone(self);
            if let Err(error) = std::thread::Builder::new()
                .name(format!("kapsl-fencer-{}", self.label))
                .spawn(move || worker.run())
            {
                self.lock().worker = false;
                log::error!(
                    "native fencer {}: no thread for deferred frees ({error}); fencing in the free",
                    self.label
                );
                if let Err(error) = self.drain() {
                    log::error!("native fencer {}: {error}", self.label);
                }
            }
        }
    }

    /// Whether some freed range waits for its fence.
    pub(super) fn has_pending(&self) -> bool {
        !self.lock().pending.is_empty()
    }

    /// Fence the device, trying again while a stream is in capture.
    pub(super) fn fence(&self) -> Result<(), String> {
        let began = Instant::now();
        loop {
            match (self.fence)() {
                Ok(()) => {
                    let mut state = self.lock();
                    state.stats.fences += 1;
                    state.stats.longest_fence = state.stats.longest_fence.max(began.elapsed());
                    return Ok(());
                }
                Err(error) if is_capture_conflict(&error) && began.elapsed() < self.retry_limit => {
                    self.lock().stats.capture_retries += 1;
                    std::thread::sleep(CAPTURE_RETRY_PAUSE);
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Give back every range freed before this call: a fence, then the
    /// release of each. For when memory is needed or taken back.
    pub(super) fn drain(&self) -> Result<(), String> {
        let target = self.lock().queued;
        self.release_through(target)
    }

    /// Release every range stamped at or below `target`, after a fence that
    /// begins now if none that began after them has completed.
    fn release_through(&self, target: u64) -> Result<(), String> {
        let unfenced = {
            let state = self.lock();
            state.fenced < target
                && state
                    .pending
                    .front()
                    .is_some_and(|(stamp, _)| *stamp <= target)
        };
        if unfenced {
            self.fence()
                .map_err(|error| format!("device fence for freed memory failed: {error}"))?;
            let mut state = self.lock();
            state.fenced = state.fenced.max(target);
        }
        self.release_fenced()
    }

    /// Return the ranges with a fence behind them to their pools. A range
    /// the pool cannot take back stays here, fenced, and is tried again.
    fn release_fenced(&self) -> Result<(), String> {
        let due: Vec<_> = {
            let mut state = self.lock();
            let fenced = state.fenced;
            let mut due = Vec::new();
            while state
                .pending
                .front()
                .is_some_and(|(stamp, _)| *stamp <= fenced)
            {
                due.extend(state.pending.pop_front());
            }
            due
        };
        let mut first_error = None;
        let mut kept = Vec::new();
        for (stamp, storage) in due {
            match storage.free() {
                Ok(()) => {}
                Err(error) => {
                    first_error.get_or_insert(error);
                    kept.push((stamp, storage));
                }
            }
        }
        if !kept.is_empty() {
            let mut state = self.lock();
            state.stats.release_failures += kept.len() as u64;
            for entry in kept.into_iter().rev() {
                state.pending.push_front(entry);
            }
        }
        first_error.map_or(Ok(()), |error| {
            Err(format!("freed memory could not be released: {error}"))
        })
    }

    fn run(self: Arc<Self>) {
        let mut last_report = Instant::now();
        let mut last_failure_log = None::<Instant>;
        loop {
            let target = {
                let mut state = self.lock();
                loop {
                    if state.closed {
                        state.worker = false;
                        return;
                    }
                    if !state.pending.is_empty() {
                        break state.queued;
                    }
                    state = self.wake.wait(state).unwrap_or_else(|p| p.into_inner());
                }
            };
            if let Err(error) = self.release_through(target) {
                if last_failure_log.is_none_or(|at| at.elapsed() > REPORT_EVERY) {
                    log::error!(
                        "native fencer {}: {error}; memory stays held and is tried again",
                        self.label
                    );
                    last_failure_log = Some(Instant::now());
                }
                std::thread::sleep(FAILURE_PAUSE);
            }
            if last_report.elapsed() > REPORT_EVERY {
                self.report();
                last_report = Instant::now();
            }
        }
    }

    fn report(&self) {
        let stats = self.lock().stats;
        if stats.frees == 0 {
            return;
        }
        log::info!(
            "native fencer {}: {} frees, {} fences ({} frees per fence), {} retries on capture, longest fence {} ms, {} release failures",
            self.label,
            stats.frees,
            stats.fences,
            stats.frees / stats.fences.max(1),
            stats.capture_retries,
            stats.longest_fence.as_millis(),
            stats.release_failures
        );
    }

    /// Stop the worker. The ranges still held stay held (see
    /// [`Self::forget_pending`]).
    pub(super) fn close(&self) {
        self.report();
        self.lock().closed = true;
        self.wake.notify_all();
    }

    /// Keep ranges that could not be released from ever being reused: their
    /// charge stays and their addresses stay unavailable, as for a live
    /// allocation that failed to free when its host went away.
    pub(super) fn forget_pending(&self) {
        for (_, storage) in self.lock().pending.drain(..) {
            std::mem::forget(storage);
        }
    }

    #[cfg(test)]
    pub(super) fn stats_for_test(&self) -> (u64, u64, u64, u64) {
        let stats = self.lock().stats;
        (
            stats.frees,
            stats.fences,
            stats.capture_retries,
            stats.release_failures,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::mpsc;

    /// What the next call of the fake fence does.
    enum Outcome {
        Ok,
        Capture,
        Fail(&'static str),
        /// Wait until the test lets it go, then succeed.
        Block(mpsc::Receiver<()>),
        Sleep(Duration),
    }

    #[derive(Default)]
    struct Device {
        /// Fences started, counting from 1: the index of the latest.
        started: AtomicU64,
        /// The highest index among the fences that have completed.
        completed: AtomicU64,
        script: Mutex<VecDeque<Outcome>>,
        /// What the fence does when the script is empty.
        always_capture: std::sync::atomic::AtomicBool,
        released: Mutex<Vec<usize>>,
        dropped: AtomicUsize,
        fail_release: AtomicUsize,
    }

    impl Device {
        fn fence(self: &Arc<Self>) -> Result<(), String> {
            let index = self.started.fetch_add(1, Ordering::AcqRel) + 1;
            let outcome = self.script.lock().unwrap().pop_front();
            let outcome = match outcome {
                Some(outcome) => outcome,
                None if self.always_capture.load(Ordering::Acquire) => Outcome::Capture,
                None => Outcome::Ok,
            };
            match outcome {
                Outcome::Ok => {}
                Outcome::Capture => {
                    return Err("DriverError(CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, \"operation not permitted when stream is capturing\")".into())
                }
                Outcome::Fail(message) => return Err(message.into()),
                Outcome::Block(gate) => {
                    let _ = gate.recv();
                }
                Outcome::Sleep(pause) => std::thread::sleep(pause),
            }
            self.completed.fetch_max(index, Ordering::AcqRel);
            Ok(())
        }

        fn script(&self, outcomes: impl IntoIterator<Item = Outcome>) {
            self.script.lock().unwrap().extend(outcomes);
        }

        fn released(&self) -> Vec<usize> {
            self.released.lock().unwrap().clone()
        }
    }

    /// A range of the fake pool. It checks the rule the quarantine exists for:
    /// when the pool takes it back, a fence that began after its free has
    /// completed.
    struct Range {
        id: usize,
        device: Arc<Device>,
        /// Fences started when the pack freed it.
        freed_after: u64,
    }

    impl DeviceAllocation for Range {
        fn pointer(&self) -> usize {
            self.id
        }
        fn bytes(&self) -> usize {
            1
        }
        fn free(&self) -> Result<(), String> {
            assert!(
                self.device.completed.load(Ordering::Acquire) > self.freed_after,
                "range {} went back to its pool before a fence that began after its free completed",
                self.id
            );
            if self.device.fail_release.load(Ordering::Acquire) > 0 {
                self.device.fail_release.fetch_sub(1, Ordering::AcqRel);
                return Err("the pool refused the range".into());
            }
            self.device.released.lock().unwrap().push(self.id);
            Ok(())
        }
    }

    impl Drop for Range {
        fn drop(&mut self) {
            self.device.dropped.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn quarantine(device: &Arc<Device>) -> Arc<DeferredFrees> {
        quarantine_with(device, CAPTURE_RETRY_LIMIT)
    }

    fn quarantine_with(device: &Arc<Device>, limit: Duration) -> Arc<DeferredFrees> {
        let device = Arc::clone(device);
        DeferredFrees::with_retry_limit("test".into(), Box::new(move || device.fence()), limit)
    }

    fn free(device: &Arc<Device>, deferred: &Arc<DeferredFrees>, id: usize) {
        deferred.defer(Box::new(Range {
            id,
            device: Arc::clone(device),
            freed_after: device.started.load(Ordering::Acquire),
        }));
    }

    fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
        let began = Instant::now();
        while !done() {
            assert!(
                began.elapsed() < Duration::from_secs(10),
                "timed out waiting for {what}"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_free_returns_while_the_fence_is_still_running() {
        let device = Arc::new(Device::default());
        let (open, gate) = mpsc::channel();
        device.script([Outcome::Block(gate)]);
        let deferred = quarantine(&device);
        free(&device, &deferred, 1);
        // The fence has begun and cannot end, and the free has returned.
        wait_for("the fence to begin", || {
            device.started.load(Ordering::Acquire) == 1
        });
        assert!(device.released().is_empty());
        assert!(deferred.has_pending());
        open.send(()).unwrap();
        wait_for("the release", || device.released() == [1]);
        assert!(!deferred.has_pending());
    }

    #[test]
    fn a_range_waits_for_a_fence_that_began_after_its_free() {
        let device = Arc::new(Device::default());
        let (open, gate) = mpsc::channel();
        device.script([Outcome::Block(gate)]);
        let deferred = quarantine(&device);
        free(&device, &deferred, 1);
        wait_for("the first fence to begin", || {
            device.started.load(Ordering::Acquire) == 1
        });
        // Freed after the first fence began: that fence proves nothing for it.
        free(&device, &deferred, 2);
        open.send(()).unwrap();
        wait_for("both releases", || device.released().len() == 2);
        assert_eq!(device.released(), [1, 2]);
        assert!(
            device.started.load(Ordering::Acquire) >= 2,
            "the second range needed its own fence"
        );
    }

    #[test]
    fn one_fence_serves_every_free_before_it() {
        let device = Arc::new(Device::default());
        let (open, gate) = mpsc::channel();
        device.script([Outcome::Block(gate)]);
        let deferred = quarantine(&device);
        free(&device, &deferred, 0);
        wait_for("the fence to begin", || {
            device.started.load(Ordering::Acquire) == 1
        });
        for id in 1..=20 {
            free(&device, &deferred, id);
        }
        open.send(()).unwrap();
        wait_for("all releases", || device.released().len() == 21);
        let (frees, fences, _, _) = deferred.stats_for_test();
        assert_eq!(frees, 21);
        assert!(fences <= 3, "{fences} fences for 21 frees");
    }

    #[test]
    fn a_fence_that_meets_a_capture_is_tried_again_and_no_free_is_rejected() {
        let device = Arc::new(Device::default());
        device.script([Outcome::Capture, Outcome::Capture, Outcome::Ok]);
        let deferred = quarantine(&device);
        free(&device, &deferred, 7);
        wait_for("the release after the capture", || device.released() == [7]);
        let (_, fences, retries, _) = deferred.stats_for_test();
        assert_eq!((fences, retries), (1, 2));
    }

    #[test]
    fn a_capture_that_never_ends_keeps_the_memory_held_and_reports_an_error() {
        let device = Arc::new(Device::default());
        device.always_capture.store(true, Ordering::Release);
        let deferred = quarantine_with(&device, Duration::from_millis(30));
        free(&device, &deferred, 3);
        let error = deferred.drain().unwrap_err();
        assert!(error.contains("STREAM_CAPTURE"), "{error}");
        assert!(device.released().is_empty());
        assert!(deferred.has_pending());
        // The capture ends: the same memory is released by the next drain.
        device.always_capture.store(false, Ordering::Release);
        deferred.drain().unwrap();
        wait_for("the release", || device.released() == [3]);
    }

    #[test]
    fn a_failed_fence_keeps_the_memory_and_the_next_one_releases_it() {
        let device = Arc::new(Device::default());
        device.script([Outcome::Fail("injected fence failure")]);
        let deferred = quarantine(&device);
        free(&device, &deferred, 5);
        wait_for("a release", || device.released() == [5]);
    }

    #[test]
    fn drain_releases_everything_freed_before_it_without_waiting_for_the_worker() {
        let device = Arc::new(Device::default());
        let (open, gate) = mpsc::channel();
        // The worker's own fence never ends; drain brings its own.
        device.script([Outcome::Block(gate)]);
        let deferred = quarantine(&device);
        free(&device, &deferred, 1);
        wait_for("the worker's fence to begin", || {
            device.started.load(Ordering::Acquire) == 1
        });
        free(&device, &deferred, 2);
        free(&device, &deferred, 3);
        deferred.drain().unwrap();
        assert_eq!(device.released(), [1, 2, 3]);
        assert!(!deferred.has_pending());
        open.send(()).unwrap();
    }

    #[test]
    fn a_range_the_pool_refuses_stays_held_fenced_and_is_released_without_another_fence() {
        let device = Arc::new(Device::default());
        device.fail_release.store(1, Ordering::Release);
        let deferred = quarantine(&device);
        free(&device, &deferred, 9);
        wait_for("the release on the second try", || device.released() == [9]);
        let (_, fences, _, failures) = deferred.stats_for_test();
        assert_eq!((fences, failures), (1, 1));
    }

    #[test]
    fn many_threads_freeing_never_see_a_range_released_early() {
        let device = Arc::new(Device::default());
        device.script((0..200).map(|i| Outcome::Sleep(Duration::from_micros(50 * (i % 7)))));
        let deferred = quarantine(&device);
        let handles: Vec<_> = (0..8)
            .map(|thread| {
                let (device, deferred) = (Arc::clone(&device), Arc::clone(&deferred));
                std::thread::spawn(move || {
                    for i in 0..200 {
                        free(&device, &deferred, thread * 1000 + i);
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        deferred.drain().unwrap();
        wait_for("every release", || device.released().len() == 1600);
        let mut seen = device.released();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 1600, "a range was released twice or lost");
    }

    #[test]
    fn closing_stops_the_worker_and_forgetting_keeps_held_memory_unreleased() {
        let device = Arc::new(Device::default());
        let (open, gate) = mpsc::channel();
        device.script([Outcome::Block(gate)]);
        let deferred = quarantine(&device);
        free(&device, &deferred, 1);
        wait_for("the fence to begin", || {
            device.started.load(Ordering::Acquire) == 1
        });
        deferred.close();
        deferred.forget_pending();
        open.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        assert!(device.released().is_empty());
        assert_eq!(
            device.dropped.load(Ordering::Acquire),
            0,
            "forgotten memory is not dropped"
        );
        assert!(!deferred.has_pending());
    }

    #[test]
    fn a_capture_is_recognised_by_its_code() {
        assert!(is_capture_conflict(
            "DriverError(CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, \"operation not permitted when stream is capturing\")"
        ));
        assert!(is_capture_conflict("CUDA_ERROR_STREAM_CAPTURE_INVALIDATED"));
        assert!(!is_capture_conflict("CUDA_ERROR_ILLEGAL_ADDRESS"));
    }
}
