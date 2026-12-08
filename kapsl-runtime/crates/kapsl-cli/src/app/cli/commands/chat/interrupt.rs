//! Ctrl+C in an interactive chat: the first press during a reply stops the
//! reply; a press at the prompt, or a second one during a reply, leaves with
//! the usual exit status 130.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub(super) struct Interrupt {
    replying: Arc<AtomicBool>,
    /// The stop flag of the current reply. Every reply gets a new one, so a
    /// stopped reply's reader thread keeps seeing its stop after the next
    /// reply begins.
    stop: Arc<Mutex<Arc<AtomicBool>>>,
}

impl Interrupt {
    /// Takes over Ctrl+C for the rest of the process. The listener runs on
    /// the Tokio runtime the command line already started; without one,
    /// Ctrl+C keeps its default behaviour and simply ends the process.
    pub(super) fn install() -> Self {
        let interrupt = Self {
            replying: Arc::new(AtomicBool::new(false)),
            stop: Arc::new(Mutex::new(Arc::new(AtomicBool::new(false)))),
        };
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let replying = interrupt.replying.clone();
            let stop = interrupt.stop.clone();
            runtime.spawn(async move {
                while tokio::signal::ctrl_c().await.is_ok() {
                    let current = lock(&stop).clone();
                    if !press_stops_reply(&replying, &current) {
                        eprintln!();
                        std::process::exit(130);
                    }
                }
            });
        }
        interrupt
    }

    /// Marks a reply as streaming; returns its stop flag, to be shared with
    /// the thread reading the stream.
    pub(super) fn begin_reply(&self) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        *lock(&self.stop) = flag.clone();
        self.replying.store(true, Ordering::SeqCst);
        flag
    }

    pub(super) fn end_reply(&self) {
        self.replying.store(false, Ordering::SeqCst);
    }

    /// Call when the prompt read returns end-of-input. On Windows a console
    /// read interrupted by Ctrl+C returns end-of-input too; the pause lets
    /// the listener claim that press and exit with 130 instead of the
    /// session ending as if Ctrl+D had been pressed.
    pub(super) fn settle_end_of_input(&self) {
        #[cfg(windows)]
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

fn lock(stop: &Mutex<Arc<AtomicBool>>) -> std::sync::MutexGuard<'_, Arc<AtomicBool>> {
    // The guarded value is a pointer swap; a panic elsewhere cannot leave it
    // half-written.
    stop.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Whether a Ctrl+C press only stops the current reply. `false` means the
/// process should leave: nothing is streaming, or a stop was already asked.
fn press_stops_reply(replying: &AtomicBool, stop: &AtomicBool) -> bool {
    replying.load(Ordering::SeqCst) && !stop.swap(true, Ordering::SeqCst)
}

#[cfg(test)]
mod tests {
    use super::{press_stops_reply, Interrupt};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    fn interrupt() -> Interrupt {
        Interrupt {
            replying: Arc::new(AtomicBool::new(false)),
            stop: Arc::new(Mutex::new(Arc::new(AtomicBool::new(false)))),
        }
    }

    #[test]
    fn the_first_press_stops_a_reply_and_the_second_leaves() {
        let replying = AtomicBool::new(true);
        let stop = AtomicBool::new(false);
        assert!(press_stops_reply(&replying, &stop));
        assert!(stop.load(Ordering::SeqCst));
        assert!(!press_stops_reply(&replying, &stop));
    }

    #[test]
    fn a_press_at_the_prompt_leaves() {
        assert!(!press_stops_reply(
            &AtomicBool::new(false),
            &AtomicBool::new(false)
        ));
    }

    #[test]
    fn a_stopped_reply_stays_stopped_when_the_next_one_begins() {
        let interrupt = interrupt();
        let first = interrupt.begin_reply();
        first.store(true, Ordering::SeqCst);
        interrupt.end_reply();
        let second = interrupt.begin_reply();
        assert!(
            first.load(Ordering::SeqCst),
            "the old reader must still stop"
        );
        assert!(!second.load(Ordering::SeqCst));
    }
}
