//! When a condition that repeats is worth a log line.

use std::time::{Duration, Instant};

/// How often a condition that lasts is said again.
const REPEAT: Duration = Duration::from_secs(60);

/// Paces the log lines of a condition that is found many times a second.
///
/// A line is due when the condition starts, when it becomes another one, and
/// once a minute while it lasts.
#[derive(Debug)]
pub struct RepeatingNotice<K> {
    said: Option<(K, Instant)>,
}

impl<K> Default for RepeatingNotice<K> {
    fn default() -> Self {
        Self { said: None }
    }
}

impl<K: PartialEq> RepeatingNotice<K> {
    /// Whether to log `what` now. The caller then does.
    pub fn is_due(&mut self, what: K) -> bool {
        self.is_due_at(what, Instant::now())
    }

    fn is_due_at(&mut self, what: K, now: Instant) -> bool {
        let repeated = self
            .said
            .as_ref()
            .is_some_and(|(said, at)| *said == what && now.duration_since(*at) < REPEAT);
        if !repeated {
            self.said = Some((what, now));
        }
        !repeated
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lasting_condition_is_said_once_a_minute() {
        let mut notice = RepeatingNotice::default();
        let start = Instant::now();
        assert!(notice.is_due_at("full", start));
        assert!(!notice.is_due_at("full", start + Duration::from_secs(59)));
        assert!(notice.is_due_at("full", start + REPEAT));
        assert!(!notice.is_due_at("full", start + REPEAT + Duration::from_secs(1)));
    }

    #[test]
    fn another_condition_is_said_at_once() {
        let mut notice = RepeatingNotice::default();
        let now = Instant::now();
        assert!(notice.is_due_at("full", now));
        assert!(notice.is_due_at("at its maximum", now));
        assert!(!notice.is_due_at("at its maximum", now));
    }
}
