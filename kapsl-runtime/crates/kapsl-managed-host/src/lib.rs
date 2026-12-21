//! The host of managed backend packs.
//!
//! A managed pack brings an adapter, an executable that speaks
//! `kapsl-managed-v1` and owns everything about its backend; the backend
//! runs in processes of its own, which the host starts, watches and stops.
//! [`ManagedPackHost`] knows no backend: it is the core's `PackHost` for
//! packs whose manifest says `execution_mode: managed`.
//!
//! [`runner`] is the other end of the protocol for a backend that is an
//! engine in this process: with it, the engine itself is the adapter of a
//! pack that brings a library and no program.
//!
//! The crate is built on `kapsl-engine-core`, which does not depend on it.
//! The process entry point builds the host and installs it in the
//! runtime's resources.

use std::path::{Path, PathBuf};
use std::time::Duration;

mod adapter;
mod child_output;
mod kv_pool;
mod kv_sizing;
mod process_group;
pub mod runner;

pub use adapter::{ManagedPackHost, PreparedManagedPackHost};
#[cfg(unix)]
pub(crate) use process_group::process_group_alive;

/// How long one inference request may take before the host gives up on it.
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// How often a replica's supervisor looks at its backend.
const SUPERVISOR_INTERVAL: Duration = Duration::from_secs(2);
/// Pause after a growth check that unmet KV demand triggered. A backend
/// repeats a waiting reservation every 20 ms; this keeps the supervisor from
/// re-evaluating at that rate while the growth it started is being applied.
const KV_DEMAND_SUPERVISION_GAP: Duration = Duration::from_millis(100);
const SUPERVISOR_BACKOFF: Duration = Duration::from_secs(2);
const MAX_RESTARTS: u32 = 5;
const MAX_CONSECUTIVE_HEALTH_FAILURES: u8 = 15;
/// A pool grows once this share of it is in use, unless the package says
/// otherwise.
const DEFAULT_KV_GROW_UTILIZATION_PERCENT: usize = 80;
/// A pool shrinks once no more than this share of it was in use for
/// [`DEFAULT_KV_SHRINK_IDLE_SECONDS`].
const DEFAULT_KV_SHRINK_UTILIZATION_PERCENT: usize = 25;
const DEFAULT_KV_SHRINK_IDLE_SECONDS: u64 = 60;

pub(crate) fn absolute_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .map_err(|error| format!("resolve {}: {error}", path.display()))
}

pub(crate) fn sanitize_identifier(value: &str) -> String {
    let sanitized = value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '-' || character == '_' {
                character
            } else {
                '-'
            }
        })
        .collect::<String>();
    let sanitized = sanitized.trim_matches('-');
    if sanitized.is_empty() {
        "model".to_string()
    } else {
        sanitized.to_string()
    }
}
