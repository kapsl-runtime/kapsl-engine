//! How an adapter is started and stopped, whatever it runs in.
//!
//! The session, the supervisor and the replica know an adapter only by these
//! traits. Where it runs is the business of the launcher that started it: a
//! process group of this system, see [`super::process`], or a container, see
//! [`super::container`].

use super::device_numbers::DeviceNumbers;
use super::process::AdapterProcessSpec;
use kapsl_engine_core::runtime::resources::{Placement, RunningBackend};
use std::io::{self, Read, Write};
use std::process::ExitStatus;

/// Starts adapters.
pub(crate) trait AdapterLauncher: Send + Sync {
    /// Start the adapter of `spec`. When this fails, nothing of the adapter
    /// is left running.
    fn launch(&self, spec: &AdapterProcessSpec) -> io::Result<LaunchedAdapter>;

    /// Where the adapters this launcher starts run.
    fn placement(&self) -> Placement {
        Placement::Process
    }
}

/// An adapter that was started, and the connection to it.
pub(crate) struct LaunchedAdapter {
    pub(crate) adapter: Box<dyn RunningAdapter>,
    /// The adapter's standard output, where its answers arrive.
    pub(crate) answers: Box<dyn Read + Send>,
    /// The adapter's standard input, where commands go.
    pub(crate) commands: Box<dyn Write + Send>,
    /// How the adapter numbers its devices where it runs.
    pub(crate) devices: DeviceNumbers,
}

/// A running adapter and everything it started. Dropping it stops it.
pub(crate) trait RunningAdapter: Send + Sync {
    /// The adapter's exit status, if it has exited.
    fn try_wait(&self) -> io::Result<Option<ExitStatus>>;

    /// Stop the adapter and everything it started. Stopping a stopped
    /// adapter checks again.
    ///
    /// Returns whether all of it is proven gone. `false` means something may
    /// still hold the replica's memory, so the caller must not free it.
    fn stop(&self) -> bool;

    /// The process or the container the adapter was started in, as a person
    /// finds it on the machine. `None` for an adapter that runs in neither.
    fn running(&self) -> Option<RunningBackend> {
        None
    }
}
