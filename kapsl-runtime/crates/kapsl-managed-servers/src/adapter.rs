//! The engine side of a managed backend pack.
//!
//! A managed pack is an executable, the adapter, that the engine starts and
//! talks to over `kapsl-managed-v1`. The adapter owns everything about its
//! backend: finding its runtime, building the backend's command line and
//! starting the backend's own processes. The engine owns the adapter's
//! process group, its deadlines and its memory admission.
//!
//! This module knows no backend. It holds the adapter process, the
//! connection to it, the calls the engine makes on it, the `Engine` of one
//! replica and the host the runtime asks for such engines.

mod channel;
mod engine;
mod host;
mod process;
mod session;

pub use host::ManagedPackHost;
