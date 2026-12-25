//! The engine side of a managed backend pack.
//!
//! A managed pack is an executable, the adapter, that the engine starts and
//! talks to over `kapsl-managed-v1`. The adapter owns everything about its
//! backend: finding its runtime, building the backend's command line and
//! starting the backend's own processes. The engine owns starting and
//! stopping the adapter, its deadlines and its memory admission.
//!
//! This module knows no backend. It holds the launcher that starts and
//! stops the adapter, the connection to it, the calls the engine makes on
//! it, one replica with the supervisor that replaces a failed adapter, the
//! `Engine` of a replica and the host the runtime asks for such engines.

mod channel;
#[cfg(target_os = "linux")]
mod container;
mod device_numbers;
mod elastic_memory;
mod engine;
mod gauges;
mod host;
mod kv;
mod kv_resize;
mod launch;
mod launcher;
mod lifecycle;
mod process;
mod replica;
mod session;
mod supervisor;

pub use host::{ManagedPackHost, PreparedManagedPackHost};
