//! The core of kapsl-engine: the runtime that loads and serves models.
//!
//! - [`runtime`]: configuration, the memory authority, KV control, the
//!   model lifecycle and the serving path
//! - [`http_client`]: the HTTP client settings every outbound request uses
//! - [`paths`]: how a canonical path is shown
//! - [`notice`]: when a condition that repeats is worth a log line
//! - [`blocking`]: waiting on a backend without stalling the async runtime
//!
//! The `kapsl` executable builds its command line, its features and its
//! protocol adapters (HTTP, gRPC, MCP) on this crate. Two more crates are
//! built on it and reached through ports it defines: the host of signed
//! backend packs (`kapsl-backend-host`) through
//! [`runtime::model::BackendPacks`], and the host of managed packs
//! (`kapsl-managed-host`) through [`runtime::resources::PackHost`]. Nothing
//! here depends on them.

pub mod blocking;
pub mod http_client;
pub mod notice;
pub mod paths;
pub mod runtime;

/// The error type of the engine's fallible entry points.
pub type DynError = Box<dyn std::error::Error + Send + Sync>;
