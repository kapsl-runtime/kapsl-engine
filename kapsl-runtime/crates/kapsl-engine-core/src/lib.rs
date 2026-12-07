//! The core of kapsl-engine: the runtime that loads and serves models.
//!
//! - [`runtime`]: configuration, the memory authority, KV control, managed
//!   backend processes, the model lifecycle and the serving path
//! - [`http_client`]: the HTTP client settings every outbound request uses
//!
//! The `kapsl` executable builds its command line, its features and its
//! protocol adapters (HTTP, gRPC, MCP) on this crate, and so does the host
//! of signed backend packs (`kapsl-backend-host`), which the model
//! lifecycle reaches through [`runtime::model::BackendPacks`]. Nothing here
//! depends on them.

pub mod http_client;
pub mod runtime;

/// The error type of the engine's fallible entry points.
pub type DynError = Box<dyn std::error::Error + Send + Sync>;
