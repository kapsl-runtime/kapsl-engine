//! The core of kapsl-engine: the runtime that loads and serves models, and the
//! backends it runs them on.
//!
//! - [`runtime`]: configuration, the memory authority, KV control, managed
//!   backend processes, the model lifecycle and the serving path
//! - [`backend`]: serving-backend selection, signed backend packs, offline
//!   bundles and the native pack host
//!
//! The `kapsl` executable builds its command line, its features and its
//! protocol adapters (HTTP, gRPC, MCP) on this crate. Nothing here depends on
//! them.

pub mod backend;
pub mod runtime;

/// The error type of the engine's fallible entry points.
pub type DynError = Box<dyn std::error::Error + Send + Sync>;
