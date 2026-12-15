//! Inbound adapters. Each module serves the runtime over one protocol.
//! Adapters depend on the runtime; the runtime does not depend on them.
//! The HTTP adapter is its own crate, `kapsl-http`.

#[cfg(feature = "grpc-server")]
pub(crate) mod grpc;
#[cfg(feature = "mcp-server")]
pub(crate) mod mcp;
pub(crate) mod native;
