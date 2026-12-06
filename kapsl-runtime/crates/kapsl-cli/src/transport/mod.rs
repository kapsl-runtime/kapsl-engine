//! Inbound adapters. Each module serves the runtime over one protocol.
//! Adapters depend on the runtime; the runtime does not depend on them.

#[cfg(feature = "grpc-server")]
pub(crate) mod grpc;
pub(crate) mod http;
#[cfg(feature = "mcp-server")]
pub(crate) mod mcp;
