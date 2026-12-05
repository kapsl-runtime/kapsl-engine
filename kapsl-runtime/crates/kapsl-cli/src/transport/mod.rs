//! Inbound adapters. Each module serves the runtime over one protocol and
//! depends on the runtime, never the other way round.

#[cfg(feature = "grpc-server")]
pub(crate) mod grpc;
#[cfg(feature = "mcp-server")]
pub(crate) mod mcp;
