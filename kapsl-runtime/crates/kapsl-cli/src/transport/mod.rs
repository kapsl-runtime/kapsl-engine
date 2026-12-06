//! Inbound adapters. Each module serves the runtime over one protocol.
//! Adapters depend on the runtime; the runtime should not depend on them.
//! (One import still does: `runtime/managed` uses the OpenAI `ChatMessage`
//! wire type from `http`.)

#[cfg(feature = "grpc-server")]
pub(crate) mod grpc;
pub(crate) mod http;
#[cfg(feature = "mcp-server")]
pub(crate) mod mcp;
