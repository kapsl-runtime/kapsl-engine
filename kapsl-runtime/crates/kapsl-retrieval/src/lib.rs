//! Retrieval for kapsl-engine.
//!
//! [`rag::RagService`] stores documents, finds the chunks that answer a query
//! and augments the prompt of an inference request with them.
//! [`extensions::ExtensionService`] installs extensions and runs their
//! connectors, whose documents go into that store.
//!
//! The application opens both and hands them to the HTTP adapter, whose
//! routes only decode a request, call them and encode the result. The stores
//! and the runtimes of the connectors are those of the SDK's `kapsl-rag`.

pub mod extensions;
pub mod rag;
