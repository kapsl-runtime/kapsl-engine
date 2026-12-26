//! The HTTP adapter of kapsl-engine.
//!
//! [`server::start_http_server`] builds every route and serves it: the model
//! and inference API, the OpenAI-compatible API, authentication and access
//! management, RAG, extensions, metrics, system information and the embedded
//! dashboard. The routes call `kapsl-engine-core` for models and inference and
//! `kapsl-auth` for every access decision.
//!
//! What the adapter cannot do itself it asks for through a trait the
//! application implements: [`engine::PackageOperations`] for the packaging
//! routes.
//!
//! [`model_views`] holds the types the model routes write, which clients
//! such as `kapsl list` read back, and [`memory_views`] those of the memory
//! authority and of a model's start, which `kapsl add-model` also reads.

pub(crate) mod auth;
pub mod engine;
pub mod extension_service;
pub(crate) mod extensions;
pub mod infer_adapter;
pub mod memory_views;
pub(crate) mod metrics;
pub mod model_views;
pub(crate) mod models;
pub(crate) mod openai;
pub(crate) mod rag;
pub(crate) mod rag_service;
pub(crate) mod reply;
pub mod server;
pub(crate) mod static_files;
pub(crate) mod system;

/// What the tests of the `kapsl` package need to check one access policy
/// across protocols.
#[cfg(feature = "test-util")]
pub mod test_util {
    pub use crate::auth::{api_auth_filter, build_auth_routes};
}

#[cfg(test)]
mod route_tests;
