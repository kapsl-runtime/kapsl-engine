//! Retrieval-augmented generation services.
//!
//! [`RagService`] holds the storage adapters. The remaining modules own
//! document ingestion, retrieval, embedding, and prompt augmentation without
//! reaching into runtime startup configuration.

mod documents;
mod embedding;
mod inference;
mod query;
mod service;
mod types;

pub use inference::{parse_infer_rag_options, validate_infer_rag_options};
pub(crate) use query::normalize_tenant_id;
pub use service::RagService;
pub use types::{InferRagOptions, RagAugmentError, RagQuery};
