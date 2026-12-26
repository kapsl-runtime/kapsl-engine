use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct InferRagOptions {
    pub enabled: Option<bool>,
    pub workspace_id: String,
    pub source_id: Option<String>,
    pub source_ids: Option<Vec<String>>,
    pub top_k: Option<usize>,
    pub min_score: Option<f32>,
    pub tenant_id: Option<String>,
    pub max_context_tokens: Option<usize>,
    pub max_chunks: Option<usize>,
    pub max_per_source: Option<usize>,
}

#[derive(Debug)]
pub enum RagAugmentError {
    BadRequest(String),
    Internal(String),
}

impl RagAugmentError {
    pub(super) fn bad_request(message: impl Into<String>) -> Self {
        Self::BadRequest(message.into())
    }

    pub(super) fn internal(message: impl Into<String>) -> Self {
        Self::Internal(message.into())
    }
}

/// Storage-independent query passed to [`super::RagService::query_chunks`].
/// Its `workspace_id` is taken as it is, so trim one that a caller sent.
#[derive(Debug, Clone)]
pub struct RagQuery {
    pub workspace_id: String,
    pub tenant_id: Option<String>,
    pub text: String,
    pub source_id: Option<String>,
    pub source_ids: Option<Vec<String>>,
    pub top_k: Option<usize>,
    pub min_score: Option<f32>,
    pub allowed_users: Vec<String>,
    pub allowed_groups: Vec<String>,
}

impl RagQuery {
    pub(super) fn for_inference(prompt: String, options: &InferRagOptions) -> Self {
        Self {
            workspace_id: options.workspace_id.trim().to_string(),
            tenant_id: options.tenant_id.clone(),
            text: prompt,
            source_id: options.source_id.clone(),
            source_ids: options.source_ids.clone(),
            top_k: options.top_k,
            min_score: options.min_score,
            allowed_users: Vec::new(),
            allowed_groups: Vec::new(),
        }
    }
}
