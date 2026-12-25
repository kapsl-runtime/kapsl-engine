use kapsl_engine_core::runtime::model::BackendRequest;
use kapsl_engine_core::runtime::resources::Placement;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct PackageKapslRequest {
    pub model_path: String,
    pub output_path: Option<String>,
    pub project_name: Option<String>,
    pub framework: Option<String>,
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub task: Option<String>,
    #[serde(default)]
    pub serving_backend: Option<BackendRequest>,
    /// Stored as `metadata.serving.placement`: where the backend runs,
    /// `native`, `process` or `container`.
    #[serde(default)]
    pub placement: Option<Placement>,
    pub version: Option<String>,
    pub metadata: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct PackageKapslResponse {
    pub(crate) status: String,
    pub kapsl_path: String,
    pub(crate) project_name: String,
    pub(crate) framework: String,
    pub(crate) version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata_path: Option<String>,
}
