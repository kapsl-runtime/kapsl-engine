//! How a model path is read: one model file, a directory of shards, or an
//! `.aimod` package.

use kapsl_core::PackageLoader;
use std::path::Path;

pub(crate) fn looks_like_model_file_path(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "onnx" | "gguf" | "safetensors" | "pt" | "pth" | "pb"
    )
}

/// Resolve a model path to a `PackageLoader`.
///
/// Priority:
/// 1. Known single-file extension (`.gguf`, `.onnx`, `.safetensors` …) →
///    `from_raw_file`
/// 2. Directory with safetensors shards → `from_directory`
/// 3. `.aimod` archive → `PackageLoader::load`
pub(crate) fn resolve_package_loader(
    path: &Path,
    model_id: impl std::fmt::Display,
) -> Result<PackageLoader, Box<dyn std::error::Error + Send + Sync>> {
    if looks_like_model_file_path(path) {
        return PackageLoader::from_raw_file(path)
            .map_err(|e| format!("Failed to load raw model {model_id}: {e}").into());
    }
    if path.is_dir() {
        return PackageLoader::from_directory(path)
            .map_err(|e| format!("Failed to load model directory {model_id}: {e}").into());
    }
    PackageLoader::load(path).map_err(|e| format!("Failed to load model {model_id}: {e}").into())
}
