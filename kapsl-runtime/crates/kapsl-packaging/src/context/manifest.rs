use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

/// What the `metadata.json` of a build context says. Every field is `None`
/// when the context has no `metadata.json` or the file leaves it out.
#[derive(Clone, Debug, Default)]
pub struct ContextManifest {
    pub project_name: Option<String>,
    pub framework: Option<String>,
    pub version: Option<String>,
    pub model_file: Option<String>,
    pub format: Option<String>,
    pub model_type: Option<String>,
    pub task: Option<String>,
    pub hardware_requirements: Option<kapsl_core::HardwareRequirements>,
    /// The package metadata, `metadata.serving` included.
    pub metadata: Option<serde_json::Value>,
}

/// Read the `metadata.json` of the build context `context_dir`, as a build
/// of the context reads it.
pub fn parse_context_manifest(context_dir: &Path) -> Result<ContextManifest, String> {
    let metadata_path = context_dir.join("metadata.json");
    if !metadata_path.exists() {
        return Ok(ContextManifest::default());
    }

    let raw = fs::read_to_string(&metadata_path)
        .map_err(|e| format!("Failed to read {}: {}", metadata_path.display(), e))?;
    let value: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
        format!(
            "Invalid metadata.json in {}: {}",
            metadata_path.display(),
            e
        )
    })?;
    let Some(obj) = value.as_object() else {
        return Err(format!(
            "metadata.json in {} must be a JSON object",
            metadata_path.display()
        ));
    };

    let project_name = obj
        .get("project_name")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let framework = obj
        .get("framework")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let version = obj
        .get("version")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let model_file = obj
        .get("model_file")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let format = obj
        .get("format")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let model_type = obj
        .get("model_type")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let task = obj.get("task").and_then(|v| v.as_str()).map(str::to_string);

    let hardware_requirements = obj
        .get("hardware_requirements")
        .cloned()
        .map(serde_json::from_value::<kapsl_core::HardwareRequirements>)
        .transpose()
        .map_err(|e| format!("Invalid hardware_requirements in metadata.json: {}", e))?;

    let metadata = obj.get("metadata").cloned();

    Ok(ContextManifest {
        project_name,
        framework,
        version,
        model_file,
        format,
        model_type,
        task,
        hardware_requirements,
        metadata,
    })
}

pub(crate) fn create_source_metadata_if_missing(
    metadata_path: &Path,
    manifest_bytes: &[u8],
) -> Result<Option<PathBuf>, String> {
    let mut file = match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(metadata_path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => return Ok(None),
        Err(error) => {
            return Err(format!(
                "Failed to create {}: {}",
                metadata_path.display(),
                error
            ));
        }
    };
    file.write_all(manifest_bytes).map_err(|e| {
        format!(
            "Failed to write generated metadata.json {}: {}",
            metadata_path.display(),
            e
        )
    })?;
    Ok(Some(metadata_path.to_path_buf()))
}
