use super::super::archive::{write_package_archive, PackageArchivePlan};
use crate::build::{find_model_file_in_context, infer_framework_from_model_path};
use crate::context::axes::{infer_format_from_model_path, resolve_axis_triple, AxisOverrides};
use crate::context::files::{
    collect_context_files, collect_existing_file_references_from_metadata,
    normalize_output_path_for_context,
};
use crate::context::manifest::{parse_context_manifest, ContextManifest};
use crate::types::PackageKapslResponse;
use kapsl_core::loader::Manifest;
use kapsl_engine_core::runtime::model::{
    apply_serving_backend_override, apply_serving_placement_override, declare_gguf_contract,
    BackendRequest,
};
use kapsl_engine_core::runtime::resources::Placement;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Inputs and precedence overrides for a directory-context package build.
///
/// Keeping these values together prevents CLI arguments from being threaded as
/// a long positional list while preserving their independent override meaning.
#[derive(Clone, Copy)]
pub struct ContextPackageRequest<'a> {
    pub context_path: &'a Path,
    pub model_override: Option<&'a Path>,
    pub output_override: Option<&'a Path>,
    pub project_name_override: Option<&'a str>,
    pub framework_override: Option<&'a str>,
    pub version_override: Option<&'a str>,
    pub metadata_override: Option<&'a serde_json::Value>,
    pub serving_backend_override: Option<&'a BackendRequest>,
    /// Stored as `metadata.serving.placement`.
    pub placement_override: Option<Placement>,
    pub axes: AxisOverrides<'a>,
}

impl<'a> ContextPackageRequest<'a> {
    pub fn new(context_path: &'a Path) -> Self {
        Self {
            context_path,
            model_override: None,
            output_override: None,
            project_name_override: None,
            framework_override: None,
            version_override: None,
            metadata_override: None,
            serving_backend_override: None,
            placement_override: None,
            axes: AxisOverrides::default(),
        }
    }
}

/// The model path as the package manifest records it: relative to the build
/// context and with forward slashes on every platform, the way the archive
/// names its entries. A package built on Windows would otherwise name a nested
/// model file with backslashes, which no other platform can resolve.
fn manifest_model_file(model_path: &Path, context_dir: &Path) -> Result<String, String> {
    let relative = model_path.strip_prefix(context_dir).map_err(|e| {
        format!(
            "Failed to compute model path relative to context {}: {}",
            model_path.display(),
            e
        )
    })?;
    Ok(relative
        .to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "/"))
}

pub fn create_kapsl_package_from_context(
    request: ContextPackageRequest<'_>,
) -> Result<PackageKapslResponse, String> {
    let ContextPackageRequest {
        context_path,
        model_override,
        output_override,
        project_name_override,
        framework_override,
        version_override,
        metadata_override,
        serving_backend_override,
        placement_override,
        axes,
    } = request;
    let context_input = PathBuf::from(context_path);
    if !context_input.exists() {
        return Err(format!(
            "Build context does not exist: {}",
            context_input.display()
        ));
    }
    if !context_input.is_dir() {
        return Err(format!(
            "Build context must be a directory: {}",
            context_input.display()
        ));
    }
    let context_dir = context_input.canonicalize().map_err(|e| {
        format!(
            "Failed to resolve build context {}: {}",
            context_input.display(),
            e
        )
    })?;

    let source_metadata_path = context_dir.join("metadata.json");
    let should_create_source_metadata = !source_metadata_path.exists();

    let ContextManifest {
        project_name: project_name_from_manifest,
        framework: framework_from_manifest,
        version: version_from_manifest,
        model_file: model_file_from_manifest,
        format: format_from_manifest,
        model_type: model_type_from_manifest,
        task: task_from_manifest,
        hardware_requirements: hardware_requirements_from_manifest,
        metadata: metadata_from_manifest,
    } = parse_context_manifest(&context_dir)?;

    let model_path = if let Some(model_path) = model_override {
        let candidate = if model_path.is_absolute() {
            model_path.to_path_buf()
        } else {
            let in_context = context_dir.join(model_path);
            if in_context.exists() {
                in_context
            } else {
                model_path.to_path_buf()
            }
        };
        if !candidate.exists() || !candidate.is_file() {
            return Err(format!(
                "Model file does not exist: {}",
                candidate.display()
            ));
        }
        candidate.canonicalize().map_err(|e| {
            format!(
                "Failed to resolve model file path {}: {}",
                candidate.display(),
                e
            )
        })?
    } else if let Some(model_file) = model_file_from_manifest.as_deref() {
        let candidate = context_dir.join(model_file);
        if !candidate.exists() || !candidate.is_file() {
            return Err(format!(
                "metadata.json model_file does not exist in context: {}",
                candidate.display()
            ));
        }
        candidate
    } else {
        find_model_file_in_context(&context_dir)?
    };

    if !model_path.starts_with(&context_dir) {
        return Err(format!(
            "Model path {} must be inside build context {}",
            model_path.display(),
            context_dir.display()
        ));
    }

    let model_file = manifest_model_file(&model_path, &context_dir)?;

    let project_name = project_name_override
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
        .or(project_name_from_manifest)
        .or_else(|| {
            context_dir
                .file_name()
                .and_then(|v| v.to_str())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "kapsl-model".to_string());

    let mut framework = framework_override
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
        .or(framework_from_manifest)
        .unwrap_or_else(|| infer_framework_from_model_path(&model_path));

    let version = version_override
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
        .or(version_from_manifest)
        .unwrap_or_else(|| "1.0.0".to_string());

    let hardware_requirements = hardware_requirements_from_manifest.unwrap_or_default();

    // Orthogonal model axes; CLI overrides win, otherwise preserve the source
    // manifest before falling back to legacy `framework` inference.
    let mut format_axis = format_from_manifest;
    let mut model_type_axis = model_type_from_manifest;
    let mut task_axis = task_from_manifest;

    // --format / --model-type / --task fill the axes.
    if axes.any() {
        let (fmt, mt, tk, fw) =
            resolve_axis_triple(infer_format_from_model_path(&model_path), axes);
        framework = fw;
        format_axis = Some(fmt);
        model_type_axis = Some(mt);
        task_axis = Some(tk);
    }

    let output_path =
        normalize_output_path_for_context(&context_dir, output_override, &project_name);
    let created_at = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| format!("System clock error: {}", e))?
        .as_secs()
        .to_string();

    let metadata_value = apply_serving_backend_override(
        metadata_override.cloned().or(metadata_from_manifest),
        serving_backend_override,
    )?;
    let metadata_value = apply_serving_placement_override(metadata_value, placement_override)?
        .map(|value| {
            yaml_serde::to_value(value)
                .map_err(|e| format!("Failed to convert metadata payload: {}", e))
        })
        .transpose()?;

    let primary_model_ext = model_path
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();

    let mut referenced_files = HashSet::new();
    referenced_files.insert(PathBuf::from(&model_file));
    if let Some(metadata) = metadata_value.as_ref() {
        collect_existing_file_references_from_metadata(
            &context_dir,
            metadata,
            &mut referenced_files,
        );
    }

    let mut keep_primary_model_files: HashSet<PathBuf> = HashSet::new();
    if !primary_model_ext.is_empty() {
        for rel in &referenced_files {
            let ext = rel
                .extension()
                .and_then(|v| v.to_str())
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if !ext.is_empty() && ext == primary_model_ext {
                keep_primary_model_files.insert(rel.to_path_buf());
            }
        }
    }

    let mut manifest = Manifest {
        project_name: project_name.clone(),
        framework: framework.clone(),
        version: version.clone(),
        created_at,
        model_file,
        format: format_axis,
        model_type: model_type_axis,
        task: task_axis,
        metadata: metadata_value,
        hardware_requirements,
        cron_jobs: Vec::new(),
    };
    declare_gguf_contract(&mut manifest);
    let entries = collect_context_files(
        &context_dir,
        &output_path,
        &primary_model_ext,
        &keep_primary_model_files,
    )?;
    write_package_archive(PackageArchivePlan {
        output_path,
        manifest,
        entries,
        source_metadata_path: should_create_source_metadata.then_some(source_metadata_path),
    })
}
