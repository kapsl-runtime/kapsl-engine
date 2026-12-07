//! The serving policy a model package declares, and the backend it resolves
//! to on this host.
//!
//! Everything here reads the package manifest and the visible hardware; none
//! of it installs or loads a backend.

use crate::runtime::model::model_path::looks_like_model_file_path;
use crate::runtime::resources::{no_cuda_reason, BUILD_USES_CUDA};
use flate2::read::GzDecoder;
use kapsl_core::loader::Manifest;
use kapsl_core::{EngineKind, PackageLoader};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use tar::Archive;

const SERVING_METADATA_KEY: &str = "serving";
const BACKEND_METADATA_KEY: &str = "backend";
const BACKEND_PACK_METADATA_KEY: &str = "backend_pack";
const BACKEND_PLAN_MANIFEST_MAX_BYTES: u64 = 1024 * 1024;

/// Deployment-time serving policy embedded in `metadata.serving.backend`.
///
/// This is deliberately separate from `EngineKind`: `EngineKind` describes the
/// model/file contract, while this policy chooses the process that serves a
/// compatible model.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServingBackendPolicy {
    Auto,
    #[serde(alias = "llama-cpp", alias = "llama.cpp")]
    LlamaCpp,
    Vllm,
    Sglang,
}

impl ServingBackendPolicy {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::LlamaCpp => "llama_cpp",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
        }
    }

    fn parse_manifest_value(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "llama_cpp" | "llama-cpp" | "llama.cpp" => Ok(Self::LlamaCpp),
            "vllm" => Ok(Self::Vllm),
            "sglang" => Ok(Self::Sglang),
            other => Err(format!(
                "unknown metadata.serving.backend `{other}`; expected `auto`, `llama_cpp`, `vllm`, or `sglang`"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResolvedServingBackend {
    /// Preserve the backend factory behavior used by packages created before
    /// `metadata.serving.backend` existed, and for formats outside this policy.
    Builtin,
    LlamaCpp,
    Vllm,
    Sglang,
}

impl ResolvedServingBackend {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Builtin => "builtin",
            Self::LlamaCpp => "llama_cpp",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
        }
    }

    /// Whether Kapsl launches and supervises this backend as a child server
    /// that owns its own GPU memory.
    pub(crate) fn is_managed_server(self) -> bool {
        matches!(self, Self::Vllm | Self::Sglang)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ServingBackendDecision {
    pub(crate) requested: Option<ServingBackendPolicy>,
    pub(crate) selected: ResolvedServingBackend,
    pub(crate) reason: &'static str,
}

/// Validate the model format at the CLI boundary before either packaging or
/// runtime dispatch. Released SDK versions historically treated unknown legacy
/// frameworks as ONNX, so this guard is intentionally duplicated here until
/// every consumer is on the fail-closed SDK resolver.
pub fn validate_model_contract(manifest: &Manifest) -> Result<(), String> {
    EngineKind::validate(manifest)?;

    if manifest.format.is_none()
        && !matches!(
            manifest.framework.trim().to_ascii_lowercase().as_str(),
            "onnx" | "llm" | "gguf" | "native" | "safetensors"
        )
    {
        return Err(format!(
            "unsupported framework `{}`: PyTorch, TensorFlow, and unknown frameworks are not \
             ONNX models and will not be routed to ONNX Runtime; export the model to ONNX, \
             GGUF, or a supported SafeTensors deployment, or declare the converted artifact's \
             explicit format",
            manifest.framework.trim()
        ));
    }

    let extension = Path::new(&manifest.model_file)
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match extension.as_str() {
        "onnx" | "gguf" | "safetensors" => Ok(()),
        "pt" | "pth" => Err(format!(
            "model_file `{}` is a PyTorch weight file, but no PyTorch serving backend is enabled. \
             Refusing to pass it to ONNX Runtime; export it to ONNX, GGUF, or a supported \
             SafeTensors deployment first",
            manifest.model_file
        )),
        "pb" => Err(format!(
            "model_file `{}` is a TensorFlow protobuf, but no TensorFlow serving backend exists. \
             Refusing to pass it to ONNX Runtime; export it to ONNX first",
            manifest.model_file
        )),
        "" => Err(format!(
            "model_file `{}` has no extension; expected `.onnx`, `.gguf`, or `.safetensors`",
            manifest.model_file
        )),
        other => Err(format!(
            "model_file `{}` has unsupported extension `.{other}`; expected `.onnx`, `.gguf`, or `.safetensors`",
            manifest.model_file
        )),
    }
}

/// Read the optional policy without treating its absence as `auto`.
///
/// Absence is a distinct legacy state so adding this feature cannot redirect an
/// existing SafeTensors package from its current in-process backend to vLLM.
pub fn manifest_serving_backend(
    manifest: &Manifest,
) -> Result<Option<ServingBackendPolicy>, String> {
    let Some(metadata) = manifest.metadata.as_ref() else {
        return Ok(None);
    };
    let Some(serving) = metadata.get(SERVING_METADATA_KEY) else {
        return Ok(None);
    };
    let serving = serving.as_mapping().ok_or_else(|| {
        "metadata.serving must be an object containing an optional `backend` string".to_string()
    })?;
    let key = serde_yaml::Value::String(BACKEND_METADATA_KEY.to_string());
    let Some(value) = serving.get(&key) else {
        return Ok(None);
    };
    let value = value.as_str().ok_or_else(|| {
        "metadata.serving.backend must be a string: `auto`, `llama_cpp`, `vllm`, or `sglang`"
            .to_string()
    })?;
    ServingBackendPolicy::parse_manifest_value(value).map(Some)
}

/// Read an optional signed-pack backend ID from
/// `metadata.serving.backend_pack`.
///
/// This is separate from `metadata.serving.backend`, which still selects a
/// managed/built-in serving process during the bridge release. Pack IDs are
/// opaque to the engine and are matched against signed descriptors.
pub(crate) fn manifest_backend_pack_pin(manifest: &Manifest) -> Result<Option<String>, String> {
    let Some(metadata) = manifest.metadata.as_ref() else {
        return Ok(None);
    };
    let Some(serving) = metadata.get(SERVING_METADATA_KEY) else {
        return Ok(None);
    };
    let serving = serving.as_mapping().ok_or_else(|| {
        "metadata.serving must be an object containing optional backend settings".to_string()
    })?;
    let key = serde_yaml::Value::String(BACKEND_PACK_METADATA_KEY.to_string());
    let Some(value) = serving.get(&key) else {
        return Ok(None);
    };
    let value = value.as_str().ok_or_else(|| {
        "metadata.serving.backend_pack must be a signed backend ID string or `auto`".to_string()
    })?;
    let normalized = value.trim().to_ascii_lowercase();
    if normalized == "auto" {
        return Ok(None);
    }
    if normalized.is_empty()
        || normalized.len() > 128
        || !normalized
            .bytes()
            .enumerate()
            .all(|(index, byte)| match byte {
                b'a'..=b'z' | b'0'..=b'9' => true,
                b'-' | b'_' | b'.' => index > 0,
                _ => false,
            })
    {
        return Err(format!(
            "metadata.serving.backend_pack `{value}` is not a valid backend ID"
        ));
    }
    Ok(Some(normalized))
}

fn is_vllm_model_contract(manifest: &Manifest) -> bool {
    manifest
        .format
        .as_deref()
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("safetensors"))
        && manifest
            .model_type
            .as_deref()
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("causal-lm"))
        && manifest
            .task
            .as_deref()
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("generate"))
}

/// Validate model-policy compatibility without making a hardware decision.
pub fn validate_serving_backend_declaration(manifest: &Manifest) -> Result<(), String> {
    if let Some(backend) = manifest_backend_pack_pin(manifest)? {
        if !EngineKind::resolve(manifest).uses_onnx_session() {
            return Err(format!(
                "metadata.serving.backend_pack `{backend}` is unsupported for model `{}` because this bridge release applies signed-pack capability selection only to ONNX contracts",
                manifest.project_name
            ));
        }
    }
    match manifest_serving_backend(manifest)? {
        None | Some(ServingBackendPolicy::Auto) => Ok(()),
        Some(ServingBackendPolicy::LlamaCpp) if EngineKind::resolve(manifest).is_gguf() => Ok(()),
        Some(ServingBackendPolicy::LlamaCpp) => Err(format!(
            "metadata.serving.backend `llama_cpp` requires a GGUF package; model `{}` resolves to {}",
            manifest.project_name,
            EngineKind::resolve(manifest).label()
        )),
        Some(ServingBackendPolicy::Vllm) if is_vllm_model_contract(manifest) => Ok(()),
        Some(ServingBackendPolicy::Vllm) => Err(format!(
            "metadata.serving.backend `vllm` requires explicit format=`safetensors`, model_type=`causal-lm`, and task=`generate` axes for model `{}`",
            manifest.project_name
        )),
        // SGLang serves the same model contract as vLLM.
        Some(ServingBackendPolicy::Sglang) if is_vllm_model_contract(manifest) => Ok(()),
        Some(ServingBackendPolicy::Sglang) => Err(format!(
            "metadata.serving.backend `sglang` requires explicit format=`safetensors`, model_type=`causal-lm`, and task=`generate` axes for model `{}`",
            manifest.project_name
        )),
    }
}

/// Resolve a package policy for the hardware visible to the deployment.
pub(crate) fn resolve_serving_backend(
    manifest: &Manifest,
    has_cuda: bool,
) -> Result<ServingBackendDecision, String> {
    validate_serving_backend_declaration(manifest)?;
    let requested = manifest_serving_backend(manifest)?;
    let kind = EngineKind::resolve(manifest);

    let (selected, reason) = match requested {
        None => (
            ResolvedServingBackend::Builtin,
            "legacy package: preserve the existing backend factory",
        ),
        Some(ServingBackendPolicy::LlamaCpp) => (
            ResolvedServingBackend::LlamaCpp,
            "package explicitly requires llama.cpp",
        ),
        Some(ServingBackendPolicy::Vllm) if has_cuda => (
            ResolvedServingBackend::Vllm,
            "package explicitly requires vLLM on CUDA",
        ),
        Some(ServingBackendPolicy::Vllm) => {
            return Err(format!(
                "model `{}` requires serving backend `vllm`, but {}",
                manifest.project_name,
                no_cuda_reason(BUILD_USES_CUDA)
            ));
        }
        // SGLang is never chosen by `auto`: it must be asked for by name.
        Some(ServingBackendPolicy::Sglang) if has_cuda => (
            ResolvedServingBackend::Sglang,
            "package explicitly requires SGLang on CUDA",
        ),
        Some(ServingBackendPolicy::Sglang) => {
            return Err(format!(
                "model `{}` requires serving backend `sglang`, but {}",
                manifest.project_name,
                no_cuda_reason(BUILD_USES_CUDA)
            ));
        }
        Some(ServingBackendPolicy::Auto) if kind.is_gguf() => (
            ResolvedServingBackend::LlamaCpp,
            "auto policy: GGUF is served by llama.cpp",
        ),
        Some(ServingBackendPolicy::Auto) if is_vllm_model_contract(manifest) && has_cuda => (
            ResolvedServingBackend::Vllm,
            "auto policy: CUDA SafeTensors causal-LM generation is served by vLLM",
        ),
        Some(ServingBackendPolicy::Auto) => (
            ResolvedServingBackend::Builtin,
            "auto policy: no external LLM backend matches; use the built-in backend factory",
        ),
    };

    Ok(ServingBackendDecision {
        requested,
        selected,
        reason,
    })
}

/// Enforce the execution boundary of the current runtime build.
pub(crate) fn validate_runtime_serving_backend(
    manifest: &Manifest,
    decision: ServingBackendDecision,
) -> Result<(), String> {
    if decision.selected.is_managed_server()
        && !cfg!(all(feature = "gpu-device-pool", target_os = "linux"))
    {
        return Err(format!(
            "selected managed serving backend `{}` ({}), but this Kapsl binary is not a Linux gpu-device-pool build. Use the Kapsl CUDA distribution; refusing to fall back to a different backend.",
            decision.selected.as_str(),
            decision.reason
        ));
    }
    if decision.selected == ResolvedServingBackend::LlamaCpp && cfg!(feature = "gguf-native") {
        return Err(
            "selected `llama_cpp`, but this binary was compiled with `gguf-native`, which replaces llama.cpp compute. Use the stable default/`cuda` runtime profile or remove the explicit policy after reviewing the backend change."
                .to_string(),
        );
    }
    if decision.selected == ResolvedServingBackend::Builtin
        && EngineKind::resolve(manifest) == EngineKind::Native
        && !cfg!(feature = "native")
    {
        return Err(
            "SafeTensors selected the built-in native backend, but this binary was compiled \
             without the `native` feature. Refusing to pass SafeTensors weights to ONNX Runtime; \
             use a native-enabled binary or select the certified managed vLLM deployment"
                .to_string(),
        );
    }
    Ok(())
}

/// Merge a CLI policy override into an arbitrary package metadata object.
pub fn apply_serving_backend_override(
    metadata: Option<serde_json::Value>,
    backend: Option<ServingBackendPolicy>,
) -> Result<Option<serde_json::Value>, String> {
    let Some(backend) = backend else {
        return Ok(metadata);
    };

    let mut metadata = metadata.unwrap_or_else(|| serde_json::json!({}));
    let metadata_object = metadata.as_object_mut().ok_or_else(|| {
        "package metadata must be a JSON object when --serving-backend is used".to_string()
    })?;
    let serving = metadata_object
        .entry(SERVING_METADATA_KEY.to_string())
        .or_insert_with(|| serde_json::json!({}));
    let serving_object = serving.as_object_mut().ok_or_else(|| {
        "metadata.serving must be a JSON object when --serving-backend is used".to_string()
    })?;
    serving_object.insert(
        BACKEND_METADATA_KEY.to_string(),
        serde_json::Value::String(backend.as_str().to_string()),
    );
    Ok(Some(metadata))
}

fn decode_bounded_manifest<R: Read>(
    reader: R,
    declared_size: Option<u64>,
) -> Result<Manifest, String> {
    if declared_size.is_some_and(|size| size > BACKEND_PLAN_MANIFEST_MAX_BYTES) {
        return Err(format!(
            "metadata.json exceeds the {} byte backend-planning limit",
            BACKEND_PLAN_MANIFEST_MAX_BYTES
        ));
    }
    let mut bytes = Vec::new();
    reader
        .take(BACKEND_PLAN_MANIFEST_MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("Failed to read metadata.json: {error}"))?;
    if bytes.len() as u64 > BACKEND_PLAN_MANIFEST_MAX_BYTES {
        return Err(format!(
            "metadata.json exceeds the {} byte backend-planning limit",
            BACKEND_PLAN_MANIFEST_MAX_BYTES
        ));
    }
    serde_json::from_slice(&bytes).map_err(|error| format!("Invalid metadata.json: {error}"))
}

/// Manifest and model size of a `.aimod` archive, read from the tar headers
/// without writing anything to disk.
#[derive(Debug, Clone)]
pub(crate) struct PackageHeader {
    pub(crate) manifest: Manifest,
    /// Size of the model file entry in bytes, from its tar header.
    pub(crate) model_bytes: u64,
}

/// Read the manifest and the model entry's size from a `.aimod` archive.
///
/// Packages are written with `metadata.json` first, immediately followed by the
/// model file, so both are reached after reading one small entry and one tar
/// header: no model bytes are decompressed. A package written in another order
/// is still handled; the scan then decompresses (without writing) past the
/// entries that come first. `Ok(None)` for anything that is not a package
/// archive (directories, raw model files), or an archive that lacks either
/// entry.
pub(crate) fn inspect_package_header(path: &Path) -> Result<Option<PackageHeader>, String> {
    if path.is_dir() || looks_like_model_file_path(path) {
        return Ok(None);
    }
    let file = File::open(path)
        .map_err(|error| format!("Failed to open package {}: {error}", path.display()))?;
    let mut archive = Archive::new(GzDecoder::new(file));
    let entries = archive
        .entries()
        .map_err(|error| format!("Failed to read package {}: {error}", path.display()))?;
    let mut manifest: Option<Manifest> = None;
    let mut sizes: Vec<(PathBuf, u64)> = Vec::new();
    for entry in entries {
        let mut entry = entry.map_err(|error| {
            format!(
                "Failed to read package entry in {}: {error}",
                path.display()
            )
        })?;
        let entry_path = entry
            .path()
            .map_err(|error| {
                format!(
                    "Failed to read package entry path in {}: {error}",
                    path.display()
                )
            })?
            .components()
            .filter(|component| !matches!(component, std::path::Component::CurDir))
            .collect::<PathBuf>();
        if entry_path == Path::new("metadata.json") {
            let size = entry.size();
            manifest = Some(decode_bounded_manifest(&mut entry, Some(size))?);
        } else {
            sizes.push((entry_path, entry.size()));
        }
        if let Some(manifest) = &manifest {
            let model_path: PathBuf = Path::new(&manifest.model_file)
                .components()
                .filter(|component| !matches!(component, std::path::Component::CurDir))
                .collect();
            if let Some((_, bytes)) = sizes.iter().find(|(entry, _)| *entry == model_path) {
                return Ok(Some(PackageHeader {
                    manifest: manifest.clone(),
                    model_bytes: *bytes,
                }));
            }
        }
    }
    Ok(None)
}

/// Read only the manifest needed for a policy decision.
///
/// In particular, this does not invoke `PackageLoader::load`, populate the
/// model cache, or honor discard-after-load settings.
pub fn inspect_serving_manifest(path: &Path) -> Result<Manifest, String> {
    if path.is_dir() {
        let metadata_path = path.join("metadata.json");
        if metadata_path.exists() {
            let file = File::open(&metadata_path)
                .map_err(|error| format!("Failed to open {}: {error}", metadata_path.display()))?;
            let size = file.metadata().ok().map(|metadata| metadata.len());
            return decode_bounded_manifest(file, size);
        }
        return PackageLoader::from_directory(path)
            .map(|loader| loader.manifest)
            .map_err(|error| format!("Failed to inspect model directory: {error}"));
    }

    if looks_like_model_file_path(path) {
        return PackageLoader::from_raw_file(path)
            .map(|loader| loader.manifest)
            .map_err(|error| format!("Failed to inspect raw model: {error}"));
    }

    let file = File::open(path)
        .map_err(|error| format!("Failed to open package {}: {error}", path.display()))?;
    let decoder = GzDecoder::new(file);
    let mut archive = Archive::new(decoder);
    let entries = archive
        .entries()
        .map_err(|error| format!("Failed to read package {}: {error}", path.display()))?;
    for entry in entries {
        let mut entry = entry.map_err(|error| {
            format!(
                "Failed to read package entry in {}: {error}",
                path.display()
            )
        })?;
        let entry_path = entry.path().map_err(|error| {
            format!(
                "Failed to read package entry path in {}: {error}",
                path.display()
            )
        })?;
        if entry_path.as_ref() == Path::new("metadata.json") {
            let size = entry.size();
            return decode_bounded_manifest(&mut entry, Some(size));
        }
    }
    Err(format!(
        "Package {} does not contain metadata.json",
        path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(format: &str, model_type: &str, task: &str) -> Manifest {
        Manifest {
            project_name: "test-model".to_string(),
            framework: if format == "gguf" {
                "gguf".to_string()
            } else {
                "safetensors".to_string()
            },
            version: "1.0.0".to_string(),
            created_at: String::new(),
            model_file: format!("model.{format}"),
            format: Some(format.to_string()),
            model_type: Some(model_type.to_string()),
            task: Some(task.to_string()),
            metadata: None,
            hardware_requirements: kapsl_core::HardwareRequirements::default(),
            cron_jobs: Vec::new(),
        }
    }

    fn set_policy(manifest: &mut Manifest, backend: &str) {
        manifest.metadata = Some(
            serde_yaml::from_str(&format!("serving:\n  backend: {backend}\n"))
                .expect("policy metadata"),
        );
    }

    fn set_pack_pin(manifest: &mut Manifest, backend: &str) {
        manifest.metadata = Some(
            serde_yaml::from_str(&format!("serving:\n  backend_pack: {backend}\n"))
                .expect("pack pin metadata"),
        );
    }

    #[test]
    fn legacy_package_preserves_builtin_selection() {
        let decision =
            resolve_serving_backend(&manifest("safetensors", "causal-lm", "generate"), true)
                .expect("legacy decision");
        assert_eq!(decision.requested, None);
        assert_eq!(decision.selected, ResolvedServingBackend::Builtin);
    }

    #[test]
    fn auto_selects_llama_cpp_for_gguf() {
        let mut manifest = manifest("gguf", "causal-lm", "generate");
        set_policy(&mut manifest, "auto");
        let decision = resolve_serving_backend(&manifest, true).expect("GGUF decision");
        assert_eq!(decision.selected, ResolvedServingBackend::LlamaCpp);
    }

    #[test]
    fn auto_selects_vllm_only_for_cuda_safetensors_generation() {
        let mut manifest = manifest("safetensors", "causal-lm", "generate");
        set_policy(&mut manifest, "auto");
        assert_eq!(
            resolve_serving_backend(&manifest, true)
                .expect("CUDA decision")
                .selected,
            ResolvedServingBackend::Vllm
        );
        assert_eq!(
            resolve_serving_backend(&manifest, false)
                .expect("CPU decision")
                .selected,
            ResolvedServingBackend::Builtin
        );
    }

    #[test]
    fn sglang_is_selected_only_by_name_and_only_on_cuda() {
        let mut safetensors = manifest("safetensors", "causal-lm", "generate");
        set_policy(&mut safetensors, "sglang");
        let decision = resolve_serving_backend(&safetensors, true).expect("CUDA decision");
        assert_eq!(decision.requested, Some(ServingBackendPolicy::Sglang));
        assert_eq!(decision.selected, ResolvedServingBackend::Sglang);
        assert_eq!(decision.selected.as_str(), "sglang");
        assert!(decision.selected.is_managed_server());
        assert!(resolve_serving_backend(&safetensors, false)
            .unwrap_err()
            .contains(&format!(
                "requires serving backend `sglang`, but {}",
                no_cuda_reason(BUILD_USES_CUDA)
            )));

        let mut gguf = manifest("gguf", "causal-lm", "generate");
        set_policy(&mut gguf, "sglang");
        assert!(validate_serving_backend_declaration(&gguf)
            .unwrap_err()
            .contains("`sglang` requires explicit format=`safetensors`"));

        let result = validate_runtime_serving_backend(&safetensors, decision);
        if cfg!(all(feature = "gpu-device-pool", target_os = "linux")) {
            assert!(result.is_ok());
        } else {
            let error = result.unwrap_err();
            assert!(error.contains("managed serving backend `sglang`"));
            assert!(error.contains("not a Linux gpu-device-pool build"));
        }

        assert!(!ResolvedServingBackend::Builtin.is_managed_server());
        assert!(!ResolvedServingBackend::LlamaCpp.is_managed_server());
        assert!(ResolvedServingBackend::Vllm.is_managed_server());
    }

    #[test]
    fn explicit_backends_reject_incompatible_models() {
        let mut safetensors = manifest("safetensors", "causal-lm", "generate");
        set_policy(&mut safetensors, "llama_cpp");
        assert!(validate_serving_backend_declaration(&safetensors)
            .unwrap_err()
            .contains("requires a GGUF package"));

        let mut gguf = manifest("gguf", "causal-lm", "generate");
        set_policy(&mut gguf, "vllm");
        assert!(validate_serving_backend_declaration(&gguf)
            .unwrap_err()
            .contains("requires explicit format=`safetensors`"));
    }

    #[test]
    fn malformed_policy_fails_instead_of_falling_back() {
        let mut manifest = manifest("gguf", "causal-lm", "generate");
        set_policy(&mut manifest, "something_else");
        assert!(manifest_serving_backend(&manifest)
            .unwrap_err()
            .contains("unknown metadata.serving.backend"));
    }

    #[test]
    fn backend_pack_pin_is_opaque_normalized_and_optional() {
        let mut pinned = manifest("onnx", "embedding", "embed");
        set_pack_pin(&mut pinned, "Vendor.Backend-1");
        assert_eq!(
            manifest_backend_pack_pin(&pinned).unwrap().as_deref(),
            Some("vendor.backend-1")
        );

        set_pack_pin(&mut pinned, "auto");
        assert_eq!(manifest_backend_pack_pin(&pinned).unwrap(), None);

        set_pack_pin(&mut pinned, "../unsafe");
        assert!(manifest_backend_pack_pin(&pinned)
            .unwrap_err()
            .contains("not a valid backend ID"));
    }

    #[test]
    fn backend_pack_pin_is_never_ignored_for_an_unmigrated_model_family() {
        let mut gguf = manifest("gguf", "causal-lm", "generate");
        set_pack_pin(&mut gguf, "vendor-backend");

        let error = validate_serving_backend_declaration(&gguf).unwrap_err();
        assert!(error.contains("unsupported"));
        assert!(error.contains("only to ONNX contracts"));
    }

    #[test]
    fn unsupported_framework_and_weight_extensions_fail_before_onnx() {
        let mut pytorch = manifest("safetensors", "causal-lm", "generate");
        pytorch.framework = "pytorch".to_string();
        pytorch.format = None;
        pytorch.model_type = None;
        pytorch.task = None;
        pytorch.model_file = "model.pt".to_string();
        let error = validate_model_contract(&pytorch).unwrap_err();
        assert!(
            error.contains("unsupported framework"),
            "unexpected: {error}"
        );
        assert!(error.contains("not ONNX models"), "unexpected: {error}");

        let mut mislabeled = manifest("safetensors", "causal-lm", "generate");
        mislabeled.framework = "onnx".to_string();
        mislabeled.format = None;
        mislabeled.model_type = None;
        mislabeled.task = None;
        mislabeled.model_file = "model.pth".to_string();
        let error = validate_model_contract(&mislabeled).unwrap_err();
        assert!(error.contains("PyTorch weight file"), "unexpected: {error}");
        assert!(error.contains("to ONNX Runtime"), "unexpected: {error}");
    }

    #[test]
    fn explicit_onnx_format_accepts_a_converted_pytorch_source_label() {
        let mut converted = manifest("safetensors", "opaque", "forward");
        converted.framework = "pytorch".to_string();
        converted.format = Some("onnx".to_string());
        converted.model_file = "converted.onnx".to_string();
        assert!(validate_model_contract(&converted).is_ok());
    }

    #[test]
    fn runtime_requires_the_managed_vllm_build_contract() {
        let decision = ServingBackendDecision {
            requested: Some(ServingBackendPolicy::Vllm),
            selected: ResolvedServingBackend::Vllm,
            reason: "test selection",
        };
        let manifest = manifest("safetensors", "causal-lm", "generate");
        let result = validate_runtime_serving_backend(&manifest, decision);
        if cfg!(all(feature = "gpu-device-pool", target_os = "linux")) {
            assert!(result.is_ok());
        } else {
            let error = result.unwrap_err();
            assert!(error.contains("not a Linux gpu-device-pool build"));
            assert!(error.contains("refusing to fall back"));
        }
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn in_process_loader_rejects_safetensors_without_native_feature() {
        let manifest = manifest("safetensors", "opaque", "forward");
        let decision = ServingBackendDecision {
            requested: None,
            selected: ResolvedServingBackend::Builtin,
            reason: "legacy package",
        };
        let error = validate_runtime_serving_backend(&manifest, decision).unwrap_err();
        assert!(error.contains("without the `native` feature"));
        assert!(error.contains("Refusing to pass SafeTensors weights to ONNX Runtime"));
    }

    #[test]
    fn cli_override_preserves_other_serving_metadata() {
        let metadata = serde_json::json!({
            "owner": "test",
            "serving": {"max_context": 4096, "backend": "auto"}
        });
        let merged =
            apply_serving_backend_override(Some(metadata), Some(ServingBackendPolicy::LlamaCpp))
                .expect("merge")
                .expect("metadata");
        assert_eq!(merged["owner"], "test");
        assert_eq!(merged["serving"]["max_context"], 4096);
        assert_eq!(merged["serving"]["backend"], "llama_cpp");
    }
}
