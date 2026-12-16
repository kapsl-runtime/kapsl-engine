//! The serving policy a model package declares, and the backend it resolves
//! to on this host.
//!
//! Everything here reads the package manifest and the visible hardware; none
//! of it installs or loads a backend.

use crate::runtime::model::model_path::looks_like_model_file_path;
use crate::runtime::model::{
    normalize_backend_id, BackendRequest, BACKEND_METADATA_KEY, BACKEND_PACK_METADATA_KEY,
    SERVING_METADATA_KEY,
};
use crate::runtime::resources::{no_cuda_reason, BUILD_USES_CUDA};
use flate2::read::GzDecoder;
use kapsl_core::loader::Manifest;
use kapsl_core::{EngineKind, PackageLoader};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use tar::Archive;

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
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::LlamaCpp => "llama_cpp",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
        }
    }

    /// The policy a load request names, when it names `auto` or one of the
    /// backends of this policy. `None` for any other backend: that request
    /// is for a backend pack chosen from the pack manifests.
    pub fn of_request(request: &BackendRequest) -> Option<Self> {
        match request {
            BackendRequest::Auto => Some(Self::Auto),
            BackendRequest::Pack(id) => Self::parse_manifest_value(id).ok(),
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

/// The request that names `policy`, as a user or a package writes it.
impl From<ServingBackendPolicy> for BackendRequest {
    fn from(policy: ServingBackendPolicy) -> Self {
        match policy {
            ServingBackendPolicy::Auto => Self::Auto,
            named => Self::Pack(named.as_str().to_string()),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResolvedServingBackend {
    /// Preserve the backend factory behavior used by packages created before
    /// `metadata.serving.backend` existed, and for formats outside this policy.
    Builtin,
    LlamaCpp,
    Vllm,
    Sglang,
}

impl ResolvedServingBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Builtin => "builtin",
            Self::LlamaCpp => "llama_cpp",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
        }
    }

    /// Whether Kapsl launches and supervises this backend as a child server
    /// that owns its own GPU memory.
    pub fn is_managed_server(self) -> bool {
        matches!(self, Self::Vllm | Self::Sglang)
    }
}

/// Where the policy of one load comes from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ServingBackendSource {
    /// The package: its `metadata.serving.backend`, or nothing for a legacy
    /// package.
    Package,
    /// The load request: `--serving-backend` on `kapsl run`, `kapsl add-model`
    /// and `kapsl backend ensure`/`plan`, or `serving_backend` in the start
    /// API. It replaces the package's own value.
    LoadRequest,
}

impl ServingBackendSource {
    /// The name `kapsl backend-plan` reports as `policy_source`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Package => "package",
            Self::LoadRequest => "load_request",
        }
    }

    /// How a message names `policy` coming from here.
    fn describe(self, policy: ServingBackendPolicy) -> String {
        match self {
            Self::Package => format!("metadata.serving.backend `{}`", policy.as_str()),
            Self::LoadRequest => format!("the requested serving backend `{}`", policy.as_str()),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ServingBackendDecision {
    /// The policy in effect: the load request's when it named one, else the
    /// package's (`None` for a legacy package).
    pub requested: Option<ServingBackendPolicy>,
    pub source: ServingBackendSource,
    pub selected: ResolvedServingBackend,
    pub reason: &'static str,
}

impl ServingBackendDecision {
    /// The policy a load request named, to hand on to whatever plans the same
    /// model again (an isolated worker). `None` when the package decided.
    pub fn load_request(&self) -> Option<ServingBackendPolicy> {
        match self.source {
            ServingBackendSource::LoadRequest => self.requested,
            ServingBackendSource::Package => None,
        }
    }
}

/// Whether the backend-specific routes of this module keep a load.
///
/// They keep a load that names one of their backends, and a load that names
/// no backend for a model in one of their formats. Every other load is for a
/// backend pack chosen from the pack manifests
/// ([`PackRouting`](super::PackRouting)). This is the border between the two
/// until each backend here is such a pack.
///
/// `requested` is the backend the load request names. A package whose
/// `metadata.serving` cannot be read stays here, where it is reported.
pub fn serving_policy_keeps(manifest: &Manifest, requested: Option<&BackendRequest>) -> bool {
    let own_format = || {
        matches!(
            kapsl_core::ModelContract::from_manifest(manifest)
                .format
                .as_str(),
            "onnx" | "gguf" | "safetensors"
        )
    };
    match requested.map(ServingBackendPolicy::of_request) {
        // A requested `auto` undoes the backend the package names.
        Some(Some(ServingBackendPolicy::Auto)) => return own_format(),
        Some(Some(_)) => return true,
        // The request names another backend.
        Some(None) => return false,
        None => {}
    }
    let Some(serving) = manifest
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get(SERVING_METADATA_KEY))
    else {
        return own_format();
    };
    let Some(serving) = serving.as_mapping() else {
        return true;
    };
    let Some(backend) = serving.get(BACKEND_METADATA_KEY) else {
        return own_format();
    };
    let Some(backend) = backend.as_str() else {
        return true;
    };
    match ServingBackendPolicy::parse_manifest_value(backend) {
        Ok(ServingBackendPolicy::Auto) => own_format(),
        Ok(_) => true,
        // Another backend's id leaves; anything else is not an id at all.
        Err(_) => normalize_backend_id(backend).is_none(),
    }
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

/// Check a package before it is written, when no backend is chosen yet.
///
/// A package for the routes of this module is checked as they demand: the
/// model contract and the serving declaration. A package for a backend pack
/// (it declares another format, or names another backend) only has to state
/// a model contract a pack manifest can list and a backend that can be read;
/// which pack serves it is decided where it is loaded. A package that
/// declares no format and names no backend stays with the model contract
/// here, which explains an unknown framework and a PyTorch weight file.
pub fn validate_package(manifest: &Manifest) -> Result<(), String> {
    let declares_format = manifest
        .format
        .as_deref()
        .is_some_and(|format| !format.trim().is_empty());
    let names_a_backend = || {
        super::package_backend_request(manifest)
            .is_ok_and(|request| request.is_some_and(|request| request.pack_id().is_some()))
    };
    let for_a_pack =
        !serving_policy_keeps(manifest, None) && (declares_format || names_a_backend());
    if !for_a_pack {
        validate_model_contract(manifest)?;
        return validate_serving_backend_declaration(manifest);
    }
    kapsl_core::ModelContract::from_manifest(manifest)
        .validate()
        .map_err(|error| format!("model `{}`: {error}", manifest.project_name))?;
    super::package_backend_request(manifest).map(|_| ())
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
pub fn manifest_backend_pack_pin(manifest: &Manifest) -> Result<Option<String>, String> {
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
    let normalized = normalize_backend_id(value).ok_or_else(|| {
        format!("metadata.serving.backend_pack `{value}` is not a valid backend ID")
    })?;
    Ok((normalized != "auto").then_some(normalized))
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
    validate_serving_backend_policy(
        manifest,
        manifest_serving_backend(manifest)?,
        ServingBackendSource::Package,
    )
}

/// Validate `policy`, the package's own or one a load request names, against
/// the model contract. The `backend_pack` pin is always the package's.
fn validate_serving_backend_policy(
    manifest: &Manifest,
    policy: Option<ServingBackendPolicy>,
    source: ServingBackendSource,
) -> Result<(), String> {
    if let Some(backend) = manifest_backend_pack_pin(manifest)? {
        if !EngineKind::resolve(manifest).uses_onnx_session() {
            return Err(format!(
                "metadata.serving.backend_pack `{backend}` is unsupported for model `{}` because this bridge release applies signed-pack capability selection only to ONNX contracts",
                manifest.project_name
            ));
        }
    }
    let Some(policy) = policy else {
        return Ok(());
    };
    let named = source.describe(policy);
    match policy {
        ServingBackendPolicy::Auto => Ok(()),
        ServingBackendPolicy::LlamaCpp if EngineKind::resolve(manifest).is_gguf() => Ok(()),
        ServingBackendPolicy::LlamaCpp => Err(format!(
            "{named} requires a GGUF package; model `{}` resolves to {}",
            manifest.project_name,
            EngineKind::resolve(manifest).label()
        )),
        // SGLang serves the same model contract as vLLM.
        ServingBackendPolicy::Vllm | ServingBackendPolicy::Sglang
            if is_vllm_model_contract(manifest) =>
        {
            Ok(())
        }
        ServingBackendPolicy::Vllm | ServingBackendPolicy::Sglang => Err(format!(
            "{named} requires explicit format=`safetensors`, model_type=`causal-lm`, and task=`generate` axes for model `{}`",
            manifest.project_name
        )),
    }
}

/// Resolve the serving backend of one load for the hardware visible to the
/// deployment.
///
/// `requested` is the policy a load request names (`--serving-backend`, or
/// `serving_backend` in the start API). It replaces the package's
/// `metadata.serving.backend`, and it is checked against the model contract
/// the same way. `None` lets the package decide. A requested `auto` is the
/// real `auto` even when the package names an engine, so a caller can undo a
/// package's choice; `auto` still never picks SGLang.
pub fn resolve_serving_backend(
    manifest: &Manifest,
    requested: Option<ServingBackendPolicy>,
    has_cuda: bool,
) -> Result<ServingBackendDecision, String> {
    let (requested, source) = match requested {
        Some(policy) => (Some(policy), ServingBackendSource::LoadRequest),
        None => (
            manifest_serving_backend(manifest)?,
            ServingBackendSource::Package,
        ),
    };
    validate_serving_backend_policy(manifest, requested, source)?;
    let kind = EngineKind::resolve(manifest);
    let from_request = source == ServingBackendSource::LoadRequest;
    let without_cuda = |policy: ServingBackendPolicy| match source {
        ServingBackendSource::Package => format!(
            "model `{}` requires serving backend `{}`, but {}",
            manifest.project_name,
            policy.as_str(),
            no_cuda_reason(BUILD_USES_CUDA)
        ),
        ServingBackendSource::LoadRequest => format!(
            "serving backend `{}` was requested for model `{}`, but {}",
            policy.as_str(),
            manifest.project_name,
            no_cuda_reason(BUILD_USES_CUDA)
        ),
    };

    let (selected, reason) = match requested {
        None => (
            ResolvedServingBackend::Builtin,
            "legacy package: preserve the existing backend factory",
        ),
        Some(ServingBackendPolicy::LlamaCpp) => (
            ResolvedServingBackend::LlamaCpp,
            if from_request {
                "the load request asks for llama.cpp"
            } else {
                "package explicitly requires llama.cpp"
            },
        ),
        Some(ServingBackendPolicy::Vllm) if has_cuda => (
            ResolvedServingBackend::Vllm,
            if from_request {
                "the load request asks for vLLM on CUDA"
            } else {
                "package explicitly requires vLLM on CUDA"
            },
        ),
        Some(policy @ ServingBackendPolicy::Vllm) => return Err(without_cuda(policy)),
        // SGLang is never chosen by `auto`: it must be asked for by name.
        Some(ServingBackendPolicy::Sglang) if has_cuda => (
            ResolvedServingBackend::Sglang,
            if from_request {
                "the load request asks for SGLang on CUDA"
            } else {
                "package explicitly requires SGLang on CUDA"
            },
        ),
        Some(policy @ ServingBackendPolicy::Sglang) => return Err(without_cuda(policy)),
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
        source,
        selected,
        reason,
    })
}

/// Enforce the execution boundary of the current runtime build.
pub fn validate_runtime_serving_backend(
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
    if decision.selected == ResolvedServingBackend::Builtin
        && EngineKind::resolve(manifest) == EngineKind::Native
    {
        return Err(
            "SafeTensors selected the built-in native backend, which Kapsl does not have. \
             Refusing to pass SafeTensors weights to ONNX Runtime; select the certified managed \
             vLLM deployment"
                .to_string(),
        );
    }
    Ok(())
}

/// Merge the backend `kapsl build --serving-backend` names into an arbitrary
/// package metadata object, as its `metadata.serving.backend`.
pub fn apply_serving_backend_override(
    metadata: Option<serde_json::Value>,
    backend: Option<&BackendRequest>,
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
    fn the_routes_keep_the_loads_for_their_backends_and_their_formats() {
        use ServingBackendPolicy::{Auto, LlamaCpp, Vllm};

        // A model in one of their formats, unless it names another backend.
        for (format, model_type, task) in [
            ("gguf", "causal-lm", "generate"),
            ("onnx", "embedding", "embed"),
            ("safetensors", "causal-lm", "generate"),
        ] {
            let mut package = manifest(format, model_type, task);
            assert!(serving_policy_keeps(&package, None), "{format}");
            assert!(
                serving_policy_keeps(&package, Some(&Auto.into())),
                "{format}"
            );
            set_policy(&mut package, "auto");
            assert!(serving_policy_keeps(&package, None), "{format}");
            // A pack pin is not `metadata.serving.backend`: the ONNX route
            // reads it.
            set_pack_pin(&mut package, "onnxruntime");
            assert!(serving_policy_keeps(&package, None), "{format}");

            set_policy(&mut package, "another-backend");
            assert!(!serving_policy_keeps(&package, None), "{format}");
            // The load request replaces what the package names.
            assert!(
                serving_policy_keeps(&package, Some(&LlamaCpp.into())),
                "{format}"
            );
            assert!(
                serving_policy_keeps(&package, Some(&Auto.into())),
                "{format}"
            );
        }
        // A package from before the format axis.
        let mut legacy = manifest("gguf", "causal-lm", "generate");
        legacy.format = None;
        assert!(serving_policy_keeps(&legacy, None));

        // A model in another format, only when it names one of their
        // backends.
        let mut other = manifest("kapsl-fake", "fake-echo", "generate");
        assert!(!serving_policy_keeps(&other, None));
        assert!(!serving_policy_keeps(&other, Some(&Auto.into())));
        assert!(serving_policy_keeps(&other, Some(&Vllm.into())));
        set_pack_pin(&mut other, "fake-native");
        assert!(!serving_policy_keeps(&other, None));
        for name in ["vllm", "sglang", "llama_cpp", "llama.cpp"] {
            set_policy(&mut other, name);
            assert!(serving_policy_keeps(&other, None), "{name}");
            assert!(!serving_policy_keeps(&other, Some(&Auto.into())), "{name}");
        }

        // A policy that cannot be read stays, and is reported here.
        for unreadable in [
            "serving: 3\n",
            "serving:\n  backend: 3\n",
            "serving:\n  backend: 'not an id!'\n",
        ] {
            other.metadata = Some(serde_yaml::from_str(unreadable).unwrap());
            assert!(serving_policy_keeps(&other, None), "{unreadable}");
        }
    }

    #[test]
    fn a_package_is_checked_for_the_route_that_will_serve_it() {
        // A package for the routes of the serving policy: their checks.
        let mut gguf = manifest("gguf", "causal-lm", "generate");
        assert!(validate_package(&gguf).is_ok());
        set_policy(&mut gguf, "vllm");
        let error = validate_package(&gguf).unwrap_err();
        assert!(
            error.contains("requires explicit format=`safetensors`"),
            "{error}"
        );

        // A package in another format, or one that names another backend,
        // is for a backend pack: it states a contract and a readable
        // backend, and nothing says here which pack serves it.
        let mut fake = manifest("kapsl-fake", "fake-echo", "generate");
        fake.framework = "kapsl-fake".to_string();
        fake.model_file = "model.json".to_string();
        assert!(validate_package(&fake).is_ok());
        set_policy(&mut fake, "fake-native");
        assert!(validate_package(&fake).is_ok());
        let mut renamed = manifest("onnx", "embedding", "embed");
        set_policy(&mut renamed, "another-backend");
        assert!(validate_package(&renamed).is_ok());

        fake.model_type = Some("Not A Value".to_string());
        let error = validate_package(&fake).unwrap_err();
        assert!(
            error.contains("model_type `not a value` is not a contract value"),
            "{error}"
        );
        fake.model_type = Some("fake-echo".to_string());
        fake.metadata = Some(
            serde_yaml::from_str("serving:\n  backend: fake-native\n  backend_pack: other\n")
                .unwrap(),
        );
        let error = validate_package(&fake).unwrap_err();
        assert!(error.contains("name different backends"), "{error}");

        // A package that declares no format and names no backend stays with
        // the model contract, which explains what it is not.
        let mut pytorch = manifest("gguf", "causal-lm", "generate");
        pytorch.format = None;
        pytorch.framework = "pytorch".to_string();
        pytorch.model_file = "model.pt".to_string();
        let error = validate_package(&pytorch).unwrap_err();
        assert!(error.contains("unsupported framework `pytorch`"), "{error}");
        set_policy(&mut pytorch, "auto");
        let error = validate_package(&pytorch).unwrap_err();
        assert!(error.contains("unsupported framework `pytorch`"), "{error}");
    }

    #[test]
    fn legacy_package_preserves_builtin_selection() {
        let decision = resolve_serving_backend(
            &manifest("safetensors", "causal-lm", "generate"),
            None,
            true,
        )
        .expect("legacy decision");
        assert_eq!(decision.requested, None);
        assert_eq!(decision.source, ServingBackendSource::Package);
        assert_eq!(decision.selected, ResolvedServingBackend::Builtin);
    }

    #[test]
    fn a_load_request_decides_for_a_package_that_names_no_engine() {
        let gguf = manifest("gguf", "causal-lm", "generate");
        let decision = resolve_serving_backend(&gguf, Some(ServingBackendPolicy::LlamaCpp), false)
            .expect("requested llama.cpp");
        assert_eq!(decision.requested, Some(ServingBackendPolicy::LlamaCpp));
        assert_eq!(decision.source, ServingBackendSource::LoadRequest);
        assert_eq!(decision.selected, ResolvedServingBackend::LlamaCpp);
        assert_eq!(decision.reason, "the load request asks for llama.cpp");
        assert_eq!(
            decision.load_request(),
            Some(ServingBackendPolicy::LlamaCpp)
        );

        let package_decides = resolve_serving_backend(&gguf, None, false).unwrap();
        assert_eq!(package_decides.selected, ResolvedServingBackend::Builtin);
        assert_eq!(package_decides.load_request(), None);
    }

    #[test]
    fn a_load_request_replaces_the_engine_the_package_names() {
        let mut safetensors = manifest("safetensors", "causal-lm", "generate");
        set_policy(&mut safetensors, "sglang");

        let vllm = resolve_serving_backend(&safetensors, Some(ServingBackendPolicy::Vllm), true)
            .expect("requested vLLM");
        assert_eq!(vllm.selected, ResolvedServingBackend::Vllm);
        assert_eq!(vllm.reason, "the load request asks for vLLM on CUDA");

        // A requested `auto` is the real auto, not the package's SGLang: vLLM on
        // CUDA, the built-in backend without it.
        let auto = Some(ServingBackendPolicy::Auto);
        let decision = resolve_serving_backend(&safetensors, auto, true).unwrap();
        assert_eq!(decision.selected, ResolvedServingBackend::Vllm);
        assert_eq!(decision.load_request(), auto);
        assert_eq!(
            resolve_serving_backend(&safetensors, auto, false)
                .unwrap()
                .selected,
            ResolvedServingBackend::Builtin
        );
    }

    #[test]
    fn a_load_request_is_checked_against_the_model_contract() {
        let gguf = manifest("gguf", "causal-lm", "generate");
        for policy in [ServingBackendPolicy::Vllm, ServingBackendPolicy::Sglang] {
            let error = resolve_serving_backend(&gguf, Some(policy), true).unwrap_err();
            assert!(
                error.contains(&format!(
                    "the requested serving backend `{}` requires explicit format=`safetensors`",
                    policy.as_str()
                )),
                "{error}"
            );
        }

        let safetensors = manifest("safetensors", "causal-lm", "generate");
        let error =
            resolve_serving_backend(&safetensors, Some(ServingBackendPolicy::LlamaCpp), true)
                .unwrap_err();
        assert!(
            error.contains("the requested serving backend `llama_cpp` requires a GGUF package"),
            "{error}"
        );

        // The package's backend-pack pin still applies.
        let mut pinned = manifest("gguf", "causal-lm", "generate");
        set_pack_pin(&mut pinned, "vendor-backend");
        let error = resolve_serving_backend(&pinned, Some(ServingBackendPolicy::LlamaCpp), false)
            .unwrap_err();
        assert!(error.contains("only to ONNX contracts"), "{error}");
    }

    #[test]
    fn a_requested_managed_engine_without_cuda_says_it_was_requested() {
        let safetensors = manifest("safetensors", "causal-lm", "generate");
        let error =
            resolve_serving_backend(&safetensors, Some(ServingBackendPolicy::Sglang), false)
                .unwrap_err();
        assert!(
            error.contains(&format!(
                "serving backend `sglang` was requested for model `test-model`, but {}",
                no_cuda_reason(BUILD_USES_CUDA)
            )),
            "{error}"
        );
    }

    #[test]
    fn auto_selects_llama_cpp_for_gguf() {
        let mut manifest = manifest("gguf", "causal-lm", "generate");
        set_policy(&mut manifest, "auto");
        let decision = resolve_serving_backend(&manifest, None, true).expect("GGUF decision");
        assert_eq!(decision.selected, ResolvedServingBackend::LlamaCpp);
    }

    #[test]
    fn auto_selects_vllm_only_for_cuda_safetensors_generation() {
        let mut manifest = manifest("safetensors", "causal-lm", "generate");
        set_policy(&mut manifest, "auto");
        assert_eq!(
            resolve_serving_backend(&manifest, None, true)
                .expect("CUDA decision")
                .selected,
            ResolvedServingBackend::Vllm
        );
        assert_eq!(
            resolve_serving_backend(&manifest, None, false)
                .expect("CPU decision")
                .selected,
            ResolvedServingBackend::Builtin
        );
    }

    #[test]
    fn sglang_is_selected_only_by_name_and_only_on_cuda() {
        let mut safetensors = manifest("safetensors", "causal-lm", "generate");
        set_policy(&mut safetensors, "sglang");
        let decision = resolve_serving_backend(&safetensors, None, true).expect("CUDA decision");
        assert_eq!(decision.requested, Some(ServingBackendPolicy::Sglang));
        assert_eq!(decision.selected, ResolvedServingBackend::Sglang);
        assert_eq!(decision.selected.as_str(), "sglang");
        assert!(decision.selected.is_managed_server());
        assert!(resolve_serving_backend(&safetensors, None, false)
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
            source: ServingBackendSource::Package,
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

    #[test]
    fn in_process_loader_rejects_safetensors() {
        let manifest = manifest("safetensors", "opaque", "forward");
        let decision = ServingBackendDecision {
            requested: None,
            source: ServingBackendSource::Package,
            selected: ResolvedServingBackend::Builtin,
            reason: "legacy package",
        };
        let error = validate_runtime_serving_backend(&manifest, decision).unwrap_err();
        assert!(error.contains("which Kapsl does not have"));
        assert!(error.contains("Refusing to pass SafeTensors weights to ONNX Runtime"));
    }

    #[test]
    fn cli_override_preserves_other_serving_metadata() {
        let metadata = serde_json::json!({
            "owner": "test",
            "serving": {"max_context": 4096, "backend": "auto"}
        });
        let merged = apply_serving_backend_override(
            Some(metadata),
            Some(&ServingBackendPolicy::LlamaCpp.into()),
        )
        .expect("merge")
        .expect("metadata");
        assert_eq!(merged["owner"], "test");
        assert_eq!(merged["serving"]["max_context"], 4096);
        assert_eq!(merged["serving"]["backend"], "llama_cpp");
    }
}
