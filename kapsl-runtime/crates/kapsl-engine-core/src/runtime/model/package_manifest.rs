//! Reading a model package's manifest, and the checks a package passes
//! before a backend pack is chosen for it.
//!
//! Everything here reads the package manifest; none of it installs or loads
//! a backend.

use crate::runtime::model::model_path::looks_like_model_file_path;
use crate::runtime::model::{
    BackendRequest, BACKEND_METADATA_KEY, PLACEMENT_METADATA_KEY, SERVING_METADATA_KEY,
};
use crate::runtime::resources::Placement;
use flate2::read::GzDecoder;
use kapsl_core::loader::Manifest;
use kapsl_core::model_contract::effective_format;
use kapsl_core::{ModelContract, PackageLoader};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use tar::Archive;

const BACKEND_PLAN_MANIFEST_MAX_BYTES: u64 = 1024 * 1024;

/// Explain a package whose file no backend pack can serve: an unknown legacy
/// framework, a PyTorch or TensorFlow weight file, or a model file that is not
/// of the format the package resolves to.
///
/// Only the three file formats Kapsl packages itself are checked. A package
/// that declares another format is for the pack of that format to check, and
/// whether a pack serves the model type and the task is decided where a pack
/// is chosen.
pub fn validate_model_contract(manifest: &Manifest) -> Result<(), String> {
    let declares_format = manifest
        .format
        .as_deref()
        .is_some_and(|format| !format.trim().is_empty());
    if !declares_format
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

    let format = effective_format(manifest);
    if !matches!(format.as_str(), "onnx" | "gguf" | "safetensors") {
        return Ok(());
    }

    let extension = Path::new(&manifest.model_file)
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match extension.as_str() {
        found @ ("onnx" | "gguf" | "safetensors") if found == format => Ok(()),
        found @ ("onnx" | "gguf" | "safetensors") => Err(format!(
            "model_file `{}` is a {found} model but the package resolves to format `{format}` \
             (framework={:?}, format={:?}); set format/framework to `{found}`",
            manifest.model_file, manifest.framework, manifest.format
        )),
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
/// A package has to state a model contract a pack manifest can list and a
/// backend that can be read; which pack serves it is decided where it is
/// loaded. A package that declares no format and names no backend is also
/// checked against the model contract of its file, which explains an
/// unknown framework and a PyTorch weight file.
pub fn validate_package(manifest: &Manifest) -> Result<(), String> {
    let declares_format = manifest
        .format
        .as_deref()
        .is_some_and(|format| !format.trim().is_empty());
    let names_a_backend = super::package_backend_request(manifest)?
        .is_some_and(|request| request.pack_id().is_some());
    if !declares_format && !names_a_backend {
        validate_model_contract(manifest)?;
    }
    ModelContract::from_manifest(manifest)
        .validate()
        .map_err(|error| format!("model `{}`: {error}", manifest.project_name))
}

/// Write into `manifest` the contract of a GGUF package that declares no
/// task.
///
/// The legacy `framework: gguf` alone means text generation: the engine reads
/// it so ([`ModelContract::from_manifest`]) and chooses the backend pack for
/// it. The pack reads the manifest itself, and takes a GGUF model without a
/// task for one that embeds or classifies. With the axes written down both
/// read the same. A model file without a package and a package built without
/// `--task` come this way.
///
/// A manifest that declares a task, or has another framework, is left as it
/// is.
pub fn declare_gguf_contract(manifest: &mut Manifest) {
    let declares_task = manifest
        .task
        .as_deref()
        .is_some_and(|task| !task.trim().is_empty());
    if declares_task || !manifest.framework.trim().eq_ignore_ascii_case("gguf") {
        return;
    }
    let ModelContract {
        format,
        model_type,
        task,
    } = ModelContract::from_manifest(manifest);
    manifest.format = Some(format);
    manifest.model_type = Some(model_type);
    manifest.task = Some(task);
}

/// Merge the backend `kapsl build --serving-backend` names into an arbitrary
/// package metadata object, as its `metadata.serving.backend`.
pub fn apply_serving_backend_override(
    metadata: Option<serde_json::Value>,
    backend: Option<&BackendRequest>,
) -> Result<Option<serde_json::Value>, String> {
    set_serving_value(
        metadata,
        BACKEND_METADATA_KEY,
        backend.map(BackendRequest::as_str),
        "--serving-backend",
    )
}

/// Merge the placement `kapsl build --placement` names into an arbitrary
/// package metadata object, as its `metadata.serving.placement`.
pub fn apply_serving_placement_override(
    metadata: Option<serde_json::Value>,
    placement: Option<Placement>,
) -> Result<Option<serde_json::Value>, String> {
    set_serving_value(
        metadata,
        PLACEMENT_METADATA_KEY,
        placement.map(Placement::as_str),
        "--placement",
    )
}

/// `metadata` with `metadata.serving.<key>` set to `value`, over what the
/// metadata held there, and everything else kept. `None` leaves `metadata`
/// as it is. `option` names the build option in the refusal of metadata that
/// is not an object.
fn set_serving_value(
    metadata: Option<serde_json::Value>,
    key: &str,
    value: Option<&str>,
    option: &str,
) -> Result<Option<serde_json::Value>, String> {
    let Some(value) = value else {
        return Ok(metadata);
    };

    let mut metadata = metadata.unwrap_or_else(|| serde_json::json!({}));
    let metadata_object = metadata
        .as_object_mut()
        .ok_or_else(|| format!("package metadata must be a JSON object when {option} is used"))?;
    let serving = metadata_object
        .entry(SERVING_METADATA_KEY.to_string())
        .or_insert_with(|| serde_json::json!({}));
    let serving_object = serving
        .as_object_mut()
        .ok_or_else(|| format!("metadata.serving must be a JSON object when {option} is used"))?;
    serving_object.insert(
        key.to_string(),
        serde_json::Value::String(value.to_string()),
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
            yaml_serde::from_str(&format!("serving:\n  backend: {backend}\n"))
                .expect("policy metadata"),
        );
    }

    #[test]
    fn a_package_states_a_contract_and_a_backend_that_can_be_read() {
        let gguf = manifest("gguf", "causal-lm", "generate");
        assert!(validate_package(&gguf).is_ok());
        // Whether the backend it names serves the model is the pack's to
        // say, where it is loaded.
        let mut onnx = manifest("onnx", "embedding", "embed");
        set_policy(&mut onnx, "llama_cpp");
        assert!(validate_package(&onnx).is_ok());

        let mut fake = manifest("kapsl-fake", "fake-echo", "generate");
        fake.framework = "kapsl-fake".to_string();
        fake.model_file = "model.json".to_string();
        assert!(validate_package(&fake).is_ok());
        set_policy(&mut fake, "fake-native");
        assert!(validate_package(&fake).is_ok());

        fake.model_type = Some("Not A Value".to_string());
        let error = validate_package(&fake).unwrap_err();
        assert!(
            error.contains("model_type `not a value` is not a contract value"),
            "{error}"
        );
        fake.model_type = Some("fake-echo".to_string());
        fake.metadata = Some(
            yaml_serde::from_str("serving:\n  backend: fake-native\n  backend_pack: other\n")
                .unwrap(),
        );
        let error = validate_package(&fake).unwrap_err();
        assert!(error.contains("name different backends"), "{error}");
        set_policy(&mut fake, "'not an id!'");
        assert!(validate_package(&fake).is_err());

        // A package that declares no format and names no backend is checked
        // against the model contract of its file, which explains what it is
        // not.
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
    fn a_gguf_manifest_without_a_task_is_given_the_contract_it_is_read_as() {
        let axes = |manifest: &Manifest| {
            [
                manifest.format.clone(),
                manifest.model_type.clone(),
                manifest.task.clone(),
            ]
        };
        let declared = |framework: &str, model_type: Option<&str>, task: Option<&str>| {
            let mut manifest = manifest("gguf", "", "");
            manifest.framework = framework.to_string();
            manifest.format = None;
            manifest.model_type = model_type.map(str::to_string);
            manifest.task = task.map(str::to_string);
            let before = (axes(&manifest), ModelContract::from_manifest(&manifest));
            declare_gguf_contract(&mut manifest);
            // Whatever is written down, the engine reads the same contract.
            assert_eq!(ModelContract::from_manifest(&manifest), before.1);
            (before.0, axes(&manifest))
        };
        let written = |model_type: &str, task: &str| {
            ["gguf", model_type, task].map(|axis| Some(axis.to_string()))
        };

        let generates = written("causal-lm", "generate");
        assert_eq!(declared("gguf", None, None).1, generates);
        assert_eq!(declared(" GGUF ", Some(""), Some(" ")).1, generates);
        // A model type without a task is served for that type's task.
        assert_eq!(
            declared("gguf", Some("embedding"), None).1,
            written("embedding", "embed")
        );

        // Nothing is added to a declared task, nor to another framework.
        for (framework, model_type, task) in [
            ("gguf", None, Some("embed")),
            ("gguf", Some("seq-classifier"), Some("rerank")),
            ("onnx", None, None),
            ("llm", None, None),
            ("safetensors", None, None),
        ] {
            let (before, after) = declared(framework, model_type, task);
            assert_eq!(after, before, "{framework} {model_type:?} {task:?}");
        }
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
    fn a_model_file_of_another_format_than_the_package_is_refused() {
        let mut mislabeled = manifest("gguf", "causal-lm", "generate");
        mislabeled.format = None;
        mislabeled.framework = "llm".to_string();
        let error = validate_model_contract(&mislabeled).unwrap_err();
        assert!(
            error.contains("is a gguf model but the package resolves to format `onnx`"),
            "unexpected: {error}"
        );
    }

    #[test]
    fn a_format_of_a_pack_is_left_to_the_pack() {
        // Whether a pack serves it is decided where a pack is chosen; the
        // file of such a format has no extension this check knows.
        let mut other = manifest("kapsl-fake", "fake-echo", "generate");
        other.model_file = "model.json".to_string();
        assert!(validate_model_contract(&other).is_ok());
        // A known format is still held to its file.
        let mut onnx = manifest("onnx", "detector", "rerank");
        assert!(validate_model_contract(&onnx).is_ok());
        onnx.model_file = "model.json".to_string();
        let error = validate_model_contract(&onnx).unwrap_err();
        assert!(
            error.contains("unsupported extension"),
            "unexpected: {error}"
        );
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
    fn cli_override_preserves_other_serving_metadata() {
        let metadata = serde_json::json!({
            "owner": "test",
            "serving": {"max_context": 4096, "backend": "auto"}
        });
        let merged = apply_serving_backend_override(
            Some(metadata),
            Some(&BackendRequest::Pack("llama_cpp".to_string())),
        )
        .expect("merge")
        .expect("metadata");
        assert_eq!(merged["owner"], "test");
        assert_eq!(merged["serving"]["max_context"], 4096);
        assert_eq!(merged["serving"]["backend"], "llama_cpp");
    }

    #[test]
    fn a_build_placement_is_stored_beside_the_other_serving_metadata() {
        let metadata = serde_json::json!({
            "owner": "test",
            "serving": {"backend": "llama-cpp", "placement": "native"}
        });
        let merged = apply_serving_placement_override(Some(metadata), Some(Placement::Process))
            .expect("merge")
            .expect("metadata");
        assert_eq!(merged["owner"], "test");
        assert_eq!(merged["serving"]["backend"], "llama-cpp");
        assert_eq!(merged["serving"]["placement"], "process");

        // The engine reads it back as the package's placement.
        let mut manifest = manifest("gguf", "causal-lm", "generate");
        manifest.metadata = Some(yaml_serde::to_value(&merged).expect("yaml metadata"));
        assert_eq!(
            crate::runtime::model::package_placement(&manifest),
            Ok(Some(Placement::Process))
        );

        // Without metadata the option makes the serving object; without the
        // option the metadata stays as it is.
        let made = apply_serving_placement_override(None, Some(Placement::Container))
            .expect("merge")
            .expect("metadata");
        assert_eq!(
            made,
            serde_json::json!({"serving": {"placement": "container"}})
        );
        assert_eq!(apply_serving_placement_override(None, None), Ok(None));

        // Metadata that is no object is refused, naming the option.
        assert_eq!(
            apply_serving_placement_override(
                Some(serde_json::json!({"serving": "native"})),
                Some(Placement::Native)
            ),
            Err("metadata.serving must be a JSON object when --placement is used".to_string())
        );
        assert_eq!(
            apply_serving_placement_override(Some(serde_json::json!([])), Some(Placement::Native)),
            Err("package metadata must be a JSON object when --placement is used".to_string())
        );
    }
}
