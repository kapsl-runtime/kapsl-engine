use crate::{
    build_contract, create_kapsl_package, create_kapsl_package_from_context,
    find_model_file_in_context, model_files_in_context, parse_context_manifest,
    resolve_axis_triple, AxisOverrides, ContextManifest, ContextPackageRequest,
    PackageKapslRequest, TempDirGuard,
};
use kapsl_core::model_contract::effective_format;
use kapsl_core::{ModelContract, PackageLoader};
use kapsl_engine_core::runtime::model::{
    inspect_serving_manifest, package_backend_request, package_placement, BackendRequest,
};
use kapsl_engine_core::runtime::resources::Placement;
use std::fs;
use std::path::{Path, PathBuf};

fn file_build_request(model_path: &Path, output_path: &Path) -> PackageKapslRequest {
    PackageKapslRequest {
        model_path: model_path.to_string_lossy().to_string(),
        output_path: Some(output_path.to_string_lossy().to_string()),
        project_name: None,
        framework: None,
        format: None,
        model_type: None,
        task: None,
        serving_backend: None,
        placement: None,
        version: None,
        metadata: None,
    }
}

#[test]
fn test_file_build_infers_safetensors_instead_of_pytorch_or_onnx() {
    let temp_dir = TempDirGuard::new("kapsl-build-safetensors-format").expect("temp dir");
    let model_path = temp_dir.path().join("model.safetensors");
    let output_path = temp_dir.path().join("model.aimod");
    fs::write(&model_path, b"dummy model").expect("model file");

    let response = create_kapsl_package(&file_build_request(&model_path, &output_path))
        .expect("safetensors package");
    assert_eq!(response.framework, "safetensors");

    let manifest = inspect_serving_manifest(&output_path).expect("packaged manifest");
    assert_eq!(manifest.framework, "safetensors");
    assert_eq!(effective_format(&manifest), "safetensors");
}

/// The `format`, `model_type` and `task` a package was written with.
fn written_axes(package: &Path) -> [Option<String>; 3] {
    let manifest = inspect_serving_manifest(package).expect("packaged manifest");
    [manifest.format, manifest.model_type, manifest.task]
}

fn axes(format: &str, model_type: &str, task: &str) -> [Option<String>; 3] {
    [format, model_type, task].map(|axis| Some(axis.to_string()))
}

#[test]
fn test_file_build_without_options_writes_the_axes_of_a_gguf_model_only() {
    let temp_dir = TempDirGuard::new("kapsl-build-bare-file").expect("temp dir");
    let build = |file: &str, framework: Option<&str>| {
        let model_path = temp_dir.path().join(file);
        let output_path = temp_dir.path().join(format!("{file}.aimod"));
        fs::write(&model_path, b"dummy model").expect("model file");
        let request = PackageKapslRequest {
            framework: framework.map(str::to_string),
            ..file_build_request(&model_path, &output_path)
        };
        create_kapsl_package(&request).expect("package");
        written_axes(&output_path)
    };

    // The pack that serves a GGUF model reads its task from the manifest.
    let generates = axes("gguf", "causal-lm", "generate");
    assert_eq!(build("bare.gguf", None), generates);
    assert_eq!(build("named.gguf", Some("gguf")), generates);

    // The others are written as before, with the framework alone.
    assert_eq!(build("bare.onnx", None), [None, None, None]);
    assert_eq!(build("llm.onnx", Some("llm")), [None, None, None]);
    assert_eq!(build("bare.safetensors", None), [None, None, None]);
}

#[test]
fn test_context_build_writes_the_axes_a_gguf_context_leaves_open() {
    let temp_dir = TempDirGuard::new("kapsl-build-bare-context").expect("temp dir");
    let context_dir = temp_dir.path();
    fs::write(context_dir.join("model.gguf"), b"dummy model").expect("model file");
    let metadata_path = context_dir.join("metadata.json");
    let build = || {
        let response = create_kapsl_package_from_context(ContextPackageRequest::new(context_dir))
            .expect("context package");
        written_axes(Path::new(&response.kapsl_path))
    };
    let generates = axes("gguf", "causal-lm", "generate");

    // No metadata.json: the one the build leaves behind says it too, so the
    // next build of the directory is the same.
    assert_eq!(build(), generates);
    let left: serde_json::Value =
        serde_json::from_slice(&fs::read(&metadata_path).expect("metadata")).expect("json");
    assert_eq!(left["model_type"], "causal-lm");
    assert_eq!(left["task"], "generate");
    assert_eq!(build(), generates);

    // A metadata.json an earlier build left without axes.
    let with = |fields: &str| {
        fs::write(
            &metadata_path,
            format!(r#"{{"framework": "gguf", "model_file": "model.gguf"{fields}}}"#),
        )
        .expect("metadata file");
        build()
    };
    assert_eq!(
        with(r#", "format": null, "model_type": null, "task": null"#),
        generates
    );
    // What metadata.json declares stands.
    assert_eq!(
        with(r#", "model_type": "embedding""#),
        axes("gguf", "embedding", "embed")
    );
    assert_eq!(
        with(r#", "task": "embed""#),
        [None, None, Some("embed".to_string())]
    );
}

#[test]
fn test_file_build_rejects_pytorch_weights_before_creating_package() {
    for extension in ["pt", "pth"] {
        let temp_dir =
            TempDirGuard::new(&format!("kapsl-build-reject-{extension}")).expect("temp dir");
        let model_path = temp_dir.path().join(format!("model.{extension}"));
        let output_path = temp_dir.path().join("model.aimod");
        fs::write(&model_path, b"dummy model").expect("model file");

        let error = create_kapsl_package(&file_build_request(&model_path, &output_path))
            .expect_err("PyTorch build must fail closed");
        assert!(
            error.contains("unsupported framework"),
            "unexpected: {error}"
        );
        assert!(!output_path.exists(), "invalid package must not be created");
    }
}

#[test]
fn test_file_build_packages_a_model_for_a_backend_pack() {
    let temp_dir = TempDirGuard::new("kapsl-build-pack-format").expect("temp dir");
    let model_path = temp_dir.path().join("model.json");
    let output_path = temp_dir.path().join("model.aimod");
    fs::write(&model_path, b"{\"kapsl_fake_model\": 1}").expect("model file");
    let request = PackageKapslRequest {
        format: Some("kapsl-fake".to_string()),
        model_type: Some("fake-echo".to_string()),
        task: Some("generate".to_string()),
        metadata: Some(serde_json::json!({
            "serving": { "backend": "fake-native", "fake-native": { "stream_chunks": 2 } }
        })),
        placement: Some(Placement::Process),
        ..file_build_request(&model_path, &output_path)
    };

    // The engine names no backend for this format: the package only has to
    // state its contract, and a backend pack is chosen where it is loaded.
    let response = create_kapsl_package(&request).expect("package for a backend pack");
    assert_eq!(response.framework, "kapsl-fake");
    let manifest = inspect_serving_manifest(&output_path).expect("packaged manifest");
    assert_eq!(manifest.format.as_deref(), Some("kapsl-fake"));
    assert_eq!(manifest.model_type.as_deref(), Some("fake-echo"));
    assert_eq!(manifest.task.as_deref(), Some("generate"));
    assert_eq!(package_placement(&manifest), Ok(Some(Placement::Process)));
    let metadata = manifest.metadata.expect("package metadata");
    assert_eq!(metadata["serving"]["backend"].as_str(), Some("fake-native"));
    assert_eq!(metadata["serving"]["placement"].as_str(), Some("process"));
    assert_eq!(
        metadata["serving"]["fake-native"]["stream_chunks"].as_i64(),
        Some(2)
    );

    // An axis that no pack manifest could list is refused before a package
    // is written.
    let refused = temp_dir.path().join("refused.aimod");
    let request = PackageKapslRequest {
        format: Some("Not A Format".to_string()),
        ..file_build_request(&model_path, &refused)
    };
    let error = create_kapsl_package(&request).expect_err("invalid format");
    assert!(error.contains("is not a contract value"), "{error}");
    assert!(!refused.exists(), "invalid package must not be created");
}

#[test]
fn test_context_auto_discovery_reports_unsupported_weights() {
    let temp_dir = TempDirGuard::new("kapsl-build-context-reject-pt").expect("temp dir");
    fs::write(temp_dir.path().join("model.pt"), b"dummy model").expect("model file");

    let error = find_model_file_in_context(temp_dir.path()).unwrap_err();
    assert!(
        error.contains("unsupported model weights"),
        "unexpected: {error}"
    );
    assert!(error.contains("model.pt"), "unexpected: {error}");
}

#[test]
fn test_context_lists_every_model_file_it_could_package() {
    let temp_dir = TempDirGuard::new("kapsl-build-context-choices").expect("temp dir");
    let context_dir = temp_dir.path();
    fs::create_dir_all(context_dir.join("onnx")).expect("nested directory");
    fs::write(context_dir.join("model.gguf"), b"dummy model").expect("gguf file");
    fs::write(context_dir.join("onnx/model.onnx"), b"dummy model").expect("onnx file");
    fs::write(context_dir.join("weights.pt"), b"dummy model").expect("PyTorch file");
    fs::write(context_dir.join("README.md"), b"notes").expect("other file");

    let listed = model_files_in_context(context_dir).expect("model files");
    assert_eq!(
        listed,
        [
            context_dir.join("model.gguf"),
            context_dir.join("onnx").join("model.onnx")
        ]
    );
    // Without --model a build cannot choose between them.
    let error = find_model_file_in_context(context_dir).unwrap_err();
    assert!(error.contains("Multiple model files"), "{error}");

    // Nothing in the context names one yet.
    let manifest = parse_context_manifest(context_dir).expect("no metadata.json");
    assert_eq!(manifest.model_file, None);
    assert_eq!(manifest.project_name, None);
    fs::write(
        context_dir.join("metadata.json"),
        r#"{"project_name": "chosen", "model_file": "model.gguf", "task": "generate"}"#,
    )
    .expect("metadata file");
    let manifest = parse_context_manifest(context_dir).expect("metadata.json");
    assert_eq!(manifest.project_name.as_deref(), Some("chosen"));
    assert_eq!(manifest.model_file.as_deref(), Some("model.gguf"));
    assert_eq!(manifest.task.as_deref(), Some("generate"));
    assert_eq!(manifest.format, None);
}

#[test]
fn test_context_build_creates_source_metadata_when_missing() {
    let temp_dir = TempDirGuard::new("kapsl-build-metadata").expect("temp dir");
    let context_dir = temp_dir.path();
    fs::write(context_dir.join("model.onnx"), b"dummy model").expect("model file");

    let response = create_kapsl_package_from_context(ContextPackageRequest::new(context_dir))
        .expect("context package");

    let metadata_path = context_dir.join("metadata.json");
    let response_metadata_path = PathBuf::from(
        response
            .metadata_path
            .as_deref()
            .expect("created metadata path"),
    );
    assert_eq!(
        response_metadata_path
            .canonicalize()
            .expect("response path"),
        metadata_path.canonicalize().expect("metadata path")
    );
    assert!(metadata_path.exists());

    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&metadata_path).expect("metadata"))
            .expect("valid metadata json");
    assert_eq!(manifest["model_file"], "model.onnx");
    assert_eq!(manifest["framework"], "onnx");
    assert_eq!(manifest["version"], "1.0.0");
}

#[test]
fn test_context_build_does_not_overwrite_existing_source_metadata() {
    let temp_dir = TempDirGuard::new("kapsl-build-existing-metadata").expect("temp dir");
    let context_dir = temp_dir.path();
    fs::write(context_dir.join("model.onnx"), b"dummy model").expect("model file");
    let existing_metadata = r#"{
  "project_name": "existing-project",
  "framework": "onnx",
  "version": "2.0.0",
  "model_file": "model.onnx",
  "metadata": {
"owner": "test"
  }
}"#;
    let metadata_path = context_dir.join("metadata.json");
    fs::write(&metadata_path, existing_metadata).expect("metadata file");

    let response = create_kapsl_package_from_context(ContextPackageRequest::new(context_dir))
        .expect("context package");

    assert_eq!(response.metadata_path, None);
    assert_eq!(
        fs::read_to_string(&metadata_path).expect("metadata"),
        existing_metadata
    );
    assert_eq!(response.project_name, "existing-project");
    assert_eq!(response.version, "2.0.0");
}

#[test]
fn test_context_build_embeds_serving_backend_without_overwriting_source_manifest() {
    let temp_dir = TempDirGuard::new("kapsl-build-serving-backend").expect("temp dir");
    let context_dir = temp_dir.path();
    fs::write(context_dir.join("model.gguf"), b"dummy model").expect("model file");
    let existing_metadata = r#"{
  "project_name": "backend-policy-model",
  "framework": "gguf",
  "version": "1.0.0",
  "model_file": "model.gguf",
  "metadata": {
    "owner": "test",
    "serving": {"max_context": 4096}
  }
}"#;
    let metadata_path = context_dir.join("metadata.json");
    fs::write(&metadata_path, existing_metadata).expect("metadata file");

    let llama_cpp = BackendRequest::Pack("llama_cpp".to_string());
    let response = create_kapsl_package_from_context(ContextPackageRequest {
        serving_backend_override: Some(&llama_cpp),
        placement_override: Some(Placement::Process),
        axes: AxisOverrides {
            format: Some("gguf"),
            model_type: Some("causal-lm"),
            task: Some("generate"),
        },
        ..ContextPackageRequest::new(context_dir)
    })
    .expect("context package");

    assert_eq!(
        fs::read_to_string(&metadata_path).expect("source metadata"),
        existing_metadata,
        "an explicit build override must not rewrite a checked-in source manifest"
    );
    let inspected = inspect_serving_manifest(Path::new(&response.kapsl_path))
        .expect("manifest-only backend inspection");
    assert_eq!(
        package_backend_request(&inspected).expect("inspected backend"),
        Some(llama_cpp)
    );
    assert_eq!(package_placement(&inspected), Ok(Some(Placement::Process)));
    let metadata = inspected.metadata.expect("package metadata");
    assert_eq!(metadata["owner"].as_str(), Some("test"));
    assert_eq!(metadata["serving"]["max_context"].as_i64(), Some(4096));
    assert_eq!(metadata["serving"]["backend"].as_str(), Some("llama_cpp"));
    assert_eq!(metadata["serving"]["placement"].as_str(), Some("process"));
}

#[test]
fn test_context_build_preserves_axes_required_by_vllm_policy() {
    let temp_dir = TempDirGuard::new("kapsl-build-vllm-axes").expect("temp dir");
    let context_dir = temp_dir.path();
    fs::write(context_dir.join("model.safetensors"), b"dummy model").expect("model file");
    fs::write(
        context_dir.join("metadata.json"),
        r#"{
  "project_name": "vllm-policy-model",
  "framework": "safetensors",
  "version": "1.0.0",
  "model_file": "model.safetensors",
  "format": "safetensors",
  "model_type": "causal-lm",
  "task": "generate",
  "metadata": {"serving": {"backend": "vllm"}}
}"#,
    )
    .expect("metadata file");

    let response = create_kapsl_package_from_context(ContextPackageRequest::new(context_dir))
        .expect("context package");
    let manifest = inspect_serving_manifest(Path::new(&response.kapsl_path))
        .expect("manifest-only backend inspection");
    assert_eq!(manifest.format.as_deref(), Some("safetensors"));
    assert_eq!(manifest.model_type.as_deref(), Some("causal-lm"));
    assert_eq!(manifest.task.as_deref(), Some("generate"));
    assert_eq!(
        kapsl_engine_core::runtime::model::package_backend_request(&manifest),
        Ok(Some(
            kapsl_engine_core::runtime::model::BackendRequest::Pack("vllm".to_string())
        ))
    );
}

#[test]
fn test_context_build_packages_nested_files_under_their_relative_paths() {
    let temp_dir = TempDirGuard::new("kapsl-build-nested-files").expect("temp dir");
    let context_dir = temp_dir.path().join("source");
    fs::create_dir_all(context_dir.join("graphs")).expect("graphs dir");
    fs::create_dir_all(context_dir.join("assets")).expect("assets dir");
    let files = [
        ("graphs/model.onnx", "fake model"),
        ("vocab.json", "root vocabulary"),
        ("graphs/vocab.json", "graph vocabulary"),
        ("assets/config.json", "model configuration"),
    ];
    for (relative, contents) in files {
        fs::write(context_dir.join(relative), contents).expect("context file");
    }
    fs::write(
        context_dir.join("metadata.json"),
        r#"{
  "project_name": "nested-files",
  "framework": "onnx",
  "version": "1.0",
  "model_file": "graphs/model.onnx"
}"#,
    )
    .expect("metadata file");
    let package = temp_dir.path().join("model.aimod");

    create_kapsl_package_from_context(ContextPackageRequest {
        output_override: Some(&package),
        ..ContextPackageRequest::new(&context_dir)
    })
    .expect("context package");

    let loader = PackageLoader::load(&package).expect("load package");
    assert_eq!(loader.manifest.model_file, "graphs/model.onnx");
    for (relative, contents) in files {
        assert_eq!(
            fs::read_to_string(loader.extracted_path.join(relative)).expect(relative),
            contents
        );
    }
}

#[test]
fn test_context_build_keeps_every_shard_of_a_split_model() {
    let temp_dir = TempDirGuard::new("kapsl-build-shards").expect("temp dir");
    let context_dir = temp_dir.path().join("source");
    fs::create_dir_all(context_dir.join("other")).expect("other dir");
    let kept = [
        ("model-00001-of-00003.safetensors", "shard one"),
        ("model-00002-of-00003.safetensors", "shard two"),
        ("model-00003-of-00003.safetensors", "shard three"),
        ("model.safetensors.index.json", "{}"),
        ("config.json", "{}"),
        // Another directory is another model's business.
        ("other/model-00001-of-00002.safetensors", "elsewhere"),
    ];
    let dropped = [
        // Not shards of the named model: other weights beside it, and a
        // split with another number of shards.
        "adapter.safetensors",
        "model-00001-of-00002.safetensors",
        "draft-00002-of-00003.safetensors",
    ];
    for (relative, contents) in kept {
        fs::write(context_dir.join(relative), contents).expect("context file");
    }
    for relative in dropped {
        fs::write(context_dir.join(relative), "other weights").expect("context file");
    }
    fs::write(
        context_dir.join("metadata.json"),
        r#"{
  "project_name": "split-model",
  "framework": "safetensors",
  "version": "1.0",
  "model_file": "model-00001-of-00003.safetensors"
}"#,
    )
    .expect("metadata file");
    let package = temp_dir.path().join("model.aimod");

    create_kapsl_package_from_context(ContextPackageRequest {
        output_override: Some(&package),
        ..ContextPackageRequest::new(&context_dir)
    })
    .expect("context package");

    let loader = PackageLoader::load(&package).expect("load package");
    for (relative, contents) in kept {
        assert_eq!(
            fs::read_to_string(loader.extracted_path.join(relative)).expect(relative),
            contents
        );
    }
    for relative in dropped {
        assert!(
            !loader.extracted_path.join(relative).exists(),
            "{relative} is in the package"
        );
    }
}

#[test]
fn test_resolve_axis_triple_fills_defaults_and_legacy_framework() {
    let ax =
        |f: Option<&'static str>, m: Option<&'static str>, t: Option<&'static str>| AxisOverrides {
            format: f,
            model_type: m,
            task: t,
        };

    // --format gguf alone -> causal-lm / generate, legacy framework "gguf".
    assert_eq!(
        resolve_axis_triple("onnx", ax(Some("gguf"), None, None)),
        (
            "gguf".into(),
            "causal-lm".into(),
            "generate".into(),
            "gguf".into()
        )
    );

    // --task embed alone -> model type inferred as embedding (coherent pair).
    assert_eq!(
        resolve_axis_triple("onnx", ax(None, None, Some("embed"))),
        (
            "onnx".into(),
            "embedding".into(),
            "embed".into(),
            "onnx".into()
        )
    );

    // --task rerank alone -> a reranker is a sequence classifier, and the
    // task stays rerank.
    assert_eq!(
        resolve_axis_triple("safetensors", ax(None, None, Some("rerank"))),
        (
            "safetensors".into(),
            "seq-classifier".into(),
            "rerank".into(),
            "safetensors".into()
        )
    );

    // onnx + generate -> legacy framework "llm".
    assert_eq!(
        resolve_axis_triple(
            "onnx",
            ax(Some("onnx"), Some("causal-lm"), Some("generate"))
        )
        .3,
        "llm"
    );

    // No overrides -> falls back to the inferred default format.
    assert_eq!(
        resolve_axis_triple("gguf", AxisOverrides::default()).0,
        "gguf"
    );

    // A format only a backend pack serves is its own legacy framework, so a
    // reader from before the split does not take it for an ONNX model.
    assert_eq!(
        resolve_axis_triple(
            "onnx",
            ax(Some("kapsl-fake"), Some("fake-echo"), Some("generate"))
        ),
        (
            "kapsl-fake".into(),
            "fake-echo".into(),
            "generate".into(),
            "kapsl-fake".into()
        )
    );
}

#[test]
fn test_build_contract_is_the_contract_a_loader_reads_of_the_build() {
    let contract = |format: &str, model_type: &str, task: &str| ModelContract {
        format: format.to_string(),
        model_type: model_type.to_string(),
        task: task.to_string(),
    };
    let nothing = ContextManifest::default();
    let untyped = AxisOverrides::default();

    // Nothing typed and no metadata.json: the model file's framework.
    assert_eq!(
        build_contract(Path::new("m.gguf"), None, &nothing, untyped),
        contract("gguf", "causal-lm", "generate")
    );
    assert_eq!(
        build_contract(Path::new("m.onnx"), None, &nothing, untyped),
        contract("onnx", "opaque", "forward")
    );
    // A typed axis fills the others as the build does.
    let embed = AxisOverrides {
        task: Some("embed"),
        ..AxisOverrides::default()
    };
    assert_eq!(
        build_contract(Path::new("m.onnx"), None, &nothing, embed),
        contract("onnx", "embedding", "embed")
    );
    // A legacy framework in metadata.json, and --framework over it.
    let legacy = ContextManifest {
        framework: Some("llm".to_string()),
        ..ContextManifest::default()
    };
    assert_eq!(
        build_contract(Path::new("m.onnx"), None, &legacy, untyped),
        contract("onnx", "causal-lm", "generate")
    );
    assert_eq!(
        build_contract(Path::new("m.onnx"), Some("onnx"), &legacy, untyped),
        contract("onnx", "opaque", "forward")
    );
    // The axes metadata.json declares.
    let declared = ContextManifest {
        model_type: Some("embedding".to_string()),
        ..ContextManifest::default()
    };
    assert_eq!(
        build_contract(Path::new("m.onnx"), None, &declared, untyped),
        contract("onnx", "embedding", "embed")
    );
}
