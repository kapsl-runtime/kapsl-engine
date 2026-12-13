use crate::bundle::{
    activate_bundle_with_manager, append_bytes, create_bundle, inspect_bundle_manifest,
    local_backend_artifact, resolve_bundle_target, sanitize_bundle_name, sha256_bytes,
    target_for_accelerator_profile, validate_bundle_relative_path, BundleRequest,
};
use crate::{
    current_platform, sha256_file, BackendAccelerator, BackendAcceleratorRequirements,
    BackendIndex, BackendManager, BackendMemoryBehavior, BackendPackCapabilities,
    BackendPackManifest, BackendTarget, STANDARD_NATIVE_ADAPTER_ABI,
};
use flate2::write::GzEncoder;
use flate2::Compression;
use kapsl_engine_core::runtime::model::inspect_serving_manifest;
use kapsl_engine_core::runtime::release::{runtime_release_version, MANAGED_VLLM_PACK_PROFILE};
use kapsl_hal::device::DeviceInfo;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tar::Builder;

use crate::test_package::write_test_package;
use crate::{
    BackendExecutionMode, BackendInstaller, BackendMemoryManifest, BACKEND_INDEX_SCHEMA_VERSION,
    BACKEND_PACK_SCHEMA_VERSION, BACKEND_RUNTIME_ABI,
};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use ed25519_dalek::{Signer, SigningKey};
use kapsl_engine_core::runtime::model::{
    apply_serving_backend_override, BackendRequest, ServingBackendPolicy,
};
use std::sync::Barrier;

fn sign_index(key: &SigningKey, bytes: &[u8]) -> String {
    let mut message = b"kapsl-backend-index-v1\0".to_vec();
    message.extend_from_slice(bytes);
    format!("ed25519:{}", BASE64.encode(key.sign(&message).to_bytes()))
}

fn sign_artifact(key: &SigningKey, digest: &str) -> String {
    let message = format!("kapsl-backend-artifact-v1\0sha256:{digest}");
    format!(
        "ed25519:{}",
        BASE64.encode(key.sign(message.as_bytes()).to_bytes())
    )
}

fn bundle_manager_fixture() -> (tempfile::TempDir, BackendManager) {
    let root = tempfile::tempdir().unwrap();
    let artifact = root.path().join("vllm.tar.gz");
    let file = File::create(&artifact).unwrap();
    let encoder = GzEncoder::new(file, Compression::fast());
    let mut archive = Builder::new(encoder);
    let payload = serde_json::json!({
        "schema_version": BACKEND_PACK_SCHEMA_VERSION,
        "backend": "vllm",
        "profile": MANAGED_VLLM_PACK_PROFILE,
        "pack_version": "test",
        "runtime_abi": BACKEND_RUNTIME_ABI,
        "platform": "linux-x86_64",
        "execution_mode": "external",
        "entrypoint": "bin/python"
    });
    append_bytes(
        &mut archive,
        "backend-pack.json",
        &serde_json::to_vec(&payload).unwrap(),
        0o644,
    )
    .unwrap();
    append_bytes(&mut archive, "bin/python", b"#!/bin/sh\n", 0o755).unwrap();
    archive.finish().unwrap();
    archive.into_inner().unwrap().finish().unwrap();

    let signing = SigningKey::from_bytes(&[19_u8; 32]);
    let digest = sha256_file(&artifact).unwrap();
    let vllm_pack = BackendPackManifest {
        schema_version: BACKEND_PACK_SCHEMA_VERSION,
        backend: "vllm".to_string(),
        profile: MANAGED_VLLM_PACK_PROFILE.to_string(),
        pack_version: "test".to_string(),
        runtime_abi: BACKEND_RUNTIME_ABI,
        adapter_abi: None,
        compatible_kapsl: format!("={}", runtime_release_version()),
        platform: "linux-x86_64".to_string(),
        architecture: "x86_64".to_string(),
        accelerator_profile: "cuda".to_string(),
        accelerator_requirements: Default::default(),
        minimum_cuda: None,
        minimum_driver: None,
        execution_mode: BackendExecutionMode::External,
        kv_mode: None,
        formats: Vec::new(),
        model_types: Vec::new(),
        tasks: Vec::new(),
        capabilities: Default::default(),
        memory_behavior: Default::default(),
        entrypoint: "bin/python".to_string(),
        artifact: "https://downloads.kapsl.test/vllm.tar.gz".to_string(),
        download_bytes: fs::metadata(&artifact).unwrap().len(),
        installed_bytes: 4096,
        sha256: digest.clone(),
        signature: sign_artifact(&signing, &digest),
        memory: BackendMemoryManifest::default(),
        installer: BackendInstaller::Extract,
        files_blake3: None,
        files: BTreeMap::from([("bin/python".to_string(), sha256_bytes(b"#!/bin/sh\n"))]),
        licenses: Vec::new(),
        priority: 100,
    };

    let onnx_artifact = root.path().join("onnx-cpu.tar.gz");
    let file = File::create(&onnx_artifact).unwrap();
    let encoder = GzEncoder::new(file, Compression::fast());
    let mut archive = Builder::new(encoder);
    let onnx_entrypoint = b"fixture ONNX native entrypoint";
    let payload = serde_json::json!({
        "schema_version": BACKEND_PACK_SCHEMA_VERSION,
        "backend": "onnx",
        "profile": crate::ONNX_CPU_PACK_PROFILE,
        "pack_version": "test",
        "runtime_abi": BACKEND_RUNTIME_ABI,
        "adapter_abi": STANDARD_NATIVE_ADAPTER_ABI,
        "platform": "linux-x86_64",
        "execution_mode": "native",
        "entrypoint": "libkapsl_backend_onnx.so"
    });
    append_bytes(
        &mut archive,
        "backend-pack.json",
        &serde_json::to_vec(&payload).unwrap(),
        0o644,
    )
    .unwrap();
    append_bytes(
        &mut archive,
        "libkapsl_backend_onnx.so",
        onnx_entrypoint,
        0o644,
    )
    .unwrap();
    archive.finish().unwrap();
    archive.into_inner().unwrap().finish().unwrap();
    let onnx_digest = sha256_file(&onnx_artifact).unwrap();
    let onnx_pack = BackendPackManifest {
        schema_version: BACKEND_PACK_SCHEMA_VERSION,
        backend: "onnx".to_string(),
        profile: crate::ONNX_CPU_PACK_PROFILE.to_string(),
        pack_version: "test".to_string(),
        runtime_abi: BACKEND_RUNTIME_ABI,
        adapter_abi: Some(STANDARD_NATIVE_ADAPTER_ABI.to_string()),
        compatible_kapsl: format!("={}", runtime_release_version()),
        platform: "linux-x86_64".to_string(),
        architecture: "x86_64".to_string(),
        accelerator_profile: "cpu".to_string(),
        accelerator_requirements: BackendAcceleratorRequirements {
            kind: Some("cpu".to_string()),
            execution_providers: vec!["cpu".to_string()],
            implicit_cpu_fallback: Some(false),
        },
        minimum_cuda: None,
        minimum_driver: None,
        execution_mode: BackendExecutionMode::Native,
        kv_mode: None,
        formats: vec!["onnx".to_string()],
        model_types: Vec::new(),
        tasks: vec!["forward".to_string()],
        capabilities: BackendPackCapabilities {
            batching: true,
            streaming: false,
            cancellation: true,
            memory_reporting: true,
            governed_device_allocator: false,
            scoped_device_allocator: false,
            kv_participation: false,
            concurrent_inference: true,
        },
        memory_behavior: BackendMemoryBehavior {
            allocation_scope: None,
            device_allocation: Some("none".to_string()),
            planned_reporting: true,
            live_reporting: true,
            request_reporting: true,
            synchronize_before_free: false,
        },
        entrypoint: "libkapsl_backend_onnx.so".to_string(),
        artifact: "https://downloads.kapsl.test/onnx-cpu.tar.gz".to_string(),
        download_bytes: fs::metadata(&onnx_artifact).unwrap().len(),
        installed_bytes: 4096,
        sha256: onnx_digest.clone(),
        signature: sign_artifact(&signing, &onnx_digest),
        memory: BackendMemoryManifest::default(),
        installer: BackendInstaller::Extract,
        files_blake3: None,
        files: BTreeMap::from([(
            "libkapsl_backend_onnx.so".to_string(),
            sha256_bytes(onnx_entrypoint),
        )]),
        licenses: Vec::new(),
        priority: 100,
    };

    let llama_artifact = root.path().join("llama-cpp-cpu.tar.gz");
    let file = File::create(&llama_artifact).unwrap();
    let encoder = GzEncoder::new(file, Compression::fast());
    let mut archive = Builder::new(encoder);
    let llama_entrypoint = b"fixture llama.cpp native entrypoint";
    let payload = serde_json::json!({
        "schema_version": BACKEND_PACK_SCHEMA_VERSION,
        "backend": "llama-cpp",
        "profile": crate::LLAMA_CPP_CPU_PACK_PROFILE,
        "pack_version": "test",
        "runtime_abi": BACKEND_RUNTIME_ABI,
        "platform": "linux-x86_64",
        "execution_mode": "native",
        "kv_mode": "native",
        "entrypoint": "lib/libkapsl_backend_llama_cpp.so"
    });
    append_bytes(
        &mut archive,
        "backend-pack.json",
        &serde_json::to_vec(&payload).unwrap(),
        0o644,
    )
    .unwrap();
    append_bytes(
        &mut archive,
        "lib/libkapsl_backend_llama_cpp.so",
        llama_entrypoint,
        0o644,
    )
    .unwrap();
    archive.finish().unwrap();
    archive.into_inner().unwrap().finish().unwrap();
    let llama_digest = sha256_file(&llama_artifact).unwrap();
    let llama_pack = BackendPackManifest {
        schema_version: BACKEND_PACK_SCHEMA_VERSION,
        backend: "llama-cpp".to_string(),
        profile: crate::LLAMA_CPP_CPU_PACK_PROFILE.to_string(),
        pack_version: "test".to_string(),
        runtime_abi: BACKEND_RUNTIME_ABI,
        adapter_abi: None,
        compatible_kapsl: format!("={}", runtime_release_version()),
        platform: "linux-x86_64".to_string(),
        architecture: "x86_64".to_string(),
        accelerator_profile: "cpu".to_string(),
        accelerator_requirements: Default::default(),
        minimum_cuda: None,
        minimum_driver: None,
        execution_mode: BackendExecutionMode::Native,
        kv_mode: Some("native".to_string()),
        formats: Vec::new(),
        model_types: Vec::new(),
        tasks: Vec::new(),
        capabilities: Default::default(),
        memory_behavior: Default::default(),
        entrypoint: "lib/libkapsl_backend_llama_cpp.so".to_string(),
        artifact: "https://downloads.kapsl.test/llama-cpp-cpu.tar.gz".to_string(),
        download_bytes: fs::metadata(&llama_artifact).unwrap().len(),
        installed_bytes: 4096,
        sha256: llama_digest.clone(),
        signature: sign_artifact(&signing, &llama_digest),
        memory: BackendMemoryManifest::default(),
        installer: BackendInstaller::Extract,
        files_blake3: None,
        files: BTreeMap::from([(
            "lib/libkapsl_backend_llama_cpp.so".to_string(),
            sha256_bytes(llama_entrypoint),
        )]),
        licenses: Vec::new(),
        priority: 100,
    };
    let index = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: runtime_release_version(),
        generated_at: "2026-08-25T00:00:00Z".to_string(),
        packs: vec![vllm_pack, onnx_pack, llama_pack],
    };
    let index_bytes = serde_json::to_vec_pretty(&index).unwrap();
    let index_path = root.path().join("backend-index.json");
    fs::write(&index_path, &index_bytes).unwrap();
    fs::write(
        root.path().join("backend-index.json.sig"),
        sign_index(&signing, &index_bytes),
    )
    .unwrap();
    let manager = BackendManager::for_test(
        root.path().join("backend-cache"),
        &runtime_release_version(),
        index_path,
        signing.verifying_key(),
        false,
    );
    (root, manager)
}

/// Writes `<name>.<extension>` and packages it as `<name>.aimod` with the
/// manifest `kapsl build` writes for such a file: the framework is the
/// extension, and a generative model also declares its `format`,
/// `model_type` and `task`.
fn write_model_package(
    root: &Path,
    name: &str,
    extension: &str,
    weights: String,
    generative: bool,
    serving_backend: Option<ServingBackendPolicy>,
) -> PathBuf {
    let model_file = format!("{name}.{extension}");
    let model = root.join(&model_file);
    let package = root.join(format!("{name}.aimod"));
    fs::write(&model, weights).unwrap();
    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        .to_string();
    let requested = serving_backend.map(BackendRequest::from);
    let metadata = apply_serving_backend_override(None, requested.as_ref())
        .unwrap()
        .map(|metadata| serde_yaml::to_value(metadata).unwrap());
    let manifest = kapsl_core::Manifest {
        project_name: name.to_string(),
        framework: extension.to_string(),
        version: "1.0.0".to_string(),
        created_at,
        model_file: model_file.clone(),
        format: generative.then(|| extension.to_string()),
        model_type: generative.then(|| "causal-lm".to_string()),
        task: generative.then(|| "generate".to_string()),
        metadata,
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    };
    write_test_package(&package, &manifest, &[(model, model_file.as_str())]);
    package
}

fn package_model(
    root: &Path,
    name: &str,
    safetensors: bool,
    serving_backend: Option<ServingBackendPolicy>,
) -> PathBuf {
    let extension = if safetensors { "safetensors" } else { "onnx" };
    let weights = format!("dummy {name} weights");
    write_model_package(root, name, extension, weights, safetensors, serving_backend)
}

fn package_gguf_model(root: &Path, name: &str) -> PathBuf {
    let weights = format!("dummy {name} GGUF weights");
    let serving_backend = Some(ServingBackendPolicy::LlamaCpp);
    write_model_package(root, name, "gguf", weights, true, serving_backend)
}

#[test]
fn parses_cross_platform_targets() {
    let info = DeviceInfo::probe();
    let (target, manifest) = resolve_bundle_target(Some("linux-x86_64-cuda"), &info).unwrap();
    assert_eq!(target.platform, "linux-x86_64");
    assert_eq!(target.architecture, "x86_64");
    assert_eq!(target.accelerator, BackendAccelerator::Cuda);
    assert_eq!(manifest.accelerator, "cuda");
}

#[test]
fn signed_bundle_accelerator_descriptor_resolves_without_backend_ids() {
    let base = BackendTarget {
        platform: "linux-x86_64".to_string(),
        architecture: "x86_64".to_string(),
        accelerator: BackendAccelerator::Cuda,
        cuda_version: Some("12.6".to_string()),
        driver_version: Some("560.28.03".to_string()),
    };
    let cpu = target_for_accelerator_profile(&base, "cpu").unwrap();
    assert_eq!(cpu.accelerator, BackendAccelerator::Cpu);
    assert_eq!(cpu.cuda_version, None);
    assert_eq!(cpu.driver_version, None);

    let cuda = target_for_accelerator_profile(&base, "cuda").unwrap();
    assert_eq!(cuda.accelerator, BackendAccelerator::Cuda);
    assert_eq!(cuda.cuda_version.as_deref(), Some("12.6"));

    let tensorrt = target_for_accelerator_profile(&base, "tensorrt").unwrap();
    assert_eq!(tensorrt.accelerator, BackendAccelerator::TensorRt);
    assert!(target_for_accelerator_profile(&base, "vendor-gpu").is_err());
}

#[test]
fn rejects_unsafe_manifest_paths() {
    assert!(validate_bundle_relative_path("models/model.aimod").is_ok());
    assert!(validate_bundle_relative_path("../model.aimod").is_err());
    assert!(validate_bundle_relative_path("/tmp/model.aimod").is_err());
}

#[test]
fn sanitizes_archive_names() {
    assert_eq!(sanitize_bundle_name("my model.aimod"), "my_model.aimod");
    assert_eq!(sanitize_bundle_name("../"), ".._");
}

#[test]
fn local_bundle_artifact_must_match_its_signed_index_entry() {
    let (root, manager) = bundle_manager_fixture();
    let index = manager.load_index().unwrap();
    let pack = index
        .packs
        .iter()
        .find(|pack| pack.backend == "onnx" && pack.profile == "cpu")
        .unwrap();
    let artifacts = root.path().join("tampered-artifacts");
    fs::create_dir(&artifacts).unwrap();
    let artifacts = artifacts.canonicalize().unwrap();
    let file_name = pack.artifact.rsplit('/').next().unwrap();
    fs::write(artifacts.join(file_name), b"not the signed archive").unwrap();

    let error = local_backend_artifact(&manager, pack, &artifacts)
        .unwrap_err()
        .to_string();
    assert!(error.contains("size mismatch") || error.contains("checksum mismatch"));
}

#[test]
fn single_model_offline_bundle_round_trips_from_cache() {
    let (root, manager) = bundle_manager_fixture();
    let model = package_model(root.path(), "model", true, None);
    let output = root.path().join("model.kapsl-bundle");
    let info = DeviceInfo::probe();
    let args = BundleRequest {
        model: vec![model],
        output: output.clone(),
        target: Some(format!("{}-cpu", current_platform())),
        backend_artifacts_dir: Some(root.path().to_path_buf()),
    };
    create_bundle(&args, &info, &manager).unwrap();

    let bundle_cache = root.path().join("bundle-cache");
    let first = activate_bundle_with_manager(&output, &info, &bundle_cache, &manager).unwrap();
    let second = activate_bundle_with_manager(&output, &info, &bundle_cache, &manager).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.len(), 1);
    assert!(first[0].is_file());
    assert_eq!(
        inspect_serving_manifest(&first[0]).unwrap().project_name,
        "model"
    );
}

#[test]
fn linux_multi_model_bundle_deduplicates_onnx_cpu_pack() {
    let (root, manager) = bundle_manager_fixture();
    let model_a = package_model(root.path(), "onnx-a", false, None);
    let model_b = package_model(root.path(), "onnx-b", false, None);
    let output = root.path().join("onnx-production.kapsl-bundle");
    create_bundle(
        &BundleRequest {
            model: vec![model_a, model_b],
            output: output.clone(),
            target: Some("linux-x86_64-cpu".to_string()),
            backend_artifacts_dir: Some(root.path().to_path_buf()),
        },
        &DeviceInfo::probe(),
        &manager,
    )
    .unwrap();

    let manifest = inspect_bundle_manifest(&output).unwrap();
    assert_eq!(manifest.models.len(), 2);
    assert_eq!(manifest.backends.len(), 1);
    assert_eq!(manifest.backends[0].backend, "onnx");
    assert_eq!(manifest.backends[0].profile, crate::ONNX_CPU_PACK_PROFILE);
}

#[test]
fn linux_multi_model_bundle_deduplicates_llama_cpp_cpu_pack() {
    let (root, manager) = bundle_manager_fixture();
    let model_a = package_gguf_model(root.path(), "gguf-a");
    let model_b = package_gguf_model(root.path(), "gguf-b");
    let output = root.path().join("gguf-production.kapsl-bundle");
    create_bundle(
        &BundleRequest {
            model: vec![model_a, model_b],
            output: output.clone(),
            target: Some("linux-x86_64-cpu".to_string()),
            backend_artifacts_dir: Some(root.path().to_path_buf()),
        },
        &DeviceInfo::probe(),
        &manager,
    )
    .unwrap();

    let manifest = inspect_bundle_manifest(&output).unwrap();
    assert_eq!(manifest.models.len(), 2);
    assert_eq!(manifest.backends.len(), 1);
    assert_eq!(manifest.backends[0].backend, "llama-cpp");
    assert_eq!(
        manifest.backends[0].profile,
        crate::LLAMA_CPP_CPU_PACK_PROFILE
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux_gguf_offline_bundle_installs_its_llama_cpp_pack() {
    let (root, manager) = bundle_manager_fixture();
    let model = package_gguf_model(root.path(), "offline-gguf");
    let output = root.path().join("offline-gguf.kapsl-bundle");
    let info = DeviceInfo::probe();
    create_bundle(
        &BundleRequest {
            model: vec![model],
            output: output.clone(),
            target: Some("linux-x86_64-cpu".to_string()),
            backend_artifacts_dir: Some(root.path().to_path_buf()),
        },
        &info,
        &manager,
    )
    .unwrap();

    let models =
        activate_bundle_with_manager(&output, &info, &root.path().join("bundle-cache"), &manager)
            .unwrap();
    assert_eq!(models.len(), 1);
    let installed = manager.list().unwrap();
    assert_eq!(installed.len(), 1);
    assert_eq!(installed[0].backend, "llama-cpp");
    assert_eq!(installed[0].profile, crate::LLAMA_CPP_CPU_PACK_PROFILE);
    assert!(installed[0].valid);
}

#[test]
fn a_bundle_carries_the_backend_pack_of_a_model_for_another_backend() {
    use crate::manager::contract_index_fixture::{contract_pack, manager_of, signing_key};

    // The index holds one backend contract v1 pack, for this release.
    let root = tempfile::tempdir().unwrap();
    let signing = signing_key();
    let runtime = runtime_release_version();
    let mut pack = contract_pack(root.path(), &signing, "example-native", false);
    pack["compatible_kapsl"] = serde_json::json!(format!("={runtime}"));
    let manager = manager_of(root.path(), &runtime, vec![pack], &signing, false);

    // No route of the serving policy keeps a package that names that
    // backend: the pack manifests choose its pack.
    let weights = root.path().join("model.safetensors");
    fs::write(&weights, "dummy weights").unwrap();
    let package = root.path().join("model.aimod");
    let manifest = kapsl_core::Manifest {
        project_name: "for-a-pack".to_string(),
        framework: "safetensors".to_string(),
        version: "1.0.0".to_string(),
        created_at: "0".to_string(),
        model_file: "model.safetensors".to_string(),
        format: Some("safetensors".to_string()),
        model_type: Some("causal-lm".to_string()),
        task: Some("generate".to_string()),
        metadata: Some(serde_yaml::from_str("serving:\n  backend: example-native\n").unwrap()),
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    };
    write_test_package(&package, &manifest, &[(weights, "model.safetensors")]);

    let output = root.path().join("model.kapsl-bundle");
    let info = DeviceInfo::probe();
    create_bundle(
        &BundleRequest {
            model: vec![package],
            output: output.clone(),
            target: Some(format!("{}-cpu", current_platform())),
            backend_artifacts_dir: None,
        },
        &info,
        &manager,
    )
    .unwrap();
    let bundled = inspect_bundle_manifest(&output).unwrap();
    let backends: Vec<(&str, &str)> = bundled
        .backends
        .iter()
        .map(|backend| (backend.backend.as_str(), backend.profile.as_str()))
        .collect();
    assert_eq!(backends, [("example-native", "cpu")]);

    // Activation checks the same closure and installs the pack the bundle
    // carries.
    assert!(manager.list().unwrap().is_empty());
    let models =
        activate_bundle_with_manager(&output, &info, &root.path().join("bundle-cache"), &manager)
            .unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(
        inspect_serving_manifest(&models[0]).unwrap().project_name,
        "for-a-pack"
    );
    let installed = manager.list().unwrap();
    assert_eq!(installed.len(), 1);
    assert_eq!(installed[0].backend, "example-native");
    assert_eq!(installed[0].profile, "cpu");
    assert!(installed[0].valid);
}

#[test]
fn multi_model_bundle_deduplicates_required_backend_pack() {
    let (root, manager) = bundle_manager_fixture();
    let model_a = package_model(
        root.path(),
        "model-a",
        true,
        Some(ServingBackendPolicy::Vllm),
    );
    let model_b = package_model(
        root.path(),
        "model-b",
        true,
        Some(ServingBackendPolicy::Vllm),
    );
    let output = root.path().join("production.kapsl-bundle");
    let args = BundleRequest {
        model: vec![model_a, model_b],
        output: output.clone(),
        target: Some("linux-x86_64-cuda".to_string()),
        backend_artifacts_dir: Some(root.path().to_path_buf()),
    };
    create_bundle(&args, &DeviceInfo::probe(), &manager).unwrap();

    let manifest = inspect_bundle_manifest(&output).unwrap();
    assert_eq!(manifest.models.len(), 2);
    assert_eq!(manifest.backends.len(), 1);
    assert_eq!(manifest.backends[0].backend, "vllm");
    assert_eq!(manifest.backends[0].profile, MANAGED_VLLM_PACK_PROFILE);
}

#[test]
fn concurrent_bundle_activation_produces_one_valid_cache() {
    let (root, manager) = bundle_manager_fixture();
    let model = package_model(root.path(), "concurrent", true, None);
    let output = root.path().join("concurrent.kapsl-bundle");
    let info = DeviceInfo::probe();
    create_bundle(
        &BundleRequest {
            model: vec![model],
            output: output.clone(),
            target: Some(format!("{}-cpu", current_platform())),
            backend_artifacts_dir: Some(root.path().to_path_buf()),
        },
        &info,
        &manager,
    )
    .unwrap();

    let cache = root.path().join("concurrent-cache");
    let manager = Arc::new(manager);
    let info = Arc::new(info);
    let barrier = Arc::new(Barrier::new(4));
    let handles = (0..4)
        .map(|_| {
            let output = output.clone();
            let cache = cache.clone();
            let manager = manager.clone();
            let info = info.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                activate_bundle_with_manager(&output, &info, &cache, &manager).unwrap()
            })
        })
        .collect::<Vec<_>>();
    let resolved = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect::<Vec<_>>();
    assert!(resolved.windows(2).all(|pair| pair[0] == pair[1]));
    assert!(resolved[0][0].is_file());
}
