use crate::manager::{
    current_platform, ensure_has_cuda, ensure_onnx_profile, host_install_target,
    lexical_target_stays_inside, published_pack_accelerators, read_json_bounded, sha256_file,
    validate_payload_manifest, version_at_least, BackendAccelerator,
    BackendAcceleratorRequirements, BackendExecutionMode, BackendIndex, BackendInstaller,
    BackendManager, BackendMemoryBehavior, BackendMemoryManifest, BackendPackCapabilities,
    BackendPackManifest, BackendPackRequirements, BackendPayloadManifest, BackendTarget,
    EnsuredBackend, InstallableBackend, InstalledPackRecord, LlamaCppBackendPackProfile,
    OnnxBackendPackProfile, PackConstraints, BACKEND_INDEX_SCHEMA_VERSION, INSTALL_RECORD_NAME,
    LLAMA_CPP_CPU_PACK_PROFILE, LLAMA_CPP_CUDA12_PACK_PROFILE, MAX_MANIFEST_BYTES,
    ONNX_CPU_PACK_PROFILE, ONNX_CUDA12_PACK_PROFILE, ONNX_TENSORRT10_PACK_PROFILE,
    PAYLOAD_MANIFEST_NAME, STANDARD_NATIVE_ADAPTER_ABI,
};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use ed25519_dalek::{Signer, SigningKey};
use flate2::write::GzEncoder;
use flate2::Compression;
use kapsl_engine_core::runtime::release::{MANAGED_SGLANG_PACK_PROFILE, MANAGED_VLLM_PACK_PROFILE};
use kapsl_hal::device::DeviceInfo;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use tar::Builder;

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

fn build_pack(path: &Path) {
    write_pack_archive(
        path,
        &BackendPayloadManifest {
            schema_version: 1,
            backend: "vllm".to_string(),
            profile: MANAGED_VLLM_PACK_PROFILE.to_string(),
            pack_version: "0.26.1".to_string(),
            runtime_abi: 1,
            adapter_abi: None,
            platform: current_platform(),
            execution_mode: BackendExecutionMode::External,
            kv_mode: None,
            entrypoint: "bin/python".to_string(),
        },
    );
}

/// A pack archive: `payload` and an executable at its entrypoint.
fn write_pack_archive(path: &Path, payload: &BackendPayloadManifest) {
    let file = File::create(path).unwrap();
    let gzip = GzEncoder::new(file, Compression::fast());
    let mut builder = Builder::new(gzip);
    let manifest = serde_json::to_vec_pretty(payload).unwrap();
    let mut header = tar::Header::new_gnu();
    header.set_size(manifest.len() as u64);
    header.set_mode(0o644);
    header.set_cksum();
    builder
        .append_data(&mut header, PAYLOAD_MANIFEST_NAME, manifest.as_slice())
        .unwrap();
    let executable = b"#!/bin/sh\nexit 0\n";
    let mut header = tar::Header::new_gnu();
    header.set_size(executable.len() as u64);
    header.set_mode(0o755);
    header.set_cksum();
    builder
        .append_data(&mut header, &payload.entrypoint, executable.as_slice())
        .unwrap();
    builder.finish().unwrap();
}

fn fixture() -> (
    tempfile::TempDir,
    BackendManager,
    BackendPackManifest,
    SigningKey,
) {
    let root = tempfile::tempdir().unwrap();
    let artifact = root.path().join("pack.tar.gz");
    build_pack(&artifact);
    let signing = SigningKey::from_bytes(&[7_u8; 32]);
    let digest = sha256_file(&artifact).unwrap();
    let executable_digest = format!("{:x}", Sha256::digest(b"#!/bin/sh\nexit 0\n"));
    let pack = BackendPackManifest {
        schema_version: 1,
        backend: "vllm".to_string(),
        profile: MANAGED_VLLM_PACK_PROFILE.to_string(),
        pack_version: "0.26.1".to_string(),
        runtime_abi: 1,
        adapter_abi: None,
        compatible_kapsl: ">=0.2.3, <0.3.0".to_string(),
        platform: current_platform(),
        architecture: std::env::consts::ARCH.to_string(),
        accelerator_profile: "cuda".to_string(),
        accelerator_requirements: Default::default(),
        minimum_cuda: Some("12.0".to_string()),
        minimum_driver: None,
        execution_mode: BackendExecutionMode::External,
        kv_mode: None,
        formats: Vec::new(),
        model_types: Vec::new(),
        tasks: Vec::new(),
        capabilities: Default::default(),
        memory_behavior: Default::default(),
        entrypoint: "bin/python".to_string(),
        artifact: format!("file://{}", artifact.display()),
        download_bytes: fs::metadata(&artifact).unwrap().len(),
        installed_bytes: 4096,
        sha256: digest.clone(),
        signature: sign_artifact(&signing, &digest),
        memory: BackendMemoryManifest::default(),
        installer: BackendInstaller::Extract,
        files_blake3: None,
        files: BTreeMap::from([("bin/python".to_string(), executable_digest)]),
        licenses: Vec::new(),
        priority: 1,
    };
    let index = BackendIndex {
        schema_version: 1,
        runtime_version: "0.2.3".to_string(),
        generated_at: "2026-08-25T00:00:00Z".to_string(),
        packs: vec![pack.clone()],
    };
    let index_path = root.path().join("backend-index.json");
    let bytes = serde_json::to_vec_pretty(&index).unwrap();
    fs::write(&index_path, &bytes).unwrap();
    fs::write(
        format!("{}.sig", index_path.display()),
        sign_index(&signing, &bytes),
    )
    .unwrap();
    let manager = BackendManager::for_test(
        root.path().join("cache"),
        "0.2.3",
        index_path,
        signing.verifying_key(),
        false,
    );
    (root, manager, pack, signing)
}

fn cuda_target() -> BackendTarget {
    BackendTarget {
        platform: current_platform(),
        architecture: std::env::consts::ARCH.to_string(),
        accelerator: BackendAccelerator::Cuda,
        cuda_version: Some("13.0".to_string()),
        driver_version: Some("580.1".to_string()),
    }
}

fn cpu_target() -> BackendTarget {
    BackendTarget {
        platform: current_platform(),
        architecture: std::env::consts::ARCH.to_string(),
        accelerator: BackendAccelerator::Cpu,
        cuda_version: None,
        driver_version: None,
    }
}

fn tensorrt_target() -> BackendTarget {
    BackendTarget {
        accelerator: BackendAccelerator::TensorRt,
        ..cuda_target()
    }
}

fn standard_native_pack(
    mut pack: BackendPackManifest,
    backend: &str,
    profile: &str,
    accelerator: &str,
) -> BackendPackManifest {
    let uses_device = accelerator != "cpu";
    pack.backend = backend.to_string();
    pack.profile = profile.to_string();
    pack.adapter_abi = Some(STANDARD_NATIVE_ADAPTER_ABI.to_string());
    pack.accelerator_profile = accelerator.to_string();
    pack.accelerator_requirements = BackendAcceleratorRequirements {
        kind: Some(accelerator.to_string()),
        execution_providers: vec![accelerator.to_string()],
        implicit_cpu_fallback: Some(false),
    };
    pack.minimum_cuda = uses_device.then(|| "12.0".to_string());
    pack.execution_mode = BackendExecutionMode::Native;
    pack.kv_mode = None;
    pack.formats = vec!["onnx".to_string()];
    pack.model_types = Vec::new();
    pack.tasks = vec!["forward".to_string(), "generate".to_string()];
    pack.capabilities = BackendPackCapabilities {
        batching: true,
        streaming: true,
        cancellation: true,
        memory_reporting: true,
        governed_device_allocator: uses_device,
        scoped_device_allocator: uses_device,
        kv_participation: false,
        concurrent_inference: true,
    };
    pack.memory_behavior = BackendMemoryBehavior {
        allocation_scope: uses_device.then(|| "kapsl-scoped-device-allocator-v1".to_string()),
        device_allocation: Some(if uses_device {
            "host-governed-scoped".to_string()
        } else {
            "none".to_string()
        }),
        planned_reporting: true,
        live_reporting: true,
        request_reporting: true,
        synchronize_before_free: uses_device,
    };
    pack
}

fn add_signed_blake3(root: &Path, pack: &mut BackendPackManifest, signing: &SigningKey) {
    pack.files_blake3 = Some(BTreeMap::from([(
        pack.entrypoint.clone(),
        blake3::hash(b"#!/bin/sh\nexit 0\n").to_hex().to_string(),
    )]));
    write_signed_index(root, vec![pack.clone()], signing);
}

/// Replace the fixture's signed index. Call it before the manager first
/// loads the index, which it caches afterwards.
fn write_signed_index(root: &Path, packs: Vec<BackendPackManifest>, signing: &SigningKey) {
    let index = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: "0.2.3".into(),
        generated_at: "2026-09-19T00:00:00Z".into(),
        packs,
    };
    let bytes = serde_json::to_vec(&index).unwrap();
    fs::write(root.join("backend-index.json"), &bytes).unwrap();
    fs::write(
        root.join("backend-index.json.sig"),
        sign_index(signing, &bytes),
    )
    .unwrap();
}

fn sglang_pack(vllm: &BackendPackManifest) -> BackendPackManifest {
    let mut sglang = vllm.clone();
    sglang.backend = "sglang".to_string();
    sglang.profile = MANAGED_SGLANG_PACK_PROFILE.to_string();
    sglang.pack_version = "0.5.23".to_string();
    sglang
}

#[test]
fn sglang_and_vllm_packs_are_planned_from_their_own_index_entries() {
    let (root, manager, vllm, signing) = fixture();
    let sglang = sglang_pack(&vllm);
    write_signed_index(root.path(), vec![vllm.clone(), sglang.clone()], &signing);

    let plan = manager.plan_sglang(&cuda_target()).unwrap();
    assert_eq!(plan.manifest, sglang);
    assert_eq!(plan.selected_backend, "sglang");
    assert_eq!(plan.profile, MANAGED_SGLANG_PACK_PROFILE);
    assert_eq!(plan.execution_mode, "external");
    assert!(plan.selection_reason.contains("SGLang"));
    assert!(plan.download_required);
    assert_eq!(manager.plan_vllm(&cuda_target()).unwrap().manifest, vllm);
}

#[test]
fn sglang_pack_must_be_in_the_signed_index() {
    // The fixture index carries only the vLLM pack.
    let (_root, manager, _vllm, _signing) = fixture();
    let error = manager.plan_sglang(&cuda_target()).unwrap_err().to_string();
    assert!(
        error.contains("no compatible signed backend pack for `sglang`"),
        "{error}"
    );
}

#[test]
fn sglang_pack_must_use_external_execution_mode() {
    let (root, manager, vllm, signing) = fixture();
    let mut sglang = sglang_pack(&vllm);
    sglang.execution_mode = BackendExecutionMode::Native;
    write_signed_index(root.path(), vec![vllm, sglang], &signing);
    let error = manager.plan_sglang(&cuda_target()).unwrap_err().to_string();
    assert!(error.contains("managed SGLang"), "{error}");
    assert!(error.contains("external execution mode"), "{error}");
}

#[test]
fn legacy_manifest_omits_blake3_and_round_trips_unchanged() {
    let (_root, manager, pack, _) = fixture();
    let bytes = serde_json::to_vec(&pack).unwrap();
    assert!(!String::from_utf8_lossy(&bytes).contains("files_blake3"));
    let restored: BackendPackManifest = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(restored, pack);
    let path = manager.ensure_pack(&restored).unwrap();
    fs::write(path.join(&restored.entrypoint), b"tampered").unwrap();
    assert!(!manager.installed_pack_is_valid(&restored).unwrap());
}

#[test]
fn blake3_requires_the_complete_legacy_file_set_and_valid_digests() {
    let (root, manager, mut pack, signing) = fixture();
    add_signed_blake3(root.path(), &mut pack, &signing);
    manager.validate_pack_manifest(&pack, None).unwrap();
    for invalid in [
        BTreeMap::new(),
        BTreeMap::from([("extra".into(), "00".repeat(32))]),
        BTreeMap::from([(pack.entrypoint.clone(), "z".repeat(64))]),
        BTreeMap::from([(pack.entrypoint.clone(), "00".repeat(31))]),
        BTreeMap::from([(pack.entrypoint.clone(), "00".repeat(33))]),
    ] {
        let mut invalid_pack = pack.clone();
        invalid_pack.files_blake3 = Some(invalid);
        assert!(manager.validate_pack_manifest(&invalid_pack, None).is_err());
    }
    let mut invalid_pack = pack.clone();
    invalid_pack
        .files_blake3
        .as_mut()
        .unwrap()
        .insert("../escape".into(), "00".repeat(32));
    invalid_pack
        .files
        .insert("../escape".into(), "00".repeat(32));
    assert!(manager.validate_pack_manifest(&invalid_pack, None).is_err());
}

#[test]
fn installed_blake3_is_bound_to_the_signed_index_not_the_receipt() {
    let (root, manager, mut pack, signing) = fixture();
    add_signed_blake3(root.path(), &mut pack, &signing);
    let plan = manager.plan_vllm(&cuda_target()).unwrap();
    assert_eq!(plan.manifest, pack);
    let installed = manager.ensure_pack(&plan.manifest).unwrap();
    assert!(manager.list().unwrap()[0].valid);
    assert!(manager.installed_pack_is_valid(&pack).unwrap());
    fs::write(installed.join(&pack.entrypoint), b"#!/bin/sh\nexit 1\n").unwrap();
    assert!(!manager.installed_pack_is_valid(&pack).unwrap());
    let receipt = installed.join(INSTALL_RECORD_NAME);
    let mut record: InstalledPackRecord = read_json_bounded(&receipt, MAX_MANIFEST_BYTES).unwrap();
    record.manifest.files_blake3.as_mut().unwrap().insert(
        pack.entrypoint.clone(),
        blake3::hash(b"#!/bin/sh\nexit 1\n").to_hex().to_string(),
    );
    fs::write(receipt, serde_json::to_vec(&record).unwrap()).unwrap();
    assert!(!manager.list().unwrap()[0].valid);
    assert!(!manager.installed_pack_is_valid(&pack).unwrap());
}

#[test]
fn changing_blake3_index_bytes_invalidates_the_signature() {
    let (root, manager, mut pack, signing) = fixture();
    add_signed_blake3(root.path(), &mut pack, &signing);
    let path = root.path().join("backend-index.json");
    let mut index: BackendIndex = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    index.packs[0].files_blake3 = None;
    let bytes = serde_json::to_vec(&index).unwrap();
    let signature = fs::read_to_string(root.path().join("backend-index.json.sig")).unwrap();
    assert!(manager
        .verify_index_bytes(&bytes, &signature)
        .unwrap_err()
        .to_string()
        .contains("signature"));
}

#[test]
fn installation_checks_both_signed_digest_maps() {
    for corrupt_blake3 in [true, false] {
        let (root, manager, mut pack, signing) = fixture();
        add_signed_blake3(root.path(), &mut pack, &signing);
        let files = if corrupt_blake3 {
            pack.files_blake3.as_mut().unwrap()
        } else {
            &mut pack.files
        };
        files.insert(pack.entrypoint.clone(), "00".repeat(32));
        assert!(manager.ensure_pack(&pack).is_err());
        assert!(!manager.installed_path(&pack).unwrap().exists());
    }
}

#[cfg(unix)]
#[test]
fn blake3_does_not_allow_an_escaping_symlink_with_matching_bytes() {
    use std::os::unix::fs::symlink;
    let (root, manager, mut pack, signing) = fixture();
    add_signed_blake3(root.path(), &mut pack, &signing);
    let installed = manager.ensure_pack(&pack).unwrap();
    let external = root.path().join("external-python");
    fs::copy(installed.join(&pack.entrypoint), &external).unwrap();
    fs::remove_file(installed.join(&pack.entrypoint)).unwrap();
    symlink(external, installed.join(&pack.entrypoint)).unwrap();
    assert!(!manager.installed_pack_is_valid(&pack).unwrap());
}

#[test]
fn signed_pack_installs_atomically_and_is_reused() {
    let (_root, manager, pack, _) = fixture();
    let selected = manager.plan_vllm(&cuda_target()).unwrap();
    assert!(!selected.installed);
    let installed = manager.ensure_pack(&pack).unwrap();
    assert!(installed.join("bin/python").is_file());
    assert!(manager.installed_pack_is_valid(&pack).unwrap());
    assert_eq!(manager.ensure_pack(&pack).unwrap(), installed);
    let listed = manager.list().unwrap();
    assert_eq!(listed.len(), 1);
    assert!(listed[0].valid);
}

#[test]
fn capability_resolver_filters_model_contract_and_records_reason() {
    let (_root, manager, pack, _) = fixture();
    let mut compatible = standard_native_pack(pack.clone(), "fake-a", "cpu", "cpu");
    compatible.priority = 20;
    let mut wrong_task = standard_native_pack(pack, "fake-b", "cpu", "cpu");
    wrong_task.priority = 100;
    wrong_task.tasks = vec!["classify".to_string()];
    let index = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: manager.runtime_version().to_string(),
        generated_at: "2026-09-03T00:00:00Z".to_string(),
        packs: vec![wrong_task, compatible],
    };
    let requirements = BackendPackRequirements {
        format: Some("onnx".to_string()),
        model_type: Some("causal-lm".to_string()),
        task: Some("generate".to_string()),
        execution_mode: Some(BackendExecutionMode::Native),
        capabilities: BackendPackCapabilities {
            batching: true,
            streaming: true,
            cancellation: true,
            memory_reporting: true,
            ..BackendPackCapabilities::default()
        },
        ..BackendPackRequirements::default()
    };

    let selected = manager
        .select_compatible_pack(&index, &requirements, &cpu_target())
        .unwrap();
    assert_eq!(selected.manifest.backend, "fake-a");
    assert!(selected
        .reason
        .contains("capability-based automatic selection"));
    assert!(selected.reason.contains("causal-lm"));
    assert!(selected.reason.contains("generate"));
}

#[test]
fn capability_resolver_requires_the_selected_execution_provider() {
    let (_root, manager, pack, _) = fixture();
    let mut cuda = standard_native_pack(pack.clone(), "fake-cuda", "cuda12", "cuda");
    cuda.priority = 100;
    let tensorrt = standard_native_pack(pack, "fake-tensorrt", "tensorrt10", "tensorrt");
    let index = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: manager.runtime_version().to_string(),
        generated_at: "2026-09-03T00:00:00Z".to_string(),
        packs: vec![cuda, tensorrt],
    };
    let requirements = BackendPackRequirements {
        format: Some("onnx".to_string()),
        task: Some("forward".to_string()),
        execution_provider: Some("tensorrt".to_string()),
        ..BackendPackRequirements::default()
    };

    let selected = manager
        .select_compatible_pack(&index, &requirements, &tensorrt_target())
        .unwrap();
    assert_eq!(selected.manifest.backend, "fake-tensorrt");
    assert!(selected.reason.contains("provider `tensorrt`"));
}

#[test]
fn capability_resolver_orders_semantic_versions_numerically() {
    let (_root, manager, pack, _) = fixture();
    let mut older = standard_native_pack(pack.clone(), "fake", "cpu", "cpu");
    older.pack_version = "0.9.0".to_string();
    let mut newer = standard_native_pack(pack, "fake", "cpu", "cpu");
    newer.pack_version = "0.10.0".to_string();
    let index = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: manager.runtime_version().to_string(),
        generated_at: "2026-09-03T00:00:00Z".to_string(),
        packs: vec![older, newer],
    };
    let requirements = BackendPackRequirements {
        backend_pin: Some("fake".to_string()),
        format: Some("onnx".to_string()),
        task: Some("forward".to_string()),
        ..BackendPackRequirements::default()
    };

    let selected = manager
        .select_compatible_pack(&index, &requirements, &cpu_target())
        .unwrap();
    assert_eq!(selected.manifest.pack_version, "0.10.0");
}

#[test]
fn explicit_backend_pin_fails_without_substitution() {
    let (_root, manager, pack, _) = fixture();
    let available = standard_native_pack(pack, "available", "cpu", "cpu");
    let index = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: manager.runtime_version().to_string(),
        generated_at: "2026-09-03T00:00:00Z".to_string(),
        packs: vec![available],
    };
    let requirements = BackendPackRequirements {
        backend_pin: Some("required".to_string()),
        format: Some("onnx".to_string()),
        task: Some("forward".to_string()),
        ..BackendPackRequirements::default()
    };

    let error = manager
        .select_compatible_pack(&index, &requirements, &cpu_target())
        .unwrap_err()
        .to_string();
    assert!(error.contains("explicit backend `required`"));
    assert!(error.contains("no compatible signed pack"));
    assert!(!error.contains("selected available"));
}

#[test]
fn equally_ranked_automatic_candidates_are_ambiguous() {
    let (_root, manager, pack, _) = fixture();
    let first = standard_native_pack(pack.clone(), "fake-a", "cpu", "cpu");
    let second = standard_native_pack(pack, "fake-b", "cpu", "cpu");
    let index = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: manager.runtime_version().to_string(),
        generated_at: "2026-09-03T00:00:00Z".to_string(),
        packs: vec![second, first],
    };
    let mut requirements = BackendPackRequirements {
        format: Some("onnx".to_string()),
        task: Some("forward".to_string()),
        ..BackendPackRequirements::default()
    };

    let error = manager
        .select_compatible_pack(&index, &requirements, &cpu_target())
        .unwrap_err()
        .to_string();
    assert!(error.contains("ambiguous"));
    assert!(error.contains("fake-a/cpu"));
    assert!(error.contains("fake-b/cpu"));

    requirements.backend_pin = Some("fake-b".to_string());
    let selected = manager
        .select_compatible_pack(&index, &requirements, &cpu_target())
        .unwrap();
    assert_eq!(selected.manifest.backend, "fake-b");
}

#[test]
fn scoped_allocator_requirement_rejects_unscoped_accelerator_pack() {
    let (_root, manager, pack, _) = fixture();
    let mut unscoped = standard_native_pack(pack, "fake-gpu", "cuda12", "cuda");
    unscoped.capabilities.scoped_device_allocator = false;
    unscoped.memory_behavior.allocation_scope = None;
    let index = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: manager.runtime_version().to_string(),
        generated_at: "2026-09-03T00:00:00Z".to_string(),
        packs: vec![unscoped],
    };
    let requirements = BackendPackRequirements {
        backend_pin: Some("fake-gpu".to_string()),
        format: Some("onnx".to_string()),
        task: Some("generate".to_string()),
        execution_mode: Some(BackendExecutionMode::Native),
        capabilities: BackendPackCapabilities {
            memory_reporting: true,
            governed_device_allocator: true,
            scoped_device_allocator: true,
            ..BackendPackCapabilities::default()
        },
        allocation_scope: Some("kapsl-scoped-device-allocator-v1".to_string()),
        ..BackendPackRequirements::default()
    };

    let error = manager
        .select_compatible_pack(&index, &requirements, &cuda_target())
        .unwrap_err()
        .to_string();
    assert!(error.contains("scoped_device_allocator"));
}

#[test]
fn governed_allocator_requirement_rejects_missing_device_synchronization() {
    let (_root, manager, pack, _) = fixture();
    let mut unsynchronized = standard_native_pack(pack, "fake-gpu", "cuda12", "cuda");
    unsynchronized.memory_behavior.synchronize_before_free = false;
    let index = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: manager.runtime_version().to_string(),
        generated_at: "2026-09-03T00:00:00Z".to_string(),
        packs: vec![unsynchronized],
    };
    let requirements = BackendPackRequirements {
        backend_pin: Some("fake-gpu".to_string()),
        format: Some("onnx".to_string()),
        task: Some("generate".to_string()),
        execution_provider: Some("cuda".to_string()),
        capabilities: BackendPackCapabilities {
            governed_device_allocator: true,
            scoped_device_allocator: true,
            ..BackendPackCapabilities::default()
        },
        allocation_scope: Some("kapsl-scoped-device-allocator-v1".to_string()),
        synchronize_before_free: true,
        ..BackendPackRequirements::default()
    };

    let error = manager
        .select_compatible_pack(&index, &requirements, &cuda_target())
        .unwrap_err()
        .to_string();
    assert!(error.contains("synchronize the device"));
}

#[test]
fn adapter_abi_is_explicit_and_fail_closed() {
    let (_root, manager, mut pack, _) = fixture();
    pack.execution_mode = BackendExecutionMode::Native;
    pack.adapter_abi = Some("vendor-private-v1".to_string());
    let error = manager
        .validate_pack_manifest(&pack, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("unsupported native adapter ABI"));

    pack.adapter_abi = Some(STANDARD_NATIVE_ADAPTER_ABI.to_string());
    pack.execution_mode = BackendExecutionMode::External;
    let error = manager
        .validate_pack_manifest(&pack, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("only native backend packs"));
}

#[test]
fn payload_must_repeat_the_signed_adapter_abi() {
    let (_root, _manager, mut signed, _) = fixture();
    signed.execution_mode = BackendExecutionMode::Native;
    signed.adapter_abi = Some(STANDARD_NATIVE_ADAPTER_ABI.to_string());
    let mut payload = BackendPayloadManifest {
        schema_version: signed.schema_version,
        backend: signed.backend.clone(),
        profile: signed.profile.clone(),
        pack_version: signed.pack_version.clone(),
        runtime_abi: signed.runtime_abi,
        adapter_abi: None,
        platform: signed.platform.clone(),
        execution_mode: signed.execution_mode,
        kv_mode: signed.kv_mode.clone(),
        entrypoint: signed.entrypoint.clone(),
    };
    assert!(validate_payload_manifest(&signed, &payload).is_err());
    payload.adapter_abi = signed.adapter_abi.clone();
    assert!(validate_payload_manifest(&signed, &payload).is_ok());
}

#[test]
fn llama_cpp_plan_requires_an_exact_native_profile() {
    let (_root, manager, mut pack, signing) = fixture();
    pack.backend = "llama-cpp".to_string();
    pack.profile = LLAMA_CPP_CPU_PACK_PROFILE.to_string();
    pack.accelerator_profile = "cpu".to_string();
    pack.minimum_cuda = None;
    pack.execution_mode = BackendExecutionMode::Native;
    pack.kv_mode = Some("native".to_string());
    let index = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: manager.runtime_version().to_string(),
        generated_at: "2026-08-25T00:00:00Z".to_string(),
        packs: vec![pack],
    };
    let bytes = serde_json::to_vec_pretty(&index).unwrap();
    let index_path = manager.config.index_path.as_ref().unwrap();
    fs::write(index_path, &bytes).unwrap();
    fs::write(
        format!("{}.sig", index_path.display()),
        sign_index(&signing, &bytes),
    )
    .unwrap();

    let plan = manager
        .plan_llama_cpp(LlamaCppBackendPackProfile::Cpu, &cpu_target())
        .unwrap();
    assert_eq!(plan.selected_backend, "llama-cpp");
    assert_eq!(plan.profile, LLAMA_CPP_CPU_PACK_PROFILE);
    assert_eq!(plan.execution_mode, "native");
    assert!(manager
        .plan_llama_cpp(LlamaCppBackendPackProfile::Cuda12, &cpu_target())
        .unwrap_err()
        .to_string()
        .contains("requires a cuda target"));
}

#[test]
fn llama_cpp_pack_requires_a_signed_kv_mode() {
    let (_root, manager, mut pack, _) = fixture();
    pack.backend = "llama-cpp".to_string();
    pack.profile = LLAMA_CPP_CPU_PACK_PROFILE.to_string();
    pack.accelerator_profile = "cpu".to_string();
    pack.minimum_cuda = None;
    pack.execution_mode = BackendExecutionMode::Native;

    let error = manager
        .validate_pack_manifest(&pack, Some(&cpu_target()))
        .unwrap_err()
        .to_string();
    assert!(error.contains("must sign an explicit kv_mode"));
}

/// `target` on Linux x86_64, the platform with published llama.cpp and ONNX
/// packs, whatever host runs the test.
fn linux(target: BackendTarget) -> BackendTarget {
    BackendTarget {
        platform: "linux-x86_64".to_string(),
        architecture: "x86_64".to_string(),
        ..target
    }
}

/// `pack` for Linux x86_64, with an archive whose payload manifest matches
/// it, signed like the fixture's pack.
fn installable(
    root: &Path,
    signing: &SigningKey,
    mut pack: BackendPackManifest,
) -> BackendPackManifest {
    pack.platform = "linux-x86_64".to_string();
    pack.architecture = "x86_64".to_string();
    let artifact = root.join(format!("{}-{}.tar.gz", pack.backend, pack.profile));
    write_pack_archive(
        &artifact,
        &BackendPayloadManifest {
            schema_version: pack.schema_version,
            backend: pack.backend.clone(),
            profile: pack.profile.clone(),
            pack_version: pack.pack_version.clone(),
            runtime_abi: pack.runtime_abi,
            adapter_abi: pack.adapter_abi.clone(),
            platform: pack.platform.clone(),
            execution_mode: pack.execution_mode,
            kv_mode: pack.kv_mode.clone(),
            entrypoint: pack.entrypoint.clone(),
        },
    );
    let digest = sha256_file(&artifact).unwrap();
    pack.artifact = format!("file://{}", artifact.display());
    pack.download_bytes = fs::metadata(&artifact).unwrap().len();
    pack.signature = sign_artifact(signing, &digest);
    pack.sha256 = digest;
    pack
}

fn llama_cpp_pack(
    base: &BackendPackManifest,
    profile: &str,
    accelerator: &str,
) -> BackendPackManifest {
    let mut pack = base.clone();
    pack.backend = "llama-cpp".to_string();
    pack.profile = profile.to_string();
    pack.accelerator_profile = accelerator.to_string();
    pack.minimum_cuda = (accelerator != "cpu").then(|| "12.0".to_string());
    pack.execution_mode = BackendExecutionMode::Native;
    pack.kv_mode = Some("native".to_string());
    pack
}

/// `backend/profile` of the pack `install_backend` installed for `target`.
fn installed_backend(
    manager: &BackendManager,
    backend: InstallableBackend,
    target: BackendTarget,
) -> String {
    match manager
        .install_backend(backend, linux(target), false)
        .unwrap()
    {
        EnsuredBackend::Pack {
            backend,
            profile,
            path,
            constraints,
            ..
        } => {
            assert!(path.join("bin/python").is_file(), "{}", path.display());
            assert!(constraints.is_none());
            format!("{backend}/{profile}")
        }
        other => panic!("expected a pack, got {other:?}"),
    }
}

#[test]
fn install_picks_each_backends_pack_by_accelerator() {
    let (root, manager, base, signing) = fixture();
    let packs = vec![
        llama_cpp_pack(&base, LLAMA_CPP_CPU_PACK_PROFILE, "cpu"),
        llama_cpp_pack(&base, LLAMA_CPP_CUDA12_PACK_PROFILE, "cuda"),
        standard_native_pack(base.clone(), "onnx", ONNX_CPU_PACK_PROFILE, "cpu"),
        standard_native_pack(base.clone(), "onnx", ONNX_CUDA12_PACK_PROFILE, "cuda"),
        standard_native_pack(
            base.clone(),
            "onnx",
            ONNX_TENSORRT10_PACK_PROFILE,
            "tensorrt",
        ),
    ]
    .into_iter()
    .map(|pack| installable(root.path(), &signing, pack))
    .collect();
    write_signed_index(root.path(), packs, &signing);

    let llama = |target| installed_backend(&manager, InstallableBackend::LlamaCpp, target);
    let onnx = |target| installed_backend(&manager, InstallableBackend::Onnx, target);
    assert_eq!(
        llama(cpu_target()),
        format!("llama-cpp/{LLAMA_CPP_CPU_PACK_PROFILE}")
    );
    assert_eq!(
        llama(cuda_target()),
        format!("llama-cpp/{LLAMA_CPP_CUDA12_PACK_PROFILE}")
    );
    // llama.cpp has no TensorRT pack; a TensorRT host runs the CUDA one.
    assert_eq!(
        llama(tensorrt_target()),
        format!("llama-cpp/{LLAMA_CPP_CUDA12_PACK_PROFILE}")
    );
    assert_eq!(onnx(cpu_target()), format!("onnx/{ONNX_CPU_PACK_PROFILE}"));
    assert_eq!(
        onnx(cuda_target()),
        format!("onnx/{ONNX_CUDA12_PACK_PROFILE}")
    );
    assert_eq!(
        onnx(tensorrt_target()),
        format!("onnx/{ONNX_TENSORRT10_PACK_PROFILE}")
    );
}

#[test]
fn install_reports_constraints_for_an_explicit_target() {
    let (root, manager, base, signing) = fixture();
    let pack = installable(
        root.path(),
        &signing,
        llama_cpp_pack(&base, LLAMA_CPP_CUDA12_PACK_PROFILE, "cuda"),
    );
    write_signed_index(root.path(), vec![pack], &signing);
    match manager
        .install_backend(InstallableBackend::LlamaCpp, linux(cuda_target()), true)
        .unwrap()
    {
        EnsuredBackend::Pack { constraints, .. } => {
            let constraints = constraints.expect("an explicit target reports constraints");
            assert_eq!(constraints.accelerator, "cuda");
            assert_eq!(constraints.minimum_cuda.as_deref(), Some("12.0"));
        }
        other => panic!("expected a pack, got {other:?}"),
    }
}

#[test]
fn install_needs_the_standard_adapter_abi_for_onnx() {
    let (root, manager, base, signing) = fixture();
    let mut pack = standard_native_pack(base, "onnx", ONNX_CPU_PACK_PROFILE, "cpu");
    pack.adapter_abi = None;
    let pack = installable(root.path(), &signing, pack);
    write_signed_index(root.path(), vec![pack], &signing);
    let error = manager
        .install_backend(InstallableBackend::Onnx, linux(cpu_target()), false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("onnx"), "{error}");
}

#[test]
fn install_refuses_a_platform_without_published_packs() {
    let (_root, manager, _, _) = fixture();
    for backend in [InstallableBackend::LlamaCpp, InstallableBackend::Onnx] {
        let target = BackendTarget {
            platform: "freebsd-x86_64".to_string(),
            architecture: "x86_64".to_string(),
            ..cpu_target()
        };
        let error = manager
            .install_backend(backend, target, false)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("not published for freebsd-x86_64"),
            "{error}"
        );
    }
}

#[test]
fn install_fetches_each_managed_servers_one_cuda_pack() {
    let (root, manager, base, signing) = fixture();
    let packs = vec![
        installable(root.path(), &signing, base.clone()),
        installable(root.path(), &signing, sglang_pack(&base)),
    ];
    write_signed_index(root.path(), packs, &signing);

    let vllm = format!("vllm/{MANAGED_VLLM_PACK_PROFILE}");
    let installed = |backend, target| installed_backend(&manager, backend, target);
    assert_eq!(installed(InstallableBackend::Vllm, cuda_target()), vllm);
    // A TensorRT host runs the same CUDA pack.
    assert_eq!(installed(InstallableBackend::Vllm, tensorrt_target()), vllm);
    assert_eq!(
        installed(InstallableBackend::Sglang, cuda_target()),
        format!("sglang/{MANAGED_SGLANG_PACK_PROFILE}")
    );
}

#[test]
fn install_refuses_managed_servers_on_a_cpu_target() {
    let (root, manager, base, signing) = fixture();
    let packs = vec![
        installable(root.path(), &signing, base.clone()),
        installable(root.path(), &signing, sglang_pack(&base)),
    ];
    write_signed_index(root.path(), packs, &signing);
    for backend in [InstallableBackend::Vllm, InstallableBackend::Sglang] {
        let error = manager
            .install_backend(backend, linux(cpu_target()), false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("runs on CUDA only"), "{error}");
    }
}

#[test]
fn install_for_this_host_says_no_cuda_device_was_found() {
    let platform = current_platform();
    let platform_has_cuda =
        published_pack_accelerators(&platform).contains(&BackendAccelerator::Cuda);
    let gpu = DeviceInfo {
        has_cuda: true,
        ..no_gpu_device_info()
    };
    for backend in [InstallableBackend::Vllm, InstallableBackend::Sglang] {
        let error = host_install_target(backend, &no_gpu_device_info()).unwrap_err();
        if platform_has_cuda {
            assert!(
                error.contains("no CUDA device was found on this host"),
                "{error}"
            );
            assert!(
                error.contains(&format!("--target {platform}-cuda")),
                "{error}"
            );
            let target = host_install_target(backend, &gpu).unwrap();
            assert_eq!(target.accelerator, BackendAccelerator::Cuda);
        } else {
            // A CPU-only platform names itself and a platform that has CUDA
            // packs, whether or not it has a GPU.
            for error in [error, host_install_target(backend, &gpu).unwrap_err()] {
                assert!(
                    error.contains(&format!(
                        "Kapsl on {platform} serves models on the CPU only"
                    )),
                    "{error}"
                );
                assert!(error.contains("--target linux-x86_64-cuda"), "{error}");
            }
        }
    }
    // Only Linux x86_64 has CUDA packs for ONNX.
    let onnx = host_install_target(InstallableBackend::Onnx, &gpu).unwrap();
    let expected = if platform_has_cuda {
        BackendAccelerator::Cuda
    } else {
        BackendAccelerator::Cpu
    };
    assert_eq!(onnx.accelerator, expected);
    // ONNX and llama.cpp publish CPU packs, so a host without CUDA gets one.
    for backend in [InstallableBackend::Onnx, InstallableBackend::LlamaCpp] {
        let target = host_install_target(backend, &no_gpu_device_info()).unwrap();
        assert_eq!(target.accelerator, BackendAccelerator::Cpu);
    }
}

#[test]
fn offline_index_anchor_rejects_a_conflicting_signed_release_index() {
    let (_root, manager, pack, signing) = fixture();
    let original = BackendIndex {
        schema_version: BACKEND_INDEX_SCHEMA_VERSION,
        runtime_version: manager.runtime_version().to_string(),
        generated_at: "2026-08-25T00:00:00Z".to_string(),
        packs: vec![pack],
    };
    let original_bytes = serde_json::to_vec_pretty(&original).unwrap();
    let original_signature = sign_index(&signing, &original_bytes);
    manager
        .cache_verified_index_bytes(&original_bytes, &original_signature)
        .unwrap();

    let mut conflicting = original;
    conflicting.generated_at = "2026-08-25T00:00:01Z".to_string();
    let conflicting_bytes = serde_json::to_vec_pretty(&conflicting).unwrap();
    let conflicting_signature = sign_index(&signing, &conflicting_bytes);
    let error = manager
        .cache_verified_index_bytes(&conflicting_bytes, &conflicting_signature)
        .unwrap_err()
        .to_string();
    assert!(error.contains("different signed backend index"));
}

#[test]
fn corrupted_archive_is_rejected_without_partial_install() {
    let (root, manager, pack, _) = fixture();
    let artifact = PathBuf::from(pack.artifact.strip_prefix("file://").unwrap());
    fs::write(&artifact, b"corrupt").unwrap();
    let error = manager.ensure_pack(&pack).unwrap_err().to_string();
    assert!(error.contains("size mismatch") || error.contains("checksum mismatch"));
    assert!(!manager.installed_path(&pack).unwrap().exists());
    assert!(root.path().join("cache").exists());
}

#[test]
fn invalid_index_signature_fails_closed() {
    let (_root, manager, _pack, _) = fixture();
    let signature_path = format!(
        "{}.sig",
        manager.config.index_path.as_ref().unwrap().display()
    );
    fs::write(
        signature_path,
        format!("ed25519:{}", BASE64.encode([0_u8; 64])),
    )
    .unwrap();
    assert!(manager
        .load_index()
        .unwrap_err()
        .to_string()
        .contains("signature verification failed"));
}

#[test]
fn abi_and_platform_mismatches_are_rejected() {
    let (_root, manager, mut pack, _) = fixture();
    pack.runtime_abi = 2;
    assert!(manager
        .validate_pack_manifest(&pack, Some(&cuda_target()))
        .unwrap_err()
        .to_string()
        .contains("ABI"));
    pack.runtime_abi = 1;
    pack.platform = "somewhere-else".to_string();
    assert!(manager
        .validate_pack_manifest(&pack, Some(&cuda_target()))
        .unwrap_err()
        .to_string()
        .contains("platform"));
}

#[test]
fn offline_missing_pack_has_actionable_error() {
    let (root, _manager, _pack, signing) = fixture();
    let index_path = root.path().join("backend-index.json");
    let manager = BackendManager::for_test(
        root.path().join("offline-cache"),
        "0.2.3",
        index_path,
        signing.verifying_key(),
        true,
    );
    assert!(manager
        .plan_vllm(&cuda_target())
        .unwrap_err()
        .to_string()
        .contains("offline"));
}

#[test]
fn concurrent_ensure_produces_one_complete_install() {
    let (_root, manager, pack, _) = fixture();
    let manager = Arc::new(manager);
    let pack = Arc::new(pack);
    let barrier = Arc::new(Barrier::new(3));
    let handles = (0..2)
        .map(|_| {
            let manager = manager.clone();
            let pack = pack.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                manager.ensure_pack(&pack)
            })
        })
        .collect::<Vec<_>>();
    barrier.wait();
    let paths = handles
        .into_iter()
        .map(|handle| handle.join().unwrap().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(paths[0], paths[1]);
    assert!(manager.installed_pack_is_valid(&pack).unwrap());
}

#[test]
fn interrupted_stage_is_removed_before_retry() {
    let (_root, manager, pack, _signing) = fixture();
    let stale = manager
        .pack_staging_root(&pack)
        .unwrap()
        .join("install-interrupted");
    fs::create_dir_all(&stale).unwrap();
    fs::write(stale.join("partial-download"), b"partial").unwrap();

    let installed = manager.ensure_pack(&pack).unwrap();
    assert!(installed.join("bin/python").is_file());
    assert!(!stale.exists());
}

#[test]
fn corrupted_cached_file_is_replaced_from_signed_pack() {
    let (_root, manager, pack, _signing) = fixture();
    let installed = manager.ensure_pack(&pack).unwrap();
    fs::write(installed.join("bin/python"), b"corrupt").unwrap();

    let repaired = manager.ensure_pack(&pack).unwrap();
    assert_eq!(
        fs::read(repaired.join("bin/python")).unwrap(),
        b"#!/bin/sh\nexit 0\n"
    );
}

#[test]
fn escaping_symlink_is_rejected() {
    assert!(!lexical_target_stays_inside(
        Path::new("/cache"),
        Path::new("/cache/bin/python"),
        Path::new("../../outside")
    ));
    assert!(lexical_target_stays_inside(
        Path::new("/cache"),
        Path::new("/cache/bin/python"),
        Path::new("../python3.12")
    ));
}

#[test]
fn numeric_versions_compare_without_lexical_errors() {
    assert!(version_at_least("13.0", "12.6"));
    assert!(version_at_least("580.10.2", "580.9"));
    assert!(!version_at_least("12.1", "12.10"));
}
fn no_gpu_device_info() -> DeviceInfo {
    DeviceInfo {
        cpu_cores: 1,
        total_memory: 0,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: Vec::new(),
    }
}

fn cuda_preferring_onnx_manifest() -> kapsl_core::Manifest {
    kapsl_core::Manifest {
        project_name: "ensure-target-test".to_string(),
        framework: "onnx".to_string(),
        version: "1.0.0".to_string(),
        created_at: "2026-08-25T00:00:00Z".to_string(),
        format: Some("onnx".to_string()),
        model_type: Some("embedding".to_string()),
        task: Some("embed".to_string()),
        model_file: "model.onnx".to_string(),
        metadata: None,
        hardware_requirements: kapsl_core::HardwareRequirements {
            preferred_provider: Some("cuda".to_string()),
            fallback_providers: vec!["cpu".to_string()],
            ..kapsl_core::HardwareRequirements::default()
        },
        cron_jobs: Vec::new(),
    }
}

#[test]
fn parses_explicit_target_triples() {
    let cuda = BackendTarget::from_triple("linux-x86_64-cuda").unwrap();
    assert_eq!(cuda.platform, "linux-x86_64");
    assert_eq!(cuda.architecture, "x86_64");
    assert_eq!(cuda.accelerator, BackendAccelerator::Cuda);
    // Synthetic targets satisfy any minimum; packs declare the real floor.
    assert_eq!(cuda.cuda_version.as_deref(), Some("999.0"));
    assert_eq!(cuda.driver_version.as_deref(), Some("9999.0"));

    let cpu = BackendTarget::from_triple("linux-aarch64-cpu").unwrap();
    assert_eq!(cpu.platform, "linux-aarch64");
    assert_eq!(cpu.accelerator, BackendAccelerator::Cpu);
    assert_eq!(cpu.cuda_version, None);
    assert_eq!(cpu.driver_version, None);

    let trt = BackendTarget::from_triple("linux-x86_64-tensorrt").unwrap();
    assert_eq!(trt.accelerator, BackendAccelerator::TensorRt);
}

#[test]
fn rejects_malformed_target_triples() {
    for bad in ["", "cuda", "-cuda", "linux-x86_64", "linux-x86_64-rocm"] {
        assert!(BackendTarget::from_triple(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn cpu_only_platforms_refuse_accelerator_targets() {
    for requested in [
        "macos-aarch64-cuda",
        "windows-x86_64-cuda",
        "windows-x86_64-tensorrt",
        "linux-aarch64-cuda",
    ] {
        let error = BackendTarget::from_triple(requested).unwrap_err();
        assert!(error.contains("runs on the CPU only"), "{error}");
    }
    for requested in [
        "macos-aarch64-cpu",
        "windows-x86_64-cpu",
        "linux-aarch64-cpu",
    ] {
        let target = BackendTarget::from_triple(requested).unwrap();
        assert_eq!(target.accelerator, BackendAccelerator::Cpu, "{requested}");
    }
}

#[test]
fn packs_are_published_per_platform_and_accelerator() {
    use BackendAccelerator::{Cpu, Cuda, TensorRt};
    assert_eq!(
        published_pack_accelerators("linux-x86_64"),
        &[Cpu, Cuda, TensorRt]
    );
    for platform in ["linux-aarch64", "macos-aarch64", "windows-x86_64"] {
        assert_eq!(published_pack_accelerators(platform), &[Cpu], "{platform}");
        assert!(crate::llama_cpp_lazy_packs_supported_for_platform(platform));
        assert!(crate::onnx_lazy_packs_supported_for_platform(platform));
    }
    for platform in ["macos-x86_64", "freebsd-x86_64"] {
        assert!(
            published_pack_accelerators(platform).is_empty(),
            "{platform}"
        );
        assert!(!crate::llama_cpp_lazy_packs_supported_for_platform(
            platform
        ));
        assert!(!crate::onnx_lazy_packs_supported_for_platform(platform));
    }
}

#[test]
fn explicit_cuda_target_selects_cuda_pack_without_a_gpu() {
    let info = no_gpu_device_info();
    let manifest = cuda_preferring_onnx_manifest();
    let target = BackendTarget::from_triple("linux-x86_64-cuda").unwrap();

    assert!(ensure_has_cuda(&info, Some(&target)));
    assert_eq!(
        ensure_onnx_profile(&manifest, &info, Some(&target)).unwrap(),
        Some(OnnxBackendPackProfile::Cuda12)
    );
}

#[test]
fn no_target_keeps_probed_device_selection() {
    let info = no_gpu_device_info();
    let manifest = cuda_preferring_onnx_manifest();

    assert!(!ensure_has_cuda(&info, None));
    assert_eq!(
        ensure_onnx_profile(&manifest, &info, None),
        crate::onnx_pack_profile_for_manifest(&manifest, &info)
    );
}

#[test]
fn explicit_cpu_target_selects_cpu_pack_even_for_cuda_preferring_model() {
    let info = no_gpu_device_info();
    let manifest = cuda_preferring_onnx_manifest();
    let target = BackendTarget::from_triple("linux-x86_64-cpu").unwrap();

    assert!(!ensure_has_cuda(&info, Some(&target)));
    assert_eq!(
        ensure_onnx_profile(&manifest, &info, Some(&target)).unwrap(),
        Some(OnnxBackendPackProfile::Cpu)
    );
}

#[test]
fn pack_constraints_are_the_declared_values() {
    let (_root, _manager, mut pack, _signing) = fixture();
    pack.accelerator_profile = "cuda".to_string();
    pack.minimum_cuda = Some("12.0".to_string());
    pack.minimum_driver = None;
    assert_eq!(
        PackConstraints::of(&pack),
        PackConstraints {
            accelerator: "cuda".to_string(),
            minimum_cuda: Some("12.0".to_string()),
            minimum_driver: None,
        }
    );
}
