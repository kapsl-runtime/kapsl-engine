use crate::llama_cpp::{
    lazy_llama_cpp_packs_by_default, llama_cpp_pack_profile_for_target,
    preliminary_llama_cpp_memory_admission, validate_api, validate_kv_mode_capability,
    validate_llama_cpp_pooled_contract, LlamaCppPackKvMode,
};
use crate::{
    BackendAccelerator, BackendPackManifest, LlamaCppBackendPackProfile, MemoryAdmissionStatus,
};
use kapsl_backend_abi::*;
use kapsl_core::Manifest;
use kapsl_hal::device::DeviceInfo;

#[test]
fn a_cuda_build_without_a_usable_cuda_device_uses_the_cpu_pack() {
    // #329: a CUDA build with every GPU hidden fell back to the CPU in the
    // planner, but its compiled-in llama.cpp still targeted CUDA device 0.
    assert!(lazy_llama_cpp_packs_by_default(true, true, true));
    // With a usable CUDA device the certified compiled-in path stays.
    assert!(!lazy_llama_cpp_packs_by_default(true, true, false));
    // Builds without their own llama.cpp always use the packs.
    assert!(lazy_llama_cpp_packs_by_default(true, false, false));
    assert!(lazy_llama_cpp_packs_by_default(true, false, true));
    // No signed packs for this platform: nothing to switch to.
    assert!(!lazy_llama_cpp_packs_by_default(false, true, true));
    assert!(!lazy_llama_cpp_packs_by_default(false, false, false));
}

fn manifest(framework: &str) -> Manifest {
    Manifest {
        project_name: "test-model".to_string(),
        framework: framework.to_string(),
        version: "1.0.0".to_string(),
        created_at: String::new(),
        model_file: format!("model.{framework}"),
        format: Some(framework.to_string()),
        model_type: Some("causal-lm".to_string()),
        task: Some("generate".to_string()),
        metadata: None,
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    }
}

fn cpu_backend_pack() -> BackendPackManifest {
    BackendPackManifest {
        schema_version: 1,
        backend: "llama_cpp".to_string(),
        profile: crate::LLAMA_CPP_CPU_PACK_PROFILE.to_string(),
        pack_version: "test".to_string(),
        runtime_abi: 1,
        adapter_abi: None,
        compatible_kapsl: "=0.2.3".to_string(),
        platform: crate::current_platform(),
        architecture: std::env::consts::ARCH.to_string(),
        accelerator_profile: "cpu".to_string(),
        accelerator_requirements: Default::default(),
        minimum_cuda: None,
        minimum_driver: None,
        execution_mode: crate::BackendExecutionMode::Native,
        kv_mode: Some("native".to_string()),
        formats: Vec::new(),
        model_types: Vec::new(),
        tasks: Vec::new(),
        capabilities: Default::default(),
        memory_behavior: Default::default(),
        entrypoint: "libkapsl_backend_llama_cpp.so".to_string(),
        artifact: "https://downloads.kapsl.net/fixture.tar.gz".to_string(),
        download_bytes: 1,
        installed_bytes: 1,
        sha256: "0".repeat(64),
        signature: "fixture".to_string(),
        memory: crate::BackendMemoryManifest::default(),
        installer: crate::BackendInstaller::Extract,
        files_blake3: None,
        files: std::collections::BTreeMap::new(),
        licenses: Vec::new(),
        priority: 0,
    }
}

#[test]
fn portable_build_selects_cpu_pack_for_gguf() {
    let manifest = manifest("gguf");
    assert_eq!(
        llama_cpp_pack_profile_for_target(&manifest, BackendAccelerator::Cpu),
        Some(LlamaCppBackendPackProfile::Cpu)
    );
    assert_eq!(
        llama_cpp_pack_profile_for_target(&manifest, BackendAccelerator::Cuda),
        Some(LlamaCppBackendPackProfile::Cuda12)
    );
}

#[test]
fn non_gguf_models_do_not_select_llama_pack() {
    let manifest = manifest("onnx");
    assert_eq!(
        llama_cpp_pack_profile_for_target(&manifest, BackendAccelerator::Cpu),
        None
    );
}

fn pooled_manifest(model_type: &str, task: &str) -> Manifest {
    let mut manifest = manifest("gguf");
    manifest.model_type = Some(model_type.to_string());
    manifest.task = Some(task.to_string());
    manifest
}

/// The CPU pack manifest as `package-linux-llama-cpp-backend-packs.sh`
/// signs it: legacy generation fields plus the pooled adapter contract.
fn pooled_cpu_backend_pack() -> BackendPackManifest {
    let mut pack = cpu_backend_pack();
    pack.adapter_abi = Some(crate::STANDARD_NATIVE_ADAPTER_ABI.to_string());
    pack.formats = vec!["gguf".to_string()];
    pack.model_types = vec![
        "causal-lm".to_string(),
        "embedding".to_string(),
        "seq-classifier".to_string(),
    ];
    pack.tasks = vec![
        "classify".to_string(),
        "embed".to_string(),
        "rerank".to_string(),
    ];
    pack
}

#[test]
fn pooled_gguf_tasks_always_select_the_cpu_pack() {
    for (model_type, task) in [
        ("embedding", "embed"),
        ("seq-classifier", "rerank"),
        ("seq-classifier", "classify"),
    ] {
        let manifest = pooled_manifest(model_type, task);
        for accelerator in [BackendAccelerator::Cpu, BackendAccelerator::Cuda] {
            assert_eq!(
                llama_cpp_pack_profile_for_target(&manifest, accelerator),
                Some(LlamaCppBackendPackProfile::Cpu),
                "{task} on {accelerator:?}"
            );
        }
    }
}

#[test]
fn pooled_contract_accepts_a_pack_that_declares_the_task() {
    let pack = pooled_cpu_backend_pack();
    for (model_type, task) in [
        ("embedding", "embed"),
        ("causal-lm", "embed"),
        ("seq-classifier", "rerank"),
        ("seq-classifier", "classify"),
    ] {
        assert!(
            validate_llama_cpp_pooled_contract(&pack, &pooled_manifest(model_type, task)).is_ok(),
            "{model_type}/{task}"
        );
    }
}

#[test]
fn pooled_contract_rejects_legacy_and_partial_packs() {
    let manifest = pooled_manifest("embedding", "embed");
    let error = validate_llama_cpp_pooled_contract(&cpu_backend_pack(), &manifest)
        .expect_err("a generation-only pack cannot serve embeddings");
    assert!(error.contains("pooled-task table"), "{error}");

    let mut without_task = pooled_cpu_backend_pack();
    without_task.tasks = vec!["embed".to_string()];
    let error = validate_llama_cpp_pooled_contract(
        &without_task,
        &pooled_manifest("seq-classifier", "rerank"),
    )
    .expect_err("undeclared task");
    assert!(error.contains("task `rerank`"), "{error}");

    let mut without_type = pooled_cpu_backend_pack();
    without_type.model_types = vec!["embedding".to_string()];
    let error =
        validate_llama_cpp_pooled_contract(&without_type, &pooled_manifest("causal-lm", "embed"))
            .expect_err("undeclared model type");
    assert!(error.contains("model type `causal-lm`"), "{error}");
}

#[test]
fn preliminary_cpu_admission_treats_host_capacity_as_kib() {
    let model = tempfile::Builder::new()
        .suffix(".safetensors")
        .tempfile()
        .unwrap();
    std::fs::write(model.path(), vec![0_u8; 1024]).unwrap();
    let info = DeviceInfo {
        cpu_cores: 4,
        // DeviceInfo reports host capacity in KiB: this is one GiB.
        total_memory: 1024 * 1024,
        os_type: "linux".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: Vec::new(),
    };

    let admission = preliminary_llama_cpp_memory_admission(
        LlamaCppBackendPackProfile::Cpu,
        model.path(),
        &manifest("safetensors"),
        &info,
        &cpu_backend_pack(),
        None,
    )
    .unwrap();
    assert_ne!(admission.status, MemoryAdmissionStatus::Rejected);
    assert_eq!(admission.available_bytes, Some(1024 * 1024 * 1024 * 9 / 10));
}

#[test]
fn api_validation_rejects_missing_shared_contract_functions() {
    let api = KapslLlamaCppApiV1 {
        magic: KAPSL_LLAMA_CPP_ENTRYPOINT_MAGIC,
        abi_version: KAPSL_LLAMA_CPP_ABI_VERSION,
        struct_size: std::mem::size_of::<KapslLlamaCppApiV1>() as u32,
        wire_format: KAPSL_LLAMA_CPP_WIRE_FORMAT_JSON_V1,
        capabilities: KAPSL_LLAMA_CAP_CPU,
        initialize: None,
        planned_memory: None,
        load_model: None,
        planned_request_memory: None,
        infer: None,
        infer_stream: None,
        cancel: None,
        actual_memory: None,
        metrics: None,
        model_info: None,
        kv_capabilities: None,
        kv_topology: None,
        batching_policy: None,
        health_check: None,
        unload: None,
        shutdown: None,
        free_buffer: None,
    };
    assert!(validate_api(LlamaCppBackendPackProfile::Cpu, &api)
        .unwrap_err()
        .contains("missing required capabilities"));
}

#[test]
fn signed_kv_mode_requires_one_exact_pack_capability() {
    assert!(validate_kv_mode_capability(
        LlamaCppPackKvMode::SharedPool,
        KAPSL_LLAMA_CAP_SHARED_POOL
    )
    .is_ok());
    assert!(validate_kv_mode_capability(
        LlamaCppPackKvMode::Native,
        KAPSL_LLAMA_CAP_NATIVE_KV | KAPSL_LLAMA_CAP_SHARED_POOL
    )
    .unwrap_err()
    .contains("instead of exactly"));
    assert!(
        validate_kv_mode_capability(LlamaCppPackKvMode::SharedPool, KAPSL_LLAMA_CAP_NATIVE_KV)
            .is_err()
    );
}
