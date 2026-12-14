//! The pack of a model, as `kapsl backend-plan`, `kapsl backend ensure` and
//! bundles ask for it.

use super::*;
use crate::manager::contract_index_fixture::{contract_pack, manager_of, signing_key, RUNTIME};
use crate::manager::{current_platform, BackendAccelerator};
use crate::selection::pack_plan;

/// A package in `format` with `metadata` as its metadata (YAML, or empty).
fn package(format: &str, metadata: &str) -> Manifest {
    Manifest {
        project_name: "demo".to_string(),
        framework: format.to_string(),
        version: "1.0.0".to_string(),
        created_at: String::new(),
        model_file: format!("model.{format}"),
        format: Some(format.to_string()),
        model_type: Some("causal-lm".to_string()),
        task: Some("generate".to_string()),
        metadata: (!metadata.is_empty()).then(|| serde_yaml::from_str(metadata).unwrap()),
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    }
}

fn names(backend: &str) -> Manifest {
    package("safetensors", &format!("serving:\n  backend: {backend}\n"))
}

fn host(accelerator: BackendAccelerator) -> BackendTarget {
    let cuda = accelerator != BackendAccelerator::Cpu;
    BackendTarget {
        platform: current_platform(),
        architecture: std::env::consts::ARCH.to_string(),
        accelerator,
        cuda_version: cuda.then(|| "13.0".to_string()),
        driver_version: cuda.then(|| "580.1".to_string()),
    }
}

#[test]
fn a_model_the_serving_policy_keeps_has_no_pack_here() {
    // This manager has no index to read, and nobody asks for one.
    let root = tempfile::tempdir().unwrap();
    let manager = BackendManager::for_test(
        root.path().join("cache"),
        RUNTIME,
        root.path().join("no-index.json"),
        signing_key().verifying_key(),
        false,
    );
    let cpu = host(BackendAccelerator::Cpu);
    for kept in [
        package("gguf", ""),
        package("onnx", ""),
        package("gguf", "serving:\n  backend: auto\n"),
        names("llama_cpp"),
    ] {
        let routed = routed_pack(&manager, &cpu, &kept, None).unwrap();
        assert!(routed.is_none(), "{:?}", kept.metadata);
    }

    // A model for another backend does ask, and so does every SafeTensors
    // model: vLLM and SGLang are packs.
    for asks in [
        names("example-native"),
        names("vllm"),
        names("auto"),
        package("safetensors", ""),
    ] {
        let error = routed_pack(&manager, &cpu, &asks, None).err().unwrap();
        assert!(
            error.contains("the backend packs of this engine cannot be read"),
            "{error}"
        );
    }
}

#[test]
fn a_model_for_another_backend_gets_the_pack_the_manifests_choose() {
    let root = tempfile::tempdir().unwrap();
    let signing = signing_key();
    let packs = vec![
        contract_pack(root.path(), &signing, "example-managed", true),
        contract_pack(root.path(), &signing, "example-native", false),
    ];
    let manager = manager_of(root.path(), RUNTIME, packs, &signing, false);
    let cpu = host(BackendAccelerator::Cpu);
    let cuda = host(BackendAccelerator::Cuda);

    // By an alias, on a CPU host: the native pack and its signed entry.
    let by_alias = names("example-native.alias");
    let routed = routed_pack(&manager, &cpu, &by_alias, None)
        .unwrap()
        .unwrap();
    assert_eq!(
        routed.identity(),
        ("example-native".to_string(), "cpu".to_string())
    );
    assert_eq!(routed.route.pack().backend, "example-native");
    assert!(routed.entry.artifact.ends_with("example-native-cpu.tar.gz"));

    // Asking installs nothing, and the plan says what a load would fetch.
    let plan = pack_plan(&manager, &routed, &by_alias, false, "detected");
    assert_eq!(plan["model"], "demo");
    assert_eq!(plan["policy"], "example-native.alias");
    assert_eq!(plan["policy_source"], "package");
    assert_eq!(plan["selected_backend"], "example-native");
    assert_eq!(plan["profile"], "cpu");
    assert_eq!(plan["installed"], false);
    assert_eq!(plan["download_required"], true);
    assert_eq!(plan["download_bytes"], routed.entry.download_bytes);
    assert_eq!(plan["memory_admission"], "accepted");
    assert_eq!(plan["execution_mode"], "native");
    assert_eq!(plan["external_process"], false);
    assert_eq!(plan["cuda"], false);
    manager.ensure_pack(&routed.entry).unwrap();
    let plan = pack_plan(&manager, &routed, &by_alias, false, "detected");
    assert_eq!(plan["installed"], true);
    assert_eq!(plan["download_required"], false);
    assert_eq!(plan["download_bytes"], 0);

    // The managed pack is built for CUDA.
    let managed = names("example-managed");
    let error = routed_pack(&manager, &cpu, &managed, None).err().unwrap();
    assert!(
        error.contains("example-managed/cu130: accelerator profile cuda does not match cpu"),
        "{error}"
    );
    let routed = routed_pack(&manager, &cuda, &managed, None)
        .unwrap()
        .unwrap();
    let plan = pack_plan(&manager, &routed, &managed, true, "override");
    assert_eq!(plan["selected_backend"], "example-managed");
    assert_eq!(plan["execution_mode"], "managed");
    assert_eq!(plan["external_process"], true);
    assert_eq!(plan["cuda_source"], "override");

    // A backend nobody ships is refused with the backends there are.
    let error = routed_pack(&manager, &cuda, &names("nobody"), None)
        .err()
        .unwrap();
    assert!(
        error.contains("no backend pack has that id or alias")
            && error.contains("example-managed, example-native"),
        "{error}"
    );
}
