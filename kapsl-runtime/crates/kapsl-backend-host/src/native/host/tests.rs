//! The host loads the cdylib the boundary tests use, here from an installed
//! backend contract v1 pack.

use super::*;
use crate::native::allocator::tests::FakePool;
use crate::native::{
    pack_capabilities_from_abi, NativeOptions, NativePackInstance, NativePackedEngine,
};
use crate::{current_platform, SignedBackendPacks, ONNX_CUDA12_PACK_PROFILE};
use kapsl_core::Manifest;
use kapsl_engine_core::runtime::model::{PackSettings, SettingOverride};
use kapsl_hal::device::DeviceInfo;
use kapsl_monitor::metrics::KapslMetrics;
use serde_json::json;

/// The test adapter as an installed contract v1 pack: its library is beside
/// the test binary.
fn installed_pack() -> InstalledPack {
    let executable = std::env::current_exe().unwrap();
    let root = executable.parent().unwrap();
    let library = format!(
        "{}kapsl_native_test_adapter{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    assert!(
        root.join(&library).is_file(),
        "Cargo must build the native adapter cdylib at {}",
        root.join(&library).display()
    );
    let digest = "0".repeat(64);
    let manifest = PackManifest::from_value(json!({
        "schema_version": 1,
        "backend": "fake-native",
        "aliases": ["fake"],
        "profile": ONNX_CUDA12_PACK_PROFILE,
        "pack_version": "1.0.0",
        "runtime_abi": 1,
        "adapter_abi": "kapsl-backend-v1",
        "compatible_kapsl": "*",
        "platform": current_platform(),
        "architecture": std::env::consts::ARCH,
        "accelerator_profile": "cuda",
        "accelerator_requirements": {
            "kind": "cuda",
            "execution_providers": ["cuda"],
            "implicit_cpu_fallback": false
        },
        "execution_mode": "native",
        "formats": ["onnx"],
        "tasks": ["forward"],
        "capabilities": pack_capabilities_from_abi(kapsl_native_test_adapter::CAPABILITIES),
        "memory_behavior": {
            "allocation_scope": "kapsl-scoped-device-allocator-v1",
            "device_allocation": "host-governed-scoped",
            "planned_reporting": true,
            "live_reporting": true,
            "request_reporting": true,
            "synchronize_before_free": true
        },
        "entrypoint": library,
        "installed_bytes": 1,
        "files": { (library.as_str()): digest, "LICENSE": digest },
        "licenses": [{ "name": "Apache-2.0", "path": "LICENSE" }]
    }))
    .unwrap();
    InstalledPack {
        manifest,
        root: root.to_path_buf(),
    }
}

fn model(mode: &str) -> Manifest {
    serde_json::from_value(json!({
        "project_name": mode, "framework": "onnx", "version": "1.0",
        "created_at": "2026-09-10", "model_file": "fake.onnx"
    }))
    .unwrap()
}

fn identity(pack: &InstalledPack) -> NativeBackendPackIdentity {
    NativeBackendPackIdentity {
        backend: pack.manifest.backend.clone(),
        profile: pack.manifest.profile.clone(),
        pack_version: pack.manifest.pack_version.clone(),
    }
}

#[test]
fn a_contract_pack_is_loaded_once_and_checked_against_its_manifest() {
    let host = NativePackHost::new();
    let installed = installed_pack();
    assert!(host.active_pack(&identity(&installed)).is_none());

    let pack = host.activate_installed(&installed).unwrap();
    assert_eq!(pack.manifest, NativePackManifest::from(&installed.manifest));
    assert!(pack.entrypoint.is_file());
    let again = host.activate_installed(&installed).unwrap();
    assert!(Arc::ptr_eq(&pack, &again));
    let by_identity = host.active_pack(&identity(&installed)).unwrap();
    assert!(Arc::ptr_eq(&pack, &by_identity));

    // The loaded library was checked against the first manifest only.
    let mut other_manifest = installed.clone();
    other_manifest.manifest.tasks.push("generate".to_string());
    let error = host.activate_installed(&other_manifest).err().unwrap();
    assert_eq!(
        error,
        format!(
            "native backend pack fake-native/{ONNX_CUDA12_PACK_PROFILE} version 1.0.0 is already \
             loaded with a different signed manifest"
        )
    );

    // A manifest that claims what the library does not do is refused, and
    // the pack is not kept.
    let host = NativePackHost::new();
    let mut claims_more = installed.clone();
    claims_more.manifest.capabilities.kv_participation = true;
    let error = host.activate_installed(&claims_more).err().unwrap();
    assert!(
        error.contains("ABI capabilities do not match its signed pack capabilities"),
        "{error}"
    );
    assert!(host.active_pack(&identity(&installed)).is_none());
}

#[test]
fn the_packs_settings_reach_the_adapter_of_an_engine_on_a_loaded_pack() {
    let host = NativePackHost::new();
    let installed = installed_pack();
    let pack = host.activate_installed(&installed).unwrap();

    let mut package = model("normal");
    package.metadata = Some(
        serde_yaml::from_str("serving:\n  fake:\n    strategy: paged\n    window: 2\n").unwrap(),
    );
    let overrides = ["window=4".parse::<SettingOverride>().unwrap()];
    let settings = PackSettings::for_pack(&package, &installed.manifest, &overrides).unwrap();

    // The physical pool is the only substitution, as in the boundary tests.
    let pool = Arc::new(FakePool::default());
    let instance = NativePackInstance::initialize_with_host(
        pack,
        &package,
        "cuda",
        pool.host(9, 1, 2048),
        0,
        9,
        1,
        NativeOptions::Settings(settings.as_object()),
    )
    .unwrap();
    let engine = NativePackedEngine { instance };
    let received: serde_json::Value = engine
        .instance
        .call_json_report(engine.instance.pack.api.model_info.unwrap())
        .unwrap();
    // The pack's settings and nothing of the engine's: a pack refuses a
    // setting it does not declare.
    assert_eq!(
        received["options"],
        json!({ "strategy": "paged", "window": 4 })
    );
}

#[test]
fn the_host_builds_engines_for_native_packs_on_one_device() {
    let resources = RuntimeResources::new(
        &DeviceInfo {
            cpu_cores: 1,
            total_memory: 10 * 1024 * 1024,
            os_type: "test".to_string(),
            os_release: "test".to_string(),
            has_cuda: false,
            has_metal: false,
            has_rocm: false,
            has_directml: false,
            devices: Vec::new(),
        },
        SignedBackendPacks::shared(),
    )
    .unwrap();
    let metrics = KapslMetrics::new(&Arc::new(prometheus::Registry::new()));
    let package = model("normal");
    let settings = PackSettings::default();
    let host = NativePackHost::new();
    assert_eq!(host.execution_mode(), ExecutionMode::Native);
    let create = |pack: &InstalledPack, device_ids: &[usize]| {
        Arc::clone(&host)
            .create_engine(
                &resources,
                PackReplicaRequest {
                    pack,
                    settings: &settings,
                    kv: Default::default(),
                    manifest: &package,
                    model_path: Path::new("fake.onnx"),
                    model_id: 9,
                    replica_id: 1,
                    device_ids,
                    tensor_parallel_size: 1,
                    target_concurrency: 1,
                    metrics: &metrics,
                },
            )
            .err()
            .unwrap()
    };
    let installed = installed_pack();

    let mut managed = installed.clone();
    managed.manifest.execution_mode = ExecutionMode::Managed;
    assert_eq!(
        create(&managed, &[0]),
        format!(
            "backend pack fake-native/{ONNX_CUDA12_PACK_PROFILE} is managed, not an in-process \
             native pack"
        )
    );
    assert_eq!(
        create(&installed, &[0, 1]),
        format!(
            "native backend pack fake-native/{ONNX_CUDA12_PACK_PROFILE} runs a replica on one \
             device, and 2 were given"
        )
    );
    assert!(host.active_pack(&identity(&installed)).is_none());

    // The pack is loaded and the replica reaches the engine's memory
    // authority, which has no device pool on a host without a GPU.
    let error = create(&installed, &[0]);
    assert!(error.contains("requires governed device memory"), "{error}");
    assert!(host.active_pack(&identity(&installed)).is_some());
}
