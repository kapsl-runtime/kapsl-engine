//! The host loads the cdylib the boundary tests use, here from an installed
//! backend contract v1 pack.

use super::*;
use crate::native::allocator::tests::FakePool;
use crate::native::{pack_capabilities_from_abi, NativePackInstance, NativePackedEngine};
use crate::{current_platform, SignedBackendPacks};
use kapsl_core::Manifest;
use kapsl_engine_core::runtime::model::{PackSettings, SettingOverride};
use kapsl_engine_core::runtime::resources::{LifecycleStage, Placement, TearDown};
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
        "profile": "cuda12",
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

/// The loaded pack of `pack`, if it was activated.
fn active(host: &NativePackHost, pack: &InstalledPack) -> Option<Arc<ActiveNativePack>> {
    let identity = (
        pack.manifest.backend.as_str(),
        pack.manifest.profile.as_str(),
        pack.manifest.pack_version.as_str(),
    );
    host.active
        .lock()
        .unwrap()
        .iter()
        .find(|active| active.manifest.identity() == identity)
        .cloned()
}

#[test]
fn a_contract_pack_is_loaded_once_and_checked_against_its_manifest() {
    let host = NativePackHost::new();
    let installed = installed_pack();
    assert!(active(&host, &installed).is_none());

    let pack = host.activate_installed(&installed).unwrap();
    assert_eq!(pack.manifest, NativePackManifest::from(&installed.manifest));
    let again = host.activate_installed(&installed).unwrap();
    assert!(Arc::ptr_eq(&pack, &again));
    let by_identity = active(&host, &installed).unwrap();
    assert!(Arc::ptr_eq(&pack, &by_identity));

    // The loaded library was checked against the first manifest only.
    let mut other_manifest = installed.clone();
    other_manifest.manifest.tasks.push("generate".to_string());
    let error = host.activate_installed(&other_manifest).err().unwrap();
    assert_eq!(
        error,
        format!(
            "native backend pack fake-native/cuda12 version 1.0.0 is already \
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
    assert!(active(&host, &installed).is_none());
}

#[test]
fn the_packs_settings_reach_the_adapter_of_an_engine_on_a_loaded_pack() {
    let host = NativePackHost::new();
    let installed = installed_pack();
    let pack = host.activate_installed(&installed).unwrap();

    let mut package = model("normal");
    package.metadata = Some(
        yaml_serde::from_str("serving:\n  fake:\n    strategy: paged\n    window: 2\n").unwrap(),
    );
    let overrides = ["window=4".parse::<SettingOverride>().unwrap()];
    let settings = PackSettings::for_pack(&package, &installed.manifest, &overrides).unwrap();

    // The physical pool is the only substitution, as in the boundary tests.
    let pool = Arc::new(FakePool::default());
    let instance = NativePackInstance::initialize_with_host(
        pack,
        &package,
        pool.host(9, 1, 2048),
        0,
        9,
        1,
        settings.as_object(),
    )
    .unwrap();
    let engine = NativePackedEngine::new(instance);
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
            .spin_up(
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
            "backend pack fake-native/cuda12 is managed, not an in-process \
             native pack"
        )
    );
    assert_eq!(
        create(&installed, &[0, 1]),
        format!(
            "native backend pack fake-native/cuda12 runs a replica on one \
             device, and 2 were given"
        )
    );
    assert!(active(&host, &installed).is_none());

    // The pack is loaded and the replica reaches the engine's memory
    // authority, which has no device pool on a host without a GPU.
    let error = create(&installed, &[0]);
    assert!(error.contains("requires governed device memory"), "{error}");
    assert!(active(&host, &installed).is_some());
}

/// A replica of `mode` on the test adapter, registered with `host` as the
/// host registers the replicas it spins up.
fn registered_replica(
    host: &NativePackHost,
    pool: &Arc<FakePool>,
    mode: &str,
) -> (NativePackedEngine, Arc<dyn ReplicaLifecycle>) {
    let pack = host.activate_installed(&installed_pack()).unwrap();
    let instance = NativePackInstance::initialize_with_host(
        pack,
        &model(mode),
        pool.host(9, 1, 2048),
        0,
        9,
        1,
        &serde_json::Map::new(),
    )
    .unwrap();
    let engine = NativePackedEngine::new(instance);
    host.register(9, 1, &engine.instance);
    let mut lifecycles = host.replica_lifecycles(9);
    assert_eq!(lifecycles.len(), 1);
    (engine, lifecycles.remove(0))
}

#[tokio::test]
async fn the_host_keeps_the_lifecycle_of_a_replica_while_its_engine_lives() {
    let host = NativePackHost::new();
    let pool = Arc::new(FakePool::default());
    let (mut engine, lifecycle) = registered_replica(&host, &pool, "normal");
    assert!(host.replica_lifecycles(8).is_empty());
    assert_eq!(lifecycle.replica_id(), 1);
    assert_eq!(lifecycle.placement(), Placement::Native);
    assert_eq!(lifecycle.stage(), LifecycleStage::Starting);

    engine.load(Path::new("fake.onnx")).await.unwrap();
    assert_eq!(lifecycle.stage(), LifecycleStage::Ready);

    // While a call into the pack runs, the model stays loaded. The engine
    // unloads it when the runtime drops it.
    let call = engine.instance.inference_guard();
    assert_eq!(lifecycle.idle(), TearDown::Proven);
    drop(call);
    assert_eq!(lifecycle.stage(), LifecycleStage::Ready);

    // Idling unloads the model, and the same replica can load it again.
    assert_eq!(lifecycle.idle(), TearDown::Proven);
    assert_eq!(lifecycle.stage(), LifecycleStage::Idle);
    assert_eq!(pool.bytes((9, 1)), 0);
    engine.load(Path::new("fake.onnx")).await.unwrap();
    assert_eq!(lifecycle.stage(), LifecycleStage::Ready);

    assert_eq!(lifecycle.tear_down(), TearDown::Proven);
    assert_eq!(lifecycle.stage(), LifecycleStage::Gone);
    assert_eq!(pool.bytes((9, 1)), 0);
    // Ending a replica that is gone changes nothing.
    assert_eq!(lifecycle.tear_down(), TearDown::Proven);

    // The host forgets a replica whose engine the runtime dropped.
    drop(engine);
    assert_eq!(lifecycle.stage(), LifecycleStage::Gone);
    assert_eq!(lifecycle.tear_down(), TearDown::Proven);
    assert!(host.replica_lifecycles(9).is_empty());
}

#[tokio::test]
async fn a_model_the_pack_cannot_unload_is_not_proven_gone() {
    let host = NativePackHost::new();
    let pool = Arc::new(FakePool::default());
    let (mut engine, lifecycle) = registered_replica(&host, &pool, "leak-unload");
    engine.load(Path::new("fake.onnx")).await.unwrap();

    pool.fail_sync(true);
    let TearDown::Unproven(reason) = lifecycle.tear_down() else {
        panic!("the unload failed, so the replica is not proven gone");
    };
    assert!(
        reason.starts_with("its model could not be unloaded: "),
        "{reason}"
    );
    assert!(matches!(lifecycle.stage(), LifecycleStage::Failed(_)));

    // The teardown can be tried again.
    pool.fail_sync(false);
    assert_eq!(lifecycle.tear_down(), TearDown::Proven);
    assert_eq!(lifecycle.stage(), LifecycleStage::Gone);
    drop(engine);
    assert_eq!(pool.bytes((9, 1)), 0);
}
