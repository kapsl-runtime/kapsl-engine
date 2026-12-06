//! Launching the process: the KV transfer config, identifiers, the
//! command line, the scheduling mode of an elastic launch, and a failed
//! spawn.

#[cfg(all(feature = "gpu-device-pool", unix))]
use crate::runtime::kv::ExternalKvCoordinator;
#[cfg(all(feature = "gpu-device-pool", unix))]
use crate::runtime::managed::tests::SYNTHETIC_PLANNER_OUTPUT;
use crate::runtime::managed::tests::{synthetic_planner_invocation, test_managed_process};
use crate::runtime::managed::{
    build_kv_transfer_config, child_cuda_visibility, managed_vllm_planner_live_resize_arguments,
    sanitize_identifier, ManagedVllmConnectorCapabilities, ManagedVllmKvCachePolicy,
    ManagedVllmLaunchSpec, ManagedVllmLiveResizeSettings, ManagedVllmMemoryArgument,
    ManagedVllmProcess, ManagedVllmProcessSpec, ManagedVllmSettings,
    EXACT_MODE_GPU_MEMORY_UTILIZATION_SENTINEL,
};
#[cfg(all(feature = "gpu-device-pool", unix))]
use crate::runtime::managed::{
    parse_managed_vllm_planner_output, reserve_loopback_port, ManagedVllmDeployment,
    ManagedVllmRuntime,
};
#[cfg(all(feature = "gpu-device-pool", unix))]
use crate::runtime::memory::MemoryAuthority;
#[cfg(all(feature = "gpu-device-pool", unix))]
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn generated_kv_config_uses_tagged_cuda_domains_and_rank_map() {
    let encoded = build_kv_transfer_config(
        "unix:///tmp/kapsl.sock",
        "worker",
        "sha256:model",
        &[0, 2],
        30_000,
        None,
        false,
        false,
    )
    .unwrap();
    let value: serde_json::Value = serde_json::from_str(&encoded).unwrap();
    let extra = &value["kv_connector_extra_config"];
    assert_eq!(extra["kapsl_memory_domains"][0]["kind"], "cuda");
    assert_eq!(extra["kapsl_memory_domains"][1]["device_id"], 2);
    assert_eq!(extra["kapsl_rank_device_map"]["0"], 0);
    assert_eq!(extra["kapsl_rank_device_map"]["1"], 2);
    assert_eq!(extra["kapsl_kv_mode"], "shared_pool");
    assert_eq!(extra["kapsl_vmm_conformance"], false);
    assert!(build_kv_transfer_config(
        "unix:///tmp/kapsl.sock",
        "worker",
        "sha256:model",
        &[0],
        30_000,
        None,
        false,
        true,
    )
    .is_err());
}

#[test]
fn exact_kv_config_carries_the_single_use_authority_proof() {
    let proof = kapsl_kv_abi::KvProvisioningGrant {
        token: "opaque-token".to_string(),
        geometry_digest: format!("sha256:{}", "a".repeat(64)),
        authority_generation: 7,
        expires_at_unix_ms: 42,
    };
    let encoded = build_kv_transfer_config(
        "unix:///tmp/kapsl.sock",
        "worker",
        "sha256:model",
        &[0],
        30_000,
        Some(&proof),
        false,
        false,
    )
    .unwrap();
    let value: serde_json::Value = serde_json::from_str(&encoded).unwrap();

    assert_eq!(
        value["kv_connector_extra_config"]["kapsl_provisioning_grant"],
        serde_json::to_value(proof).unwrap()
    );

    let live_encoded = build_kv_transfer_config(
        "unix:///tmp/kapsl.sock",
        "worker",
        "sha256:model",
        &[0],
        30_000,
        None,
        true,
        true,
    )
    .unwrap();
    let live_value: serde_json::Value = serde_json::from_str(&live_encoded).unwrap();
    assert_eq!(
        live_value["kv_connector_extra_config"]["kapsl_live_resize"],
        true
    );
    assert_eq!(
        live_value["kv_connector_extra_config"]["kapsl_vmm_conformance"],
        true
    );
}

#[test]
fn identifiers_are_safe_and_never_empty() {
    assert_eq!(sanitize_identifier("Qwen/Qwen 3"), "Qwen-Qwen-3");
    assert_eq!(sanitize_identifier("///"), "model");
}

#[test]
fn cuda_visibility_without_parent_mapping_uses_logical_ids() {
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
        assert_eq!(child_cuda_visibility(&[0, 2]).unwrap(), "0,2");
    }
}

#[test]
fn managed_process_passes_the_model_as_a_named_vllm_argument() {
    let directory = tempfile::tempdir().unwrap();
    let model_root = directory.path().join("model");
    std::fs::create_dir(&model_root).unwrap();
    let process = ManagedVllmProcess::new(
        ManagedVllmProcessSpec {
            python: PathBuf::from("python"),
            model_root: model_root.clone(),
            served_model_name: "test-model".to_string(),
            endpoint: "http://127.0.0.1:12345".to_string(),
            port: 12345,
            log_path: directory.path().join("vllm.log"),
            settings: ManagedVllmSettings {
                gpu_memory_utilization: 0.25,
                kv_cache_policy: ManagedVllmKvCachePolicy::LegacyFraction {
                    gpu_memory_utilization: 0.25,
                },
                live_resize: None,
                legacy_top_level_fraction_authored: false,
                max_model_len: 512,
                startup_timeout: Duration::from_secs(30),
                enforce_eager: true,
            },
            tensor_parallel_size: 1,
            cuda_visible_devices: "0".to_string(),
            planner_invocation: None,
            connector_capabilities: ManagedVllmConnectorCapabilities::default(),
        },
        ManagedVllmLaunchSpec {
            kv_transfer_config: "{}".to_string(),
            memory_argument: ManagedVllmMemoryArgument::LegacyFraction(0.25),
        },
        None,
    );

    let command = process.build_command().unwrap();
    let arguments = command
        .get_args()
        .map(std::ffi::OsStr::to_os_string)
        .collect::<Vec<_>>();
    assert!(arguments
        .windows(2)
        .any(|pair| pair[0] == "--model" && pair[1] == model_root.as_os_str()));
}

#[test]
fn exact_process_uses_the_pinned_byte_flag_and_only_the_startup_sentinel() {
    let directory = tempfile::tempdir().unwrap();
    let model_root = directory.path().join("model");
    std::fs::create_dir(&model_root).unwrap();
    let mut process = test_managed_process();
    let process = Arc::get_mut(&mut process).expect("test owns the process");
    process.spec.model_root = model_root;
    process.spec.log_path = directory.path().join("vllm.log");
    process.install_exact_launch("{\"exact\":true}".to_string(), 316_416, 309);

    let command = process.build_command().unwrap();
    let arguments = command
        .get_args()
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect::<Vec<_>>();

    assert!(arguments
        .windows(2)
        .any(|pair| pair == ["--kv-cache-memory-bytes", "316416"]));
    assert!(arguments.windows(2).any(|pair| {
        pair == [
            "--gpu-memory-utilization",
            EXACT_MODE_GPU_MEMORY_UTILIZATION_SENTINEL,
        ]
    }));
    assert_eq!(
        arguments
            .iter()
            .filter(|argument| *argument == "--gpu-memory-utilization")
            .count(),
        1
    );
    assert!(arguments
        .iter()
        .any(|argument| argument == "--enable-prefix-caching"));
    assert!(!arguments
        .iter()
        .any(|argument| argument == "--no-async-scheduling"));
}

#[test]
fn eager_flag_follows_the_setting() {
    let directory = tempfile::tempdir().unwrap();
    let model_root = directory.path().join("model");
    std::fs::create_dir(&model_root).unwrap();
    let mut process = test_managed_process();
    let process = Arc::get_mut(&mut process).expect("test owns the process");
    process.spec.model_root = model_root;
    process.spec.log_path = directory.path().join("vllm.log");
    let eager_arguments = |process: &ManagedVllmProcess| {
        process
            .build_command()
            .unwrap()
            .get_args()
            .filter(|argument| *argument == "--enforce-eager")
            .count()
    };

    assert_eq!(eager_arguments(process), 1);
    process.spec.settings.enforce_eager = false;
    assert_eq!(eager_arguments(process), 0);
}

fn test_live_resize_settings() -> ManagedVllmLiveResizeSettings {
    ManagedVllmLiveResizeSettings {
        maximum_concurrency: 8,
        grow_utilization_percent: 80,
        shrink_utilization_percent: 25,
        shrink_idle: Duration::from_secs(60),
    }
}

/// Number of `--no-async-scheduling` arguments in an elastic launch for a
/// connector with the given capabilities.
fn elastic_launch_sync_scheduling_flags(capabilities: ManagedVllmConnectorCapabilities) -> usize {
    let directory = tempfile::tempdir().unwrap();
    let model_root = directory.path().join("model");
    std::fs::create_dir(&model_root).unwrap();
    let mut process = test_managed_process();
    let process = Arc::get_mut(&mut process).expect("test owns the process");
    process.spec.model_root = model_root;
    process.spec.log_path = directory.path().join("vllm.log");
    process.spec.settings.live_resize = Some(test_live_resize_settings());
    process.spec.connector_capabilities = capabilities;
    process.install_exact_launch("{\"exact\":true}".to_string(), 316_416, 309);

    process
        .build_command()
        .unwrap()
        .get_args()
        .filter(|argument| *argument == "--no-async-scheduling")
        .count()
}

#[test]
fn elastic_process_disables_overlapping_vllm_batches() {
    // A connector that declares nothing is safe only with one model batch
    // in flight. This is the launch every connector up to 0.7.1 gets.
    assert_eq!(
        elastic_launch_sync_scheduling_flags(ManagedVllmConnectorCapabilities::default()),
        1
    );
}

#[test]
fn elastic_process_keeps_async_scheduling_for_a_connector_that_fences_it() {
    assert_eq!(
        elastic_launch_sync_scheduling_flags(ManagedVllmConnectorCapabilities {
            live_resize_async_scheduling: true,
            ..Default::default()
        }),
        0
    );
}

#[test]
fn fixed_pool_process_never_changes_vllm_scheduling() {
    for live_resize_async_scheduling in [false, true] {
        let mut process = test_managed_process();
        let process = Arc::get_mut(&mut process).expect("test owns the process");
        process.spec.connector_capabilities = ManagedVllmConnectorCapabilities {
            live_resize_async_scheduling,
            ..Default::default()
        };

        assert!(!process
            .build_command()
            .unwrap()
            .get_args()
            .any(|argument| argument == "--no-async-scheduling"));
    }
}

#[test]
fn planner_resolves_geometry_under_the_scheduling_mode_of_the_launch() {
    let directory = tempfile::tempdir().unwrap();
    let mut invocation = synthetic_planner_invocation(directory.path());
    let fencing = ManagedVllmConnectorCapabilities {
        live_resize_async_scheduling: true,
        ..Default::default()
    };

    // A fixed pool is planned without either flag, whatever the connector.
    invocation.connector_capabilities = fencing;
    assert!(managed_vllm_planner_live_resize_arguments(&invocation).is_empty());

    invocation.live_resize = Some(test_live_resize_settings());
    assert_eq!(
        managed_vllm_planner_live_resize_arguments(&invocation),
        ["--live-resize", "--live-resize-async-scheduling"]
    );

    // The launch passes --no-async-scheduling, and the planner forces the
    // same mode when it is given --live-resize alone.
    invocation.connector_capabilities = ManagedVllmConnectorCapabilities::default();
    assert_eq!(
        managed_vllm_planner_live_resize_arguments(&invocation),
        ["--live-resize"]
    );
}

#[cfg(all(unix, feature = "gpu-device-pool"))]
#[tokio::test]
async fn failed_child_spawn_releases_exact_grant_and_participant_namespace() {
    use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};

    let directory = tempfile::tempdir().unwrap();
    let model_root = directory.path().join("model");
    std::fs::create_dir(&model_root).unwrap();
    let invocation = synthetic_planner_invocation(directory.path());
    let mut template =
        parse_managed_vllm_planner_output(SYNTHETIC_PLANNER_OUTPUT, &invocation).unwrap();
    // The host test exercises lifecycle cleanup without opening CUDA. The
    // production planner binds this same claim to CUDA domains.
    template.grant_request.memory_domains = BTreeSet::from([kapsl_kv_abi::KvMemoryDomain::Host]);
    let authority = MemoryAuthority::new_accounting_only_for_test(&DeviceInfo {
        cpu_cores: 1,
        total_memory: 1024 * 1024 * 1024,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: true,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: vec![Device {
            id: 0,
            name: "synthetic-cuda".to_string(),
            backend: DeviceBackend::Cuda,
            memory_mb: 1024,
            compute_units: 1,
            pci_bus_id: None,
            partition_id: None,
            driver_version: None,
            cuda_version: None,
            compute_capability: None,
            utilization_gpu_pct: None,
            temperature_c: None,
            supports_fp16: true,
            supports_int8: true,
        }],
    })
    .unwrap();
    let coordinator =
        ExternalKvCoordinator::new(authority.clone(), Duration::from_secs(30)).unwrap();
    let port = reserve_loopback_port().unwrap();
    let deployment = Arc::new(ManagedVllmDeployment {
        python: directory.path().join("missing-python"),
        connector_capabilities: ManagedVllmConnectorCapabilities::default(),
        control_endpoint: format!("unix://{}", directory.path().join("kv.sock").display()),
        runtime_root: directory.path().to_path_buf(),
        lease_ttl_ms: 30_000,
        runtimes: parking_lot::Mutex::new(HashMap::new()),
        kv_growth_demand: parking_lot::Mutex::new(None),
        coordinator: parking_lot::RwLock::new(Some(coordinator.clone())),
    });
    let process = Arc::new(ManagedVllmProcess::new(
        ManagedVllmProcessSpec {
            python: directory.path().join("missing-python"),
            model_root,
            served_model_name: "test-model".to_string(),
            endpoint: format!("http://127.0.0.1:{port}"),
            port,
            log_path: directory.path().join("vllm.log"),
            settings: ManagedVllmSettings {
                gpu_memory_utilization: 0.5,
                kv_cache_policy: invocation.policy.clone(),
                live_resize: None,
                legacy_top_level_fraction_authored: false,
                max_model_len: invocation.max_model_len,
                startup_timeout: invocation.timeout,
                enforce_eager: true,
            },
            tensor_parallel_size: 1,
            cuda_visible_devices: "0".to_string(),
            planner_invocation: Some(invocation.clone()),
            connector_capabilities: ManagedVllmConnectorCapabilities::default(),
        },
        ManagedVllmLaunchSpec {
            kv_transfer_config: String::new(),
            memory_argument: ManagedVllmMemoryArgument::ExactBytes(0),
        },
        None,
    ));
    *process.exact_plan.lock() = Some(template);

    process
        .prepare_exact_launch(&deployment, &invocation.participant_base)
        .await
        .unwrap();
    assert!(!authority.snapshot().rows.is_empty());
    assert!(process.spawn_child().is_err());
    assert!(process.child.lock().is_none());

    let runtime = ManagedVllmRuntime {
        process: process.clone(),
        model_id: 1,
        replica_id: 0,
        participant_id: invocation.participant_base.clone(),
        participant_retired: parking_lot::Mutex::new(false),
    };
    assert!(runtime.shutdown(&deployment));
    assert!(authority.snapshot().rows.is_empty());
    assert_eq!(
        coordinator.cancel_provisional_kv_grants(&invocation.participant_base),
        0
    );
    assert!(!coordinator
        .managed_participant_is_active(&invocation.participant_base)
        .unwrap());
    assert!(std::net::TcpListener::bind(("127.0.0.1", port)).is_ok());
}
