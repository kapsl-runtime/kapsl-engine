use crate::runtime::kv::{ExternalKvCoordinator, ProvisionalKvCandidate};
use crate::runtime::managed::server::{
    managed_kv_participant_config, ManagedKvStatus, ManagedServerDeployment, ManagedServerDriver,
};
use crate::runtime::managed::sglang::{
    certified_sglang_shared_pool_profile, check_sglang_environment, kv_bytes_per_token,
    kv_pool_claim_bytes, managed_sglang_memory_report, sglang_engine_for, shared_pool_bounds,
    validate_managed_sglang_launch_policy, ManagedSglangEnvironment, ManagedSglangSettings,
    SglangDriver, SglangKvGeometry, SglangLiveResizePolicy, SglangSharedPool,
    DEFAULT_TOKENS_PER_REQUEST, MANAGED_SGLANG_ADAPTER_VERSION, MANAGED_SGLANG_BACKEND_VERSION,
    MANAGED_SGLANG_SHARED_POOL_PROFILE_ID,
};
use crate::runtime::managed::{
    DEFAULT_KV_GROW_UTILIZATION_PERCENT, DEFAULT_KV_SHRINK_IDLE_SECONDS,
    DEFAULT_KV_SHRINK_UTILIZATION_PERCENT, DEFAULT_STARTUP_TIMEOUT, MANAGED_VLLM_KV_ABI_MAJOR,
    MANAGED_VLLM_KV_ABI_MINOR,
};
use crate::runtime::model::ResolvedServingBackend;
use kapsl_core::loader::Manifest;
use kapsl_engine_api::{MemoryAllocationClass, MemoryAllocationSource, MemoryDomain};
use kapsl_kv_abi::{KvAdapterProfile, KvMemoryDomain};
use parking_lot::Mutex;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use kapsl_kv_abi::KvCoordinator as _;
use std::collections::HashMap;

fn manifest(sglang: Option<&str>) -> Manifest {
    Manifest {
        project_name: "test-model".to_string(),
        framework: "safetensors".to_string(),
        version: "1.0.0".to_string(),
        created_at: String::new(),
        model_file: "model.safetensors".to_string(),
        format: Some("safetensors".to_string()),
        model_type: Some("causal-lm".to_string()),
        task: Some("generate".to_string()),
        metadata: sglang.map(|settings| {
            serde_yaml::from_str(&format!(
                "serving:\n  backend: sglang\n  sglang: {settings}\n"
            ))
            .expect("serving metadata")
        }),
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    }
}

fn driver(admitted_kv_bytes: u64) -> SglangDriver {
    SglangDriver {
        python: PathBuf::from("/opt/sglang/bin/python"),
        model_root: PathBuf::from("/models/qwen"),
        served_model_name: "qwen".to_string(),
        port: 30000,
        pool_tokens: 8192,
        context_length: None,
        cuda_visible_devices: "1".to_string(),
        participant_config: "{\"kapsl_kv_mode\":\"opaque\"}".to_string(),
        admitted_kv_bytes,
        shared: None,
    }
}

#[test]
fn settings_default_and_parse_every_field() {
    let defaults = ManagedSglangSettings::from_manifest(&manifest(None)).unwrap();
    assert_eq!(defaults.max_total_tokens, None);
    assert_eq!(defaults.startup_timeout, DEFAULT_STARTUP_TIMEOUT);
    assert_eq!(
        defaults.pool_tokens(4).unwrap(),
        4 * DEFAULT_TOKENS_PER_REQUEST
    );
    assert_eq!(defaults.pool_tokens(0).unwrap(), DEFAULT_TOKENS_PER_REQUEST);

    let settings = ManagedSglangSettings::from_manifest(&manifest(Some(
            "{max_total_tokens: 2048, context_length: 1024, kv_pool_bytes: 4096, startup_timeout_seconds: 60}",
        )))
        .unwrap();
    assert_eq!(
        settings,
        ManagedSglangSettings {
            max_total_tokens: Some(2048),
            context_length: Some(1024),
            kv_pool_bytes: Some(4096),
            startup_timeout: Duration::from_secs(60),
            live_resize: None,
        }
    );
    assert_eq!(settings.pool_tokens(4).unwrap(), 2048);
}

#[test]
fn live_resize_selects_the_shared_tier_with_vllm_defaults_or_thresholds() {
    let defaults = SglangLiveResizePolicy {
        grow_utilization_percent: DEFAULT_KV_GROW_UTILIZATION_PERCENT as u64,
        shrink_utilization_percent: DEFAULT_KV_SHRINK_UTILIZATION_PERCENT as u64,
        shrink_idle: Duration::from_secs(DEFAULT_KV_SHRINK_IDLE_SECONDS),
    };
    let parse = |settings: &str| {
        ManagedSglangSettings::from_manifest(&manifest(Some(settings)))
            .unwrap()
            .live_resize
    };
    assert_eq!(parse("{live_resize: true}"), Some(defaults.clone()));
    assert_eq!(parse("{live_resize: false}"), None);
    assert_eq!(parse("{live_resize: {enabled: false}}"), None);
    assert_eq!(
            parse(
                "{live_resize: {grow_utilization_percent: 90, shrink_utilization_percent: 10, shrink_idle_seconds: 30}}"
            ),
            Some(SglangLiveResizePolicy {
                grow_utilization_percent: 90,
                shrink_utilization_percent: 10,
                shrink_idle: Duration::from_secs(30),
            })
        );
    assert_eq!(
        parse("{live_resize: {}, context_length: 8191}"),
        Some(defaults)
    );
}

#[test]
fn live_resize_rejects_bad_thresholds_and_an_opaque_pool_size() {
    for (settings, expected) in [
        ("{live_resize: 1}", "must be a boolean or an object"),
        ("{live_resize: {grow: 90}}", "is not supported"),
        (
            "{live_resize: {enabled: false, shrink_idle_seconds: 5}}",
            "when enabled is false",
        ),
        (
            "{live_resize: {grow_utilization_percent: 20, shrink_utilization_percent: 20}}",
            "shrink_utilization_percent < grow_utilization_percent",
        ),
        (
            "{live_resize: {grow_utilization_percent: 101}}",
            "grow_utilization_percent <= 100",
        ),
        (
            "{live_resize: {shrink_idle_seconds: 3601}}",
            "must not exceed 3600",
        ),
        (
            "{live_resize: true, kv_pool_bytes: 4096}",
            "remove one of them",
        ),
    ] {
        let error =
            validate_managed_sglang_launch_policy(&manifest(Some(settings))).expect_err(settings);
        assert!(error.contains(expected), "{settings}: {error}");
    }
}

#[test]
fn shared_pool_bounds_hold_one_context_and_end_one_token_past_the_limit() {
    // Qwen2.5-0.5B rows are 256 bytes, so 2 MiB granules give A = 8192.
    assert_eq!(
        shared_pool_bounds(8192, 8191, 65535).unwrap(),
        (8192, 65536)
    );
    // Both ends round up to whole granules in every stripe.
    assert_eq!(
        shared_pool_bounds(8192, 8192, 40_000).unwrap(),
        (16384, 40960)
    );
    // The maximum is never below the minimum.
    assert_eq!(
        shared_pool_bounds(8192, 32768, 4096).unwrap(),
        (40960, 40960)
    );
    assert!(shared_pool_bounds(0, 8191, 65535).is_err());
    assert!(shared_pool_bounds(8192, 8191, u64::from(u32::MAX) + 1)
        .unwrap_err()
        .contains("max_total_tokens"));
}

#[test]
fn settings_reject_unknown_keys_and_unusable_values() {
    for (settings, expected) in [
        ("{max_total_token: 2048}", "is not a managed SGLang setting"),
        ("{max_total_tokens: 0}", "must be a positive integer"),
        ("{max_total_tokens: -1}", "must be a positive integer"),
        ("{max_total_tokens: 4294967296}", "must not exceed"),
        ("{context_length: many}", "must be a positive integer"),
        ("{kv_pool_bytes: 0}", "must be a positive integer"),
        ("{startup_timeout_seconds: 5}", "between 30 and 1800"),
        ("[1, 2]", "must be an object"),
    ] {
        let error =
            validate_managed_sglang_launch_policy(&manifest(Some(settings))).expect_err(settings);
        assert!(error.contains(expected), "{settings}: {error}");
    }
}

#[test]
fn kv_geometry_follows_the_model_config() {
    let root = tempfile::tempdir().unwrap();
    let write = |config: serde_json::Value| {
        std::fs::write(root.path().join("config.json"), config.to_string()).unwrap();
    };

    // Qwen2.5-0.5B: 24 layers, 2 KV heads of 64 dimensions, 16-bit floats.
    write(serde_json::json!({
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "hidden_size": 896,
        "torch_dtype": "bfloat16",
    }));
    assert_eq!(
        kv_bytes_per_token(root.path()).unwrap(),
        2 * 24 * 2 * 64 * 2
    );

    // Without grouped-query attention every attention head holds KV.
    write(serde_json::json!({
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "hidden_size": 768,
    }));
    assert_eq!(
        kv_bytes_per_token(root.path()).unwrap(),
        2 * 12 * 12 * 64 * 2
    );

    // An explicit head dimension wins over hidden_size / heads.
    write(serde_json::json!({
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "hidden_size": 1024,
        "head_dim": 128,
    }));
    assert_eq!(kv_bytes_per_token(root.path()).unwrap(), 2 * 2 * 128 * 2);

    write(serde_json::json!({"num_attention_heads": 4, "hidden_size": 1024}));
    let error = kv_bytes_per_token(root.path()).unwrap_err();
    assert!(error.contains("num_hidden_layers"), "{error}");
    assert!(error.contains("kv_pool_bytes"), "{error}");

    write(
        serde_json::json!({"num_hidden_layers": 2, "num_attention_heads": 3, "hidden_size": 1024}),
    );
    assert!(kv_bytes_per_token(root.path())
        .unwrap_err()
        .contains("head_dim"));
}

#[test]
fn kv_pool_claim_covers_the_padding_page_and_per_page_rounding() {
    assert_eq!(
        kv_pool_claim_bytes(8192, 12_288).unwrap(),
        8193 * 12_288 + 8192
    );
    assert!(kv_pool_claim_bytes(u64::MAX, 2).is_err());
    assert!(kv_pool_claim_bytes(u64::from(u32::MAX), u64::MAX / 2).is_err());
}

#[test]
fn memory_report_admits_weights_workspace_and_the_whole_pool() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("model-00001.safetensors"), [0u8; 4096]).unwrap();
    std::fs::write(root.path().join("model-00002.safetensors"), [0u8; 1024]).unwrap();
    std::fs::write(root.path().join("tokenizer.json"), [0u8; 512]).unwrap();

    let report = managed_sglang_memory_report(root.path(), 1, 7, 0, Some(1_000_000)).unwrap();
    let rows = report
        .allocations
        .iter()
        .map(|allocation| {
            assert_eq!(allocation.domain, MemoryDomain::Cuda { device_id: 1 });
            assert_eq!(allocation.source, MemoryAllocationSource::BackendManaged);
            (
                allocation.allocation_id.as_str(),
                allocation.class,
                allocation.bytes,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        rows,
        vec![
            (
                "managed-sglang:7:0:weights:1",
                MemoryAllocationClass::PersistentWeights,
                5120
            ),
            (
                "managed-sglang:7:0:workspace:1",
                MemoryAllocationClass::TransientWorkspace,
                256 * 1024 * 1024
            ),
            (
                "managed-sglang:7:0:kv-pool:1",
                MemoryAllocationClass::KvCache,
                1_000_000
            ),
        ]
    );

    // A shared pool is charged through its grant, not at model load.
    let shared = managed_sglang_memory_report(root.path(), 1, 7, 0, None).unwrap();
    assert_eq!(
        shared
            .allocations
            .iter()
            .map(|allocation| allocation.class)
            .collect::<Vec<_>>(),
        [
            MemoryAllocationClass::PersistentWeights,
            MemoryAllocationClass::TransientWorkspace
        ]
    );

    let empty = tempfile::tempdir().unwrap();
    assert!(managed_sglang_memory_report(empty.path(), 0, 1, 0, Some(1))
        .unwrap_err()
        .contains("no .safetensors weights"));
}

fn shared_pool(root: &Path) -> SglangSharedPool {
    let prepared = ManagedServerDeployment::prepare(
        ResolvedServingBackend::Sglang,
        "SGLang",
        sglang_engine_for,
        PathBuf::from("/opt/sglang/bin/python"),
        Some(root),
        None,
        30_000,
        vec![certified_sglang_shared_pool_profile()],
    )
    .unwrap();
    assert_eq!(
        prepared.shared_pool_profiles,
        ["kapsl-sglang-adapter,0.3.0,0.5.23,sglang-v1-striped-cuda-vmm/mha-nhd-token"]
    );
    SglangSharedPool {
        deployment: prepared.deployment,
        participant_base: "kapsl-model-1-0".to_string(),
        model_fingerprint: "sha256:model".to_string(),
        device_id: 2,
        // Qwen2.5-0.5B.
        geometry: SglangKvGeometry {
            layers: 24,
            kv_heads: 2,
            head_dim: 64,
            row_bytes: 256,
            bytes_per_token: 48 * 256,
            max_position_embeddings: Some(32768),
        },
        context_length: 8191,
        pool_tokens: 65535,
        target_concurrency: 8,
        grant_ttl: Duration::from_secs(660),
        policy: SglangLiveResizePolicy {
            grow_utilization_percent: 80,
            shrink_utilization_percent: 25,
            shrink_idle: Duration::from_secs(60),
        },
        low_since: Mutex::new(None),
    }
}

#[test]
fn grant_request_is_a_striped_elastic_sglang_grant_starting_at_the_minimum() {
    let root = tempfile::tempdir().unwrap();
    let pool = shared_pool(root.path());
    let request = pool.grant_request(8192).unwrap();
    assert_eq!(request.backend, "sglang");
    assert_eq!(request.participant_base, "kapsl-model-1-0");
    assert_eq!(request.capacity_pool_id, "sglang.pool.0");
    assert_eq!(
        request.group_ids,
        BTreeSet::from(["sglang.kv.0".to_string()])
    );
    assert_eq!(
        request.memory_domains,
        BTreeSet::from([KvMemoryDomain::Cuda { device_id: 2 }])
    );
    assert_eq!(
        request.adapter_profile,
        KvAdapterProfile {
            adapter_id: "kapsl-sglang-adapter".to_string(),
            adapter_version: "0.3.0".to_string(),
            backend_version: "0.5.23".to_string(),
            profile_id: "sglang-v1-striped-cuda-vmm/mha-nhd-token".to_string(),
        }
    );
    assert_eq!(
        request.candidates,
        [ProvisionalKvCandidate {
            block_count: 8192,
            bytes_per_block: 12_288,
            effective_target_concurrency: 8,
        }]
    );
    assert_eq!(request.maximum_block_count, Some(65536));
    assert_eq!(request.stripe_count, Some(48));
    assert_eq!(request.ttl, Duration::from_secs(660));
    // The digest is canonical and changes with what it certifies.
    assert!(request.geometry_digest.starts_with("sha256:"));
    assert_eq!(request.geometry_digest.len(), "sha256:".len() + 64);
    assert_eq!(
        request.geometry_digest,
        pool.grant_request(8192).unwrap().geometry_digest
    );
    assert_ne!(
        request.geometry_digest,
        pool.grant_request(16384).unwrap().geometry_digest
    );
}

#[test]
fn grant_request_refuses_more_buffers_than_one_pool_can_carry() {
    let root = tempfile::tempdir().unwrap();
    let mut pool = shared_pool(root.path());
    pool.geometry.layers = 127;
    assert!(pool.grant_request(8192).unwrap_err().contains("127 layers"));
}

#[test]
fn command_runs_the_adapter_launcher_with_one_config_document() {
    let mut driver = driver(1);
    driver.context_length = Some(4096);
    let command = driver.command().unwrap();
    assert_eq!(command.get_program(), "/opt/sglang/bin/python");
    let args = command
        .get_args()
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        args,
        [
            "-m",
            "kapsl_sglang_adapter.launch",
            "--model-path",
            "/models/qwen",
            "--served-model-name",
            "qwen",
            "--host",
            "127.0.0.1",
            "--port",
            "30000",
            "--max-total-tokens",
            "8192",
            "--context-length",
            "4096",
        ]
    );
    let environment = command
        .get_envs()
        .filter_map(|(name, value)| {
            Some((
                name.to_string_lossy().into_owned(),
                value?.to_string_lossy().into_owned(),
            ))
        })
        .collect::<HashMap<_, _>>();
    assert_eq!(
        environment["KAPSL_KV_PARTICIPANT_CONFIG"],
        "{\"kapsl_kv_mode\":\"opaque\"}"
    );
    assert_eq!(environment["CUDA_VISIBLE_DEVICES"], "1");
    assert_eq!(
        environment["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"],
        "false"
    );
    assert!(!environment
        .keys()
        .any(|name| name.starts_with("KAPSL_KV_") && name != "KAPSL_KV_PARTICIPANT_CONFIG"));
}

#[test]
fn participant_config_is_the_opaque_contract_document() {
    let config = managed_kv_participant_config(
        "unix:///run/kapsl/kv-control.sock",
        "kapsl-model-1-0",
        "sha256:model",
        kapsl_kv_abi::KvParticipantMode::Opaque,
        &[3],
        30_000,
    )
    .unwrap();
    config.validate().unwrap();
    assert_eq!(
        serde_json::to_value(&config).unwrap(),
        serde_json::json!({
            "kapsl_control_endpoint": "unix:///run/kapsl/kv-control.sock",
            "kapsl_participant_id": "kapsl-model-1-0",
            "kapsl_model_fingerprint": "sha256:model",
            "kapsl_kv_mode": "opaque",
            "kapsl_memory_domains": [{"kind": "cuda", "device_id": 3}],
            "kapsl_rank_device_map": {"0": 3},
            "kapsl_lease_ttl_ms": 30_000,
            "kapsl_live_resize": false,
            "kapsl_vmm_conformance": false,
        })
    );
}

#[test]
fn environment_check_names_every_mismatch() {
    let supported = || ManagedSglangEnvironment {
        sglang: MANAGED_SGLANG_BACKEND_VERSION.to_string(),
        adapter_distribution: MANAGED_SGLANG_ADAPTER_VERSION.to_string(),
        adapter: MANAGED_SGLANG_ADAPTER_VERSION.to_string(),
        pinned_sglang: vec![MANAGED_SGLANG_BACKEND_VERSION.to_string()],
        kv_abi_major: MANAGED_VLLM_KV_ABI_MAJOR,
        kv_abi_minor: MANAGED_VLLM_KV_ABI_MINOR,
        participant_config_env: "KAPSL_KV_PARTICIPANT_CONFIG".to_string(),
        shared_pool_profile_id: MANAGED_SGLANG_SHARED_POOL_PROFILE_ID.to_string(),
        shared_pool_abi_major: 1,
        shared_pool_abi_minor: 6,
    };
    check_sglang_environment(&supported()).unwrap();

    let mut old_pool = supported();
    old_pool.shared_pool_abi_minor = 5;
    assert!(check_sglang_environment(&old_pool)
        .unwrap_err()
        .contains("shared-pool tier"));

    let mut drifted = supported();
    drifted.sglang = "0.5.24".to_string();
    drifted.adapter = "0.1.0".to_string();
    drifted.kv_abi_minor += 1;
    drifted.participant_config_env = "KAPSL_KV_CONTROL_ENDPOINT".to_string();
    let error = check_sglang_environment(&drifted).unwrap_err();
    for expected in [
        "SGLang 0.5.24 is installed",
        "kapsl-sglang-adapter 0.1.0",
        "speaks KV ABI",
        "reads its configuration from KAPSL_KV_CONTROL_ENDPOINT",
    ] {
        assert!(error.contains(expected), "{expected}: {error}");
    }

    let mut unpinned = supported();
    unpinned.pinned_sglang = vec!["0.5.22".to_string()];
    assert!(check_sglang_environment(&unpinned)
        .unwrap_err()
        .contains("does not pin SGLang"));
}

fn coordinator() -> Arc<ExternalKvCoordinator> {
    use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
    let info = DeviceInfo {
        cpu_cores: 1,
        total_memory: 1024 * 1024,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: vec![Device {
            id: 0,
            name: "test-cpu".to_string(),
            backend: DeviceBackend::Cpu,
            memory_mb: 0,
            compute_units: 1,
            pci_bus_id: None,
            partition_id: None,
            driver_version: None,
            cuda_version: None,
            compute_capability: None,
            utilization_gpu_pct: None,
            temperature_c: None,
            supports_fp16: false,
            supports_int8: true,
        }],
    };
    let memory = crate::runtime::memory::MemoryAuthority::new(&info).expect("authority");
    ExternalKvCoordinator::new(memory, Duration::from_secs(30)).expect("coordinator")
}

fn registration(max_allocations: Option<u64>) -> kapsl_kv_abi::KvParticipantRegistration {
    kapsl_kv_abi::KvParticipantRegistration {
        participant_id: "kapsl-model-1-0:scheduler".to_string(),
        backend: "sglang".to_string(),
        model_fingerprint: "sha256:test".to_string(),
        capabilities: kapsl_kv_abi::KvBackendCapabilities::opaque_connected(),
        capacity_model: kapsl_kv_abi::KvCapacityModel {
            groups: vec![kapsl_kv_abi::KvCapacityGroup {
                group_id: "sglang.kv.0".to_string(),
                pool_id: "sglang.pool.0".to_string(),
                allocation_granularity_tokens: 1,
                bytes_per_allocation: 64,
                memory_domains: vec![kapsl_kv_abi::KvMemoryDomain::Host],
                max_allocations,
            }],
        },
        adapter_profile: None,
        topology: None,
        provisioning_grant: None,
    }
}

#[test]
fn readiness_needs_a_registered_pool_within_the_admitted_bytes() {
    let coordinator = coordinator();
    let base = "kapsl-model-1-0";
    assert_eq!(driver(6400).kv_status(&coordinator, base).unwrap(), None);

    let receipt = coordinator.register(&registration(Some(100))).unwrap();
    assert_eq!(
        driver(6400).kv_status(&coordinator, base).unwrap(),
        Some(ManagedKvStatus {
            revision: receipt.participant_epoch,
            capacity_bytes: 6400,
            leased_bytes: 0,
            active_leases: 0,
        })
    );

    // A server whose pool is larger than what was admitted stays unroutable.
    let error = driver(6399).kv_status(&coordinator, base).unwrap_err();
    assert!(error.contains("registered a 6400-byte KV pool"), "{error}");
    assert!(error.contains("6399 bytes were admitted"), "{error}");
}

#[test]
fn readiness_refuses_a_pool_without_a_ceiling() {
    let coordinator = coordinator();
    coordinator.register(&registration(None)).unwrap();
    let error = driver(u64::MAX)
        .kv_status(&coordinator, "kapsl-model-1-0")
        .unwrap_err();
    assert!(error.contains("no ceiling"), "{error}");
}
