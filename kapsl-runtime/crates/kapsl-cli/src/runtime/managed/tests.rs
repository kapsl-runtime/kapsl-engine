#[cfg(all(feature = "gpu-device-pool", unix))]
use crate::runtime::kv::ExternalKvCoordinator;
use crate::runtime::kv::{
    ManagedVllmKvDeviceSnapshot, ManagedVllmKvResizeSnapshot, ProvisionalKvCandidate,
};
use crate::runtime::managed::bridge::{ManagedVllmBridgeError, ManagedVllmSseStream};
use crate::runtime::managed::{
    align_managed_vllm_elastic_plan, bridge_error_is_transport_failure, build_kv_transfer_config,
    certified_vllm_elastic_profile, certified_vllm_profile, checked_round_up,
    child_cuda_visibility, is_managed_vllm_device_memory_unavailable, kv_trim_candidate,
    logged_cuda_graph_bytes, managed_vllm_chat_input, managed_vllm_cuda_graph_bytes,
    managed_vllm_fixed_grant_candidate, managed_vllm_geometry_digest, managed_vllm_memory_report,
    managed_vllm_memory_report_with_overhead, managed_vllm_planner_live_resize_arguments,
    managed_vllm_planner_load_error_for_tests, managed_vllm_planner_log_tail,
    managed_vllm_process_overhead_bytes, managed_vllm_request_timeouts,
    managed_vllm_wire_request_timeouts, managed_vllm_wire_response_head,
    parse_certified_vllm_environment, parse_managed_vllm_planner_output,
    planner_policy_for_invocation, reduced_kv_grant_notice, refresh_kv_gauges_of,
    sanitize_identifier, size_managed_vllm_kv_cache, translate_managed_vllm_stream,
    ManagedVllmConnectorCapabilities, ManagedVllmKvCacheGeometry, ManagedVllmKvCacheGroupGeometry,
    ManagedVllmKvCachePolicy, ManagedVllmLaunchSpec, ManagedVllmLiveResizeSettings,
    ManagedVllmMemoryArgument, ManagedVllmPlannerFailure, ManagedVllmPlannerGeometry,
    ManagedVllmPlannerInvocation, ManagedVllmPlannerPolicy, ManagedVllmPlannerSizing,
    ManagedVllmProcess, ManagedVllmProcessSpec, ManagedVllmReplicaState, ManagedVllmSettings,
    ManagedVllmTelemetry, BRIDGE_HEADER_TIMEOUT, BRIDGE_IDLE_BODY_TIMEOUT,
    DEFAULT_COMPILED_STARTUP_TIMEOUT, DEFAULT_REQUEST_TIMEOUT, DEFAULT_STARTUP_TIMEOUT,
    EXACT_MODE_GPU_MEMORY_UTILIZATION_SENTINEL, MANAGED_VLLM_ADAPTER_VERSION,
    MANAGED_VLLM_BACKEND_VERSION, MANAGED_VLLM_CHAT_MARKER, MANAGED_VLLM_CUDA_RUNTIME_VERSION,
    MANAGED_VLLM_ELASTIC_PROFILE_ID, MANAGED_VLLM_KV_ABI_MAJOR, MANAGED_VLLM_KV_ABI_MINOR,
    MANAGED_VLLM_PLANNER_ERROR_MESSAGE_CHARS, MANAGED_VLLM_PLANNER_SCHEMA_VERSION,
    MANAGED_VLLM_PROFILE_ID, MANAGED_VLLM_PYTHON_VERSION, MANAGED_VLLM_TORCHAUDIO_VERSION,
    MANAGED_VLLM_TORCHVISION_VERSION, MANAGED_VLLM_TORCH_VERSION, PROCESS_OVERHEAD_BYTES,
};
#[cfg(target_os = "linux")]
use crate::runtime::managed::{linux_proc_stat_is_live_group_member, parse_linux_proc_stat};
#[cfg(all(feature = "gpu-device-pool", unix))]
use crate::runtime::managed::{reserve_loopback_port, ManagedVllmDeployment, ManagedVllmRuntime};
#[cfg(all(unix, feature = "gpu-device-pool"))]
use crate::runtime::memory::MemoryAuthority;
use crate::DynError;
use futures::{stream, StreamExt};
use kapsl_core::loader::Manifest;
use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, MemoryAllocationClass, MemoryDomain, MemoryReport,
    OpenAiWireFormat, OpenAiWireHeaderName, OpenAiWireRequest, TensorDtype,
};
#[cfg(all(feature = "gpu-device-pool", unix))]
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

// Frozen output emitted by kapsl_vllm_connector.planning 0.7.3. Keeping
// one exact cross-language fixture catches JSON/digest/arithmetic drift
// before the executor-backed planner is exercised on a GPU host.
const SYNTHETIC_PLANNER_OUTPUT: &str = r#"{"geometry":{"attention_backend":"FLASH_ATTN","identity":{"adapter_id":"kapsl-vllm-connector","adapter_version":"0.7.3","backend_version":"0.26.1rc1.dev1130+g2ec6f0d71","layout_version":1,"profile_id":"vllm-v1-packed-cuda-ipc/flash-attn"},"layout_id":"vllm-v1-packed","max_model_len":1024,"model_fingerprint":"sha256:model","ranks":[{"cache_groups":[{"block_size_tokens":16,"bytes_per_group_block":1024,"element_type":{"bits":16,"bytes":2,"name":"float16"},"group_id":"vllm.group.0","key_head_dim":4,"kv_heads":4,"layers":["layer.0"],"policy":{"kind":"full_attention"},"required_blocks_per_sequence":64,"value_head_dim":4}],"device_id":0,"fixed_overhead_blocks":1,"pool_bytes_per_block":1024,"rank":0,"required_blocks_per_sequence":64}],"tensor_parallel_size":1,"total_pool_bytes_per_block":1024},"geometry_digest":"sha256:b5b06c1a25d7615f047dc73d2701954924e6f1072a8cd9c8aa77bc93922326c2","policy":{"alignment_blocks":1,"headroom_percent":20,"prefix_blocks":0,"strict_concurrency":false,"target_concurrency":4},"schema_version":1,"sizing":{"ranks":[{"base_blocks":257,"bytes_per_block":1024,"concurrency_reduced":false,"desired_blocks":309,"desired_bytes":316416,"device_id":0,"effective_target_concurrency":4,"headroom_blocks":52,"maximum_blocks":309,"maximum_bytes":316416,"minimum_blocks":65,"minimum_bytes":66560,"rank":0,"sequence_blocks":64}],"total_desired_bytes":316416,"total_maximum_bytes":316416},"status":"planned","supported":true}"#;

#[cfg(target_os = "linux")]
#[test]
fn linux_proc_stat_parser_distinguishes_live_and_zombie_group_members() {
    let live = "101 (worker name (rank 0)) S 10 77 77 0 -1";
    let zombie = "102 (worker name) Z 10 77 77 0 -1";
    let other_group = "103 (worker name) S 10 88 88 0 -1";

    assert_eq!(parse_linux_proc_stat(live).unwrap(), (77, b'S'));
    assert_eq!(parse_linux_proc_stat(zombie).unwrap(), (77, b'Z'));
    assert_ne!(parse_linux_proc_stat(other_group).unwrap().0, 77);
    assert!(linux_proc_stat_is_live_group_member(live, 77).unwrap());
    assert!(!linux_proc_stat_is_live_group_member(zombie, 77).unwrap());
    assert!(!linux_proc_stat_is_live_group_member(other_group, 77).unwrap());
    assert!(parse_linux_proc_stat("malformed").is_err());
}

fn kv_snapshot(backing_bytes: u64) -> ManagedVllmKvDeviceSnapshot {
    ManagedVllmKvDeviceSnapshot {
        device_id: 0,
        total_blocks: 320,
        allocated_blocks: backing_bytes / 196_608,
        backing_bytes,
        participant_active: true,
        ..Default::default()
    }
}

fn resize_shape(minimum: u64, current: u64, alignment: u64) -> ManagedVllmKvResizeSnapshot {
    ManagedVllmKvResizeSnapshot {
        minimum_block_count: minimum,
        current_block_count: current,
        maximum_block_count: 320,
        resize_alignment_blocks: alignment,
        ..Default::default()
    }
}

#[test]
fn an_idle_pool_is_trimmed_to_its_aligned_floor() {
    // 100 blocks mapped at 196 608 bytes each; floor 30, alignment 16.
    let devices = [kv_snapshot(100 * 196_608)];
    let candidate =
        kv_trim_candidate("p", &resize_shape(30, 100, 16), &devices).expect("trimmable");
    assert_eq!(candidate.target_block_count, 32);
    assert_eq!(candidate.alignment_blocks, 16);
    assert_eq!(candidate.grew_ago, None);
    assert_eq!(
        candidate.bytes,
        [(
            crate::runtime::memory::MemoryDomain::Cuda { device_id: 0 },
            68 * 196_608
        )]
    );
}

#[test]
fn a_pool_in_use_resizing_or_at_its_floor_is_not_trimmed() {
    let shape = resize_shape(30, 100, 16);
    let busy = [ManagedVllmKvDeviceSnapshot {
        active_sequences: 1,
        ..kv_snapshot(100 * 196_608)
    }];
    assert!(kv_trim_candidate("p", &shape, &busy).is_none());

    let idle = [kv_snapshot(100 * 196_608)];
    let resizing = ManagedVllmKvResizeSnapshot {
        pending_generation: Some(4),
        ..shape.clone()
    };
    assert!(kv_trim_candidate("p", &resizing, &idle).is_none());
    // 32 mapped is already the aligned floor.
    assert!(kv_trim_candidate("p", &resize_shape(30, 32, 16), &idle).is_none());
    assert!(kv_trim_candidate("p", &shape, &[]).is_none());
}

#[test]
fn a_trim_candidate_says_when_its_pool_last_grew() {
    let grew = ManagedVllmKvResizeSnapshot {
        since_last_growth: Some(Duration::from_secs(2)),
        ..resize_shape(30, 100, 16)
    };
    let candidate =
        kv_trim_candidate("p", &grew, &[kv_snapshot(100 * 196_608)]).expect("trimmable");
    assert_eq!(candidate.grew_ago, Some(Duration::from_secs(2)));
}

fn backing_gauge(metrics: &kapsl_monitor::metrics::KapslMetrics) -> i64 {
    metrics
        .managed_vllm
        .kv_backing_bytes
        .with_label_values(&["m", "0", "0"])
        .get()
}

#[test]
fn a_scrape_shows_a_resize_without_waiting_for_the_autoscaler() {
    let registry = Arc::new(prometheus::Registry::new());
    let metrics = kapsl_monitor::metrics::KapslMetrics::new(&registry);
    let telemetry = ManagedVllmTelemetry::new(metrics.clone(), "m".to_string(), 0, &[0], 1);
    telemetry.refresh_live(&[kv_snapshot(18_874_368)]);
    assert_eq!(backing_gauge(&metrics), 18_874_368);

    // The coordinator completes a growth. Nothing asks the replica for its
    // metrics, so the gauge still shows the old size.
    let coordinator = std::cell::Cell::new(31_457_280_u64);
    assert_eq!(backing_gauge(&metrics), 18_874_368);

    // A scrape brings it up to date, and brings the shrink in as well.
    let live = [("p0", false, &*telemetry)];
    refresh_kv_gauges_of(live, |_| vec![kv_snapshot(coordinator.get())]);
    assert_eq!(backing_gauge(&metrics), 31_457_280);
    coordinator.set(18_874_368);
    refresh_kv_gauges_of(live, |_| vec![kv_snapshot(coordinator.get())]);
    assert_eq!(backing_gauge(&metrics), 18_874_368);
}

#[test]
fn a_scrape_leaves_a_released_replica_at_zero() {
    let registry = Arc::new(prometheus::Registry::new());
    let metrics = kapsl_monitor::metrics::KapslMetrics::new(&registry);
    let telemetry = ManagedVllmTelemetry::new(metrics.clone(), "m".to_string(), 0, &[0], 1);
    telemetry.refresh_live(&[kv_snapshot(18_874_368)]);
    telemetry.mark_released();
    assert_eq!(backing_gauge(&metrics), 0);

    // Even a coordinator that still reports the old size cannot bring a
    // retired replica back.
    refresh_kv_gauges_of([("p0", true, &*telemetry)], |_| {
        vec![kv_snapshot(18_874_368)]
    });
    assert_eq!(backing_gauge(&metrics), 0);
}

#[test]
fn a_scrape_asks_the_coordinator_about_each_replica_by_its_own_participant() {
    let registry = Arc::new(prometheus::Registry::new());
    let metrics = kapsl_monitor::metrics::KapslMetrics::new(&registry);
    let first = ManagedVllmTelemetry::new(metrics.clone(), "m".to_string(), 0, &[0], 1);
    let second = ManagedVllmTelemetry::new(metrics.clone(), "m".to_string(), 1, &[0], 1);
    refresh_kv_gauges_of([("p0", false, &*first), ("p1", false, &*second)], |id| {
        vec![kv_snapshot(if id == "p0" {
            31_457_280
        } else {
            18_874_368
        })]
    });
    let gauge = |replica: &str| {
        metrics
            .managed_vllm
            .kv_backing_bytes
            .with_label_values(&["m", replica, "0"])
            .get()
    };
    assert_eq!((gauge("0"), gauge("1")), (31_457_280, 18_874_368));
}

fn settings_from_metadata(metadata: &str) -> Result<ManagedVllmSettings, String> {
    let metadata = serde_yaml::from_str(metadata).expect("test metadata YAML");
    ManagedVllmSettings::from_manifest(&Manifest {
        project_name: "test".to_string(),
        framework: "safetensors".to_string(),
        version: "1".to_string(),
        created_at: "now".to_string(),
        model_file: "model.safetensors".to_string(),
        format: Some("safetensors".to_string()),
        model_type: Some("causal-lm".to_string()),
        task: Some("generate".to_string()),
        metadata: Some(metadata),
        hardware_requirements: Default::default(),
        cron_jobs: Vec::new(),
    })
}

fn synthetic_planner_invocation(root: &Path) -> ManagedVllmPlannerInvocation {
    ManagedVllmPlannerInvocation {
        model_root: root.to_path_buf(),
        model_fingerprint: "sha256:model".to_string(),
        participant_base: "kapsl-test-1-0".to_string(),
        device_ids: vec![0],
        tensor_parallel_size: 1,
        max_model_len: 1024,
        resolved_target_concurrency: 4,
        policy: ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(4),
            headroom_percent: 20,
            min_bytes: None,
            max_bytes: None,
            strict: false,
        },
        live_resize: None,
        connector_capabilities: ManagedVllmConnectorCapabilities::default(),
        timeout: Duration::from_secs(300),
        cuda_visible_devices: "0".to_string(),
        output_path: root.join("kv-plan.json"),
        log_path: root.join("kv-planner.log"),
    }
}

fn simple_kv_geometry() -> ManagedVllmKvCacheGeometry {
    ManagedVllmKvCacheGeometry {
        groups: vec![ManagedVllmKvCacheGroupGeometry {
            group_id: "group.0".to_string(),
            block_size_tokens: 16,
            bytes_per_block: 100,
            block_alignment: 1,
            prefix_retention_blocks: 0,
        }],
        allocation_alignment_bytes: 1,
        fixed_overhead_bytes: 0,
    }
}

fn test_managed_process() -> Arc<ManagedVllmProcess> {
    Arc::new(ManagedVllmProcess::new(
        ManagedVllmProcessSpec {
            python: PathBuf::from("python"),
            model_root: PathBuf::from("model"),
            served_model_name: "test-model".to_string(),
            endpoint: "http://127.0.0.1:12345".to_string(),
            port: 12345,
            log_path: PathBuf::from("vllm-test.log"),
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
    ))
}

#[test]
fn certified_profile_matches_certified_tuple() {
    assert_eq!(
            certified_vllm_profile(),
            "kapsl-vllm-connector,0.7.3,0.26.1rc1.dev1130+g2ec6f0d71,vllm-v1-packed-cuda-ipc/flash-attn"
        );
    assert_eq!(
            certified_vllm_elastic_profile(),
            "kapsl-vllm-connector,0.7.3,0.26.1rc1.dev1130+g2ec6f0d71,vllm-v1-packed-cuda-vmm/flash-attn-blnhc"
        );
}

#[test]
fn kv_policy_defaults_to_exact_auto_sizing() {
    let settings = settings_from_metadata("{}\n").unwrap();

    assert_eq!(
        settings.kv_cache_policy,
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency: None,
            headroom_percent: 20,
            min_bytes: None,
            max_bytes: None,
            strict: false,
        }
    );
    assert!(settings.validate_launch_policy().is_ok());
}

#[test]
fn memory_mode_override_is_explicit_and_never_reinterprets_authored_legacy() {
    let mut settings = ManagedVllmSettings {
        gpu_memory_utilization: 0.5,
        kv_cache_policy: ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(8),
            headroom_percent: 20,
            min_bytes: None,
            max_bytes: None,
            strict: false,
        },
        live_resize: None,
        legacy_top_level_fraction_authored: false,
        max_model_len: 1024,
        startup_timeout: Duration::from_secs(300),
        enforce_eager: true,
    };
    settings
        .apply_memory_mode_override(Some("legacy-fraction"))
        .unwrap();
    assert_eq!(
        settings.kv_cache_policy,
        ManagedVllmKvCachePolicy::LegacyFraction {
            gpu_memory_utilization: 0.5
        }
    );
    assert!(settings.apply_memory_mode_override(Some("exact")).is_err());
    assert!(settings
        .apply_memory_mode_override(Some("unexpected"))
        .is_err());
}

#[test]
fn python_planner_fixture_has_matching_digest_arithmetic_and_grant_ladder() {
    let directory = tempfile::tempdir().unwrap();
    let invocation = synthetic_planner_invocation(directory.path());

    let template =
        parse_managed_vllm_planner_output(SYNTHETIC_PLANNER_OUTPUT, &invocation).unwrap();

    assert_eq!(template.requested_bytes_per_rank, 316_416);
    assert_eq!(template.minimum_bytes_per_rank, 66_560);
    assert_eq!(template.target_concurrency, 4);
    assert_eq!(
        template
            .grant_request
            .candidates
            .iter()
            .map(|candidate| (
                candidate.block_count,
                candidate.effective_target_concurrency,
            ))
            .collect::<Vec<_>>(),
        vec![
            (309, 4),
            (257, 4),
            (232, 3),
            (193, 3),
            (155, 2),
            (129, 2),
            (78, 1),
            (65, 1),
        ]
    );
    assert_eq!(template.grant_request.candidates[0].bytes_per_block, 1024);
    assert_eq!(
        template.grant_request.geometry_digest,
        "sha256:b5b06c1a25d7615f047dc73d2701954924e6f1072a8cd9c8aa77bc93922326c2"
    );
}

/// What the connector's planner answers for a fixed pool of `bytes`: with
/// a cap and no floor, room for one `max_model_len` sequence.
fn fixed_planner_output(bytes: u64) -> serde_json::Value {
    let mut value: serde_json::Value = serde_json::from_str(SYNTHETIC_PLANNER_OUTPUT).unwrap();
    value["policy"] = serde_json::json!({
        "alignment_blocks": 1,
        "headroom_percent": 0,
        "max_bytes": bytes,
        "prefix_blocks": 0,
        "strict_concurrency": true,
        "target_concurrency": 1,
    });
    let rank = &mut value["sizing"]["ranks"][0];
    rank["base_blocks"] = serde_json::json!(65);
    rank["headroom_blocks"] = serde_json::json!(0);
    rank["desired_blocks"] = serde_json::json!(65);
    rank["desired_bytes"] = serde_json::json!(66_560);
    rank["maximum_blocks"] = serde_json::json!(65);
    rank["maximum_bytes"] = serde_json::json!(66_560);
    rank["effective_target_concurrency"] = serde_json::json!(1);
    value["sizing"]["total_desired_bytes"] = serde_json::json!(66_560);
    value["sizing"]["total_maximum_bytes"] = serde_json::json!(66_560);
    value
}

#[test]
fn a_fixed_kv_size_is_rounded_down_to_whole_blocks() {
    let directory = tempfile::tempdir().unwrap();
    let mut invocation = synthetic_planner_invocation(directory.path());
    // 100,000 bytes are 97.66 blocks of 1,024 bytes. No one writing a
    // fixed size knows the block size, so it is never a whole number.
    invocation.policy = ManagedVllmKvCachePolicy::Fixed { bytes: 100_000 };

    // The planner rounds a floor up and a cap down, so the size goes to
    // it as a cap alone (kapsl-engine#331).
    let policy = planner_policy_for_invocation(&invocation.policy, 4, None).unwrap();
    assert_eq!(policy.min_bytes, None);
    assert_eq!(policy.max_bytes, Some(100_000));
    assert!(policy.strict_concurrency);

    let template =
        parse_managed_vllm_planner_output(&fixed_planner_output(100_000).to_string(), &invocation)
            .unwrap();

    // One candidate: the pool is this size or the load is denied.
    assert_eq!(
        template.grant_request.candidates,
        vec![ProvisionalKvCandidate {
            block_count: 97,
            bytes_per_block: 1024,
            effective_target_concurrency: 1,
        }]
    );
    assert_eq!(template.requested_bytes_per_rank, 97 * 1024);
    assert_eq!(template.maximum_bytes_per_rank, 97 * 1024);
    assert_eq!(template.maximum_block_count, 97);
    assert_eq!(template.minimum_bytes_per_rank, 66_560);
    assert_eq!(template.grant_request.maximum_block_count, None);
    assert!(!template.live_resize);
}

#[test]
fn a_fixed_kv_size_that_is_a_whole_number_of_blocks_is_kept() {
    let directory = tempfile::tempdir().unwrap();
    let mut invocation = synthetic_planner_invocation(directory.path());
    invocation.policy = ManagedVllmKvCachePolicy::Fixed { bytes: 128 * 1024 };

    let template = parse_managed_vllm_planner_output(
        &fixed_planner_output(128 * 1024).to_string(),
        &invocation,
    )
    .unwrap();

    assert_eq!(template.grant_request.candidates.len(), 1);
    assert_eq!(template.grant_request.candidates[0].block_count, 128);
    assert_eq!(template.requested_bytes_per_rank, 128 * 1024);
}

#[test]
fn a_fixed_kv_size_below_one_sequence_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let mut invocation = synthetic_planner_invocation(directory.path());
    // 60 blocks, and one sequence needs 65. The connector's planner
    // refuses this itself; an answer that claims otherwise fails the
    // cross-check.
    invocation.policy = ManagedVllmKvCachePolicy::Fixed { bytes: 60 * 1024 };
    assert!(parse_managed_vllm_planner_output(
        &fixed_planner_output(60 * 1024).to_string(),
        &invocation,
    )
    .unwrap_err()
    .contains("byte cap violates its minimum"));

    let value = fixed_planner_output(60 * 1024);
    let geometry: ManagedVllmPlannerGeometry =
        serde_json::from_value(value["geometry"].clone()).unwrap();
    let sizing: ManagedVllmPlannerSizing = serde_json::from_value(value["sizing"].clone()).unwrap();
    let policy: ManagedVllmPlannerPolicy = serde_json::from_value(value["policy"].clone()).unwrap();
    assert!(
        managed_vllm_fixed_grant_candidate(&geometry.ranks[0], &sizing.ranks[0], &policy)
            .unwrap_err()
            .contains("cannot hold one max_model_len sequence")
    );
}

#[test]
fn elastic_planner_fixture_separates_initial_physical_and_virtual_maximum() {
    let directory = tempfile::tempdir().unwrap();
    let mut invocation = synthetic_planner_invocation(directory.path());
    invocation.live_resize = Some(ManagedVllmLiveResizeSettings {
        maximum_concurrency: 8,
        grow_utilization_percent: 80,
        shrink_utilization_percent: 25,
        shrink_idle: Duration::from_secs(60),
    });
    let mut value: serde_json::Value = serde_json::from_str(SYNTHETIC_PLANNER_OUTPUT).unwrap();
    value["geometry"]["identity"]["profile_id"] =
        serde_json::json!(MANAGED_VLLM_ELASTIC_PROFILE_ID);
    value["geometry"]["layout_id"] = serde_json::json!("BLNHC");
    value["policy"]["maximum_concurrency"] = serde_json::json!(8);
    value["sizing"]["ranks"][0]["maximum_blocks"] = serde_json::json!(616);
    value["sizing"]["ranks"][0]["maximum_bytes"] = serde_json::json!(630_784);
    value["sizing"]["total_maximum_bytes"] = serde_json::json!(630_784);
    value["geometry_digest"] =
        serde_json::json!(managed_vllm_geometry_digest(&value["geometry"]).unwrap());

    let mut template = parse_managed_vllm_planner_output(&value.to_string(), &invocation).unwrap();

    assert!(template.live_resize);
    assert_eq!(template.requested_bytes_per_rank, 316_416);
    assert_eq!(template.maximum_bytes_per_rank, 630_784);
    assert_eq!(template.grant_request.maximum_block_count, Some(616));
    align_managed_vllm_elastic_plan(&mut template, 64).unwrap();
    assert_eq!(template.minimum_bytes_per_rank, 128 * 1024);
    assert_eq!(template.requested_bytes_per_rank, 320 * 1024);
    assert_eq!(template.maximum_block_count, 640);
    assert_eq!(template.maximum_bytes_per_rank, 640 * 1024);
    assert_eq!(template.grant_request.maximum_block_count, Some(640));
    assert!(template
        .grant_request
        .candidates
        .iter()
        .all(|candidate| candidate.block_count.is_multiple_of(64)));
}

#[test]
fn planner_output_rejects_digest_identity_arithmetic_and_packed_stride_drift() {
    let directory = tempfile::tempdir().unwrap();
    let invocation = synthetic_planner_invocation(directory.path());
    let baseline: serde_json::Value = serde_json::from_str(SYNTHETIC_PLANNER_OUTPUT).unwrap();

    let mut bad_digest = baseline.clone();
    bad_digest["geometry_digest"] = serde_json::json!(format!("sha256:{}", "0".repeat(64)));
    assert!(
        parse_managed_vllm_planner_output(&bad_digest.to_string(), &invocation)
            .unwrap_err()
            .contains("digest")
    );

    let mut bad_identity = baseline.clone();
    bad_identity["geometry"]["identity"]["backend_version"] = serde_json::json!("other");
    let digest = managed_vllm_geometry_digest(&bad_identity["geometry"]).unwrap();
    bad_identity["geometry_digest"] = serde_json::json!(digest);
    assert!(
        parse_managed_vllm_planner_output(&bad_identity.to_string(), &invocation)
            .unwrap_err()
            .contains("identity")
    );

    let mut bad_arithmetic = baseline.clone();
    bad_arithmetic["sizing"]["ranks"][0]["desired_blocks"] = serde_json::json!(308);
    assert!(
        parse_managed_vllm_planner_output(&bad_arithmetic.to_string(), &invocation)
            .unwrap_err()
            .contains("sizing")
    );

    let mut bad_stride = baseline;
    bad_stride["geometry"]["ranks"][0]["pool_bytes_per_block"] = serde_json::json!(2048);
    bad_stride["geometry"]["total_pool_bytes_per_block"] = serde_json::json!(2048);
    bad_stride["sizing"]["ranks"][0]["bytes_per_block"] = serde_json::json!(2048);
    bad_stride["sizing"]["ranks"][0]["desired_bytes"] = serde_json::json!(632832);
    bad_stride["sizing"]["ranks"][0]["minimum_bytes"] = serde_json::json!(133120);
    bad_stride["sizing"]["ranks"][0]["maximum_bytes"] = serde_json::json!(632832);
    bad_stride["sizing"]["total_desired_bytes"] = serde_json::json!(632832);
    bad_stride["sizing"]["total_maximum_bytes"] = serde_json::json!(632832);
    let digest = managed_vllm_geometry_digest(&bad_stride["geometry"]).unwrap();
    bad_stride["geometry_digest"] = serde_json::json!(digest);
    assert!(
        parse_managed_vllm_planner_output(&bad_stride.to_string(), &invocation)
            .unwrap_err()
            .contains("packed pool")
    );
}

#[test]
fn kv_policy_parses_auto_fixed_and_both_legacy_forms() {
    let auto = settings_from_metadata(
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      target_concurrency: 16
      headroom_percent: 25
      min_bytes: 268435456
      max_bytes: 2147483648
      strict: true
"#,
    )
    .unwrap();
    assert_eq!(
        auto.kv_cache_policy,
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(16),
            headroom_percent: 25,
            min_bytes: Some(268_435_456),
            max_bytes: Some(2_147_483_648),
            strict: true,
        }
    );
    assert!(auto.validate_launch_policy().is_ok());

    let fixed = settings_from_metadata(
        r#"
serving:
  vllm:
    kv_cache:
      mode: fixed
      bytes: 536870912
"#,
    )
    .unwrap();
    assert_eq!(
        fixed.kv_cache_policy,
        ManagedVllmKvCachePolicy::Fixed { bytes: 536_870_912 }
    );
    assert!(fixed.validate_launch_policy().is_ok());

    let explicit_legacy = settings_from_metadata(
        r#"
serving:
  vllm:
    kv_cache:
      mode: legacy_fraction
      gpu_memory_utilization: 0.4
"#,
    )
    .unwrap();
    assert_eq!(explicit_legacy.gpu_memory_utilization, 0.4);
    assert!(!explicit_legacy.legacy_top_level_fraction_authored);
    assert!(explicit_legacy.validate_launch_policy().is_ok());
    assert_eq!(
        explicit_legacy.kv_cache_policy,
        ManagedVllmKvCachePolicy::LegacyFraction {
            gpu_memory_utilization: 0.4,
        }
    );

    let migrated_legacy = settings_from_metadata(
        r#"
serving:
  vllm:
    gpu_memory_utilization: 0.3
"#,
    )
    .unwrap();
    assert_eq!(migrated_legacy.gpu_memory_utilization, 0.3);
    assert!(migrated_legacy.legacy_top_level_fraction_authored);
    assert_eq!(
        migrated_legacy.kv_cache_policy,
        ManagedVllmKvCachePolicy::LegacyFraction {
            gpu_memory_utilization: 0.3,
        }
    );
}

#[test]
fn live_resize_policy_parses_bounded_thresholds_and_requires_auto_mode() {
    let settings = settings_from_metadata(
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      target_concurrency: 4
      live_resize:
        maximum_concurrency: 16
        grow_utilization_percent: 75
        shrink_utilization_percent: 20
        shrink_idle_seconds: 45
"#,
    )
    .unwrap();
    assert_eq!(
        settings.live_resize,
        Some(ManagedVllmLiveResizeSettings {
            maximum_concurrency: 16,
            grow_utilization_percent: 75,
            shrink_utilization_percent: 20,
            shrink_idle: Duration::from_secs(45),
        })
    );
    settings.validate_launch_policy().unwrap();

    let disabled = settings_from_metadata(
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      live_resize:
        enabled: false
"#,
    )
    .unwrap();
    assert!(disabled.live_resize.is_none());

    for metadata in [
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      live_resize: {}
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      target_concurrency: 8
      live_resize:
        maximum_concurrency: 4
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      live_resize:
        maximum_concurrency: 8
        grow_utilization_percent: 25
        shrink_utilization_percent: 25
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      live_resize:
        enabled: false
        maximum_concurrency: 8
"#,
    ] {
        let result = settings_from_metadata(metadata)
            .and_then(|settings| settings.validate_launch_policy().map(|_| settings));
        assert!(
            result.is_err(),
            "live resize metadata should fail: {metadata}"
        );
    }
}

#[test]
fn kv_policy_rejects_cross_mode_and_legacy_conflicts() {
    let conflicts = [
        r#"
serving:
  vllm:
    gpu_memory_utilization: 0.5
    kv_cache:
      mode: auto
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      bytes: 1024
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: fixed
      bytes: 1024
      target_concurrency: 2
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: legacy_fraction
      min_bytes: 1024
"#,
    ];
    for metadata in conflicts {
        assert!(
            settings_from_metadata(metadata)
                .unwrap_err()
                .contains("conflict"),
            "metadata should be rejected as conflicting: {metadata}"
        );
    }
}

#[test]
fn kv_policy_rejects_missing_invalid_and_unknown_modes() {
    let invalid = [
        r#"
serving:
  vllm:
    kv_cache: auto
"#,
        r#"
serving:
  vllm:
    kv_cache: {}
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: elastic
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: fixed
"#,
    ];
    for metadata in invalid {
        assert!(settings_from_metadata(metadata).is_err(), "{metadata}");
    }
}

#[test]
fn kv_policy_validates_numeric_bounds_and_strict_type() {
    let invalid = [
        ("target_concurrency: 0", "target_concurrency"),
        ("headroom_percent: 101", "headroom_percent"),
        ("min_bytes: 0", "min_bytes"),
        ("max_bytes: 0", "max_bytes"),
        ("min_bytes: 20\n      max_bytes: 10", "must not exceed"),
        ("strict: 'yes'", "strict"),
    ];
    for (fields, expected) in invalid {
        let metadata = format!(
            "serving:\n  vllm:\n    kv_cache:\n      mode: auto\n      {}\n",
            fields
        );
        let error = settings_from_metadata(&metadata).unwrap_err();
        assert!(error.contains(expected), "unexpected error: {error}");
    }

    for value in ["0", "-1"] {
        let metadata =
            format!("serving:\n  vllm:\n    kv_cache:\n      mode: fixed\n      bytes: {value}\n");
        assert!(settings_from_metadata(&metadata).is_err());
    }
    for value in ["0.09", "0.91", ".nan"] {
        let metadata = format!(
                "serving:\n  vllm:\n    kv_cache:\n      mode: legacy_fraction\n      gpu_memory_utilization: {value}\n"
            );
        assert!(settings_from_metadata(&metadata).is_err());
    }
}

#[test]
fn checked_kv_sizing_applies_block_headroom_and_byte_alignment() {
    let geometry = ManagedVllmKvCacheGeometry {
        groups: vec![ManagedVllmKvCacheGroupGeometry {
            group_id: "group.0".to_string(),
            block_size_tokens: 16,
            bytes_per_block: 1024,
            block_alignment: 4,
            prefix_retention_blocks: 0,
        }],
        allocation_alignment_bytes: 4096,
        fixed_overhead_bytes: 0,
    };
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 25,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };

    let sizing = size_managed_vllm_kv_cache(&policy, &geometry, 33, 99, usize::MAX).unwrap();

    assert_eq!(sizing.minimum_required_bytes, 4096);
    assert_eq!(sizing.requested_bytes, 8192);
    assert_eq!(sizing.granted_bytes, 8192);
    assert_eq!(sizing.effective_target_concurrency, 2);
    assert_eq!(sizing.groups[0].sequence_blocks, 3);
    assert_eq!(sizing.groups[0].granted_blocks, 8);
}

#[test]
fn checked_kv_sizing_rejects_hybrid_groups_without_the_certified_planner() {
    let geometry = ManagedVllmKvCacheGeometry {
        groups: vec![
            ManagedVllmKvCacheGroupGeometry {
                group_id: "full".to_string(),
                block_size_tokens: 16,
                bytes_per_block: 100,
                block_alignment: 2,
                prefix_retention_blocks: 2,
            },
            ManagedVllmKvCacheGroupGeometry {
                group_id: "sliding".to_string(),
                block_size_tokens: 32,
                bytes_per_block: 200,
                block_alignment: 1,
                prefix_retention_blocks: 1,
            },
        ],
        allocation_alignment_bytes: 256,
        fixed_overhead_bytes: 64,
    };
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 50,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };

    let error = size_managed_vllm_kv_cache(&policy, &geometry, 33, 1, usize::MAX).unwrap_err();
    assert!(error.contains("hybrid geometry requires the certified connector planner"));
}

#[test]
fn checked_kv_sizing_reduces_only_to_whole_sequence_concurrency() {
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(4),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };

    let sizing = size_managed_vllm_kv_cache(&policy, &simple_kv_geometry(), 32, 1, 450).unwrap();

    assert_eq!(sizing.requested_bytes, 800);
    assert_eq!(sizing.granted_bytes, 400);
    assert_eq!(sizing.target_concurrency, 4);
    assert_eq!(sizing.effective_target_concurrency, 2);
    assert!(!sizing.headroom_reduced);
}

#[test]
fn strict_kv_sizing_rejects_any_target_reduction() {
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(4),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: None,
        strict: true,
    };

    let error = size_managed_vllm_kv_cache(&policy, &simple_kv_geometry(), 32, 1, 450).unwrap_err();
    assert!(error.contains("strict"));
}

#[test]
fn strict_kv_sizing_sheds_headroom_before_reducing_concurrency() {
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 100,
        min_bytes: None,
        max_bytes: None,
        strict: true,
    };

    let sizing = size_managed_vllm_kv_cache(&policy, &simple_kv_geometry(), 32, 1, 450).unwrap();

    assert_eq!(sizing.requested_bytes, 800);
    assert_eq!(sizing.granted_bytes, 400);
    assert_eq!(sizing.effective_target_concurrency, 2);
    assert!(sizing.headroom_reduced);
}

#[test]
fn strict_kv_sizing_sheds_optional_prefix_before_reducing_concurrency() {
    let mut geometry = simple_kv_geometry();
    geometry.groups[0].prefix_retention_blocks = 2;
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: Some(400),
        strict: true,
    };

    let sizing = size_managed_vllm_kv_cache(&policy, &geometry, 32, 1, usize::MAX).unwrap();

    assert_eq!(sizing.requested_bytes, 600);
    assert_eq!(sizing.granted_bytes, 400);
    assert_eq!(sizing.effective_target_concurrency, 2);
}

#[test]
fn optional_headroom_is_shed_before_one_sequence_context_capacity() {
    let policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 100,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };

    let sizing = size_managed_vllm_kv_cache(&policy, &simple_kv_geometry(), 32, 1, 250).unwrap();

    assert_eq!(sizing.minimum_required_bytes, 200);
    assert_eq!(sizing.requested_bytes, 800);
    assert_eq!(sizing.granted_bytes, 200);
    assert_eq!(sizing.effective_target_concurrency, 1);
    assert!(sizing.headroom_reduced);
}

#[test]
fn min_floor_is_aligned_and_max_cap_reduces_concurrency() {
    let mut geometry = simple_kv_geometry();
    geometry.groups[0].bytes_per_block = 128;
    geometry.allocation_alignment_bytes = 64;
    let floor_policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(1),
        headroom_percent: 0,
        min_bytes: Some(500),
        max_bytes: None,
        strict: false,
    };
    let floor = size_managed_vllm_kv_cache(&floor_policy, &geometry, 16, 1, usize::MAX).unwrap();
    assert_eq!(floor.minimum_required_bytes, 128);
    assert_eq!(floor.granted_bytes, 512);
    assert_eq!(floor.groups[0].granted_blocks, 4);
    assert_eq!(floor.unassigned_bytes, 0);

    let cap_policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(4),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: Some(450),
        strict: false,
    };
    let capped =
        size_managed_vllm_kv_cache(&cap_policy, &simple_kv_geometry(), 32, 1, usize::MAX).unwrap();
    assert_eq!(capped.granted_bytes, 400);
    assert_eq!(capped.effective_target_concurrency, 2);
}

#[test]
fn min_max_and_available_bytes_cannot_violate_one_sequence_minimum() {
    let cases = [
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(1),
            headroom_percent: 0,
            min_bytes: Some(199),
            max_bytes: None,
            strict: false,
        },
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(1),
            headroom_percent: 0,
            min_bytes: None,
            max_bytes: Some(199),
            strict: false,
        },
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(1),
            headroom_percent: 0,
            min_bytes: Some(300),
            max_bytes: Some(250),
            strict: false,
        },
    ];
    for policy in cases {
        assert!(
            size_managed_vllm_kv_cache(&policy, &simple_kv_geometry(), 32, 1, usize::MAX,).is_err()
        );
    }

    let normal = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(1),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };
    assert!(size_managed_vllm_kv_cache(&normal, &simple_kv_geometry(), 32, 1, 199,).is_err());
}

#[test]
fn fixed_kv_sizing_rounds_down_to_whole_blocks_and_requires_minimum_and_authority_fit() {
    let mut geometry = simple_kv_geometry();
    geometry.groups[0].bytes_per_block = 128;
    geometry.allocation_alignment_bytes = 64;

    let valid = size_managed_vllm_kv_cache(
        &ManagedVllmKvCachePolicy::Fixed { bytes: 512 },
        &geometry,
        16,
        1,
        1024,
    )
    .unwrap();
    assert_eq!(valid.minimum_required_bytes, 128);
    assert_eq!(valid.granted_bytes, 512);

    // 500 bytes hold three whole 128-byte blocks.
    let rounded = size_managed_vllm_kv_cache(
        &ManagedVllmKvCachePolicy::Fixed { bytes: 500 },
        &geometry,
        16,
        1,
        1024,
    )
    .unwrap();
    assert_eq!(rounded.requested_bytes, 500);
    assert_eq!(rounded.granted_bytes, 384);
    assert_eq!(rounded.groups[0].granted_blocks, 3);

    for (bytes, available) in [(64, 1024), (512, 511)] {
        assert!(size_managed_vllm_kv_cache(
            &ManagedVllmKvCachePolicy::Fixed { bytes },
            &geometry,
            16,
            1,
            available,
        )
        .is_err());
    }

    // 100-byte blocks only align to 64 bytes in runs of 16, and 512 bytes
    // hold no whole run.
    let mut incompatible_stride = simple_kv_geometry();
    incompatible_stride.allocation_alignment_bytes = 64;
    assert!(size_managed_vllm_kv_cache(
        &ManagedVllmKvCachePolicy::Fixed { bytes: 512 },
        &incompatible_stride,
        16,
        1,
        1024,
    )
    .unwrap_err()
    .contains("one-sequence minimum"));
}

#[test]
fn checked_kv_sizing_rejects_invalid_geometry_policy_and_overflow() {
    let auto = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(1),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };
    let mut geometry = simple_kv_geometry();
    geometry.groups.push(geometry.groups[0].clone());
    assert!(size_managed_vllm_kv_cache(&auto, &geometry, 16, 1, usize::MAX).is_err());

    let mut geometry = simple_kv_geometry();
    geometry.groups[0].block_alignment = 0;
    assert!(size_managed_vllm_kv_cache(&auto, &geometry, 16, 1, usize::MAX).is_err());

    let overflow = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: Some(2),
        headroom_percent: 0,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };
    assert!(size_managed_vllm_kv_cache(
        &overflow,
        &ManagedVllmKvCacheGeometry {
            groups: vec![ManagedVllmKvCacheGroupGeometry {
                group_id: "overflow".to_string(),
                block_size_tokens: 1,
                bytes_per_block: 1,
                block_alignment: 1,
                prefix_retention_blocks: 0,
            }],
            allocation_alignment_bytes: 1,
            fixed_overhead_bytes: 0,
        },
        usize::MAX,
        1,
        usize::MAX,
    )
    .unwrap_err()
    .contains("overflow"));
    assert!(checked_round_up(usize::MAX, 2, "test").is_err());

    let invalid_policy = ManagedVllmKvCachePolicy::Auto {
        target_concurrency: None,
        headroom_percent: 101,
        min_bytes: None,
        max_bytes: None,
        strict: false,
    };
    assert!(
        size_managed_vllm_kv_cache(&invalid_policy, &simple_kv_geometry(), 16, 0, usize::MAX,)
            .is_err()
    );
    assert!(size_managed_vllm_kv_cache(
        &ManagedVllmKvCachePolicy::LegacyFraction {
            gpu_memory_utilization: 0.5,
        },
        &simple_kv_geometry(),
        16,
        1,
        usize::MAX,
    )
    .is_err());
}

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
fn memory_report_accepts_the_package_primary_model_file() {
    let directory = tempfile::tempdir().unwrap();
    let model_file = directory.path().join("model.safetensors");
    std::fs::write(&model_file, vec![0_u8; 123]).unwrap();

    let from_directory = managed_vllm_memory_report(directory.path(), &[0], 7, 0, false).unwrap();
    let from_model_file = managed_vllm_memory_report(&model_file, &[0], 7, 0, false).unwrap();

    assert_eq!(from_model_file.allocations, from_directory.allocations);
    assert_eq!(from_model_file.allocations[0].bytes, 123);
    assert!(managed_vllm_memory_report(&model_file, &[], 7, 0, false).is_err());
}

#[test]
fn a_kv_grant_below_the_target_concurrency_is_spelled_out() {
    // Model 2 of #324: a target of 16, granted 4,944 tokens of a 4,096
    // max_model_len.
    let notice = reduced_kv_grant_notice("coder15", 16, 1, 141_754_368, 2_255_683_584);
    assert!(notice.contains("`coder15`"));
    assert!(notice.contains("room for 1 of its target 16 concurrent"));
    assert!(notice.contains("141754368 bytes of KV cache"));
    assert!(notice.contains("asked for 2255683584 bytes"));
    assert!(notice.contains("kv_cache.strict"));
}

#[test]
fn every_vllm_process_is_charged_its_own_overhead_on_its_device() {
    const MIB: usize = 1024 * 1024;
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("model.safetensors"), vec![0_u8; 64]).unwrap();
    let process_charges = |report: &MemoryReport| {
        report
            .allocations
            .iter()
            .filter(|allocation| allocation.allocation_id.contains(":process:"))
            .map(|allocation| {
                (
                    allocation.domain.clone(),
                    allocation.class,
                    allocation.bytes,
                )
            })
            .collect::<Vec<_>>()
    };

    // Two tensor-parallel ranks are two processes.
    let report = managed_vllm_memory_report_with_overhead(
        directory.path(),
        &[0, 1],
        7,
        0,
        false,
        PROCESS_OVERHEAD_BYTES,
    )
    .unwrap();
    assert_eq!(
        process_charges(&report),
        vec![
            (
                MemoryDomain::Cuda { device_id: 0 },
                MemoryAllocationClass::ModelSession,
                768 * MIB
            ),
            (
                MemoryDomain::Cuda { device_id: 1 },
                MemoryAllocationClass::ModelSession,
                768 * MIB
            ),
        ]
    );
    // Above the 0.68 GiB measured for the 0.5B and 1.5B models of #324.
    assert!(PROCESS_OVERHEAD_BYTES > 697 * MIB);

    // The 1.5B model of #324: its request was weights, an eighth of them
    // as workspace, and 28 layers of CUDA graphs. The process then used
    // 0.66 GiB more than that.
    let qwen15 = tempfile::tempdir().unwrap();
    let weights = std::fs::File::create(qwen15.path().join("model.safetensors")).unwrap();
    weights.set_len(3_087_467_144).unwrap();
    std::fs::write(
        qwen15.path().join("config.json"),
        r#"{"model_type": "qwen2", "num_hidden_layers": 28}"#,
    )
    .unwrap();
    let total = |report: &MemoryReport| {
        report
            .allocations
            .iter()
            .map(|allocation| allocation.bytes)
            .sum::<usize>()
    };
    let before =
        managed_vllm_memory_report_with_overhead(qwen15.path(), &[0], 2, 0, true, 0).unwrap();
    assert_eq!(total(&before), 4_178_043_609);
    assert!(process_charges(&before).is_empty());
    let after = managed_vllm_memory_report_with_overhead(
        qwen15.path(),
        &[0],
        2,
        0,
        true,
        PROCESS_OVERHEAD_BYTES,
    )
    .unwrap();
    assert_eq!(total(&after), 4_178_043_609 + 768 * MIB);
}

#[test]
fn the_process_overhead_charge_can_be_set_by_the_operator() {
    const MIB: usize = 1024 * 1024;
    assert_eq!(
        managed_vllm_process_overhead_bytes(None).unwrap(),
        PROCESS_OVERHEAD_BYTES
    );
    assert_eq!(
        managed_vllm_process_overhead_bytes(Some("  ")).unwrap(),
        PROCESS_OVERHEAD_BYTES
    );
    assert_eq!(
        managed_vllm_process_overhead_bytes(Some("1g")).unwrap(),
        1024 * MIB
    );
    assert_eq!(
        managed_vllm_process_overhead_bytes(Some("536870912")).unwrap(),
        512 * MIB
    );
    assert_eq!(managed_vllm_process_overhead_bytes(Some("0")).unwrap(), 0);
    let error = managed_vllm_process_overhead_bytes(Some("lots")).unwrap_err();
    assert!(error.contains("KAPSL_VLLM_PROCESS_OVERHEAD_BYTES"));
}

#[test]
fn compiled_launch_charges_cuda_graph_memory_on_every_device() {
    const MIB: usize = 1024 * 1024;
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("model.safetensors"), vec![0_u8; 64]).unwrap();
    std::fs::write(
        directory.path().join("config.json"),
        r#"{"model_type": "qwen2", "num_hidden_layers": 28}"#,
    )
    .unwrap();

    let eager = managed_vllm_memory_report(directory.path(), &[0, 1], 7, 0, false).unwrap();
    assert!(eager
        .allocations
        .iter()
        .all(|allocation| !allocation.allocation_id.contains("cuda-graphs")));

    let compiled = managed_vllm_memory_report(directory.path(), &[0, 1], 7, 0, true).unwrap();
    let graphs = compiled
        .allocations
        .iter()
        .filter(|allocation| allocation.allocation_id.contains("cuda-graphs"))
        .collect::<Vec<_>>();
    assert_eq!(graphs.len(), 2);
    for (allocation, device_id) in graphs.iter().zip([0, 1]) {
        assert_eq!(allocation.domain, MemoryDomain::Cuda { device_id });
        assert_eq!(allocation.class, MemoryAllocationClass::ModelSession);
        // 28 layers at 24 MiB, above the 512 MiB floor and above the
        // 0.48 GiB pinned vLLM captured for 28-layer Qwen2.5 1.5B.
        assert_eq!(allocation.bytes, 672 * MIB);
        assert!(allocation.bytes > 492 * MIB);
    }
    assert_eq!(compiled.allocations.len(), eager.allocations.len() + 2);
}

#[test]
fn cuda_graph_charge_follows_decoder_depth() {
    const MIB: usize = 1024 * 1024;
    let directory = tempfile::tempdir().unwrap();
    let charge = |config: &str| {
        std::fs::write(directory.path().join("config.json"), config).unwrap();
        managed_vllm_cuda_graph_bytes(directory.path())
    };

    // Shallow models get the floor; 24-layer Qwen2.5 0.5B captured 0.40 GiB.
    assert_eq!(charge(r#"{"num_hidden_layers": 24}"#), 576 * MIB);
    assert_eq!(charge(r#"{"num_hidden_layers": 4}"#), 512 * MIB);
    assert_eq!(charge(r#"{"num_hidden_layers": 80}"#), 1920 * MIB);
    assert_eq!(charge(r#"{"n_layer": 32}"#), 768 * MIB);
    // A multimodal config keeps the decoder depth in its text config.
    assert_eq!(
        charge(r#"{"vision_config": {"depth": 32}, "text_config": {"num_hidden_layers": 36}}"#),
        864 * MIB
    );
    assert_eq!(charge(r#"{"hidden_size": 1536}"#), 2048 * MIB);
    assert_eq!(charge(r#"{"num_hidden_layers": 0}"#), 2048 * MIB);
    assert_eq!(charge("not json"), 2048 * MIB);
    std::fs::remove_file(directory.path().join("config.json")).unwrap();
    assert_eq!(managed_vllm_cuda_graph_bytes(directory.path()), 2048 * MIB);
}

#[test]
fn logged_cuda_graph_bytes_takes_the_largest_worker_figure() {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let log = "\
(EngineCore pid=1) INFO 11-27 02:08:11 [gpu_worker.py:512] Initial free memory 23.01 GiB
(Worker_TP0 pid=2) INFO 11-27 02:08:17 [model_runner.py:895] Graph capturing finished in 5 secs, took 0.48 GiB
(Worker_TP1 pid=3) INFO 11-27 02:08:17 [model_runner.py:895] Graph capturing finished in 5 secs, took 0.52 GiB\x1b[0m
(Worker_TP1 pid=3) INFO Graph capturing finished in 5 secs, took -0.10 GiB
(Worker_TP1 pid=3) INFO Graph capturing finished in 5 secs, took 9.0 MiB
";
    assert_eq!(
        logged_cuda_graph_bytes(log),
        Some((0.52 * GIB).round() as usize)
    );
    assert_eq!(logged_cuda_graph_bytes("no capture here\n"), None);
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

#[test]
fn enforce_eager_parses_as_an_optional_boolean() {
    let settings = |vllm: &str| {
        settings_from_metadata(&format!(
            "
serving:
  vllm:
    {vllm}
"
        ))
    };

    assert!(!settings("max_model_len: 1024").unwrap().enforce_eager);
    assert!(settings("enforce_eager: true").unwrap().enforce_eager);
    assert!(!settings("enforce_eager: false").unwrap().enforce_eager);
    assert!(settings("enforce_eager: 0")
        .unwrap_err()
        .contains("enforce_eager must be a boolean"));
}

#[test]
fn compiled_launches_get_the_longer_default_startup_timeout() {
    let settings = |vllm: &str| {
        settings_from_metadata(&format!(
            "
serving:
  vllm:
    {vllm}
"
        ))
        .unwrap()
    };

    assert_eq!(
        settings("max_model_len: 1024").startup_timeout,
        DEFAULT_COMPILED_STARTUP_TIMEOUT
    );
    assert_eq!(
        settings("enforce_eager: true").startup_timeout,
        DEFAULT_STARTUP_TIMEOUT
    );
    assert_eq!(
        settings("enforce_eager: false").startup_timeout,
        DEFAULT_COMPILED_STARTUP_TIMEOUT
    );
    // An authored timeout wins in either mode, whatever the key order.
    assert_eq!(
        settings("startup_timeout_seconds: 120\n    enforce_eager: true").startup_timeout,
        Duration::from_secs(120)
    );
    assert_eq!(
        settings("enforce_eager: false\n    startup_timeout_seconds: 90").startup_timeout,
        Duration::from_secs(90)
    );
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

fn certified_environment_report() -> serde_json::Value {
    serde_json::json!({
        "python": MANAGED_VLLM_PYTHON_VERSION,
        "torch": MANAGED_VLLM_TORCH_VERSION,
        "torchvision": MANAGED_VLLM_TORCHVISION_VERSION,
        "torchaudio": MANAGED_VLLM_TORCHAUDIO_VERSION,
        "vllm": MANAGED_VLLM_BACKEND_VERSION,
        "connector_distribution": MANAGED_VLLM_ADAPTER_VERSION,
        "connector": MANAGED_VLLM_ADAPTER_VERSION,
        "profile": MANAGED_VLLM_PROFILE_ID,
        "elastic_profile": MANAGED_VLLM_ELASTIC_PROFILE_ID,
        "kv_abi_major": MANAGED_VLLM_KV_ABI_MAJOR,
        "kv_abi_minor": MANAGED_VLLM_KV_ABI_MINOR,
        "cuda_runtime": MANAGED_VLLM_CUDA_RUNTIME_VERSION,
        "cuda_available": true,
        "planner_schema_version": 1,
        "planner_schema_const": 1,
        "exact_cache_memory_flag": true,
        "exact_cache_memory_guard_compatible": true,
        "no_async_scheduling_flag": true,
        "live_resize_async_scheduling": true,
        "live_resize_drains_tail": true,
    })
}

#[test]
fn environment_probe_reports_what_the_connector_declares() {
    let mut report = certified_environment_report();
    assert_eq!(
        parse_certified_vllm_environment(&report.to_string()).unwrap(),
        ManagedVllmConnectorCapabilities {
            live_resize_async_scheduling: true,
            live_resize_drains_tail: true,
        }
    );

    // A connector without the declarations is certified all the same,
    // keeps the synchronous launch and is shrunk only while idle.
    report["live_resize_async_scheduling"] = serde_json::json!(false);
    report["live_resize_drains_tail"] = serde_json::json!(false);
    assert_eq!(
        parse_certified_vllm_environment(&report.to_string()).unwrap(),
        ManagedVllmConnectorCapabilities::default()
    );
}

#[test]
fn environment_probe_rejects_a_missing_or_malformed_declaration() {
    let mut report = certified_environment_report();
    report["live_resize_async_scheduling"] = serde_json::json!("true");
    assert!(parse_certified_vllm_environment(&report.to_string())
        .unwrap_err()
        .contains("live-resize scheduling capability"));

    report
        .as_object_mut()
        .unwrap()
        .remove("live_resize_async_scheduling");
    assert!(parse_certified_vllm_environment(&report.to_string())
        .unwrap_err()
        .contains("live-resize scheduling capability"));

    let mut report = certified_environment_report();
    report["live_resize_drains_tail"] = serde_json::json!(1);
    assert!(parse_certified_vllm_environment(&report.to_string())
        .unwrap_err()
        .contains("tail-drain capability"));
    report
        .as_object_mut()
        .unwrap()
        .remove("live_resize_drains_tail");
    assert!(parse_certified_vllm_environment(&report.to_string())
        .unwrap_err()
        .contains("tail-drain capability"));
}

#[test]
fn environment_probe_still_pins_the_connector_version_exactly() {
    // The declaration does not replace the pin: the previous connector
    // is refused even though it would be launched synchronously.
    let mut report = certified_environment_report();
    report["connector"] = serde_json::json!("0.7.1");
    report["connector_distribution"] = serde_json::json!("0.7.1");
    report["live_resize_async_scheduling"] = serde_json::json!(false);
    report["live_resize_drains_tail"] = serde_json::json!(false);

    assert!(parse_certified_vllm_environment(&report.to_string())
        .unwrap_err()
        .contains("binary environment mismatch"));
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

#[test]
fn zero_request_timeout_uses_the_default_instead_of_disabling_dispatch() {
    let input = BinaryTensorPacket::new(vec![1], TensorDtype::Uint8, vec![1]).unwrap();
    let request = InferenceRequest::new(input).with_metadata(kapsl_engine_api::RequestMetadata {
        timeout_ms: Some(0),
        ..Default::default()
    });

    let timeouts = managed_vllm_request_timeouts(&request);

    assert_eq!(timeouts.total, DEFAULT_REQUEST_TIMEOUT);
    assert_eq!(timeouts.headers, BRIDGE_HEADER_TIMEOUT);
    assert_eq!(timeouts.idle_body, BRIDGE_IDLE_BODY_TIMEOUT);
}

#[test]
fn wire_timeout_uses_internal_metadata_and_zero_retains_default() {
    let mut request = OpenAiWireRequest::new(
        kapsl_engine_api::OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        b"{}".to_vec(),
    );
    request.metadata = Some(kapsl_engine_api::OpenAiWireMetadata {
        timeout_ms: Some(1250),
        ..Default::default()
    });
    let timeouts = managed_vllm_wire_request_timeouts(&request);
    assert_eq!(timeouts.total, Duration::from_millis(1250));
    assert_eq!(timeouts.headers, Duration::from_millis(1250));
    assert_eq!(timeouts.idle_body, Duration::from_millis(1250));

    request.metadata.as_mut().unwrap().timeout_ms = Some(0);
    assert_eq!(
        managed_vllm_wire_request_timeouts(&request).total,
        DEFAULT_REQUEST_TIMEOUT
    );
}

#[test]
fn wire_response_head_forwards_only_allowlisted_headers() {
    let mut headers = hyper::HeaderMap::new();
    headers.insert(
        hyper::header::CONTENT_TYPE,
        "application/json".parse().unwrap(),
    );
    headers.insert(hyper::header::CACHE_CONTROL, "no-store".parse().unwrap());
    headers.insert("x-request-id", "request-7".parse().unwrap());
    headers.insert("retry-after", "2".parse().unwrap());
    headers.insert("openai-processing-ms", "3.5".parse().unwrap());
    headers.insert("authorization", "secret".parse().unwrap());
    headers.insert("set-cookie", "private=true".parse().unwrap());

    let head = managed_vllm_wire_response_head(hyper::StatusCode::TOO_MANY_REQUESTS, &headers)
        .expect("allowlisted response head");
    assert_eq!(head.status, 429);
    assert_eq!(head.headers.len(), 5);
    assert!(head
        .headers
        .iter()
        .all(|header| header.value != b"secret" && header.value != b"private=true"));
    assert!(head.headers.iter().any(|header| {
        header.name == OpenAiWireHeaderName::RequestId && header.value == b"request-7"
    }));
}

#[test]
fn stale_health_revision_cannot_restore_routability_or_revive_stopped_process() {
    let process = test_managed_process();
    assert!(!process.mark_routable(0, 0, 0), "Planned is not routable");

    process.generation.store(1, Ordering::Release);
    process
        .readiness
        .store(ManagedVllmReplicaState::Starting as u8, Ordering::Release);
    process.readiness_epoch.fetch_add(1, Ordering::AcqRel);
    let stale_probe = process.readiness_snapshot();

    process.mark_suspect();
    assert!(!process.mark_routable(stale_probe.0, stale_probe.1, stale_probe.2));
    let fresh_probe = process.readiness_snapshot();
    assert!(process.mark_routable(fresh_probe.0, fresh_probe.1, fresh_probe.2));
    assert_eq!(process.state(), ManagedVllmReplicaState::Routable);

    let pre_shutdown_probe = process.readiness_snapshot();
    assert!(process.terminate());
    process.mark_suspect();
    assert_eq!(process.state(), ManagedVllmReplicaState::Stopped);
    assert!(!process.mark_routable(
        pre_shutdown_probe.0,
        pre_shutdown_probe.1,
        pre_shutdown_probe.2
    ));
}

#[test]
fn kv_detach_fence_invalidates_routable_and_stale_health_but_not_stopped() {
    let process = test_managed_process();
    process.generation.store(1, Ordering::Release);
    process
        .readiness
        .store(ManagedVllmReplicaState::Starting as u8, Ordering::Release);
    process.readiness_epoch.fetch_add(1, Ordering::AcqRel);

    let initial_probe = process.readiness_snapshot();
    assert!(process.mark_routable(initial_probe.0, initial_probe.1, initial_probe.2));
    let stale_health = process.readiness_snapshot();
    process.kv_readiness_fence.advance();

    assert!(process.ensure_routable().is_err());
    assert_eq!(process.state(), ManagedVllmReplicaState::Suspect);
    assert!(!process.mark_routable(stale_health.0, stale_health.1, stale_health.2));

    let reactivated_probe = process.readiness_snapshot();
    assert!(process.mark_routable(
        reactivated_probe.0,
        reactivated_probe.1,
        reactivated_probe.2
    ));
    assert_eq!(process.state(), ManagedVllmReplicaState::Routable);
    assert_eq!(
        process.published_kv_readiness_epoch.load(Ordering::Acquire),
        process.kv_readiness_fence.snapshot()
    );

    let stopped_probe = process.readiness_snapshot();
    assert!(process.terminate());
    process.kv_readiness_fence.advance();
    assert_eq!(process.state(), ManagedVllmReplicaState::Stopped);
    assert!(!process.mark_routable(stopped_probe.0, stopped_probe.1, stopped_probe.2));
    assert_eq!(process.state(), ManagedVllmReplicaState::Stopped);
}

#[test]
fn oversized_response_is_not_treated_as_process_transport_failure() {
    assert!(!bridge_error_is_transport_failure(
        &ManagedVllmBridgeError::ResponseBodyExceeded { limit: 1 }
    ));
}

#[test]
fn request_deadlines_do_not_evict_an_otherwise_healthy_replica() {
    for error in [
        ManagedVllmBridgeError::HeaderTimeout,
        ManagedVllmBridgeError::IdleBodyTimeout,
        ManagedVllmBridgeError::TotalTimeout,
    ] {
        assert!(!bridge_error_is_transport_failure(&error));
    }
    assert!(bridge_error_is_transport_failure(
        &ManagedVllmBridgeError::Request("connection reset".to_string())
    ));
    assert!(bridge_error_is_transport_failure(
        &ManagedVllmBridgeError::Body("connection reset".to_string())
    ));
}

#[tokio::test]
async fn translated_stream_fails_if_upstream_eof_arrives_before_done() {
    let upstream: ManagedVllmSseStream = Box::pin(stream::iter(vec![Ok(
        br#"{"choices":[{"delta":{"content":"hello"}}]}"#.to_vec(),
    )]));
    let errors = Arc::new(AtomicU64::new(0));
    let generated_tokens = Arc::new(AtomicU64::new(0));
    let output = translate_managed_vllm_stream(
        upstream,
        test_managed_process(),
        errors.clone(),
        generated_tokens,
        true,
    )
    .collect::<Vec<_>>()
    .await;

    assert_eq!(output.len(), 2);
    assert_eq!(output[0].as_ref().unwrap().data, b"hello");
    assert!(output[1]
        .as_ref()
        .unwrap_err()
        .to_string()
        .contains("before the terminal [DONE]"));
    assert_eq!(errors.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn translated_stream_accepts_done_and_surfaces_upstream_error_events() {
    let successful: ManagedVllmSseStream = Box::pin(stream::iter(vec![
        Ok(br#"{"choices":[{"delta":{"content":"ok"}}]}"#.to_vec()),
        Ok(b"[DONE]".to_vec()),
    ]));
    let successful_errors = Arc::new(AtomicU64::new(0));
    let output = translate_managed_vllm_stream(
        successful,
        test_managed_process(),
        successful_errors.clone(),
        Arc::new(AtomicU64::new(0)),
        true,
    )
    .collect::<Vec<_>>()
    .await;
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].as_ref().unwrap().data, b"ok");
    assert_eq!(successful_errors.load(Ordering::Relaxed), 0);

    let failed: ManagedVllmSseStream = Box::pin(stream::iter(vec![Ok(
        br#"{"error":{"message":"engine failed"}}"#.to_vec(),
    )]));
    let failed_errors = Arc::new(AtomicU64::new(0));
    let output = translate_managed_vllm_stream(
        failed,
        test_managed_process(),
        failed_errors.clone(),
        Arc::new(AtomicU64::new(0)),
        true,
    )
    .collect::<Vec<_>>()
    .await;
    assert_eq!(output.len(), 1);
    assert!(output[0]
        .as_ref()
        .unwrap_err()
        .to_string()
        .contains("engine failed"));
    assert_eq!(failed_errors.load(Ordering::Relaxed), 1);
}

#[test]
fn chat_envelope_uses_the_internal_marker() {
    let messages = vec![crate::transport::http::openai::types::ChatMessage {
        role: "user".to_string(),
        content: serde_json::json!("hello"),
    }];
    let encoded = managed_vllm_chat_input(&messages, &["stop".to_string()]).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(value[MANAGED_VLLM_CHAT_MARKER], true);
    assert_eq!(value["messages"][0]["role"], "user");
    assert_eq!(value["stop"][0], "stop");
}

/// The end of a real planner log (RTX 3090, 2026-11-28): a training job
/// held 21.8 GiB when an idle reload started the planner.
const PLANNER_OOM_LOG: &str = concat!(
        "[W1128 10:41:07.000000000 CUDACachingAllocator.cpp:1270] memory allocation failed with OOM on device 0\n",
        r#"{"error": {"kind": "runtime_geometry_unavailable", "message": "certified runtime geometry provider failed: CUDA out of memory. Tried to allocate 260.00 MiB. GPU 0 has a total capacity of 23.56 GiB of which 176.44 MiB is free. Process 27165 has 256.00 MiB memory in use. Process 27985 has 21.83 GiB memory in use."}, "schema_version": 1, "status": "error", "supported": false}"#,
        "\n[rank0]:[W1128 10:41:08.000000000 ProcessGroupNCCL.cpp:1479] process group destroyed at exit\n",
    );

const PLANNER_LOG_PATH: &str = "/tmp/kapsl-vllm-1/model-0-replica-0/kv-planner.log";

fn planner_failure(log: &str) -> Option<ManagedVllmPlannerFailure> {
    ManagedVllmPlannerFailure::from_log("exit status: 2", Path::new(PLANNER_LOG_PATH), log)
}

fn planner_document(kind: &str, message: &str) -> String {
    serde_json::json!({
        "error": {"kind": kind, "message": message},
        "schema_version": MANAGED_VLLM_PLANNER_SCHEMA_VERSION,
        "status": "error",
        "supported": false,
    })
    .to_string()
}

#[test]
fn a_planner_out_of_memory_report_is_device_memory_unavailable() {
    let failure = planner_failure(PLANNER_OOM_LOG).expect("the planner's error document");
    assert!(failure.device_memory_unavailable());
    let message = failure.to_string();
    assert!(
            message.starts_with(
                "managed vLLM geometry planner exited with exit status: 2: certified runtime geometry provider failed: CUDA out of memory."
            ),
            "{message}"
        );
    assert!(
        message.ends_with(&format!(
            "(planner error runtime_geometry_unavailable; log: {PLANNER_LOG_PATH})"
        )),
        "{message}"
    );

    // The CUDA runtime's own allocation error counts too.
    let cuda_error = planner_document(
        "runtime_geometry_unavailable",
        "certified runtime geometry provider failed: CUDA error: out of memory",
    );
    assert!(planner_failure(&cuda_error)
        .expect("document")
        .device_memory_unavailable());

    // The load transaction keeps the failure as a source, so the whole
    // load error is recognisable and reads the same as before.
    let load_error = managed_vllm_planner_load_error_for_tests(
            "runtime_geometry_unavailable",
            "certified runtime geometry provider failed: CUDA out of memory. Tried to allocate 260.00 MiB.",
        );
    assert!(is_managed_vllm_device_memory_unavailable(
        load_error.as_ref()
    ));
    assert!(load_error.to_string().starts_with(
            "Failed to load model 7 on device 0: Backend error: managed vLLM geometry planner exited with exit status: 2: certified runtime geometry provider failed: CUDA out of memory."
        ));
}

#[test]
fn other_planner_failures_are_not_device_memory_unavailable() {
    // Planning rejections fail the same way on every retry, even when
    // their message talks about memory.
    let rejected = planner_failure(&planner_document(
        "planning_failed",
        "--max-bytes is below the one-sequence minimum; CUDA out of memory would follow",
    ))
    .expect("document");
    assert!(!rejected.device_memory_unavailable());
    assert!(rejected
        .to_string()
        .contains("(planner error planning_failed; log: "));
    assert!(!is_managed_vllm_device_memory_unavailable(
        managed_vllm_planner_load_error_for_tests(
            "planning_failed",
            "--max-model-len must be positive"
        )
        .as_ref()
    ));

    // Geometry that is unavailable for any reason but CUDA memory.
    for message in [
        "pinned vLLM is not installed; certified runtime geometry is unavailable",
        "model must be an existing Hugging Face directory: /models/missing",
        "certified runtime geometry provider failed: NCCL error: unhandled system error",
    ] {
        let failure = planner_failure(&planner_document("runtime_geometry_unavailable", message))
            .expect("document");
        assert!(!failure.device_memory_unavailable(), "{message}");
    }

    // No usable document: the failure stays an unstructured exit.
    let oom_document = planner_document(
        "runtime_geometry_unavailable",
        "certified runtime geometry provider failed: CUDA out of memory.",
    );
    for log in [
        String::new(),
        "Traceback (most recent call last):\ntorch.OutOfMemoryError: CUDA out of memory.\n"
            .to_string(),
        oom_document[..oom_document.len() - 10].to_string(),
        oom_document.replace("\"status\":\"error\"", "\"status\":\"planned\""),
        oom_document.replace("\"supported\":false", "\"supported\":true"),
        oom_document.replace("\"schema_version\":1", "\"schema_version\":2"),
        oom_document.replace("runtime_geometry_unavailable", "out_of_memory"),
        planner_document("runtime_geometry_unavailable", "  "),
    ] {
        assert!(planner_failure(&log).is_none(), "{log}");
    }

    let plain: DynError = "Failed to load model 7 on device 0: Backend error: managed vLLM geometry planner exited with exit status: 2; log: /tmp/kv-planner.log".into();
    assert!(!is_managed_vllm_device_memory_unavailable(plain.as_ref()));
}

#[test]
fn only_the_current_planner_run_is_read_from_its_log() {
    let directory = tempfile::tempdir().unwrap();
    let log_path = directory.path().join("kv-planner.log");
    std::fs::write(&log_path, PLANNER_OOM_LOG).unwrap();
    let run_start = std::fs::metadata(&log_path).unwrap().len();

    // An earlier run's out-of-memory report does not describe this run.
    let tail = managed_vllm_planner_log_tail(&log_path, run_start).unwrap();
    assert!(ManagedVllmPlannerFailure::from_log("exit status: 1", &log_path, &tail).is_none());

    let mut log = std::fs::OpenOptions::new()
        .append(true)
        .open(&log_path)
        .unwrap();
    use std::io::Write as _;
    writeln!(
        log,
        "{}",
        planner_document("planning_failed", "--max-model-len must be positive")
    )
    .unwrap();
    let tail = managed_vllm_planner_log_tail(&log_path, run_start).unwrap();
    let failure = ManagedVllmPlannerFailure::from_log("exit status: 2", &log_path, &tail)
        .expect("this run's document");
    assert!(!failure.device_memory_unavailable());

    // A long explanation is cut in the message but still classified.
    let long = format!(
        "certified runtime geometry provider failed: CUDA out of memory. {}",
        "é".repeat(4 * MANAGED_VLLM_PLANNER_ERROR_MESSAGE_CHARS)
    );
    let failure = planner_failure(&planner_document("runtime_geometry_unavailable", &long))
        .expect("document");
    assert!(failure.device_memory_unavailable());
    assert!(failure.to_string().contains("é… (planner error"));
    assert!(failure.to_string().chars().count() < 2 * MANAGED_VLLM_PLANNER_ERROR_MESSAGE_CHARS);
}
