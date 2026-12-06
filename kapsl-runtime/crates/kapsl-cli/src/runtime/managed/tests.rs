use crate::runtime::managed::{
    ManagedVllmConnectorCapabilities, ManagedVllmKvCachePolicy, ManagedVllmLaunchSpec,
    ManagedVllmMemoryArgument, ManagedVllmPlannerInvocation, ManagedVllmProcess,
    ManagedVllmProcessSpec, ManagedVllmSettings,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

mod environment;
mod kv_cache;
mod kv_pool;
mod launch;
mod memory_report;
mod planner;
mod process;
mod settings;
mod wire;

// Frozen output emitted by kapsl_vllm_connector.planning 0.7.3. Keeping
// one exact cross-language fixture catches JSON/digest/arithmetic drift
// before the executor-backed planner is exercised on a GPU host.
const SYNTHETIC_PLANNER_OUTPUT: &str = r#"{"geometry":{"attention_backend":"FLASH_ATTN","identity":{"adapter_id":"kapsl-vllm-connector","adapter_version":"0.7.3","backend_version":"0.26.1rc1.dev1130+g2ec6f0d71","layout_version":1,"profile_id":"vllm-v1-packed-cuda-ipc/flash-attn"},"layout_id":"vllm-v1-packed","max_model_len":1024,"model_fingerprint":"sha256:model","ranks":[{"cache_groups":[{"block_size_tokens":16,"bytes_per_group_block":1024,"element_type":{"bits":16,"bytes":2,"name":"float16"},"group_id":"vllm.group.0","key_head_dim":4,"kv_heads":4,"layers":["layer.0"],"policy":{"kind":"full_attention"},"required_blocks_per_sequence":64,"value_head_dim":4}],"device_id":0,"fixed_overhead_blocks":1,"pool_bytes_per_block":1024,"rank":0,"required_blocks_per_sequence":64}],"tensor_parallel_size":1,"total_pool_bytes_per_block":1024},"geometry_digest":"sha256:b5b06c1a25d7615f047dc73d2701954924e6f1072a8cd9c8aa77bc93922326c2","policy":{"alignment_blocks":1,"headroom_percent":20,"prefix_blocks":0,"strict_concurrency":false,"target_concurrency":4},"schema_version":1,"sizing":{"ranks":[{"base_blocks":257,"bytes_per_block":1024,"concurrency_reduced":false,"desired_blocks":309,"desired_bytes":316416,"device_id":0,"effective_target_concurrency":4,"headroom_blocks":52,"maximum_blocks":309,"maximum_bytes":316416,"minimum_blocks":65,"minimum_bytes":66560,"rank":0,"sequence_blocks":64}],"total_desired_bytes":316416,"total_maximum_bytes":316416},"status":"planned","supported":true}"#;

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
