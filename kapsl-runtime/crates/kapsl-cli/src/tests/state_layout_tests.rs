use crate::app::cli::{Args, PerformanceProfile};
use kapsl_engine_core::runtime::config::resolve_runtime_state_layout;
use kapsl_engine_core::runtime::env::DEFAULT_AUTH_STORE_FILENAME;
use std::path::PathBuf;

#[test]
fn test_state_dir_namespaces_runtime_state_paths() {
    let state_dir = PathBuf::from("state");
    let args = Args {
        input: vec![],
        model: vec![],
        offline: false,
        transport: "socket".to_string(),
        socket: "dummy.sock".to_string(),
        kv_control_socket: None,
        kv_control_lease_ttl_ms: 30_000,
        kv_shared_pool_profile: Vec::new(),
        bind: "127.0.0.1".to_string(),
        port: 9096,
        batch_size: 4,
        scheduler_queue_size: 256,
        scheduler_max_micro_batch: 4,
        scheduler_queue_delay_ms: 2,
        performance_profile: PerformanceProfile::Standard,
        metrics_port: 9095,
        #[cfg(feature = "grpc-server")]
        grpc_port: None,
        #[cfg(feature = "grpc-server")]
        grpc_bind: "127.0.0.1".parse().unwrap(),
        #[cfg(feature = "grpc-server")]
        grpc_max_message_bytes: 16 * 1024 * 1024,
        http_bind: "127.0.0.1".to_string(),
        #[cfg(feature = "mcp-server")]
        mcp_port: None,
        state_dir: Some(state_dir.clone()),
        topology: "data-parallel".to_string(),
        tp_degree: 1,
        serving_backend: None,
        placement: None,
        pack_setting: Vec::new(),
        idle_unload_seconds: None,
        idle_unload_model: Vec::new(),
        idle_reload: false,
        fail_fast: false,
        reclaim_idle_floor_seconds: None,
        preempt_grace_seconds: None,
        reclaim_pressure_idle_seconds: None,
        reclaim_on_pressure: false,
        worker: false,
        worker_model_id: None,
        onnx_memory_pattern: None,
        onnx_disable_cpu_mem_arena: None,
        onnx_session_buckets: None,
        onnx_bucket_dim_granularity: None,
        onnx_bucket_max_dims: None,
        onnx_peak_concurrency_hint: None,
        onnx_intra_op_threads: None,
        onnx_model_tuning: Vec::new(),
        shm_size_mb: None,
        kv_compression_bits: Some(3_u8),
    };

    let layout = resolve_runtime_state_layout(args.state_dir.as_deref());
    assert_eq!(layout.rag_root, state_dir.join("rag-data"));
    assert_eq!(layout.extensions_root, state_dir.join("extensions"));
    assert_eq!(
        layout.extensions_config_root,
        state_dir.join("extensions-config")
    );
    assert_eq!(
        layout.auth_store_path,
        state_dir.join(DEFAULT_AUTH_STORE_FILENAME)
    );
}
