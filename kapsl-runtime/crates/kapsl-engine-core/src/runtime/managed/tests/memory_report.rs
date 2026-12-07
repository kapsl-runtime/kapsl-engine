//! What a replica reports to the memory authority: the KV grant, the
//! process overhead and the CUDA graph charge.

use crate::runtime::managed::{
    logged_cuda_graph_bytes, managed_vllm_cuda_graph_bytes, managed_vllm_memory_report,
    managed_vllm_memory_report_with_overhead, managed_vllm_process_overhead_bytes,
    reduced_kv_grant_notice, PROCESS_OVERHEAD_BYTES,
};
use kapsl_engine_api::{MemoryAllocationClass, MemoryDomain, MemoryReport};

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
