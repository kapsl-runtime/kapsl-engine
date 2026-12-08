//! The planner's answer: the frozen connector fixtures, fixed KV sizes,
//! what is rejected, and how the planner's failures are classified.

use crate::tests::{synthetic_planner_invocation, SYNTHETIC_PLANNER_OUTPUT};
use crate::{
    align_managed_vllm_elastic_plan, managed_vllm_fixed_grant_candidate,
    managed_vllm_geometry_digest, managed_vllm_planner_load_error_for_tests,
    managed_vllm_planner_log_tail, parse_managed_vllm_planner_output,
    planner_policy_for_invocation, ManagedVllmKvCachePolicy, ManagedVllmLiveResizeSettings,
    ManagedVllmPlannerFailure, ManagedVllmPlannerGeometry, ManagedVllmPlannerPolicy,
    ManagedVllmPlannerSizing, MANAGED_VLLM_ELASTIC_PROFILE_ID,
    MANAGED_VLLM_PLANNER_ERROR_MESSAGE_CHARS, MANAGED_VLLM_PLANNER_SCHEMA_VERSION,
};
use kapsl_engine_core::runtime::kv::ProvisionalKvCandidate;
use kapsl_engine_core::runtime::memory::DeviceMemoryUnavailable;
use kapsl_engine_core::runtime::model::IdleReloadError;
use kapsl_engine_core::DynError;
use std::path::Path;
use std::time::Duration;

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
    assert!(DeviceMemoryUnavailable::is_in_chain(load_error.as_ref()));
    assert!(load_error.to_string().starts_with(
            "Failed to load model 7 on device 0: Backend error: managed vLLM geometry planner exited with exit status: 2: certified runtime geometry provider failed: CUDA out of memory."
        ));
}

#[test]
fn a_planner_out_of_memory_makes_an_idle_reload_the_memory_in_use_error() {
    let out_of_memory = managed_vllm_planner_load_error_for_tests(
        "runtime_geometry_unavailable",
        "certified runtime geometry provider failed: CUDA out of memory. Tried to allocate 260.00 MiB.",
    );
    let error = IdleReloadError::from_load_error(7, out_of_memory.as_ref());
    assert!(
        matches!(error, IdleReloadError::MemoryUnavailable { .. }),
        "{error}"
    );
    assert!(error.retry_after_seconds().is_some());
    let message = error.to_string();
    assert!(
        message.contains("cannot be reloaded right now"),
        "{message}"
    );
    // The planner's own explanation is kept.
    assert!(
        message.contains("CUDA out of memory. Tried to allocate 260.00 MiB."),
        "{message}"
    );

    let rejected = managed_vllm_planner_load_error_for_tests(
        "planning_failed",
        "--max-model-len must be positive",
    );
    let error = IdleReloadError::from_load_error(7, rejected.as_ref());
    assert!(matches!(error, IdleReloadError::Failed { .. }), "{error}");
    assert_eq!(error.retry_after_seconds(), None);
    assert!(error
        .to_string()
        .contains("--max-model-len must be positive"));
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
    assert!(!DeviceMemoryUnavailable::is_in_chain(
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
    assert!(!DeviceMemoryUnavailable::is_in_chain(plain.as_ref()));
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
