//! The certified profile and the environment probe.

use crate::runtime::managed::{
    certified_vllm_elastic_profile, certified_vllm_profile, parse_certified_vllm_environment,
    ManagedVllmConnectorCapabilities, MANAGED_VLLM_ADAPTER_VERSION, MANAGED_VLLM_BACKEND_VERSION,
    MANAGED_VLLM_CUDA_RUNTIME_VERSION, MANAGED_VLLM_ELASTIC_PROFILE_ID, MANAGED_VLLM_KV_ABI_MAJOR,
    MANAGED_VLLM_KV_ABI_MINOR, MANAGED_VLLM_PROFILE_ID, MANAGED_VLLM_PYTHON_VERSION,
    MANAGED_VLLM_TORCHAUDIO_VERSION, MANAGED_VLLM_TORCHVISION_VERSION, MANAGED_VLLM_TORCH_VERSION,
};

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
