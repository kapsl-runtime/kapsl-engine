use crate::runtime::kv::ExternalKvCoordinator;
use crate::runtime::managed::bridge::{ManagedVllmBridgeError, ManagedVllmSseStream};
use crate::runtime::managed::server::{
    managed_server_bridge_error, managed_server_completion_text, managed_server_output_packet,
    managed_server_request_payload, translate_managed_server_stream, ManagedKvStatus,
    ManagedServerDriver, ManagedServerProcess, ManagedServerSpec,
};
use crate::runtime::managed::ManagedVllmReplicaState;
use crate::runtime::serving::MANAGED_VLLM_CHAT_MARKER;
use futures::StreamExt;
use kapsl_engine_api::{BinaryTensorPacket, EngineError, InferenceRequest, TensorDtype};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::runtime::managed::build_kv_transfer_config;

struct TestDriver;

impl ManagedServerDriver for TestDriver {
    fn name(&self) -> &'static str {
        "TestServer"
    }

    fn log_label(&self) -> &'static str {
        "test-server"
    }

    fn command(&self) -> Result<Command, EngineError> {
        Err(EngineError::backend("the test driver starts no process"))
    }

    fn kv_status(
        &self,
        _coordinator: &ExternalKvCoordinator,
        _participant_base: &str,
    ) -> Result<Option<ManagedKvStatus>, String> {
        Ok(None)
    }
}

fn process() -> ManagedServerProcess {
    ManagedServerProcess::new(
        Box::new(TestDriver),
        ManagedServerSpec {
            served_model_name: "model".to_string(),
            participant_base: "kapsl-model-1-0".to_string(),
            replica_id: 0,
            endpoint: "http://127.0.0.1:9".to_string(),
            log_path: std::env::temp_dir().join("kapsl-managed-server-test.log"),
            startup_timeout: Duration::from_secs(1),
            target_concurrency: 4,
        },
    )
    .expect("process")
}

/// Put a process in the state `spawn_child` leaves behind, without a child.
fn start_generation(process: &ManagedServerProcess) -> (u64, u64, u64) {
    process.generation.fetch_add(1, Ordering::AcqRel);
    process.published_kv_revision.store(0, Ordering::Release);
    process
        .readiness
        .store(ManagedVllmReplicaState::Starting as u8, Ordering::Release);
    process.readiness_epoch.fetch_add(1, Ordering::AcqRel);
    process.readiness_snapshot()
}

#[test]
fn a_failed_launch_leaves_the_replica_unroutable() {
    let process = process();
    assert_eq!(process.state(), ManagedVllmReplicaState::Planned);
    assert!(process.spawn_child().is_err());
    assert_eq!(process.state(), ManagedVllmReplicaState::Suspect);
    assert!(process.ensure_routable().is_err());
}

#[test]
fn routable_is_bound_to_the_observed_lifecycle_revision() {
    let process = process();
    let (generation, readiness_epoch, kv_epoch) = start_generation(&process);

    // A transport failure after the probe was taken fences its result.
    process.mark_suspect();
    assert!(!process.mark_routable(generation, readiness_epoch, kv_epoch, 7));
    assert_eq!(process.state(), ManagedVllmReplicaState::Suspect);

    let (generation, readiness_epoch, kv_epoch) = process.readiness_snapshot();
    assert!(process.mark_routable(generation, readiness_epoch, kv_epoch, 7));
    assert_eq!(process.state(), ManagedVllmReplicaState::Routable);

    // Participant retirement advances the fence; the published state is
    // then stale for dispatch and for a probe taken before it.
    let (generation, readiness_epoch, kv_epoch) = process.readiness_snapshot();
    process.kv_readiness_fence.advance();
    assert!(!process.mark_routable(generation, readiness_epoch, kv_epoch, 7));
    assert_eq!(
        process.published_kv_readiness_epoch.load(Ordering::Acquire),
        kv_epoch
    );
    assert_ne!(process.kv_readiness_fence.snapshot(), kv_epoch);
}

#[test]
fn a_generation_accepts_only_the_registration_that_made_it_routable() {
    let process = process();
    let (generation, readiness_epoch, kv_epoch) = start_generation(&process);
    assert!(process.mark_routable(generation, readiness_epoch, kv_epoch, 7));

    // The same registration keeps the replica routable.
    let (generation, readiness_epoch, kv_epoch) = process.readiness_snapshot();
    assert!(process.mark_routable(generation, readiness_epoch, kv_epoch, 7));

    // A second registration under a live generation is a second process.
    let (generation, readiness_epoch, kv_epoch) = process.readiness_snapshot();
    assert!(!process.mark_routable(generation, readiness_epoch, kv_epoch, 8));
    assert_eq!(process.state(), ManagedVllmReplicaState::Suspect);

    // A supervised restart starts a generation that accepts a new one.
    let (generation, readiness_epoch, kv_epoch) = start_generation(&process);
    assert!(process.mark_routable(generation, readiness_epoch, kv_epoch, 8));
    assert_eq!(process.state(), ManagedVllmReplicaState::Routable);
}

#[test]
fn a_stopped_process_never_becomes_routable() {
    let process = process();
    let (generation, readiness_epoch, kv_epoch) = start_generation(&process);
    assert!(process.terminate());
    assert!(!process.mark_routable(generation, readiness_epoch, kv_epoch, 7));
    assert_eq!(process.state(), ManagedVllmReplicaState::Stopped);
    assert!(process.spawn_child().is_err());
    assert_eq!(process.state(), ManagedVllmReplicaState::Stopped);
}

/// The vLLM connector config as the runtime built it by hand before the
/// shared participant configuration type existed.
fn hand_built_vllm_extra_config(
    device_ids: &[usize],
    grant: Option<&kapsl_kv_abi::KvProvisioningGrant>,
    live_resize: bool,
    vmm_conformance: bool,
) -> serde_json::Value {
    let memory_domains = device_ids
        .iter()
        .map(|device_id| serde_json::json!({"kind": "cuda", "device_id": device_id}))
        .collect::<Vec<_>>();
    let rank_device_map = device_ids
        .iter()
        .enumerate()
        .map(|(rank, device_id)| (rank.to_string(), serde_json::json!(device_id)))
        .collect::<serde_json::Map<_, _>>();
    let mut extra = serde_json::json!({
        "kapsl_control_endpoint": "unix:///tmp/kapsl.sock",
        "kapsl_participant_id": "kapsl-model-1-0",
        "kapsl_model_fingerprint": "sha256:model",
        "kapsl_kv_mode": "shared_pool",
        "kapsl_memory_domains": memory_domains,
        "kapsl_rank_device_map": rank_device_map,
        "kapsl_lease_ttl_ms": 30_000,
        "kapsl_live_resize": live_resize,
        "kapsl_vmm_conformance": vmm_conformance,
    });
    if let Some(grant) = grant {
        extra["kapsl_provisioning_grant"] = serde_json::to_value(grant).unwrap();
    }
    extra
}

#[test]
fn vllm_connector_config_is_unchanged_by_the_shared_participant_type() {
    let grant = kapsl_kv_abi::KvProvisioningGrant {
        token: "kvg1_token".to_string(),
        geometry_digest: format!("sha256:{}", "a".repeat(64)),
        authority_generation: 7,
        expires_at_unix_ms: 42,
    };
    for (device_ids, grant, live_resize, vmm_conformance) in [
        (&[0usize][..], None, false, false),
        (&[0, 2][..], None, false, false),
        (&[1][..], Some(&grant), false, false),
        (&[3, 1][..], Some(&grant), true, false),
        (&[0][..], Some(&grant), true, true),
    ] {
        let encoded = build_kv_transfer_config(
            "unix:///tmp/kapsl.sock",
            "kapsl-model-1-0",
            "sha256:model",
            device_ids,
            30_000,
            grant,
            live_resize,
            vmm_conformance,
        )
        .unwrap();
        let value: serde_json::Value = serde_json::from_str(&encoded).unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "kv_connector": "KapslConnectorV1",
                "kv_role": "kv_both",
                "kv_connector_module_path": "kapsl_vllm_connector",
                "kv_connector_extra_config": hand_built_vllm_extra_config(
                    device_ids,
                    grant,
                    live_resize,
                    vmm_conformance,
                ),
            })
        );
    }
}

fn request(prompt: &str) -> InferenceRequest {
    let data = prompt.as_bytes().to_vec();
    InferenceRequest::new(
        BinaryTensorPacket::new(vec![1, data.len() as i64], TensorDtype::Utf8, data).unwrap(),
    )
}

#[test]
fn request_payload_distinguishes_prompts_from_the_chat_envelope() {
    let (path, body) =
        managed_server_request_payload("served", &request("plain prompt"), false).unwrap();
    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(path, "/v1/completions");
    assert_eq!(body["model"], "served");
    assert_eq!(body["prompt"], "plain prompt");
    assert_eq!(body["stream"], false);
    assert_eq!(body["max_tokens"], 256);

    let envelope = serde_json::json!({
        MANAGED_VLLM_CHAT_MARKER: true,
        "messages": [{"role": "user", "content": "hello"}],
        "stop": ["END"],
    })
    .to_string();
    let (path, body) = managed_server_request_payload("served", &request(&envelope), true).unwrap();
    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(path, "/v1/chat/completions");
    assert_eq!(body["messages"][0]["content"], "hello");
    assert_eq!(body["stop"][0], "END");
    assert_eq!(body["stream"], true);
    assert!(body.get("prompt").is_none());
}

#[test]
fn completion_text_reads_chat_and_text_choices() {
    let chat = serde_json::json!({"choices": [{"message": {"content": "hi"}}]});
    assert_eq!(
        managed_server_completion_text("TestServer", &chat, true).unwrap(),
        "hi"
    );
    let text = serde_json::json!({"choices": [{"text": "there"}]});
    assert_eq!(
        managed_server_completion_text("TestServer", &text, false).unwrap(),
        "there"
    );
    let error = managed_server_completion_text("TestServer", &serde_json::json!({}), true)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("managed TestServer response has no choices"),
        "{error}"
    );
    assert!(managed_server_output_packet("TestServer", String::new()).is_err());
}

#[test]
fn bridge_errors_are_reported_under_the_server_name() {
    for (error, expected) in [
        (
            ManagedVllmBridgeError::HeaderTimeout,
            "managed TestServer request dispatch: response headers timed out",
        ),
        (
            ManagedVllmBridgeError::TotalTimeout,
            "managed TestServer request dispatch: request timed out",
        ),
        (
            ManagedVllmBridgeError::Cancelled,
            "managed TestServer request dispatch: request was cancelled",
        ),
    ] {
        let message =
            managed_server_bridge_error("TestServer", "request dispatch", error).to_string();
        assert!(message.contains(expected), "{message}");
        assert!(!message.contains("vLLM"), "{message}");
    }
}

#[tokio::test]
async fn translated_stream_yields_text_until_done_and_fails_on_truncation() {
    let events = |items: Vec<&'static str>| -> ManagedVllmSseStream {
        Box::pin(futures::stream::iter(
            items.into_iter().map(|item| Ok(item.as_bytes().to_vec())),
        ))
    };
    let run = |upstream: ManagedVllmSseStream| async move {
        let errors = Arc::new(AtomicU64::new(0));
        let items = translate_managed_server_stream(
            upstream,
            Arc::new(process()),
            errors.clone(),
            Arc::new(AtomicU64::new(0)),
            true,
        )
        .collect::<Vec<_>>()
        .await;
        (items, errors.load(Ordering::Relaxed))
    };

    let (items, errors) = run(events(vec![
        r#"{"choices":[{"delta":{"role":"assistant"}}]}"#,
        r#"{"choices":[{"delta":{"content":"hel"}}]}"#,
        r#"{"choices":[{"delta":{"content":"lo"}}]}"#,
        "[DONE]",
    ]))
    .await;
    let text = items
        .iter()
        .map(|item| match item {
            Ok(packet) => String::from_utf8(packet.data.clone()).unwrap(),
            Err(error) => panic!("unexpected stream error: {error}"),
        })
        .collect::<String>();
    assert_eq!((text.as_str(), errors), ("hello", 0));

    let (items, errors) = run(events(vec![r#"{"choices":[{"delta":{"content":"x"}}]}"#])).await;
    assert_eq!((items.len(), errors), (2, 1));
    match &items[1] {
        Err(error) => assert!(error
            .to_string()
            .contains("ended before the terminal [DONE] event")),
        Ok(_) => panic!("a truncated stream must end with an error"),
    }
}
