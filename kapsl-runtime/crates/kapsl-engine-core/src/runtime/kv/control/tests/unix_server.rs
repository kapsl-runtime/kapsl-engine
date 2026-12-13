//! The Unix socket server end to end.

use crate::runtime::kv::control::tests::{provisional_request, registration, test_memory};
use crate::runtime::kv::control::{ExternalKvCoordinator, KvControlServer, ProvisionalKvLauncher};
use kapsl_kv_abi::{
    KvAbiVersion, KvContractError, KvControlRequest, KvControlRequestEnvelope, KvControlResponse,
    KvControlResponseEnvelope, KvProvisionalCandidate, KvProvisionalGrantRequest,
    KAPSL_KV_ABI_VERSION,
};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Duration;

/// One request over the socket and its answer.
#[cfg(unix)]
async fn call(path: &Path, envelope: &KvControlRequestEnvelope) -> KvControlResponseEnvelope {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixStream;

    let mut stream = UnixStream::connect(path).await.unwrap();
    let mut frame = serde_json::to_vec(envelope).unwrap();
    frame.push(b'\n');
    stream.write_all(&frame).await.unwrap();
    let mut reader = BufReader::new(stream);
    let mut response = Vec::new();
    reader.read_until(b'\n', &mut response).await.unwrap();
    serde_json::from_slice(&response).unwrap()
}

#[cfg(unix)]
#[tokio::test]
async fn a_backend_asks_for_its_provisional_grant_over_the_socket() {
    let coordinator = ExternalKvCoordinator::new(test_memory(), Duration::from_secs(30)).unwrap();
    let path = std::env::temp_dir().join(format!(
        "kapsl-kv-control-grant-test-{}.sock",
        std::process::id()
    ));
    let server = KvControlServer::bind(&path, coordinator.clone())
        .await
        .unwrap();
    let task = tokio::spawn(server.run());

    let template = provisional_request(Vec::new());
    let _permit = coordinator
        .allow_provisional_launcher(ProvisionalKvLauncher {
            participant_base: template.participant_base.clone(),
            backends: [template.backend.clone()].into(),
            memory_domains: template.memory_domains.clone(),
        })
        .unwrap();
    let mut envelope = KvControlRequestEnvelope {
        abi_version: KAPSL_KV_ABI_VERSION,
        request_id: "rpc-grant".to_string(),
        request: KvControlRequest::ReserveProvisional {
            request: KvProvisionalGrantRequest {
                participant_base: template.participant_base,
                backend: template.backend,
                model_fingerprint: template.model_fingerprint,
                geometry_digest: template.geometry_digest.clone(),
                adapter_profile: template.adapter_profile,
                capacity_pool_id: template.capacity_pool_id,
                group_ids: template.group_ids,
                memory_domains: template.memory_domains,
                candidates: vec![KvProvisionalCandidate {
                    block_count: 4,
                    bytes_per_block: 4096,
                    effective_target_concurrency: 2,
                }],
                maximum_block_count: None,
                stripe_count: None,
                ttl_ms: 30_000,
            },
        },
    };

    // A backend built for an older KV ABI cannot ask.
    envelope.abi_version = KvAbiVersion::new(1, 6);
    assert!(matches!(
        call(&path, &envelope).await.response,
        KvControlResponse::Error {
            error: KvContractError::InvalidRequest { .. }
        }
    ));
    assert_eq!(coordinator.provisional_grant_count(), 0);

    envelope.abi_version = KAPSL_KV_ABI_VERSION;
    let response = call(&path, &envelope).await;
    assert_eq!(response.request_id, "rpc-grant");
    let KvControlResponse::ProvisionalGrant { grant } = response.response else {
        panic!("no grant: {:?}", response.response);
    };
    assert_eq!(grant.selected_candidate_index, 0);
    assert_eq!(grant.proof.geometry_digest, template.geometry_digest);
    assert_eq!(coordinator.provisional_grant_count(), 1);

    envelope.request_id = "rpc-cancel".to_string();
    envelope.request = KvControlRequest::CancelProvisional {
        participant_base: "vllm".to_string(),
    };
    assert_eq!(
        call(&path, &envelope).await.response,
        KvControlResponse::Ack
    );
    assert_eq!(coordinator.provisional_grant_count(), 0);

    task.abort();
    let _ = task.await;
}

#[cfg(unix)]
#[tokio::test]
async fn unix_server_dispatches_the_versioned_wire_envelope() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixStream;

    let coordinator = ExternalKvCoordinator::new(test_memory(), Duration::from_secs(30)).unwrap();
    let path = std::env::temp_dir().join(format!(
        "kapsl-kv-control-test-{}-{}.sock",
        std::process::id(),
        coordinator.next_lease_id.load(Ordering::Relaxed)
    ));
    let server = KvControlServer::bind(&path, coordinator.clone())
        .await
        .unwrap();
    let task = tokio::spawn(server.run());

    let envelope = KvControlRequestEnvelope {
        abi_version: KAPSL_KV_ABI_VERSION,
        request_id: "rpc-register".to_string(),
        request: KvControlRequest::Register {
            registration: registration(),
        },
    };
    let mut stream = UnixStream::connect(&path).await.unwrap();
    let mut frame = serde_json::to_vec(&envelope).unwrap();
    frame.push(b'\n');
    stream.write_all(&frame).await.unwrap();
    let mut reader = BufReader::new(stream);
    let mut response = Vec::new();
    reader.read_until(b'\n', &mut response).await.unwrap();
    let response: KvControlResponseEnvelope = serde_json::from_slice(&response).unwrap();
    assert_eq!(response.request_id, "rpc-register");
    assert!(matches!(
        response.response,
        KvControlResponse::Registered { .. }
    ));
    assert_eq!(coordinator.participant_count(), 1);

    task.abort();
    let _ = task.await;
}
