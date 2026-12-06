//! The Unix socket server end to end.

use crate::runtime::kv::control::tests::{registration, test_memory};
use crate::runtime::kv::control::{ExternalKvCoordinator, KvControlServer};
use kapsl_kv_abi::{
    KvControlRequest, KvControlRequestEnvelope, KvControlResponse, KvControlResponseEnvelope,
    KAPSL_KV_ABI_VERSION,
};
use std::sync::atomic::Ordering;
use std::time::Duration;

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
