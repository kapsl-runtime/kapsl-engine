//! The participant's client against the socket server: what a backend in a
//! process of its own does to take its KV pool from the engine.

use crate::runtime::kv::control::tests::{
    allowed_test_profiles, elastic_registration_with_grant, provisional_request, reservation,
    resize_ack, resize_poll, shared_attachment, test_memory, TestElasticBacking,
    TestElasticProvisioner,
};
use crate::runtime::kv::control::{
    ExternalKvCoordinator, KvControlClient, KvControlServer, ProvisionalKvLauncher,
    ProvisionalKvLauncherPermit,
};
use kapsl_kv_abi::{
    KvContractError, KvControlRequest, KvParticipantRegistration, KvPoolResizeStage,
    KvProvisionalCandidate, KvProvisionalGrantRequest, KvRegistrationReceipt, KvResizeActor,
    KvShard,
};
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::Arc;
use std::time::Duration;

/// A coordinator with an elastic test pool behind a socket, and a client of
/// that socket. The client blocks its thread, so the tests run the server
/// on other threads.
struct Served {
    coordinator: Arc<ExternalKvCoordinator>,
    client: KvControlClient,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
    _permit: ProvisionalKvLauncherPermit,
    _directory: tempfile::TempDir,
}

impl Drop for Served {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn served() -> Served {
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestElasticProvisioner {
            backing: Arc::new(TestElasticBacking::default()),
            initial_block_count: 4,
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("kv.sock");
    let server = KvControlServer::bind(&socket, coordinator.clone())
        .await
        .unwrap();
    let server = tokio::spawn(server.run());
    let template = provisional_request(Vec::new());
    let permit = coordinator
        .allow_provisional_launcher(ProvisionalKvLauncher {
            participant_base: template.participant_base,
            backends: [template.backend].into(),
            memory_domains: template.memory_domains,
        })
        .unwrap();
    let client = KvControlClient::new(
        &format!("unix://{}", socket.display()),
        Duration::from_secs(10),
    )
    .unwrap();
    Served {
        coordinator,
        client,
        server,
        _permit: permit,
        _directory: directory,
    }
}

/// What a launcher asks for before its backend registers: four blocks, or
/// two, of a pool that can grow to eight.
fn grant_request() -> KvProvisionalGrantRequest {
    let template = provisional_request(Vec::new());
    let candidate = |block_count, effective_target_concurrency| KvProvisionalCandidate {
        block_count,
        bytes_per_block: 4096,
        effective_target_concurrency,
    };
    KvProvisionalGrantRequest {
        participant_base: template.participant_base,
        backend: template.backend,
        model_fingerprint: template.model_fingerprint,
        geometry_digest: template.geometry_digest,
        adapter_profile: template.adapter_profile,
        capacity_pool_id: template.capacity_pool_id,
        group_ids: template.group_ids,
        memory_domains: template.memory_domains,
        candidates: vec![candidate(4, 2), candidate(2, 1)],
        maximum_block_count: Some(8),
        stripe_count: None,
        ttl_ms: 30_000,
    }
}

/// Register the elastic test pool through the client.
fn register(
    client: &KvControlClient,
) -> (
    KvParticipantRegistration,
    KvRegistrationReceipt,
    Vec<OwnedFd>,
) {
    let grant = client.reserve_provisional(grant_request()).unwrap();
    assert_eq!(grant.selected_candidate_index, 0);
    let registration = elastic_registration_with_grant(grant.proof);
    let (receipt, handles) = client.register(registration.clone()).unwrap();
    (registration, receipt, handles)
}

fn closes_on_exec(descriptor: &OwnedFd) -> bool {
    // SAFETY: the descriptor is open and owned by the caller.
    let flags = unsafe { libc::fcntl(descriptor.as_raw_fd(), libc::F_GETFD) };
    flags >= 0 && flags & libc::FD_CLOEXEC != 0
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_participant_takes_its_pool_and_its_segments_over_the_socket() {
    let served = served().await;
    let (registration, receipt, handles) = register(&served.client);
    let id = registration.participant_id.as_str();

    // The pool starts with its floor and its first headroom, one segment
    // each, and one descriptor comes for each.
    let segments = &receipt.shared_pools[0].elastic.as_ref().unwrap().segments;
    assert_eq!(segments.len(), 2);
    assert_eq!(handles.len(), 2);
    assert!(handles.iter().all(closes_on_exec));
    assert_eq!(served.coordinator.participant_count(), 1);

    served
        .client
        .attach(id, shared_attachment(&receipt))
        .unwrap();
    served
        .client
        .activate(id, receipt.participant_epoch)
        .unwrap();
    let lease = served.client.reserve(id, reservation(None)).unwrap();
    served.client.heartbeat(id).unwrap();
    served.client.release(id, &lease.lease_id, None).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_growth_brings_the_descriptor_of_its_segment() {
    let served = served().await;
    let (registration, receipt, _handles) = register(&served.client);
    let id = registration.participant_id.as_str();
    served
        .client
        .attach(id, shared_attachment(&receipt))
        .unwrap();
    served
        .client
        .activate(id, receipt.participant_epoch)
        .unwrap();

    // Nothing is pending until the engine decides to resize.
    let worker = KvResizeActor::Worker {
        shard: KvShard::default(),
    };
    let (idle, handles) = served
        .client
        .poll_resize(id, resize_poll(&receipt, worker, 0))
        .unwrap();
    assert!(!idle.pending && idle.operations.is_empty() && handles.is_empty());

    served
        .coordinator
        .request_managed_resize("vllm", 8, false)
        .unwrap();
    let (grow, handles) = served
        .client
        .poll_resize(id, resize_poll(&receipt, worker, 0))
        .unwrap();
    assert!(grow.pending);
    assert_eq!(grow.operations.len(), 1);
    assert_eq!(grow.operations[0].stage, KvPoolResizeStage::MapWorkers);
    assert_eq!(grow.operations[0].segments.len(), 1);
    assert_eq!(handles.len(), 1);
    assert!(closes_on_exec(&handles[0]));
    served
        .client
        .ack_resize(id, resize_ack(&grow.operations[0], worker))
        .unwrap();

    // The scheduler's stage maps nothing, so it brings no descriptor.
    let (activate, handles) = served
        .client
        .poll_resize(id, resize_poll(&receipt, KvResizeActor::Scheduler, 0))
        .unwrap();
    assert_eq!(
        activate.operations[0].stage,
        KvPoolResizeStage::ActivateScheduler
    );
    assert!(handles.is_empty());
    served
        .client
        .ack_resize(
            id,
            resize_ack(&activate.operations[0], KvResizeActor::Scheduler),
        )
        .unwrap();
    let pool = served
        .coordinator
        .managed_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert_eq!(pool.current_block_count, 8);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refusal_of_the_engine_is_the_contracts_error() {
    let served = served().await;
    // Nobody registered under this name.
    assert!(matches!(
        served.client.heartbeat("vllm:nobody"),
        Err(KvContractError::NotFound { .. })
    ));
    // A registration of another epoch is refused by the engine, not here.
    let (registration, receipt, _handles) = register(&served.client);
    assert!(matches!(
        served
            .client
            .activate(&registration.participant_id, receipt.participant_epoch + 1),
        Err(KvContractError::InvalidRequest { .. })
    ));
    // An answer of another kind is not taken for the one that was asked for.
    let (answer, handles) = served
        .client
        .call(KvControlRequest::CancelProvisional {
            participant_base: "vllm".to_string(),
        })
        .unwrap();
    assert_eq!(answer, kapsl_kv_abi::KvControlResponse::Ack);
    assert!(handles.is_empty());
}

#[test]
fn an_engine_that_cannot_be_reached_is_a_transport_error() {
    let directory = tempfile::tempdir().unwrap();
    let endpoint = format!("unix://{}", directory.path().join("gone.sock").display());
    let client = KvControlClient::new(&endpoint, Duration::from_secs(1)).unwrap();
    assert!(matches!(
        client.heartbeat("vllm:engine-1"),
        Err(KvContractError::Transport { .. })
    ));
}

#[test]
fn the_endpoint_is_a_unix_socket_with_an_absolute_path() {
    let second = Duration::from_secs(1);
    for endpoint in [
        "",
        "/run/kapsl/kv.sock",
        "tcp://127.0.0.1:9",
        "unix://kv.sock",
    ] {
        assert!(
            KvControlClient::new(endpoint, second).is_err(),
            "{endpoint}"
        );
    }
    assert!(KvControlClient::new("unix:///run/kapsl/kv.sock", Duration::ZERO).is_err());
    assert!(KvControlClient::new("unix:///run/kapsl/kv.sock", second).is_ok());
}
