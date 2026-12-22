//! A pool that takes its memory from the engine, against the engine's own
//! control plane: the coordinator with its elastic test pool behind the
//! socket server. Only the CUDA mapping is replaced.

use crate::runtime::kv::control::tests::{
    allowed_test_profiles, provisional_request, shared_registration, test_memory,
    TestElasticBacking, TestElasticProvisioner,
};
use crate::runtime::kv::control::{
    EngineKvConnection, ExternalKvCoordinator, ImportedKvPool, ImportedKvPoolRequest,
    KvControlServer, KvRoomRefusal, KvSegmentMapper, ProvisionalKvLauncher,
    ProvisionalKvLauncherPermit, ProvisionedSharedPools, SharedPoolProvisioner,
};
use crate::runtime::memory::{
    ElasticKvBeforeRelease, ElasticKvGeometry, LiveResize, MemoryLease, MemoryOwner,
};
use kapsl_kv_abi::{KvContractError, KvMemoryDomain, KvParticipantRegistration};
use parking_lot::Mutex;
use std::collections::BTreeSet;
use std::os::fd::{AsRawFd, BorrowedFd};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const BLOCK: usize = 4096;
const BASE_ADDRESS: usize = 0x4000_0000;
const LONG: Duration = Duration::from_secs(10);

/// The elastic test pool, which also tells how its sizes are aligned.
struct Aligned(TestElasticProvisioner);

impl SharedPoolProvisioner for Aligned {
    fn provision(
        &self,
        registration: &KvParticipantRegistration,
        owner: MemoryOwner,
        participant_epoch: u64,
        precharged: Option<MemoryLease>,
        minimum_block_count: Option<u64>,
        stripe_count: Option<u32>,
    ) -> Result<ProvisionedSharedPools, KvContractError> {
        self.0.provision(
            registration,
            owner,
            participant_epoch,
            precharged,
            minimum_block_count,
            stripe_count,
        )
    }

    fn live_resize_alignment_blocks(
        &self,
        _memory_domains: &BTreeSet<KvMemoryDomain>,
        _bytes_per_block: u64,
    ) -> Result<u64, KvContractError> {
        Ok(2)
    }
}

/// What a pool mapped, in place of CUDA.
#[derive(Default)]
struct Mapped {
    segments: Mutex<Vec<(usize, usize)>>,
    cleared: Mutex<Vec<(usize, usize)>>,
    released: AtomicBool,
}

impl Mapped {
    fn segments(&self) -> Vec<(usize, usize)> {
        self.segments.lock().clone()
    }

    fn end(&self) -> usize {
        self.segments
            .lock()
            .last()
            .map_or(0, |(offset, length)| offset + length)
    }
}

struct FakeMapper(Arc<Mapped>);

impl KvSegmentMapper for FakeMapper {
    fn base_address(&self) -> usize {
        BASE_ADDRESS
    }

    fn map(
        &self,
        handle: BorrowedFd<'_>,
        offset_bytes: usize,
        length_bytes: usize,
    ) -> Result<(), String> {
        // SAFETY: `fcntl` only reads the flags of the descriptor.
        if unsafe { libc::fcntl(handle.as_raw_fd(), libc::F_GETFD) } < 0 {
            return Err("the descriptor is not open".to_string());
        }
        if offset_bytes != self.0.end() {
            return Err(format!(
                "byte {offset_bytes} is not where the mapped range ends"
            ));
        }
        self.0.segments.lock().push((offset_bytes, length_bytes));
        Ok(())
    }

    fn zero(&self, ranges: &[(usize, usize)]) -> Result<(), String> {
        let end = self.0.end();
        if ranges.iter().any(|(offset, bytes)| offset + bytes > end) {
            return Err("a block to clear is not mapped".to_string());
        }
        self.0.cleared.lock().extend_from_slice(ranges);
        Ok(())
    }

    unsafe fn unmap_tail(&self, target_bytes: usize) -> Result<(), String> {
        let mut segments = self.0.segments.lock();
        if segments
            .iter()
            .any(|(offset, length)| *offset < target_bytes && offset + length > target_bytes)
        {
            return Err(format!("byte {target_bytes} lies inside a segment"));
        }
        segments.retain(|(offset, _)| *offset < target_bytes);
        Ok(())
    }

    unsafe fn release(&self) -> Result<(), String> {
        self.0.segments.lock().clear();
        self.0.released.store(true, Ordering::Release);
        Ok(())
    }
}

/// An engine with an elastic pool to give: two blocks at first, eight at
/// most, resized two blocks at a time.
struct Engine {
    coordinator: Arc<ExternalKvCoordinator>,
    endpoint: String,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
    _permit: ProvisionalKvLauncherPermit,
    _directory: tempfile::TempDir,
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn engine() -> Engine {
    engine_mapping(2).await
}

/// An engine that maps `initial_block_count` blocks for a new pool.
async fn engine_mapping(initial_block_count: u64) -> Engine {
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(Aligned(TestElasticProvisioner {
            backing: Arc::new(TestElasticBacking::default()),
            initial_block_count,
        }))),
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
    Engine {
        coordinator,
        endpoint: format!("unix://{}", socket.display()),
        server,
        _permit: permit,
        _directory: directory,
    }
}

impl Engine {
    /// What a backend that this engine started asks for: a pool of eight
    /// blocks, of which the first belongs to the backend's host.
    fn request(&self) -> ImportedKvPoolRequest {
        let grant = provisional_request(Vec::new());
        let registration = shared_registration();
        ImportedKvPoolRequest {
            control_endpoint: self.endpoint.clone(),
            participant_base: grant.participant_base,
            lease_ttl: Duration::from_secs(30),
            backend: grant.backend,
            model_fingerprint: grant.model_fingerprint,
            profile: grant.adapter_profile,
            geometry_digest: grant.geometry_digest,
            memory_domain: KvMemoryDomain::Host,
            topology: registration.topology.unwrap(),
            tokens_per_block: 16,
            geometry: ElasticKvGeometry {
                bytes_per_block: BLOCK,
                max_blocks: 8,
                floor_blocks: 2,
                reserved_blocks: 1,
                max_sequences: 2,
            },
            fixed_size: false,
            before_release: None,
        }
    }

    fn attach(&self, request: ImportedKvPoolRequest) -> (Arc<ImportedKvPool>, Arc<Mapped>) {
        let mapped = Arc::new(Mapped::default());
        let mapper = FakeMapper(mapped.clone());
        let pool = ImportedKvPool::attach(request, |virtual_bytes| {
            assert_eq!(virtual_bytes, 8 * BLOCK);
            Ok(Box::new(mapper) as Box<dyn KvSegmentMapper>)
        })
        .unwrap();
        (pool, mapped)
    }

    fn mapped_blocks(&self) -> u64 {
        self.coordinator
            .managed_resize_snapshot("vllm")
            .unwrap()
            .unwrap()
            .current_block_count
    }

    /// Whether a resize the engine started is not applied yet.
    fn resizing(&self) -> bool {
        self.coordinator
            .managed_resize_snapshot("vllm")
            .unwrap()
            .unwrap()
            .pending_generation
            .is_some()
    }

    fn unmet_blocks(&self) -> u64 {
        self.coordinator
            .managed_resize_snapshot("vllm")
            .unwrap()
            .unwrap()
            .unmet_demand_blocks
    }

    fn leases(&self) -> usize {
        self.coordinator.state.lock().leases.len()
    }
}

/// Wait until `reached` holds. Panics with `what` when it does not in time.
fn wait_until(what: &str, reached: impl Fn() -> bool) {
    let until = Instant::now() + LONG;
    while !reached() {
        assert!(Instant::now() < until, "timed out waiting until {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn release(pool: &ImportedKvPool) {
    // SAFETY: the tests use no block's memory.
    unsafe { pool.release_after_fence() }.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pool_serves_the_blocks_the_engine_mapped() {
    let engine = engine().await;
    let (pool, mapped) = engine.attach(engine.request());

    assert_eq!(pool.id(), "vllm:runner");
    assert_eq!(pool.base_address(), BASE_ADDRESS);
    assert_eq!(pool.max_blocks(), 8);
    assert_eq!(pool.blocks_in_service(), 2);
    assert_eq!(mapped.segments(), [(0, 2 * BLOCK)]);
    assert_eq!(engine.coordinator.participant_count(), 1);
    assert_eq!(engine.mapped_blocks(), 2);

    // Lowest first and cleared, as the pool inside the engine hands out.
    assert_eq!(pool.allocate(2).unwrap(), [0, 1]);
    assert_eq!(*mapped.cleared.lock(), [(0, 2 * BLOCK)]);
    // No block that the engine did not put in service.
    assert!(pool
        .allocate(1)
        .unwrap_err()
        .contains("2 blocks in service"));
    pool.free(&[1]);
    assert_eq!(pool.allocate(1).unwrap(), [1]);
    pool.free(&[0, 1]);
    release(&pool);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_without_room_waits_for_the_engine_to_grow_the_pool() {
    let engine = engine().await;
    let (pool, mapped) = engine.attach(engine.request());
    // The block of the backend's host.
    assert_eq!(pool.allocate(1).unwrap(), [0]);

    // What the engine's supervisor does for a pool that turned a
    // reservation away: it starts a growth.
    let coordinator = engine.coordinator.clone();
    let supervisor = std::thread::spawn(move || {
        let unmet = || {
            coordinator
                .managed_resize_snapshot("vllm")
                .unwrap()
                .unwrap()
                .unmet_demand_blocks
        };
        let until = Instant::now() + LONG;
        while unmet() == 0 {
            assert!(Instant::now() < until, "no demand was recorded");
            std::thread::sleep(Duration::from_millis(5));
        }
        coordinator
            .request_managed_resize("vllm", 4, false)
            .unwrap();
    });

    // Two blocks beside the host's one do not fit two blocks in service.
    let room = pool.hold_room(2 * BLOCK, LONG, &|| false).unwrap();
    supervisor.join().unwrap();
    assert_eq!(pool.blocks_in_service(), 4);
    assert_eq!(mapped.segments(), [(0, 2 * BLOCK), (2 * BLOCK, 2 * BLOCK)]);
    assert_eq!(engine.mapped_blocks(), 4);
    // The request's lease and the one of the host's block.
    assert_eq!(engine.leases(), 2);
    assert_eq!(pool.allocate(2).unwrap(), [1, 2]);

    // A second request has room for one block more, and not for two.
    let second = pool.hold_room(BLOCK, LONG, &|| false).unwrap();
    assert!(matches!(
        pool.hold_room(2 * BLOCK, Duration::ZERO, &|| false),
        Err(KvRoomRefusal::NoRoom(_))
    ));
    drop(second);

    // When its requests have ended the pool holds no lease, and the engine
    // may take the tail back.
    pool.free(&[1, 2]);
    drop(room);
    assert_eq!(engine.leases(), 0);
    engine
        .coordinator
        .request_managed_resize("vllm", 2, false)
        .unwrap();
    wait_until("the tail is unmapped", || !engine.resizing());
    assert_eq!(engine.mapped_blocks(), 2);
    assert_eq!(pool.blocks_in_service(), 2);
    assert_eq!(mapped.segments(), [(0, 2 * BLOCK)]);
    assert!(pool.failure().is_none());
    pool.free(&[0]);
    release(&pool);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_is_refused_when_the_pool_does_not_grow_in_time() {
    let engine = engine().await;
    let (pool, _mapped) = engine.attach(engine.request());

    let refused = pool.hold_room(2 * BLOCK, Duration::from_millis(300), &|| false);
    assert!(matches!(refused, Err(KvRoomRefusal::NoRoom(_))));
    // The engine knows what was missing, and the pool keeps no lease for a
    // request that did not start.
    assert_eq!(engine.unmet_blocks(), 2);
    assert_eq!(engine.leases(), 0);

    // A request that was cancelled does not wait.
    let started = Instant::now();
    let cancelled = pool.hold_room(2 * BLOCK, LONG, &|| true);
    assert!(matches!(cancelled, Err(KvRoomRefusal::NoRoom(_))));
    assert!(started.elapsed() < LONG / 2);

    // One block beside the host's fits the two in service.
    let room = pool.hold_room(BLOCK, Duration::ZERO, &|| false).unwrap();
    assert_eq!(engine.leases(), 2);
    drop(room);
    assert_eq!(engine.leases(), 0);
    release(&pool);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tail_with_live_blocks_stays_until_they_are_free() {
    let engine = engine().await;
    let cleared_for_release = Arc::new(AtomicUsize::new(0));
    let mut request = engine.request();
    let before_release: ElasticKvBeforeRelease = {
        let calls = cleared_for_release.clone();
        Box::new(move || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
    };
    request.before_release = Some(before_release);
    let (pool, mapped) = engine.attach(request);

    engine
        .coordinator
        .request_managed_resize("vllm", 4, false)
        .unwrap();
    wait_until("the growth is in service", || !engine.resizing());
    assert_eq!(pool.blocks_in_service(), 4);
    assert_eq!(pool.allocate(4).unwrap(), [0, 1, 2, 3]);

    // The engine asks for the tail while two of its blocks are live.
    engine
        .coordinator
        .request_managed_resize("vllm", 2, false)
        .unwrap();
    std::thread::sleep(Duration::from_millis(400));
    assert!(engine.resizing());
    assert_eq!(pool.blocks_in_service(), 4);
    assert_eq!(mapped.segments().len(), 2);
    assert_eq!(cleared_for_release.load(Ordering::Relaxed), 0);

    pool.free(&[2, 3]);
    wait_until("the tail is unmapped", || !engine.resizing());
    assert_eq!(engine.mapped_blocks(), 2);
    assert_eq!(pool.blocks_in_service(), 2);
    assert_eq!(mapped.segments(), [(0, 2 * BLOCK)]);
    // What the backend's host still pointed at was cleared first.
    assert_eq!(cleared_for_release.load(Ordering::Relaxed), 1);
    assert!(pool.failure().is_none());
    pool.free(&[0, 1]);
    release(&pool);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_released_pool_hands_its_memory_back() {
    let engine = engine().await;
    let (pool, mapped) = engine.attach(engine.request());
    let room = pool.hold_room(BLOCK, Duration::ZERO, &|| false).unwrap();
    assert_eq!(engine.leases(), 2);

    release(&pool);
    assert!(mapped.released.load(Ordering::Acquire));
    assert!(mapped.segments().is_empty());
    // The engine has its memory back: nothing is registered any more.
    assert_eq!(engine.coordinator.participant_count(), 0);
    assert_eq!(engine.leases(), 0);
    assert!(pool.allocate(1).unwrap_err().contains("released"));
    // A second release has nothing left to do, and neither has the room.
    release(&pool);
    drop(room);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pool_that_lost_its_engine_hands_out_no_more_blocks() {
    let engine = engine().await;
    let mut request = engine.request();
    // Leases that live for 300 ms are renewed every 100 ms, and an engine
    // that does not answer is tolerated for 200 ms.
    request.lease_ttl = Duration::from_millis(300);
    let (pool, _mapped) = engine.attach(request);
    assert_eq!(pool.allocate(1).unwrap(), [0]);

    engine.server.abort();
    wait_until("the pool notices", || pool.failure().is_some());
    assert!(pool.allocate(1).unwrap_err().contains("lost the engine"));
    assert!(matches!(
        pool.hold_room(BLOCK, LONG, &|| false),
        Err(KvRoomRefusal::Failed(_))
    ));
    release(&pool);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pool_the_engine_does_not_resize_takes_its_maximum_at_once() {
    let engine = engine_mapping(8).await;
    let mut request = engine.request();
    request.fixed_size = true;
    let (pool, mapped) = engine.attach(request);

    assert_eq!(pool.blocks_in_service(), 8);
    assert_eq!(mapped.segments(), [(0, 8 * BLOCK)]);
    assert_eq!(engine.mapped_blocks(), 8);
    assert_eq!(pool.allocate(8).unwrap(), (0..8).collect::<Vec<u32>>());
    pool.free(&(0..8).collect::<Vec<u32>>());
    release(&pool);
}

#[test]
fn the_connection_an_engine_sends_is_read() {
    let sent = |live_resize: Option<serde_json::Value>| {
        let mut connection = serde_json::json!({
            "kapsl_control_endpoint": "unix:///run/kapsl/kv.sock",
            "kapsl_participant_id": "kapsl-chat-1-0",
            "lease_ttl_ms": 30_000,
            "target_concurrency": 4,
        });
        if let Some(live_resize) = live_resize {
            connection["live_resize"] = live_resize;
        }
        EngineKvConnection::parse(&connection)
    };

    let connection = sent(Some(serde_json::json!({
        "grow_utilization_percent": 90,
        "shrink_utilization_percent": 10,
        "shrink_idle_seconds": 120,
    })))
    .unwrap();
    assert_eq!(connection.control_endpoint, "unix:///run/kapsl/kv.sock");
    assert_eq!(connection.participant_base, "kapsl-chat-1-0");
    assert_eq!(connection.lease_ttl, Duration::from_secs(30));
    let resize = connection.live_resize.on().unwrap();
    assert_eq!(resize.grow_utilization_percent, 90);
    assert_eq!(resize.shrink_utilization_percent, 10);
    assert_eq!(resize.shrink_idle, Duration::from_secs(120));

    assert_eq!(
        sent(Some(serde_json::json!(false))).unwrap().live_resize,
        LiveResize::Off
    );
    assert_eq!(sent(None).unwrap().live_resize, LiveResize::Unset);
    let error =
        EngineKvConnection::parse(&serde_json::json!({ "lease_ttl_ms": 30_000 })).unwrap_err();
    assert!(error.contains("kapsl_control_endpoint"), "{error}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pool_the_engine_cannot_give_is_refused_before_anything_is_mapped() {
    let engine = engine().await;
    let never = |_: usize| -> Result<Box<dyn KvSegmentMapper>, String> {
        panic!("nothing is reserved for a pool that is refused")
    };

    // A geometry that cannot be served.
    let mut request = engine.request();
    request.geometry.reserved_blocks = 8;
    let error = ImportedKvPool::attach(request, never).err().unwrap();
    assert!(error.contains("leaves none to requests"), "{error}");

    // A backend the engine did not announce.
    let mut request = engine.request();
    request.participant_base = "sglang".to_string();
    let error = ImportedKvPool::attach(request, never).err().unwrap();
    assert!(error.contains("set the pool's memory aside"), "{error}");
    assert_eq!(engine.coordinator.participant_count(), 0);
    assert_eq!(engine.coordinator.provisional_grant_count(), 0);
}
