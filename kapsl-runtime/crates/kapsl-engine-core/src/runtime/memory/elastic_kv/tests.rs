//! The pool's bookkeeping against a counting backing and a host budget, so
//! it runs on every CI runner. Nothing here touches a GPU.

use super::*;
use std::sync::atomic::AtomicBool;

const MIB: usize = 1 << 20;
const GRANULARITY: usize = 2 * MIB;
const BLOCK: usize = MIB;

#[derive(Default)]
struct Recorded {
    /// Ends of the mapped segments, ascending.
    segments: Vec<usize>,
    zeroed: Vec<(usize, usize)>,
    released: bool,
}

/// What the next calls of the backing do.
#[derive(Default)]
struct Faults {
    /// Fail the next mapping; `true` also leaves it for the pool to clean up.
    grow: Mutex<Option<bool>>,
    release_tail: AtomicBool,
    zero: AtomicBool,
    release: AtomicBool,
}

#[derive(Clone, Default)]
struct FakeBacking {
    recorded: Arc<Mutex<Recorded>>,
    faults: Arc<Faults>,
}

impl FakeBacking {
    fn mapped(&self) -> usize {
        self.recorded.lock().segments.last().copied().unwrap_or(0)
    }
}

impl ElasticKvBacking for FakeBacking {
    fn base_address(&self) -> Result<usize, String> {
        Ok(0x1000_0000)
    }

    fn grow_to(&self, target_bytes: usize) -> Result<(), ElasticGrowError> {
        if let Some(backing_retained) = self.faults.grow.lock().take() {
            return Err(ElasticGrowError {
                message: "injected map failure".to_string(),
                backing_retained,
            });
        }
        let mut recorded = self.recorded.lock();
        assert!(target_bytes > recorded.segments.last().copied().unwrap_or(0));
        assert!(target_bytes.is_multiple_of(GRANULARITY));
        recorded.segments.push(target_bytes);
        Ok(())
    }

    fn zero(&self, ranges: &[(usize, usize)]) -> Result<(), String> {
        if self.faults.zero.swap(false, Ordering::AcqRel) {
            return Err("injected clear failure".to_string());
        }
        let mut recorded = self.recorded.lock();
        let mapped = recorded.segments.last().copied().unwrap_or(0);
        for (offset, bytes) in ranges {
            assert!(offset + bytes <= mapped, "cleared an unmapped range");
        }
        recorded.zeroed.extend_from_slice(ranges);
        Ok(())
    }

    unsafe fn release_tail(&self, target_bytes: usize) -> Result<(), String> {
        if self.faults.release_tail.swap(false, Ordering::AcqRel) {
            return Err("injected unmap failure".to_string());
        }
        let mut recorded = self.recorded.lock();
        assert!(
            target_bytes == 0 || recorded.segments.contains(&target_bytes),
            "a tail ends at a segment boundary"
        );
        recorded.segments.retain(|end| *end <= target_bytes);
        Ok(())
    }

    unsafe fn release(&self) -> Result<(), String> {
        if self.faults.release.swap(false, Ordering::AcqRel) {
            return Err("injected release failure".to_string());
        }
        let mut recorded = self.recorded.lock();
        recorded.segments.clear();
        recorded.released = true;
        Ok(())
    }
}

struct Fixture {
    memory: Arc<MemoryAuthority>,
    pools: ElasticKvPools,
    backing: FakeBacking,
}

impl Fixture {
    /// `kv_budget` is what the authority grants KV in total.
    fn new(kv_budget: usize) -> Self {
        // The host adapter gives KV half of its safe budget.
        let memory = MemoryAuthority::with_host_budget_for_test(2 * kv_budget);
        Self {
            pools: ElasticKvPools::new(memory.clone()),
            memory,
            backing: FakeBacking::default(),
        }
    }

    fn pool_with(
        &self,
        max_blocks: usize,
        floor_blocks: usize,
        shrink_idle: Duration,
        before_release: Option<ElasticKvBeforeRelease>,
    ) -> Arc<ElasticKvPool> {
        let backing = self.backing.clone();
        self.pools
            .create(
                ElasticKvRequest {
                    device_id: 0,
                    model_id: 7,
                    replica_id: 2,
                    geometry: ElasticKvGeometry {
                        bytes_per_block: BLOCK,
                        max_blocks,
                        floor_blocks,
                    },
                    policy: ElasticKvPolicy { shrink_idle },
                    before_release,
                },
                MemoryDomain::Host,
                GRANULARITY,
                move |_, _| Ok(Box::new(backing) as Box<dyn ElasticKvBacking>),
            )
            .unwrap()
    }

    fn pool(&self, max_blocks: usize, floor_blocks: usize) -> Arc<ElasticKvPool> {
        self.pool_with(max_blocks, floor_blocks, Duration::from_secs(60), None)
    }

    fn charged(&self) -> usize {
        self.memory.host.reserved_bytes()
    }
}

impl ElasticKvPools {
    /// For tests of the code around pools: a pool of 1 MiB blocks on the
    /// host domain, over a backing that maps nothing.
    pub(crate) fn create_for_test(
        &self,
        model_id: u32,
        replica_id: u32,
        max_blocks: usize,
        floor_blocks: usize,
    ) -> Arc<ElasticKvPool> {
        self.create(
            ElasticKvRequest {
                device_id: 0,
                model_id,
                replica_id,
                geometry: ElasticKvGeometry {
                    bytes_per_block: BLOCK,
                    max_blocks,
                    floor_blocks,
                },
                policy: ElasticKvPolicy::default(),
                before_release: None,
            },
            MemoryDomain::Host,
            GRANULARITY,
            |_, _| Ok(Box::new(FakeBacking::default()) as Box<dyn ElasticKvBacking>),
        )
        .unwrap()
    }
}

/// Take blocks in several reservations, so each maps its own segment.
fn take(pool: &ElasticKvPool, counts: &[usize]) -> Vec<u32> {
    counts
        .iter()
        .flat_map(|count| pool.allocate(*count).unwrap())
        .collect()
}

fn release(pool: &ElasticKvPool) {
    // SAFETY: the fake backing maps nothing.
    unsafe { pool.release_after_fence() }.unwrap();
}

fn manifest(serving: &str) -> Manifest {
    Manifest {
        project_name: "test-model".to_string(),
        framework: "gguf".to_string(),
        version: "1.0.0".to_string(),
        created_at: String::new(),
        model_file: "model.gguf".to_string(),
        format: Some("gguf".to_string()),
        model_type: None,
        task: None,
        metadata: Some(serde_yaml::from_str(serving).unwrap()),
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    }
}

#[test]
fn a_new_pool_maps_and_charges_only_its_floor() {
    let fixture = Fixture::new(512 * MIB);
    // Three blocks round up to two 2 MiB units.
    let pool = fixture.pool(1024, 3);
    assert_eq!(pool.mapped_bytes(), 4 * MIB);
    assert_eq!(fixture.backing.mapped(), 4 * MIB);
    assert_eq!(fixture.charged(), 4 * MIB);
    assert_eq!(pool.max_blocks(), 1024);
    assert_eq!(pool.base_address(), 0x1000_0000);
    release(&pool);
    assert_eq!(fixture.charged(), 0);
    assert!(fixture.backing.recorded.lock().released);
}

#[test]
fn blocks_come_lowest_first_and_cleared() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024, 4);
    assert_eq!(pool.allocate(3).unwrap(), vec![0, 1, 2]);
    pool.free(&[1]);
    // The hole below the frontier is used before a new block.
    assert_eq!(pool.allocate(2).unwrap(), vec![1, 3]);
    assert_eq!(
        fixture.backing.recorded.lock().zeroed,
        vec![(0, 3 * BLOCK), (BLOCK, BLOCK), (3 * BLOCK, BLOCK)],
        "neighbouring blocks clear as one range, and a reused block is cleared again"
    );
    assert_eq!(pool.mapped_bytes(), 4 * MIB, "the floor was enough");
    release(&pool);
}

#[test]
fn a_reservation_that_does_not_fit_maps_a_whole_step() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024, 4);
    assert_eq!(pool.allocate(5).unwrap(), vec![0, 1, 2, 3, 4]);
    // One block was missing; the pool mapped its 64 MiB step instead.
    assert_eq!(pool.mapped_bytes(), 68 * MIB);
    assert_eq!(fixture.charged(), 68 * MIB);
    assert_eq!(
        fixture.backing.recorded.lock().segments,
        vec![4 * MIB, 68 * MIB]
    );
    // A reservation larger than the step maps exactly what it needs.
    pool.allocate(295).unwrap();
    assert_eq!(pool.mapped_bytes(), 300 * MIB);
    // The step grows with the pool: a quarter of what is mapped.
    pool.allocate(1).unwrap();
    assert_eq!(pool.mapped_bytes(), 376 * MIB);
    assert_eq!(fixture.charged(), 376 * MIB);
    release(&pool);
}

#[test]
fn growth_falls_back_to_the_least_the_request_needs() {
    let fixture = Fixture::new(40 * MIB);
    let pool = fixture.pool(1024, 4);
    // 68 MiB does not fit the 40 MiB budget; 6 MiB does.
    assert_eq!(pool.allocate(5).unwrap().len(), 5);
    assert_eq!(pool.mapped_bytes(), 6 * MIB);
    assert_eq!(fixture.charged(), 6 * MIB);
    release(&pool);
}

#[test]
fn a_refused_growth_takes_nothing_and_asks_reclaim() {
    let fixture = Fixture::new(40 * MIB);
    let (sender, mut demands) = mpsc::channel(4);
    fixture.pools.install_growth_demand(sender);
    let pool = fixture.pool(1024, 4);
    assert_eq!(pool.allocate(4).unwrap(), vec![0, 1, 2, 3]);

    let error = pool.allocate(40).unwrap_err();
    assert!(error.contains("could not grow by"), "{error}");
    assert_eq!(pool.mapped_bytes(), 4 * MIB);
    assert_eq!(fixture.charged(), 4 * MIB);
    assert_eq!(
        demands.try_recv().unwrap(),
        KvGrowthDemand {
            model_id: 7,
            bytes: vec![(MemoryDomain::Host, 40 * MIB)],
        }
    );
    // Nothing was taken: the next block is still the lowest free one.
    pool.free(&[2]);
    assert_eq!(pool.allocate(1).unwrap(), vec![2]);
    release(&pool);
}

#[test]
fn the_pool_stops_at_its_worst_case() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(6, 2);
    assert_eq!(pool.allocate(6).unwrap().len(), 6);
    assert_eq!(
        pool.mapped_bytes(),
        6 * MIB,
        "never more than the address range"
    );
    let error = pool.allocate(1).unwrap_err();
    assert!(error.contains("is exhausted"), "{error}");
    release(&pool);
}

#[test]
fn an_idle_tail_returns_after_a_whole_window() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool_with(1024, 4, Duration::from_secs(60), None);
    let start = Instant::now();
    let blocks = take(&pool, &[5, 65]);
    assert_eq!(pool.mapped_bytes(), 132 * MIB);
    pool.free(&blocks[2..]);

    // Inside the window nothing moves.
    assert_eq!(
        pool.release_idle_tail(start + Duration::from_secs(30))
            .unwrap(),
        0
    );
    // The first window saw 70 blocks in use, which reach into the last
    // segment, so it keeps everything and starts a new window.
    assert_eq!(
        pool.release_idle_tail(start + Duration::from_secs(61))
            .unwrap(),
        0
    );
    assert_eq!(pool.mapped_bytes(), 132 * MIB);
    // The second window used two blocks: both upper segments return.
    assert_eq!(
        pool.release_idle_tail(start + Duration::from_secs(122))
            .unwrap(),
        128 * MIB
    );
    assert_eq!(pool.mapped_bytes(), 4 * MIB);
    assert_eq!(fixture.backing.mapped(), 4 * MIB);
    assert_eq!(fixture.charged(), 4 * MIB);
    release(&pool);
}

#[test]
fn a_shrink_keeps_live_blocks_and_the_floor() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool_with(1024, 4, Duration::from_secs(1), None);
    let start = Instant::now();
    let blocks = take(&pool, &[5, 65]);
    // Block 69 stays live in the last segment: nothing can be unmapped.
    pool.free(&blocks[..69]);
    assert_eq!(
        pool.release_idle_tail(start + Duration::from_secs(2))
            .unwrap(),
        0
    );
    assert_eq!(
        pool.release_idle_tail(start + Duration::from_secs(4))
            .unwrap(),
        0
    );
    assert!(pool.trim_candidate(Instant::now()).is_none());
    assert_eq!(pool.trim_to_blocks(0).unwrap(), 132);

    // With every block free the pool still keeps its floor.
    pool.free(&blocks[69..]);
    assert_eq!(pool.trim_to_blocks(0).unwrap(), 4);
    assert_eq!(pool.mapped_bytes(), 4 * MIB);
    assert_eq!(fixture.charged(), 4 * MIB);
    release(&pool);
}

#[test]
fn reclaim_trims_to_a_segment_end() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024, 4);
    let blocks = take(&pool, &[5, 64, 64]);
    assert_eq!(
        fixture.backing.recorded.lock().segments,
        vec![4 * MIB, 68 * MIB, 132 * MIB, 196 * MIB]
    );
    pool.free(&blocks[10..]);

    let now = Instant::now();
    let candidate = pool.trim_candidate(now).unwrap();
    assert_eq!(candidate.participant_id, pool.id());
    assert_eq!(candidate.current_block_count, 196);
    // Ten live blocks end inside the second segment.
    assert_eq!(candidate.target_block_count, 68);
    assert_eq!(candidate.alignment_blocks, 1);
    assert_eq!(candidate.bytes, vec![(MemoryDomain::Host, 128 * MIB)]);
    assert!(candidate.grew_ago.is_some());
    assert_eq!(fixture.pools.trim_candidates(7, now), vec![(2, candidate)]);
    assert!(fixture.pools.trim_candidates(8, now).is_empty());

    // 150 blocks lie inside the last segment: the pool gives the whole
    // segment and reports where it stopped.
    assert_eq!(pool.trim_to_blocks(150).unwrap(), 132);
    assert_eq!(fixture.charged(), 132 * MIB);
    // A target below the live blocks stops at their segment.
    assert_eq!(pool.trim_to_blocks(1).unwrap(), 68);
    assert_eq!(fixture.charged(), 68 * MIB);
    assert!(pool.trim_candidate(Instant::now()).is_none());

    let found = fixture.pools.find(pool.id()).unwrap();
    assert!(Arc::ptr_eq(&found, &pool));
    release(&pool);
}

#[test]
fn the_hook_runs_before_memory_is_unmapped_and_can_refuse() {
    let fixture = Fixture::new(512 * MIB);
    let refuse = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicU64::new(0));
    let backing = fixture.backing.clone();
    let hook = {
        let (refuse, calls) = (refuse.clone(), calls.clone());
        Box::new(move || {
            assert_eq!(backing.mapped(), 68 * MIB, "the tail is still mapped");
            calls.fetch_add(1, Ordering::Relaxed);
            if refuse.load(Ordering::Acquire) {
                Err("table upload failed".to_string())
            } else {
                Ok(())
            }
        }) as ElasticKvBeforeRelease
    };
    let pool = fixture.pool_with(1024, 4, Duration::from_secs(60), Some(hook));
    let blocks = pool.allocate(5).unwrap();
    pool.free(&blocks);

    assert_eq!(pool.trim_to_blocks(0).unwrap_err(), "table upload failed");
    assert_eq!(
        pool.mapped_bytes(),
        68 * MIB,
        "a refused shrink changes nothing"
    );
    assert_eq!(fixture.charged(), 68 * MIB);

    refuse.store(false, Ordering::Release);
    assert_eq!(pool.trim_to_blocks(0).unwrap(), 4);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    release(&pool);
}

#[test]
fn a_failed_unmap_keeps_its_charge_until_a_retry_succeeds() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024, 4);
    let blocks = pool.allocate(5).unwrap();
    pool.free(&blocks);

    fixture
        .backing
        .faults
        .release_tail
        .store(true, Ordering::Release);
    let error = pool.trim_to_blocks(0).unwrap_err();
    assert!(error.contains("could not unmap"), "{error}");
    // The tail is out of use but may still be mapped, so it stays charged
    // and reclaim is not offered it again.
    assert_eq!(pool.mapped_bytes(), 4 * MIB);
    assert_eq!(fixture.charged(), 68 * MIB);
    assert!(pool.trim_candidate(Instant::now()).is_none());
    assert_eq!(
        pool.allocate(4).unwrap(),
        vec![0, 1, 2, 3],
        "the floor still serves"
    );

    // The next growth first finishes the unmap, then maps again.
    assert_eq!(pool.allocate(1).unwrap(), vec![4]);
    assert_eq!(pool.mapped_bytes(), 68 * MIB);
    assert_eq!(fixture.charged(), 68 * MIB);
    assert_eq!(
        fixture.backing.recorded.lock().segments,
        vec![4 * MIB, 68 * MIB]
    );
    release(&pool);
    assert_eq!(fixture.charged(), 0);
}

#[test]
fn a_failed_mapping_returns_its_charge_unless_the_backing_kept_it() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024, 4);

    // Undone by the backing: the step fails, the least the request needs
    // is tried next and maps.
    *fixture.backing.faults.grow.lock() = Some(false);
    assert_eq!(pool.allocate(5).unwrap().len(), 5);
    assert_eq!(pool.mapped_bytes(), 6 * MIB);
    assert_eq!(fixture.charged(), 6 * MIB);

    // Not undone: the charge of the failed step stays until cleanup works.
    *fixture.backing.faults.grow.lock() = Some(true);
    let error = pool.allocate(2).unwrap_err();
    assert!(error.contains("injected map failure"), "{error}");
    assert_eq!(pool.mapped_bytes(), 6 * MIB);
    assert_eq!(fixture.charged(), 70 * MIB);
    // The retry cleans up first and returns that charge before mapping.
    assert_eq!(pool.allocate(2).unwrap(), vec![5, 6]);
    assert_eq!(pool.mapped_bytes(), 70 * MIB);
    assert_eq!(fixture.charged(), 70 * MIB);
    release(&pool);
}

#[test]
fn blocks_that_cannot_be_cleared_are_not_handed_out() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024, 4);
    assert_eq!(pool.allocate(3).unwrap(), vec![0, 1, 2]);
    pool.free(&[0]);
    fixture.backing.faults.zero.store(true, Ordering::Release);
    assert!(pool.allocate(2).unwrap_err().contains("could not clear"));
    assert_eq!(pool.allocate(2).unwrap(), vec![0, 3]);
    release(&pool);
}

#[test]
fn a_released_pool_hands_out_nothing_and_a_failed_release_keeps_the_charge() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024, 4);
    fixture
        .backing
        .faults
        .release
        .store(true, Ordering::Release);
    // SAFETY: the fake backing maps nothing.
    assert!(unsafe { pool.release_after_fence() }.is_err());
    assert_eq!(fixture.charged(), 4 * MIB);
    assert!(pool.allocate(1).unwrap_err().contains("is released"));
    assert!(pool.trim_candidate(Instant::now()).is_none());
    assert_eq!(
        pool.release_idle_tail(Instant::now() + Duration::from_secs(600))
            .unwrap(),
        0
    );

    release(&pool);
    assert_eq!(fixture.charged(), 0);
    // A second release is a no-op.
    release(&pool);
    drop(pool);
    assert!(fixture.pools.is_empty());
}

#[test]
fn a_failed_start_releases_what_it_took() {
    let fixture = Fixture::new(512 * MIB);
    *fixture.backing.faults.grow.lock() = Some(false);
    let backing = fixture.backing.clone();
    let result = fixture.pools.create(
        ElasticKvRequest {
            device_id: 0,
            model_id: 7,
            replica_id: 2,
            geometry: ElasticKvGeometry {
                bytes_per_block: BLOCK,
                max_blocks: 16,
                floor_blocks: 4,
            },
            policy: ElasticKvPolicy::default(),
            before_release: None,
        },
        MemoryDomain::Host,
        GRANULARITY,
        move |_, _| Ok(Box::new(backing) as Box<dyn ElasticKvBacking>),
    );
    assert!(result.err().unwrap().contains("could not map its floor"));
    assert_eq!(fixture.charged(), 0);
    assert!(fixture.backing.recorded.lock().released);
    assert!(fixture.pools.is_empty());
}

#[test]
fn geometry_is_checked_and_rounded_to_the_device_granularity() {
    let geometry = |bytes_per_block, max_blocks, floor_blocks| ElasticKvGeometry {
        bytes_per_block,
        max_blocks,
        floor_blocks,
    };
    assert_eq!(
        pool_extent(&geometry(3 * MIB / 2, 5, 1), GRANULARITY),
        Ok((8 * MIB, 2 * MIB))
    );
    // A floor above the worst case is the worst case; no floor is one block.
    assert_eq!(
        pool_extent(&geometry(MIB, 4, 9), GRANULARITY),
        Ok((4 * MIB, 4 * MIB))
    );
    assert_eq!(
        pool_extent(&geometry(MIB, 4, 0), GRANULARITY),
        Ok((4 * MIB, 2 * MIB))
    );
    assert!(pool_extent(&geometry(0, 4, 1), GRANULARITY).is_err());
    assert!(pool_extent(&geometry(MIB, 0, 1), GRANULARITY).is_err());
    assert!(pool_extent(&geometry(MIB, usize::MAX / 2, 1), GRANULARITY).is_err());
}

#[test]
fn live_resize_is_read_from_the_backend_serving_settings() {
    let policy = |serving: &str| ElasticKvPolicy::from_manifest(&manifest(serving), "llama_cpp");
    assert_eq!(policy("serving:\n  backend: llama_cpp\n"), Ok(None));
    assert_eq!(policy("other: 1\n"), Ok(None));
    assert_eq!(
        policy("serving:\n  llama_cpp:\n    live_resize: true\n"),
        Ok(Some(ElasticKvPolicy::default()))
    );
    assert_eq!(
        policy("serving:\n  llama_cpp:\n    live_resize: false\n"),
        Ok(None)
    );
    assert_eq!(
        policy("serving:\n  llama_cpp:\n    live_resize:\n      shrink_idle_seconds: 15\n"),
        Ok(Some(ElasticKvPolicy {
            shrink_idle: Duration::from_secs(15)
        }))
    );
    assert_eq!(
        policy("serving:\n  llama_cpp:\n    live_resize:\n      enabled: false\n"),
        Ok(None)
    );
    for (serving, expected) in [
        (
            "serving:\n  llama_cpp:\n    live_resizes: true\n",
            "metadata.serving.llama_cpp.live_resizes is not supported",
        ),
        (
            "serving:\n  llama_cpp:\n    live_resize: 5\n",
            "must be a boolean or an object",
        ),
        (
            "serving:\n  llama_cpp:\n    live_resize:\n      shrink_idle_seconds: 0\n",
            "must be a positive integer",
        ),
        (
            "serving:\n  llama_cpp:\n    live_resize:\n      shrink_idle_seconds: 3601\n",
            "must not exceed 3600",
        ),
        (
            "serving:\n  llama_cpp:\n    live_resize:\n      grow_utilization_percent: 80\n",
            "expected enabled or shrink_idle_seconds",
        ),
        (
            "serving:\n  llama_cpp:\n    live_resize:\n      enabled: false\n      shrink_idle_seconds: 5\n",
            "when enabled is false",
        ),
    ] {
        let error = policy(serving).unwrap_err();
        assert!(error.contains(expected), "{serving}: {error}");
    }
}

#[test]
fn room_held_for_a_request_is_mapped_before_it_starts() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024, 4);
    assert_eq!(pool.mapped_bytes(), 4 * MIB);

    // 100 blocks do not fit the floor: the pool maps them now.
    let room = pool.hold_room(100 * BLOCK).unwrap();
    assert_eq!(pool.mapped_bytes(), 100 * MIB);
    assert_eq!(fixture.charged(), 100 * MIB);
    // Neither reclaim nor the idle window takes held room.
    assert!(pool.trim_candidate(Instant::now()).is_none());
    assert_eq!(pool.trim_to_blocks(0).unwrap(), 100);
    assert_eq!(
        pool.release_idle_tail(Instant::now() + Duration::from_secs(120))
            .unwrap(),
        0
    );

    // The request's blocks come out of its room: nothing more is mapped,
    // and the 40 blocks it has not taken yet stay held.
    let blocks = pool.allocate(60).unwrap();
    assert_eq!(pool.mapped_bytes(), 100 * MIB);
    assert_eq!(pool.trim_to_blocks(0).unwrap(), 100);

    // The request ends: its blocks come back and its room is given up.
    pool.free(&blocks);
    drop(room);
    assert_eq!(pool.trim_to_blocks(0).unwrap(), 4);
    assert_eq!(fixture.charged(), 4 * MIB);
    release(&pool);
}

#[test]
fn a_request_without_room_is_refused_before_it_starts() {
    let fixture = Fixture::new(40 * MIB);
    let (sender, mut demands) = mpsc::channel(4);
    fixture.pools.install_growth_demand(sender);
    let pool = fixture.pool(1024, 4);

    // The 40 MiB the device has hold one request of 30 MiB, not two.
    let first = pool.hold_room(30 * BLOCK).unwrap();
    assert_eq!(pool.mapped_bytes(), 30 * MIB);
    let error = pool.hold_room(30 * BLOCK).err().unwrap();
    assert!(error.contains("could not grow by"), "{error}");
    assert_eq!(pool.mapped_bytes(), 30 * MIB);
    assert_eq!(
        demands.try_recv().unwrap(),
        KvGrowthDemand {
            model_id: 7,
            bytes: vec![(MemoryDomain::Host, 30 * MIB)],
        }
    );

    // When the first request has ended, its room serves the next one.
    drop(first);
    let second = pool.hold_room(30 * BLOCK).unwrap();
    assert_eq!(pool.mapped_bytes(), 30 * MIB);
    drop(second);
    release(&pool);
}

#[test]
fn requests_that_wait_for_a_slot_hold_no_more_than_the_pool() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(64, 4);
    // Three requests of 48 blocks are admitted; the pool holds 64.
    let rooms: Vec<_> = (0..3)
        .map(|_| pool.hold_room(48 * BLOCK).unwrap())
        .collect();
    assert_eq!(pool.mapped_bytes(), 64 * MIB);
    drop(rooms);
    release(&pool);
}

#[test]
fn a_request_plan_gives_its_pooled_kv_claim_to_the_pool() {
    let fixture = Fixture::new(512 * MIB);
    let owner = MemoryOwner::new(7, 2);
    let kv = |owner: MemoryOwner, bytes: usize| {
        MemoryClaim::runtime_allocation(
            MemoryDomain::Host,
            owner,
            MemoryAllocationClass::KvCache,
            "gguf:request-kv",
            bytes,
        )
    };
    let scratch = MemoryClaim::runtime(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::RequestTransient,
        MIB,
    );
    let mut plan = MemoryPlan::new();
    plan.push(kv(owner, 20 * BLOCK)).push(scratch.clone());

    // Without a pool the plan is the authority's as it stands.
    assert!(fixture.pools.hold_request_room(&plan).unwrap().is_none());

    let pool = fixture.pool(1024, 4);
    let (rest, room) = fixture.pools.hold_request_room(&plan).unwrap().unwrap();
    assert_eq!(rest.claims(), &[scratch]);
    assert_eq!(room.len(), 1);
    // 20 blocks did not fit the floor, so the pool mapped a growth step.
    assert_eq!(pool.mapped_bytes(), 68 * MIB);

    // Another replica's KV, and KV a backend holds itself, are not the
    // pool's to admit.
    let mut other = MemoryPlan::new();
    other.push(kv(MemoryOwner::new(7, 3), BLOCK));
    other.push(MemoryClaim::external(
        MemoryDomain::Host,
        owner,
        MemoryAllocationClass::KvCache,
        "own-kv",
        BLOCK,
    ));
    assert!(fixture.pools.hold_request_room(&other).unwrap().is_none());

    drop(room);
    release(&pool);
}

#[test]
fn live_resize_is_read_from_the_engine_s_own_key_first() {
    let read = |serving: &str| ElasticKvPolicy::read(&manifest(serving), "llama_cpp");
    assert_eq!(
        read("serving:\n  kv:\n    live_resize: true\n"),
        Ok(Some((ElasticKvPolicy::default(), ElasticKvSource::Engine)))
    );
    // Of the switch's thresholds only the idle time applies to this pool.
    assert_eq!(
        read(
            "serving:\n  kv:\n    live_resize:\n      shrink_idle_seconds: 15\n      \
             maximum_concurrency: 8\n      grow_utilization_percent: 70\n"
        ),
        Ok(Some((
            ElasticKvPolicy {
                shrink_idle: Duration::from_secs(15)
            },
            ElasticKvSource::Engine
        )))
    );
    assert_eq!(read("serving:\n  kv:\n    live_resize: false\n"), Ok(None));
    assert_eq!(
        read("serving:\n  llama_cpp:\n    live_resize: true\n"),
        Ok(Some((
            ElasticKvPolicy::default(),
            ElasticKvSource::BackendSection
        )))
    );
    // Both spellings in one package are refused, whatever they say.
    for both in [
        "serving:\n  kv:\n    live_resize: true\n  llama_cpp:\n    live_resize: true\n",
        "serving:\n  kv:\n    live_resize: false\n  llama_cpp:\n    live_resize: true\n",
    ] {
        assert_eq!(
            read(both),
            Err(
                "metadata.serving.kv.live_resize and metadata.serving.llama_cpp.live_resize are \
                 both set; keep metadata.serving.kv.live_resize"
                    .to_string()
            )
        );
    }
    assert_eq!(
        read("serving:\n  kv:\n    live_resize: 5\n"),
        Err("metadata.serving.kv.live_resize must be a boolean or an object".to_string())
    );
    assert_eq!(
        ElasticKvPolicy::from_manifest(
            &manifest("serving:\n  kv:\n    live_resize: true\n"),
            "llama_cpp"
        ),
        Ok(Some(ElasticKvPolicy::default()))
    );
}
