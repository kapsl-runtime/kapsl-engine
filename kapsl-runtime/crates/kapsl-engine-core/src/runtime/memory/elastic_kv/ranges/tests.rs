//! Byte ranges against a backing that maps nothing and a host budget, and a
//! random run against a model that keeps nothing but a list of live ranges.

use super::*;
use crate::runtime::memory::elastic_kv::{ElasticGrowError, MIN_GROWTH_STEP_BYTES};
use crate::runtime::memory::{KvGrowthDemand, MemoryAuthority};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::time::Duration;
use tokio::sync::mpsc;

const KIB: usize = 1 << 10;
const MIB: usize = 1 << 20;
const GRANULARITY: usize = 2 * MIB;
const BASE: usize = 0x1000_0000;
const RUNS: usize = 4;
const IDLE: Duration = Duration::from_secs(60);

/// What the next calls of the backing do.
#[derive(Default)]
struct Faults {
    /// Fail the next mapping; `true` also leaves it for the pool to clean up.
    grow: Option<bool>,
    release_tail: bool,
}

#[derive(Default)]
struct Recorded {
    /// Ends of the segments that take physical memory, ascending.
    segments: Vec<usize>,
    /// The `(offset, bytes)` the test holds. None may lose its memory.
    live: Vec<(usize, usize)>,
    faults: Faults,
    /// Bytes mapped each time the address was read.
    address_reads: Vec<usize>,
}

#[derive(Clone, Default)]
struct FakeBacking(Arc<Mutex<Recorded>>);

impl FakeBacking {
    fn mapped(&self) -> usize {
        self.0.lock().segments.last().copied().unwrap_or(0)
    }
}

impl ElasticKvBacking for FakeBacking {
    fn base_address(&self) -> Result<usize, String> {
        // Like the CUDA backing, which has no address while nothing is mapped.
        let mut recorded = self.0.lock();
        let mapped = recorded.segments.last().copied().unwrap_or(0);
        recorded.address_reads.push(mapped);
        if mapped == 0 {
            return Err(
                "GPU backing is not ready; initialization or cleanup is incomplete".to_string(),
            );
        }
        Ok(BASE)
    }

    fn grow_to(&self, target_bytes: usize) -> Result<(), ElasticGrowError> {
        let mut recorded = self.0.lock();
        assert!(target_bytes > recorded.segments.last().copied().unwrap_or(0));
        assert!(target_bytes.is_multiple_of(GRANULARITY));
        let fault = recorded.faults.grow.take();
        if fault != Some(false) {
            recorded.segments.push(target_bytes);
        }
        match fault {
            None => Ok(()),
            Some(backing_retained) => Err(ElasticGrowError {
                message: "injected map failure".to_string(),
                backing_retained,
            }),
        }
    }

    fn zero(&self, _ranges: &[(usize, usize)]) -> Result<(), String> {
        panic!("byte ranges are not cleared");
    }

    unsafe fn release_tail(&self, target_bytes: usize) -> Result<(), String> {
        let mut recorded = self.0.lock();
        assert!(
            target_bytes == 0 || recorded.segments.contains(&target_bytes),
            "a tail ends at a segment boundary"
        );
        for (offset, bytes) in &recorded.live {
            assert!(
                offset + bytes <= target_bytes,
                "unmapped the live range at {offset}"
            );
        }
        if std::mem::take(&mut recorded.faults.release_tail) {
            return Err("injected unmap failure".to_string());
        }
        recorded.segments.retain(|end| *end <= target_bytes);
        Ok(())
    }

    unsafe fn release(&self) -> Result<(), String> {
        self.0.lock().segments.clear();
        Ok(())
    }
}

struct Fixture {
    memory: Arc<MemoryAuthority>,
    pools: ElasticKvPools,
    backing: FakeBacking,
}

impl Fixture {
    /// `budget` is what the authority grants working memory in total.
    fn new(budget: usize) -> Self {
        // The host adapter gives each group of classes half of its budget.
        let memory = MemoryAuthority::with_host_budget_for_test(2 * budget);
        Self {
            pools: ElasticKvPools::new(memory.clone()),
            memory,
            backing: FakeBacking::default(),
        }
    }

    fn pool(&self, max_bytes: usize, floor_bytes: usize) -> Arc<ElasticRangePool> {
        let backing = self.backing.clone();
        self.pools
            .create_ranges(
                ElasticRangeRequest {
                    device_id: 0,
                    model_id: 7,
                    replica_id: 2,
                    class: MemoryAllocationClass::TransientWorkspace,
                    max_bytes,
                    floor_bytes,
                    grows_by_quarter: true,
                    max_runs: RUNS,
                    policy: ElasticKvPolicy { shrink_idle: IDLE },
                },
                MemoryDomain::Host,
                GRANULARITY,
                move |_, _| Ok(Box::new(backing) as Box<dyn ElasticKvBacking>),
            )
            .unwrap()
    }

    fn charged(&self) -> usize {
        self.memory.host.reserved_bytes()
    }
}

fn release(pool: &ElasticRangePool) {
    // SAFETY: the fake backing maps nothing.
    unsafe { pool.release_after_fence() }.unwrap();
}

#[test]
fn a_pool_without_a_floor_maps_nothing_until_it_is_used() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024 * MIB, 0);
    assert_eq!((pool.mapped_bytes(), fixture.charged()), (0, 0));
    assert!(pool.trim_candidate(Instant::now()).is_none());

    let address = pool.allocate(100, 64).unwrap();
    assert_eq!(address, BASE);
    assert_eq!(pool.mapped_bytes(), MIN_GROWTH_STEP_BYTES);
    assert_eq!(fixture.charged(), MIN_GROWTH_STEP_BYTES);
    assert_eq!(pool.free(address).unwrap(), 100);

    // Everything goes back, and the pool can grow again.
    assert_eq!(pool.trim_to_bytes(0).unwrap(), 0);
    assert_eq!((fixture.backing.mapped(), fixture.charged()), (0, 0));
    assert_eq!(pool.allocate(100, 64).unwrap(), BASE);
    release(&pool);
    assert_eq!(fixture.charged(), 0);
    assert!(pool.allocate(1, 1).unwrap_err().contains("is released"));
}

#[test]
fn a_floor_stays_mapped() {
    let fixture = Fixture::new(512 * MIB);
    // Three MiB round up to two 2 MiB units.
    let pool = fixture.pool(1024 * MIB, 3 * MIB);
    assert_eq!((pool.mapped_bytes(), fixture.charged()), (4 * MIB, 4 * MIB));
    let address = pool.allocate(5 * MIB, 256).unwrap();
    pool.free(address).unwrap();
    assert_eq!(pool.trim_to_bytes(0).unwrap(), 4 * MIB);
    release(&pool);
}

#[test]
fn a_floor_is_mapped_before_the_address_is_read() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024 * MIB, 3 * MIB);
    assert_eq!(fixture.backing.0.lock().address_reads, vec![4 * MIB]);
    assert_eq!(pool.allocate(100, 64).unwrap(), BASE);
    release(&pool);
}

#[test]
fn a_pool_without_a_floor_reads_its_address_once_something_is_mapped() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024 * MIB, 0);
    // Opening asks for no address: there is nothing mapped to have one.
    assert!(fixture.backing.0.lock().address_reads.is_empty());
    assert_eq!(pool.allocate(100, 64).unwrap(), BASE);
    assert_eq!(
        fixture.backing.0.lock().address_reads.last(),
        Some(&MIN_GROWTH_STEP_BYTES)
    );
    // Nothing was handed out at an address the pool does not know.
    assert!(pool
        .free(BASE + MIB)
        .unwrap_err()
        .contains("had not handed out"));
    release(&pool);
}

#[test]
fn a_pool_without_a_floor_keeps_its_address_when_it_gives_everything_back() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024 * MIB, 0);
    // Before anything is mapped, no address was handed out.
    assert!(pool.free(BASE).unwrap_err().contains("had not handed out"));
    // Room for a request maps before the first allocation.
    let room = pool.hold_room(8 * MIB).unwrap();
    assert!(pool.mapped_bytes() >= 8 * MIB);
    drop(room);
    assert_eq!(pool.trim_to_bytes(0).unwrap(), 0);
    assert_eq!((fixture.backing.mapped(), fixture.charged()), (0, 0));
    // The pool grows again from nothing and shrinks again.
    let address = pool.allocate(MIB, 256).unwrap();
    assert_eq!(address, BASE);
    assert_eq!(pool.free(address).unwrap(), MIB);
    assert_eq!(pool.trim_to_bytes(0).unwrap(), 0);
    assert_eq!((fixture.backing.mapped(), fixture.charged()), (0, 0));
    release(&pool);
    assert_eq!(fixture.charged(), 0);
}

#[test]
fn a_range_goes_to_the_lowest_hole_it_fits() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024 * MIB, 0);
    let take = |bytes, alignment| pool.allocate(bytes, alignment).unwrap() - BASE;
    assert_eq!(take(100, 64), 0);
    // The 28 bytes the alignment skips stay usable.
    assert_eq!(take(100, 64), 128);
    assert_eq!(take(100, 64), 256);
    assert_eq!(take(20, 4), 100);
    // Neighbouring holes become one.
    pool.free(BASE + 100).unwrap();
    pool.free(BASE + 128).unwrap();
    assert_eq!(take(156, 4), 100);
    pool.free(BASE).unwrap();
    // 101 bytes do not fit the hole of 100.
    assert_eq!(take(101, 1), 356);
    assert_eq!(take(100, 1), 0);
    release(&pool);
}

#[test]
fn a_wrong_size_alignment_or_address_changes_nothing() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(4 * MIB, 0);
    assert!(pool.allocate(0, 64).is_err());
    assert!(pool.allocate(64, 0).is_err());
    assert!(pool.allocate(64, 48).is_err());
    for bytes in [4 * MIB + 1, usize::MAX] {
        let error = pool.allocate(bytes, 64).unwrap_err();
        assert!(error.contains("is exhausted"), "{error}");
    }
    assert_eq!(pool.mapped_bytes(), 0);

    let address = pool.allocate(4 * MIB, 64).unwrap();
    for wrong in [0, BASE - 1, address + 1, usize::MAX] {
        assert!(pool.free(wrong).unwrap_err().contains("not handed out"));
    }
    pool.free(address).unwrap();
    assert!(pool.free(address).is_err(), "freed twice");
    release(&pool);
}

#[test]
fn the_largest_rooms_stay_mapped_until_their_requests_end() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024 * MIB, 0);
    let now = Instant::now();
    let large = pool.hold_room(100 * MIB).unwrap();
    assert_eq!(pool.mapped_bytes(), 100 * MIB);
    assert!(pool.trim_candidate(now).is_none());
    assert_eq!(pool.trim_to_bytes(0).unwrap(), 100 * MIB);
    // Five more requests, of which three can run beside the large one.
    let small = (0..5)
        .map(|_| pool.hold_room(10 * MIB).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(pool.kept_bytes(&pool.state.lock()), 130 * MIB);
    drop(large);
    assert_eq!(pool.kept_bytes(&pool.state.lock()), 40 * MIB);
    drop(small);

    let mapped = pool.mapped_bytes();
    let candidate = pool.trim_candidate(now).unwrap();
    assert_eq!(candidate.participant_id, pool.id());
    assert_eq!(candidate.current_block_count, mapped as u64);
    assert_eq!(candidate.target_block_count, 0);
    assert_eq!(candidate.bytes, vec![(MemoryDomain::Host, mapped)]);
    release(&pool);
}

#[test]
fn an_idle_pool_gives_everything_back_after_a_whole_window() {
    let fixture = Fixture::new(512 * MIB);
    let pool = fixture.pool(1024 * MIB, 0);
    let start = Instant::now();
    let address = pool.allocate(10 * MIB, 256).unwrap();
    pool.free(address).unwrap();
    assert_eq!(pool.release_idle_tail(start + IDLE / 2).unwrap(), 0);
    // The first window saw the range in use, the second one nothing.
    let first = start + IDLE + Duration::from_secs(1);
    assert_eq!(pool.release_idle_tail(first).unwrap(), 0);
    assert_eq!(
        pool.release_idle_tail(first + IDLE).unwrap(),
        MIN_GROWTH_STEP_BYTES
    );
    assert_eq!((pool.mapped_bytes(), fixture.charged()), (0, 0));
    release(&pool);
}

#[test]
fn a_refused_growth_takes_nothing_and_asks_reclaim() {
    let fixture = Fixture::new(40 * MIB);
    let (sender, mut demands) = mpsc::channel(4);
    fixture.pools.install_growth_demand(sender);
    let pool = fixture.pool(1024 * MIB, 0);
    let mut refused = |bytes| {
        assert_eq!(
            demands.try_recv().unwrap(),
            KvGrowthDemand {
                model_id: 7,
                bytes: vec![(MemoryDomain::Host, bytes)],
            }
        );
    };
    let error = pool.hold_room(50 * MIB).err().unwrap();
    assert!(error.contains("could not grow by"), "{error}");
    refused(50 * MIB);
    assert!(pool.allocate(60 * MIB, 64).is_err());
    refused(60 * MIB);
    assert_eq!((pool.mapped_bytes(), fixture.charged()), (0, 0));
    assert_eq!(pool.allocate(30 * MIB, 64).unwrap(), BASE);
    release(&pool);
}

/// What the pool must do, worked out the slow way.
#[derive(Default)]
struct Model {
    /// Live `(offset, bytes)`.
    live: Vec<(usize, usize)>,
    /// Rooms of the requests that run or wait.
    rooms: Vec<(ElasticRangeRoom, usize)>,
}

impl Model {
    /// The lowest aligned offset that overlaps no live range: the start of
    /// the region or the first aligned offset after some live range.
    fn place(&self, bytes: usize, alignment: usize) -> usize {
        std::iter::once(0)
            .chain(self.live.iter().map(|(offset, bytes)| offset + bytes))
            .map(|offset| (BASE + offset).next_multiple_of(alignment) - BASE)
            .filter(|offset| {
                self.live
                    .iter()
                    .all(|(start, length)| offset + bytes <= *start || start + length <= *offset)
            })
            .min()
            .unwrap()
    }

    fn held(&self, max_bytes: usize) -> usize {
        let mut rooms = self
            .rooms
            .iter()
            .map(|(_, bytes)| *bytes)
            .collect::<Vec<_>>();
        rooms.sort_unstable();
        rooms.iter().rev().take(RUNS).sum::<usize>().min(max_bytes)
    }

    fn kept(&self, max_bytes: usize) -> usize {
        self.live
            .iter()
            .map(|(offset, bytes)| offset + bytes)
            .fold(self.held(max_bytes), usize::max)
    }
}

/// Every step is checked against the model. The backing checks that no live
/// range is unmapped, also when an earlier unmap failed.
fn random_steps(seed: u64) {
    const MAX_BYTES: usize = 300 * MIB;
    let mut random = StdRng::seed_from_u64(seed);
    // Less than the pool may ask for, so that growth is refused at times.
    let fixture = Fixture::new(200 * MIB);
    let pool = fixture.pool(MAX_BYTES, 0);
    let mut model = Model::default();
    let mut now = Instant::now();

    for step in 0..2000 {
        let context = format!("seed {seed}, step {step}");
        let mapped = pool.mapped_bytes();
        match random.gen_range(0..100) {
            0..=44 => {
                let bytes = match random.gen_range(0..3) {
                    0 => random.gen_range(1..=4 * KIB),
                    1 => random.gen_range(1..=MIB),
                    _ => random.gen_range(1..=24 * MIB),
                };
                let alignment = 1 << random.gen_range(0..=16);
                let expected = model.place(bytes, alignment);
                match pool.allocate(bytes, alignment) {
                    Ok(address) => {
                        assert_eq!(address, BASE + expected, "{context}");
                        model.live.push((expected, bytes));
                    }
                    // Only memory that is not mapped can be refused.
                    Err(error) => {
                        assert!(expected + bytes > mapped, "{context}: {error}");
                    }
                }
            }
            45..=79 if !model.live.is_empty() => {
                let index = random.gen_range(0..model.live.len());
                let (offset, bytes) = model.live.swap_remove(index);
                assert_eq!(pool.free(BASE + offset), Ok(bytes), "{context}");
            }
            80..=84 => {
                let bytes = random.gen_range(1..=60 * MIB);
                match pool.hold_room(bytes) {
                    Ok(room) => model.rooms.push((room, bytes)),
                    Err(error) => {
                        let mut rooms = model
                            .rooms
                            .iter()
                            .map(|(_, bytes)| *bytes)
                            .chain([bytes])
                            .collect::<Vec<_>>();
                        rooms.sort_unstable();
                        let needed = rooms.iter().rev().take(RUNS).sum::<usize>();
                        assert!(needed > mapped, "{context}: {error}");
                    }
                }
            }
            85..=90 if !model.rooms.is_empty() => {
                let index = random.gen_range(0..model.rooms.len());
                drop(model.rooms.swap_remove(index));
            }
            91..=93 => {
                let target = random.gen_range(0..=MAX_BYTES);
                if let Ok(left) = pool.trim_to_bytes(target) {
                    assert_eq!(left, pool.mapped_bytes(), "{context}");
                    let segments = fixture.backing.0.lock().segments.clone();
                    let kept = model.kept(MAX_BYTES);
                    // One segment less would cut into what must stay, unless
                    // the target asked for no more.
                    let below = segments.iter().rev().nth(1).copied().unwrap_or(0);
                    assert!(left <= target || below < kept, "{context}");
                }
            }
            94..=96 => {
                now += Duration::from_secs(random.gen_range(1..=90));
                // An injected failure is an error here; the checks below hold
                // either way.
                let _ = pool.release_idle_tail(now);
            }
            97 => fixture.backing.0.lock().faults.grow = Some(random.gen()),
            98 => fixture.backing.0.lock().faults.release_tail = true,
            _ => {}
        }

        let mapped = pool.mapped_bytes();
        assert!(mapped >= model.kept(MAX_BYTES), "{context}");
        // What the backing holds is charged, also after a failed cleanup.
        let backed = fixture.backing.mapped();
        assert!(mapped <= backed, "{context}");
        assert_eq!(fixture.charged(), backed, "{context}");
        fixture.backing.0.lock().live.clone_from(&model.live);
    }

    fixture.backing.0.lock().faults = Faults::default();
    model.rooms.clear();
    for (offset, bytes) in std::mem::take(&mut model.live) {
        assert_eq!(pool.free(BASE + offset), Ok(bytes));
    }
    fixture.backing.0.lock().live.clear();
    // Nothing is lost between the ranges: the whole pool falls free.
    assert_eq!(pool.trim_to_bytes(0), Ok(0));
    assert_eq!((fixture.backing.mapped(), fixture.charged()), (0, 0));
    release(&pool);
}

#[test]
fn random_ranges_match_a_simple_model() {
    for seed in 0..8 {
        random_steps(seed);
    }
}
