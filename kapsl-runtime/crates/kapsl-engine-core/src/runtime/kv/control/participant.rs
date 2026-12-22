//! A KV block pool whose memory the engine maps and this process imports.
//!
//! A backend inside the engine process takes its KV blocks from an
//! `ElasticKvPool`, which maps device memory itself and charges the memory
//! authority for it. A backend in a process of its own has no authority to
//! charge: the engine that started it owns the memory of the device. Such a
//! backend takes its blocks from the pool here. The pool registers with the
//! engine's KV control plane as a participant, the engine maps the memory
//! and hands its segments over, and the pool maps them at the same offsets
//! of its own address range.
//!
//! Both pools look the same to the host of the backend: a base address,
//! blocks handed out lowest first and cleared, room held for a request
//! until it ends. They differ in who decides the size:
//!
//! - this pool never maps memory on its own. It hands out the blocks the
//!   engine put in service and refuses the rest;
//! - the room of a request is a lease of the control plane. A lease the
//!   engine refuses is the demand that makes the engine grow the pool, so a
//!   request without room waits here until the growth has arrived or its
//!   time is up;
//! - the engine resizes in two stages each way, which a thread of the pool
//!   applies: map the new segments, then put their blocks in service; take
//!   the tail out of service, then unmap it.

use super::client::KvControlClient;
use crate::runtime::memory::{ElasticKvBeforeRelease, ElasticKvGeometry, LiveResize};
use kapsl_kv_abi::{
    KvAdapterProfile, KvAttachmentView, KvBackendCapabilities, KvCapacityGroup, KvCapacityModel,
    KvContractError, KvFeature, KvGroupReservation, KvMemoryDomain, KvParticipantRegistration,
    KvPoolResizeOperation, KvPoolResizeStage, KvProvisionalCandidate, KvProvisionalGrantRequest,
    KvReleaseCompletion, KvReserveRequest, KvResizeAckRequest, KvResizeActor, KvResizePollRequest,
    KvResizePollResult, KvSequenceKey, KvShard, KvSharedPoolAllocationMode, KvSharedPoolAttachment,
    KvSharedPoolDetachRequest, KvTopology, KvVmmSegmentDescriptor,
};
use parking_lot::{Condvar, Mutex};
use serde_json::Value;
use std::collections::BTreeSet;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

/// One call to the control plane waits this long at most.
const CONTROL_TIMEOUT: Duration = Duration::from_secs(10);
/// How often the pool asks the engine for a resize.
const RESIZE_POLL: Duration = Duration::from_millis(100);
/// How soon a request without room asks again when nothing here changed.
const ROOM_RECHECK: Duration = Duration::from_millis(250);
/// How long the engine keeps the memory of a pool aside before the pool
/// registers.
const GRANT_TTL_MS: u64 = 60_000;
/// Pauses between the attempts to settle a call whose answer was lost.
const RETRY_DELAYS: [Duration; 3] = [
    Duration::from_millis(50),
    Duration::from_millis(250),
    Duration::from_secs(1),
];
/// A pool registers under the name the engine announced, with this suffix.
const PARTICIPANT_SUFFIX: &str = "runner";
/// The lease of the blocks the host of the backend keeps for itself.
const OWN_BLOCKS_LEASE: &str = "pool-blocks";
const WARNING_INTERVAL: Duration = Duration::from_secs(5);

/// What maps the engine's memory into this process. Offsets and sizes are
/// bytes from the base of one address range, reserved for the whole pool.
pub trait KvSegmentMapper: Send + Sync {
    /// Address of byte 0, fixed for the life of the pool.
    fn base_address(&self) -> usize;

    /// Map the memory behind `handle` at `offset_bytes`, which is where the
    /// mapped part of the range ends.
    fn map(
        &self,
        handle: BorrowedFd<'_>,
        offset_bytes: usize,
        length_bytes: usize,
    ) -> Result<(), String>;

    /// Zero-fill mapped `(offset, bytes)` ranges and wait for the device.
    fn zero(&self, ranges: &[(usize, usize)]) -> Result<(), String>;

    /// Unmap everything from `target_bytes` up, after the device finished
    /// the work queued so far.
    ///
    /// # Safety
    /// Nothing may use the tail any more.
    unsafe fn unmap_tail(&self, target_bytes: usize) -> Result<(), String>;

    /// Unmap everything and give the address range back.
    ///
    /// # Safety
    /// Nothing may use the pool any more.
    unsafe fn release(&self) -> Result<(), String>;
}

/// What the engine tells a backend it started in a process of its own
/// about its KV control plane: the `kv_connection` of `initialize`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineKvConnection {
    /// `unix://<socket>` of the control plane.
    pub control_endpoint: String,
    /// The name the engine announced for the participants of the
    /// replica.
    pub participant_base: String,
    pub lease_ttl: Duration,
    /// Whether the engine resizes the replica's pool, and how.
    pub live_resize: LiveResize,
}

impl EngineKvConnection {
    /// Read the `kv_connection` an engine sends.
    pub fn parse(connection: &Value) -> Result<Self, String> {
        let text = |key: &str| {
            connection
                .get(key)
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
                .map(str::to_string)
                .ok_or_else(|| format!("kv_connection.{key} must be a non-empty string"))
        };
        let lease_ttl_ms = connection
            .get("lease_ttl_ms")
            .and_then(Value::as_u64)
            .filter(|milliseconds| *milliseconds > 0)
            .ok_or_else(|| "kv_connection.lease_ttl_ms must be a positive integer".to_string())?;
        let live_resize = match connection.get("live_resize") {
            None | Some(Value::Null) => LiveResize::Unset,
            Some(raw) => LiveResize::parse(raw, "kv_connection.live_resize")?,
        };
        Ok(Self {
            control_endpoint: text("kapsl_control_endpoint")?,
            participant_base: text("kapsl_participant_id")?,
            lease_ttl: Duration::from_millis(lease_ttl_ms),
            live_resize,
        })
    }
}

/// One pool to take from the engine.
pub struct ImportedKvPoolRequest {
    /// `unix://<socket>` of the engine's KV control plane.
    pub control_endpoint: String,
    /// The name the engine announced for the KV participants of this
    /// replica.
    pub participant_base: String,
    pub lease_ttl: Duration,
    /// The backend name the engine announced.
    pub backend: String,
    pub model_fingerprint: String,
    pub profile: KvAdapterProfile,
    /// `sha256:` and 64 lowercase hex digits over the geometry below.
    pub geometry_digest: String,
    pub memory_domain: KvMemoryDomain,
    /// The layout of the cache, with one cache group.
    pub topology: KvTopology,
    /// Tokens one block holds, as the control plane counts them.
    pub tokens_per_block: u32,
    /// `floor_blocks` stay mapped for the life of the pool. The engine
    /// starts the pool with them.
    pub geometry: ElasticKvGeometry,
    /// The engine keeps the pool at the size it starts with
    /// (`live_resize: false`). The pool then asks for its maximum at once,
    /// and is refused when the engine has not that much. Otherwise it
    /// starts at its floor and the engine grows it on demand.
    pub fixed_size: bool,
    pub before_release: Option<ElasticKvBeforeRelease>,
}

/// Why a request got no room.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvRoomRefusal {
    /// The engine has no memory for the request now.
    NoRoom(String),
    /// The pool cannot serve any request.
    Failed(String),
}

impl std::fmt::Display for KvRoomRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoRoom(reason) | Self::Failed(reason) => formatter.write_str(reason),
        }
    }
}

/// Room an admitted request holds in a pool until it ends: blocks the
/// engine keeps in service for it.
pub struct ImportedKvRoom {
    pool: Arc<ImportedKvPool>,
    room: u64,
}

impl Drop for ImportedKvRoom {
    fn drop(&mut self) {
        self.pool.give_back(self.room);
    }
}

struct Blocks {
    /// Blocks the engine put in service. The pool hands out none above.
    in_service: u32,
    /// Free block IDs below `frontier`.
    free: BTreeSet<u32>,
    /// One past the highest live block ID.
    frontier: u32,
    closed: bool,
}

#[derive(Default)]
struct Leases {
    /// The lease of the host's own blocks, held while a request holds room.
    own_blocks: Option<String>,
    /// The lease of each admitted request: `(room, lease)`.
    rooms: Vec<(u64, String)>,
    next_room: u64,
}

/// How far the engine's resizes are applied here.
struct Progress {
    mapped_blocks: u64,
    worker_generation: u64,
    scheduler_generation: u64,
    /// The shrink last reported as waiting for live blocks in its tail.
    deferred_generation: u64,
    last_contact: Instant,
    next_heartbeat: Instant,
    warned_at: Option<Instant>,
    released: bool,
}

/// What wakes the pool's thread and the requests that wait for room.
#[derive(Default)]
struct Signal {
    stop: AtomicBool,
    nudges: Mutex<u64>,
    nudged: Condvar,
    room_changes: Mutex<u64>,
    room_changed: Condvar,
}

impl Signal {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.nudge();
        self.room_may_be_free();
    }

    /// Have the pool's thread look for a resize now.
    fn nudge(&self) {
        *self.nudges.lock() += 1;
        self.nudged.notify_all();
    }

    /// Wait for a nudge that came after `seen`, for `limit` at most.
    fn wait_for_nudge(&self, seen: &mut u64, limit: Duration) {
        let mut nudges = self.nudges.lock();
        if *nudges == *seen && !self.stopped() {
            self.nudged.wait_for(&mut nudges, limit);
        }
        *seen = *nudges;
    }

    fn room_may_be_free(&self) {
        *self.room_changes.lock() += 1;
        self.room_changed.notify_all();
    }

    fn room_changes(&self) -> u64 {
        *self.room_changes.lock()
    }

    /// Wait for a change of room that came after `seen`, for `limit` at
    /// most.
    fn wait_for_room(&self, seen: u64, limit: Duration) {
        let mut changes = self.room_changes.lock();
        if *changes == seen {
            self.room_changed.wait_for(&mut changes, limit);
        }
    }
}

/// An attempt to settle an acknowledgement.
enum Settled {
    Done,
    /// The engine still offers the stage: acknowledge it again.
    Again,
}

/// A KV block pool of one model replica whose memory the engine owns.
pub struct ImportedKvPool {
    client: KvControlClient,
    participant_id: String,
    epoch: u64,
    binding_id: String,
    shard: KvShard,
    group_id: String,
    bytes_per_block: usize,
    tokens_per_block: u32,
    max_blocks: usize,
    reserved_blocks: usize,
    lease_ttl: Duration,
    base_address: usize,
    mapper: Box<dyn KvSegmentMapper>,
    before_release: Option<ElasticKvBeforeRelease>,
    blocks: Mutex<Blocks>,
    leases: Mutex<Leases>,
    progress: Mutex<Progress>,
    failure: Mutex<Option<String>>,
    signal: Arc<Signal>,
}

fn refused(what: &str, error: KvContractError) -> String {
    format!("the engine's KV control plane refused to {what}: {error}")
}

fn blocks_up(blocks: u64, alignment: u64) -> Option<u64> {
    blocks.div_ceil(alignment).checked_mul(alignment)
}

/// Map `segments`, which continue the mapped range at `from_bytes` and end
/// at `to_bytes`, each from the descriptor it names.
fn map_segments(
    mapper: &dyn KvSegmentMapper,
    segments: &[KvVmmSegmentDescriptor],
    handles: &[OwnedFd],
    from_bytes: u64,
    to_bytes: u64,
) -> Result<(), String> {
    let mut ordered = segments.iter().collect::<Vec<_>>();
    ordered.sort_by_key(|segment| segment.offset_bytes);
    let mut end = from_bytes;
    for segment in ordered {
        if segment.stripe != 0 || segment.offset_bytes != end {
            return Err(format!(
                "segment {} at byte {} does not continue the range mapped up to byte {end}",
                segment.segment_id, segment.offset_bytes
            ));
        }
        let handle = handles
            .get(segment.handle_index as usize)
            .ok_or_else(|| format!("segment {} came without its descriptor", segment.segment_id))?;
        let range = usize::try_from(segment.offset_bytes)
            .ok()
            .zip(usize::try_from(segment.length_bytes).ok())
            .ok_or_else(|| format!("segment {} lies beyond this platform", segment.segment_id))?;
        mapper
            .map(handle.as_fd(), range.0, range.1)
            .map_err(|error| format!("map segment {}: {error}", segment.segment_id))?;
        end = segment
            .offset_bytes
            .checked_add(segment.length_bytes)
            .ok_or_else(|| format!("segment {} overflows", segment.segment_id))?;
    }
    if end != to_bytes {
        return Err(format!(
            "the segments end at byte {end}, and the pool is mapped up to byte {to_bytes}"
        ));
    }
    Ok(())
}

impl ImportedKvPool {
    /// Take a pool of `request` from the engine: have the engine set its
    /// floor aside, register, map what the engine mapped, and report the
    /// mapping. `reserve` reserves the address range of the whole pool,
    /// given its size in bytes; nothing is mapped in it yet.
    ///
    /// The engine must have announced the backend before
    /// (`allow_provisional_launcher`), which it does for a pack it starts.
    pub fn attach(
        request: ImportedKvPoolRequest,
        reserve: impl FnOnce(usize) -> Result<Box<dyn KvSegmentMapper>, String>,
    ) -> Result<Arc<Self>, String> {
        let geometry = request.geometry;
        if geometry.bytes_per_block == 0
            || geometry.max_blocks == 0
            || request.tokens_per_block == 0
        {
            return Err("imported KV pool geometry contains a zero dimension".to_string());
        }
        if geometry.reserved_blocks >= geometry.max_blocks {
            return Err(format!(
                "imported KV pool keeps {} of its {} blocks to itself and leaves none to requests",
                geometry.reserved_blocks, geometry.max_blocks
            ));
        }
        let [group] = request.topology.cache_groups.as_slice() else {
            return Err("an imported KV pool holds exactly one cache group".to_string());
        };
        let group_id = group.group_id.clone();
        let layers = group.layers.clone();
        let shard = request.topology.shard;
        let bytes_per_block = geometry.bytes_per_block as u64;
        let domains = BTreeSet::from([request.memory_domain.clone()]);
        let client = KvControlClient::new(&request.control_endpoint, CONTROL_TIMEOUT)?;

        // The engine maps whole allocation granules, so the sizes of the
        // pool are multiples of what it says.
        let alignment = client
            .live_resize_alignment(domains.clone(), bytes_per_block)
            .map_err(|error| refused("tell the alignment of its pools", error))?
            .max(1);
        let too_large = || "imported KV pool size overflows this platform".to_string();
        let maximum = blocks_up(geometry.max_blocks as u64, alignment)
            .filter(|maximum| u32::try_from(*maximum).is_ok())
            .ok_or_else(too_large)?;
        let virtual_bytes = maximum
            .checked_mul(bytes_per_block)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(too_large)?;
        let floor = geometry
            .floor_blocks
            .max(geometry.reserved_blocks.saturating_add(1)) as u64;
        let floor = blocks_up(floor, alignment)
            .ok_or_else(too_large)?
            .min(maximum);
        // A pool the engine does not resize keeps all of it for its life.
        let floor = if request.fixed_size { maximum } else { floor };

        let pool_id = format!("{}.pool.0", request.backend);
        let grant = client
            .reserve_provisional(KvProvisionalGrantRequest {
                participant_base: request.participant_base.clone(),
                backend: request.backend.clone(),
                model_fingerprint: request.model_fingerprint.clone(),
                geometry_digest: request.geometry_digest.clone(),
                adapter_profile: request.profile.clone(),
                capacity_pool_id: pool_id.clone(),
                group_ids: BTreeSet::from([group_id.clone()]),
                memory_domains: domains,
                candidates: vec![KvProvisionalCandidate {
                    block_count: floor,
                    bytes_per_block,
                    effective_target_concurrency: if request.fixed_size {
                        geometry.max_sequences.max(1) as u64
                    } else {
                        1
                    },
                }],
                maximum_block_count: Some(maximum),
                stripe_count: None,
                ttl_ms: GRANT_TTL_MS,
            })
            .map_err(|error| refused("set the pool's memory aside", error))?;

        let participant_id = format!("{}:{PARTICIPANT_SUFFIX}", request.participant_base);
        let registration = KvParticipantRegistration {
            participant_id: participant_id.clone(),
            backend: request.backend.clone(),
            model_fingerprint: request.model_fingerprint.clone(),
            capabilities: KvBackendCapabilities::cuda_vmm_shared_pool()
                .with_feature(KvFeature::ExternalPoolAttachment)
                .with_feature(KvFeature::ParticipantBlockSelection)
                .with_feature(KvFeature::ProvisioningGrant),
            capacity_model: KvCapacityModel {
                groups: vec![KvCapacityGroup {
                    group_id: group_id.clone(),
                    pool_id,
                    allocation_granularity_tokens: request.tokens_per_block,
                    bytes_per_allocation: bytes_per_block,
                    memory_domains: vec![request.memory_domain.clone()],
                    max_allocations: Some(maximum),
                }],
            },
            adapter_profile: Some(request.profile.clone()),
            topology: Some(request.topology.clone()),
            provisioning_grant: Some(grant.proof),
        };
        let (receipt, handles) = match client.register(registration.clone()) {
            Ok(registered) => registered,
            Err(error) => {
                // The memory set aside is of no use to anybody else.
                let _ = client.cancel_provisional(&request.participant_base);
                return Err(refused("register the pool", error));
            }
        };
        receipt.validate_for(&registration).map_err(|error| {
            format!("the engine answered with a pool it did not ask for: {error}")
        })?;
        let [binding] = receipt.shared_pools.as_slice() else {
            return Err("the engine answered with more than one pool".to_string());
        };
        let elastic = binding
            .elastic
            .as_ref()
            .filter(|elastic| {
                binding.bytes_per_block == bytes_per_block
                    && binding.block_count == maximum
                    && binding.allocation_mode == KvSharedPoolAllocationMode::ParticipantManaged
                    && elastic.stripe_count.is_none()
            })
            .ok_or_else(|| {
                "the engine answered with a pool of another shape than the one registered"
                    .to_string()
            })?;
        let mapped_blocks = elastic.mapped_block_count;
        let in_service = u32::try_from(mapped_blocks).map_err(|_| too_large())?;
        let mapped_bytes = mapped_blocks
            .checked_mul(bytes_per_block)
            .ok_or_else(too_large)?;

        let mapper = reserve(virtual_bytes)?;
        let started = map_segments(
            mapper.as_ref(),
            &elastic.segments,
            &handles,
            0,
            mapped_bytes,
        )
        .and_then(|()| {
            // The mappings keep the memory alive from here on.
            drop(handles);
            client
                .attach(
                    &participant_id,
                    KvSharedPoolAttachment {
                        participant_epoch: receipt.participant_epoch,
                        binding_id: binding.binding_id.clone(),
                        shard,
                        profile: request.profile.clone(),
                        imported_bytes: virtual_bytes as u64,
                        mapped_bytes: Some(mapped_bytes),
                        views: layers
                            .into_iter()
                            .map(|layer| KvAttachmentView {
                                group_id: group_id.clone(),
                                layer,
                                stripe: 0,
                                offset_bytes: 0,
                                length_bytes: virtual_bytes as u64,
                            })
                            .collect(),
                    },
                )
                .and_then(|()| client.activate(&participant_id, receipt.participant_epoch))
                .map_err(|error| refused("put the pool in service", error))
        });
        if let Err(error) = started {
            // SAFETY: no block of this pool has been handed out.
            if let Err(release) = unsafe { mapper.release() } {
                log::error!(
                    "imported KV pool {participant_id} could not unmap after a failed start: {release}"
                );
            }
            return Err(format!(
                "imported KV pool {participant_id} could not start: {error}"
            ));
        }

        let now = Instant::now();
        let pool = Arc::new(Self {
            client,
            epoch: receipt.participant_epoch,
            binding_id: binding.binding_id.clone(),
            shard,
            group_id,
            bytes_per_block: geometry.bytes_per_block,
            tokens_per_block: request.tokens_per_block,
            max_blocks: geometry.max_blocks,
            reserved_blocks: geometry.reserved_blocks,
            lease_ttl: request.lease_ttl,
            base_address: mapper.base_address(),
            mapper,
            before_release: request.before_release,
            blocks: Mutex::new(Blocks {
                in_service,
                free: BTreeSet::new(),
                frontier: 0,
                closed: false,
            }),
            leases: Mutex::new(Leases::default()),
            progress: Mutex::new(Progress {
                mapped_blocks,
                worker_generation: 0,
                scheduler_generation: 0,
                deferred_generation: 0,
                last_contact: now,
                next_heartbeat: now + request.lease_ttl / 3,
                warned_at: None,
                released: false,
            }),
            failure: Mutex::new(None),
            signal: Arc::new(Signal::default()),
            participant_id,
        });
        let served = Arc::downgrade(&pool);
        let signal = Arc::clone(&pool.signal);
        std::thread::Builder::new()
            .name("kapsl-kv-pool".to_string())
            .spawn(move || serve(served, signal))
            .map_err(|error| format!("start the thread of an imported KV pool: {error}"))?;
        log::info!(
            "[imported-kv] {} attached: {} of {} blocks of {} bytes in service, floor {}",
            pool.participant_id,
            in_service,
            maximum,
            pool.bytes_per_block,
            floor
        );
        Ok(pool)
    }

    /// The name the pool registered under.
    pub fn id(&self) -> &str {
        &self.participant_id
    }

    /// Device address of block 0. Block `n` starts `n * bytes_per_block`
    /// above it, mapped or not.
    pub fn base_address(&self) -> usize {
        self.base_address
    }

    pub fn max_blocks(&self) -> usize {
        self.max_blocks
    }

    /// Blocks the engine has in service now.
    pub fn blocks_in_service(&self) -> usize {
        self.blocks.lock().in_service as usize
    }

    /// Why the pool hands out no more blocks, if it stopped.
    pub fn failure(&self) -> Option<String> {
        self.failure.lock().clone()
    }

    fn healthy(&self) -> Result<(), String> {
        match self.failure.lock().as_ref() {
            Some(failure) => Err(format!(
                "imported KV pool {} lost the engine's authority: {failure}",
                self.participant_id
            )),
            None => Ok(()),
        }
    }

    /// Stop handing out blocks: what the engine and this pool know of each
    /// other no longer agrees.
    fn fail(&self, error: String) {
        {
            let mut failure = self.failure.lock();
            if failure.is_none() {
                log::error!(
                    "imported KV pool {} hands out no more blocks: {error}",
                    self.participant_id
                );
                *failure = Some(error);
            }
        }
        // The requests that wait for room learn of it.
        self.signal.room_may_be_free();
    }

    fn block_bytes(&self, blocks: u64) -> u64 {
        blocks.saturating_mul(self.bytes_per_block as u64)
    }

    /// Take `count` zero-filled blocks, lowest IDs first. Takes none when
    /// the blocks in service cannot hold all of them.
    pub fn allocate(&self, count: usize) -> Result<Vec<u32>, String> {
        if count == 0 {
            return Ok(Vec::new());
        }
        self.healthy()?;
        let mut blocks = self.blocks.lock();
        if blocks.closed {
            return Err(format!(
                "imported KV pool {} is released",
                self.participant_id
            ));
        }
        let from_frontier = count.saturating_sub(blocks.free.len());
        let needed = (blocks.frontier as usize).saturating_add(from_frontier);
        let limit = (blocks.in_service as usize).min(self.max_blocks);
        if needed > limit {
            return Err(format!(
                "imported KV pool {} has {limit} blocks in service: {count} more do not fit",
                self.participant_id
            ));
        }
        let previous_frontier = blocks.frontier;
        let mut taken = Vec::with_capacity(count);
        while taken.len() < count {
            match blocks.free.pop_first() {
                Some(block) => taken.push(block),
                None => break,
            }
        }
        let from_frontier = (count - taken.len()) as u32;
        taken.extend(previous_frontier..previous_frontier + from_frontier);
        blocks.frontier = previous_frontier + from_frontier;

        // IDs are ascending, so neighbours clear as one range.
        let mut ranges = Vec::<(usize, usize)>::new();
        for block in &taken {
            let offset = *block as usize * self.bytes_per_block;
            match ranges.last_mut() {
                Some((start, bytes)) if *start + *bytes == offset => {
                    *bytes += self.bytes_per_block;
                }
                _ => ranges.push((offset, self.bytes_per_block)),
            }
        }
        if let Err(error) = self.mapper.zero(&ranges) {
            blocks.frontier = previous_frontier;
            blocks
                .free
                .extend(taken.into_iter().filter(|block| *block < previous_frontier));
            return Err(format!(
                "imported KV pool {} could not clear its blocks: {error}",
                self.participant_id
            ));
        }
        Ok(taken)
    }

    /// Give blocks back. Their memory stays mapped until the engine
    /// shrinks the pool.
    pub fn free(&self, freed: &[u32]) {
        let mut blocks = self.blocks.lock();
        for block in freed {
            if *block >= blocks.frontier || !blocks.free.insert(*block) {
                log::error!(
                    "imported KV pool {} was given back block {block}, which it had not handed out",
                    self.participant_id
                );
            }
        }
        while blocks
            .frontier
            .checked_sub(1)
            .is_some_and(|top| blocks.free.remove(&top))
        {
            blocks.frontier -= 1;
        }
    }

    /// Ask the engine for a lease of `blocks` under `key`. `None` when the
    /// engine has no room for it, which it then remembers as demand.
    fn reserve_lease(&self, key: &str, blocks: u32) -> Result<Option<String>, String> {
        let request = KvReserveRequest {
            sequence: KvSequenceKey {
                request_id: key.to_string(),
                sequence_id: key.to_string(),
            },
            groups: vec![KvGroupReservation {
                group_id: self.group_id.clone(),
                token_capacity: blocks.saturating_mul(self.tokens_per_block).max(1),
                minimum_blocks: Some(blocks),
            }],
            prefix: None,
            priority: 0,
            ttl_ms: Some(u64::try_from(self.lease_ttl.as_millis()).unwrap_or(u64::MAX)),
        };
        // The engine answers a repeated reservation with the lease it gave,
        // so a lost answer is settled by asking again.
        let mut delays = RETRY_DELAYS.iter();
        loop {
            match self.client.reserve(&self.participant_id, request.clone()) {
                Ok(lease) => return Ok(Some(lease.lease_id)),
                Err(KvContractError::CapacityExhausted { .. }) => return Ok(None),
                Err(KvContractError::Transport { message }) => match delays.next() {
                    Some(delay) => std::thread::sleep(*delay),
                    None => return Err(format!("reserve KV room: {message}")),
                },
                Err(error) => return Err(refused("lease KV room", error)),
            }
        }
    }

    /// Give a lease back. A lease that cannot be given back would be
    /// renewed with the others for ever, so that ends the pool.
    fn release_lease(&self, lease: &str) {
        let mut delays = RETRY_DELAYS.iter();
        loop {
            let released = self.client.release(
                &self.participant_id,
                lease,
                Some(KvReleaseCompletion::BackendSynchronized),
            );
            match released {
                // Not found: an earlier attempt, whose answer was lost, gave
                // it back, or the engine let it expire.
                Ok(()) | Err(KvContractError::NotFound { .. }) => return,
                Err(KvContractError::Transport { message }) => match delays.next() {
                    Some(delay) => std::thread::sleep(*delay),
                    None => return self.fail(format!("give KV lease {lease} back: {message}")),
                },
                Err(error) => return self.fail(refused("take a KV lease back", error)),
            }
        }
    }

    /// One attempt to lease room of `blocks`. `None` when the engine has no
    /// room now.
    fn try_room(self: &Arc<Self>, blocks: u32) -> Result<Option<ImportedKvRoom>, String> {
        let mut leases = self.leases.lock();
        // The blocks the host keeps count as leased while a request runs,
        // so the engine sees how full the pool is. Between requests the
        // pool holds no lease, which is when the engine may shrink it; the
        // floor keeps those blocks mapped.
        if leases.own_blocks.is_none() && self.reserved_blocks != 0 {
            let own = u32::try_from(self.reserved_blocks).unwrap_or(u32::MAX);
            match self.reserve_lease(OWN_BLOCKS_LEASE, own)? {
                Some(lease) => leases.own_blocks = Some(lease),
                None => return Ok(None),
            }
        }
        let room = leases.next_room;
        match self.reserve_lease(&format!("room-{room}"), blocks)? {
            Some(lease) => {
                leases.next_room += 1;
                leases.rooms.push((room, lease));
                Ok(Some(ImportedKvRoom {
                    pool: Arc::clone(self),
                    room,
                }))
            }
            None => Ok(None),
        }
    }

    /// Hold room for a request that will need `bytes` of blocks. A pool
    /// without room waits, for `wait` at most and while `cancelled` says
    /// no: the engine grows the pool for the refused lease when it can. The
    /// room stays the request's until the guard drops.
    pub fn hold_room(
        self: &Arc<Self>,
        bytes: usize,
        wait: Duration,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<ImportedKvRoom, KvRoomRefusal> {
        let most = self.max_blocks - self.reserved_blocks;
        let blocks = bytes.div_ceil(self.bytes_per_block).clamp(1, most);
        let blocks = u32::try_from(blocks).unwrap_or(u32::MAX);
        let until = Instant::now() + wait;
        loop {
            self.healthy().map_err(KvRoomRefusal::Failed)?;
            let seen = self.signal.room_changes();
            match self.try_room(blocks) {
                Ok(Some(room)) => return Ok(room),
                Ok(None) => {}
                Err(error) => {
                    self.fail(error.clone());
                    return Err(KvRoomRefusal::Failed(error));
                }
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() || cancelled() {
                self.give_back_own_blocks_when_idle();
                return Err(KvRoomRefusal::NoRoom(format!(
                    "imported KV pool {} has no room for {blocks} more blocks",
                    self.participant_id
                )));
            }
            // The growth the engine starts for the refused lease arrives
            // with the next poll.
            self.signal.nudge();
            self.signal.wait_for_room(seen, left.min(ROOM_RECHECK));
        }
    }

    fn give_back_own_blocks_when_idle(&self) {
        let mut leases = self.leases.lock();
        if leases.rooms.is_empty() {
            if let Some(lease) = leases.own_blocks.take() {
                self.release_lease(&lease);
            }
        }
    }

    fn give_back(&self, room: u64) {
        {
            let mut leases = self.leases.lock();
            let Some(index) = leases.rooms.iter().position(|(held, _)| *held == room) else {
                return;
            };
            let (_, lease) = leases.rooms.swap_remove(index);
            self.release_lease(&lease);
        }
        self.give_back_own_blocks_when_idle();
        self.signal.room_may_be_free();
    }

    /// Whether a call that failed with `error` may be tried again later:
    /// the engine keeps every lease for its whole lifetime, so an engine
    /// that does not answer is tolerated for two thirds of it.
    fn tolerate(
        &self,
        progress: &mut Progress,
        what: &str,
        error: KvContractError,
    ) -> Result<(), String> {
        let message = match error {
            KvContractError::Transport { message } => message,
            error => return Err(refused(what, error)),
        };
        let now = Instant::now();
        if now.saturating_duration_since(progress.last_contact) >= self.lease_ttl * 2 / 3 {
            return Err(format!(
                "the engine's KV control plane does not answer ({what}): {message}"
            ));
        }
        if progress
            .warned_at
            .is_none_or(|warned| now.saturating_duration_since(warned) >= WARNING_INTERVAL)
        {
            progress.warned_at = Some(now);
            log::warn!(
                "imported KV pool {}: could not {what} and will try again: {message}",
                self.participant_id
            );
        }
        Ok(())
    }

    /// Renew the leases of the pool when that is due.
    fn heartbeat(&self, progress: &mut Progress) -> Result<(), String> {
        let now = Instant::now();
        if now < progress.next_heartbeat {
            return Ok(());
        }
        match self.client.heartbeat(&self.participant_id) {
            Ok(()) => {
                progress.last_contact = now;
                progress.next_heartbeat = now + self.lease_ttl / 3;
                Ok(())
            }
            Err(error) => {
                progress.next_heartbeat = now + (self.lease_ttl / 3).min(Duration::from_secs(1));
                self.tolerate(progress, "renew its leases", error)
            }
        }
    }

    /// One resize poll. `None` when the engine did not answer in time.
    fn poll(
        &self,
        progress: &mut Progress,
        actor: KvResizeActor,
        applied_generation: u64,
    ) -> Result<Option<(KvResizePollResult, Vec<OwnedFd>)>, String> {
        let request = KvResizePollRequest {
            participant_epoch: self.epoch,
            actor,
            applied_generation,
        };
        match self.client.poll_resize(&self.participant_id, request) {
            Ok(polled) => {
                progress.last_contact = Instant::now();
                Ok(Some(polled))
            }
            Err(error) => self
                .tolerate(progress, "ask for a resize", error)
                .map(|()| None),
        }
    }

    /// The scheduler stage on offer, and whether any resize is under way.
    fn poll_scheduler(
        &self,
        progress: &mut Progress,
    ) -> Result<(Option<KvPoolResizeOperation>, bool), String> {
        let applied = progress.scheduler_generation;
        let Some((polled, handles)) = self.poll(progress, KvResizeActor::Scheduler, applied)?
        else {
            return Ok((None, false));
        };
        if !handles.is_empty() || polled.operations.len() > 1 {
            return Err(
                "the engine answered a scheduler poll with descriptors or several operations"
                    .to_string(),
            );
        }
        Ok((polled.operations.into_iter().next(), polled.pending))
    }

    /// Apply the worker stage on offer, if any, and say which it was.
    fn worker_turn(&self, progress: &mut Progress) -> Result<Option<KvPoolResizeStage>, String> {
        let actor = KvResizeActor::Worker { shard: self.shard };
        let applied = progress.worker_generation;
        let Some((polled, handles)) = self.poll(progress, actor, applied)? else {
            return Ok(None);
        };
        let mut operations = polled.operations;
        if operations.len() > 1 {
            return Err("the engine sent several worker operations for one pool".to_string());
        }
        let Some(operation) = operations.pop() else {
            return Ok(None);
        };
        self.apply_worker_stage(progress, &operation, &handles)?;
        Ok(Some(operation.stage))
    }

    fn check_operation(&self, operation: &KvPoolResizeOperation) -> Result<(), String> {
        operation
            .validate()
            .map_err(|error| format!("the engine sent a resize that is not valid: {error}"))?;
        if operation.participant_epoch != self.epoch
            || operation.binding_id != self.binding_id
            || operation.bytes_per_block != self.bytes_per_block as u64
            || operation.stripe_count.is_some()
        {
            return Err(format!(
                "resize generation {} is not addressed to this pool",
                operation.resize_generation
            ));
        }
        Ok(())
    }

    /// Map the segments of a growth, or unmap the tail of a shrink.
    fn apply_worker_stage(
        &self,
        progress: &mut Progress,
        operation: &KvPoolResizeOperation,
        handles: &[OwnedFd],
    ) -> Result<(), String> {
        self.check_operation(operation)?;
        let target = operation.target_block_count;
        match operation.stage {
            KvPoolResizeStage::MapWorkers => {
                if operation.from_block_count != progress.mapped_blocks {
                    return Err(format!(
                        "a growth starts at {} blocks, and {} are mapped",
                        operation.from_block_count, progress.mapped_blocks
                    ));
                }
                map_segments(
                    self.mapper.as_ref(),
                    &operation.segments,
                    handles,
                    self.block_bytes(operation.from_block_count),
                    self.block_bytes(target),
                )?;
            }
            KvPoolResizeStage::UnmapWorkers => {
                let in_service = u64::from(self.blocks.lock().in_service);
                if in_service != target {
                    return Err(format!(
                        "asked to unmap down to {target} blocks while {in_service} are in service"
                    ));
                }
                if let Some(before_release) = &self.before_release {
                    before_release()?;
                }
                let target_bytes = usize::try_from(self.block_bytes(target))
                    .map_err(|_| "a shrink ends beyond this platform".to_string())?;
                // SAFETY: the blocks above the target went out of service
                // when no live block lay there, the hook above cleared what
                // the host of the backend still pointed at, and the mapper
                // waits for the device's queued work before it unmaps.
                unsafe { self.mapper.unmap_tail(target_bytes) }?;
            }
            stage => {
                return Err(format!("the engine answered a worker poll with {stage:?}"));
            }
        }
        progress.mapped_blocks = target;
        self.acknowledge(operation, KvResizeActor::Worker { shard: self.shard })?;
        progress.worker_generation = operation.resize_generation;
        log::info!(
            "[imported-kv] {}: {:?} generation {}, {target} blocks mapped",
            self.participant_id,
            operation.stage,
            operation.resize_generation
        );
        Ok(())
    }

    /// Put the blocks of a growth in service, or take the tail of a shrink
    /// out of service. `false` when a shrink has to wait: live blocks still
    /// lie in its tail. The engine keeps the stage on offer, so the next
    /// turn finds it again, or finds that the engine took it back.
    fn apply_scheduler_stage(
        &self,
        progress: &mut Progress,
        operation: &KvPoolResizeOperation,
    ) -> Result<bool, String> {
        self.check_operation(operation)?;
        let target = u32::try_from(operation.target_block_count)
            .map_err(|_| "a resize ends beyond the blocks a pool can address".to_string())?;
        let growth = operation.stage == KvPoolResizeStage::ActivateScheduler;
        {
            let mut blocks = self.blocks.lock();
            if u64::from(blocks.in_service) != operation.from_block_count {
                return Err(format!(
                    "{:?} starts at {} blocks, and {} are in service",
                    operation.stage, operation.from_block_count, blocks.in_service
                ));
            }
            match operation.stage {
                KvPoolResizeStage::ActivateScheduler => {
                    if progress.mapped_blocks != operation.target_block_count {
                        return Err(format!(
                            "asked to put {target} blocks in service while {} are mapped",
                            progress.mapped_blocks
                        ));
                    }
                }
                KvPoolResizeStage::RetireScheduler => {
                    if blocks.frontier > target {
                        let frontier = blocks.frontier;
                        if progress.deferred_generation != operation.resize_generation {
                            progress.deferred_generation = operation.resize_generation;
                            log::warn!(
                                "imported KV pool {}: the shrink to {target} blocks waits, live \
                                 blocks reach up to block {frontier}",
                                self.participant_id
                            );
                        }
                        return Ok(false);
                    }
                }
                stage => {
                    return Err(format!(
                        "the engine answered a scheduler poll with {stage:?}"
                    ));
                }
            }
            blocks.in_service = target;
        }
        self.acknowledge(operation, KvResizeActor::Scheduler)?;
        progress.scheduler_generation = operation.resize_generation;
        log::info!(
            "[imported-kv] {}: {:?} generation {}, {target} blocks in service",
            self.participant_id,
            operation.stage,
            operation.resize_generation
        );
        if growth {
            // The room a waiting request was refused may be there now.
            self.signal.room_may_be_free();
        }
        Ok(true)
    }

    /// Whether the engine still offers the stage of `operation` to `actor`.
    fn still_offered(
        &self,
        operation: &KvPoolResizeOperation,
        actor: KvResizeActor,
    ) -> Result<bool, KvContractError> {
        let request = KvResizePollRequest {
            participant_epoch: self.epoch,
            actor,
            applied_generation: operation.resize_generation.saturating_sub(1),
        };
        let (polled, _handles) = self.client.poll_resize(&self.participant_id, request)?;
        Ok(polled.operations.iter().any(|offered| {
            offered.resize_generation == operation.resize_generation
                && offered.stage == operation.stage
                && offered.binding_id == operation.binding_id
        }))
    }

    /// Tell the engine that a stage is applied.
    ///
    /// An acknowledgement cannot simply be repeated: once it has arrived
    /// the stage moves on and a second copy no longer matches. So after an
    /// answer was lost, ask whether the engine still offers the stage and
    /// acknowledge again only if it does.
    fn acknowledge(
        &self,
        operation: &KvPoolResizeOperation,
        actor: KvResizeActor,
    ) -> Result<(), String> {
        let request = KvResizeAckRequest {
            participant_epoch: self.epoch,
            actor,
            binding_id: operation.binding_id.clone(),
            resize_generation: operation.resize_generation,
            stage: operation.stage,
            applied_block_count: operation.target_block_count,
        };
        let mut delays = RETRY_DELAYS.iter();
        let mut outcome_known = true;
        loop {
            let attempt = if outcome_known {
                self.client
                    .ack_resize(&self.participant_id, request.clone())
                    .map(|()| Settled::Done)
            } else {
                self.still_offered(operation, actor).map(|offered| {
                    if offered {
                        Settled::Again
                    } else {
                        Settled::Done
                    }
                })
            };
            match attempt {
                Ok(Settled::Done) => return Ok(()),
                Ok(Settled::Again) => outcome_known = true,
                Err(KvContractError::Transport { message }) => {
                    let Some(delay) = delays.next() else {
                        return Err(format!(
                            "acknowledge resize generation {}: {message}",
                            operation.resize_generation
                        ));
                    };
                    outcome_known = false;
                    std::thread::sleep(*delay);
                }
                Err(error) => return Err(refused("take a resize acknowledgement", error)),
            }
        }
    }

    /// Take one resize as far as it goes now.
    fn drive_resize(&self, progress: &mut Progress) -> Result<(), String> {
        let (operation, pending) = self.poll_scheduler(progress)?;
        if let Some(operation) = operation {
            // A shrink starts with the scheduler stage, a growth ends with
            // it.
            let shrink = operation.stage == KvPoolResizeStage::RetireScheduler;
            if self.apply_scheduler_stage(progress, &operation)? && shrink {
                self.worker_turn(progress)?;
            }
            return Ok(());
        }
        if pending && self.worker_turn(progress)? == Some(KvPoolResizeStage::MapWorkers) {
            if let (Some(operation), _) = self.poll_scheduler(progress)? {
                self.apply_scheduler_stage(progress, &operation)?;
            }
        }
        Ok(())
    }

    /// What the pool's thread does at each turn.
    fn service(&self) {
        if self.failure.lock().is_some() {
            return;
        }
        let served = {
            let mut progress = self.progress.lock();
            if progress.released {
                return;
            }
            self.heartbeat(&mut progress)
                .and_then(|()| self.drive_resize(&mut progress))
        };
        if let Err(error) = served {
            self.fail(error);
        }
    }

    /// Unmap the whole pool and hand its memory back to the engine. The
    /// pool hands out no block afterwards. A failed unmapping can be tried
    /// again.
    ///
    /// # Safety
    /// Nothing may use a block of this pool any more.
    pub unsafe fn release_after_fence(&self) -> Result<(), String> {
        self.signal.stop();
        self.blocks.lock().closed = true;
        {
            // The pool's thread is not inside a resize while this is held.
            let mut progress = self.progress.lock();
            if progress.released {
                return Ok(());
            }
            // SAFETY: the caller's contract.
            unsafe { self.mapper.release() }.map_err(|error| {
                format!(
                    "imported KV pool {} could not unmap its memory: {error}",
                    self.participant_id
                )
            })?;
            progress.mapped_blocks = 0;
            progress.released = true;
        }
        // The engine takes the memory back only from a participant without
        // leases.
        let held = {
            let mut leases = self.leases.lock();
            let mut held = leases
                .rooms
                .drain(..)
                .map(|(_, lease)| lease)
                .collect::<Vec<_>>();
            held.extend(leases.own_blocks.take());
            held
        };
        for lease in held {
            let _ = self.client.release(
                &self.participant_id,
                &lease,
                Some(KvReleaseCompletion::BackendSynchronized),
            );
        }
        let detached = self.client.detach(
            &self.participant_id,
            KvSharedPoolDetachRequest {
                participant_epoch: self.epoch,
                binding_ids: vec![self.binding_id.clone()],
                shard: self.shard,
                completion: KvReleaseCompletion::BackendSynchronized,
            },
        );
        if let Err(error) = detached {
            log::warn!(
                "imported KV pool {} could not hand its memory back, so the engine takes it \
                 when this process has ended: {error}",
                self.participant_id
            );
        }
        Ok(())
    }
}

impl Drop for ImportedKvPool {
    fn drop(&mut self) {
        self.signal.stop();
        if !self.progress.get_mut().released {
            log::error!(
                "imported KV pool {} was dropped before its memory was unmapped; the engine \
                 takes it back when this process has ended",
                self.participant_id
            );
        }
    }
}

/// The thread of one pool: it renews the leases and applies the resizes
/// the engine asks for, until the pool is released or dropped.
fn serve(pool: Weak<ImportedKvPool>, signal: Arc<Signal>) {
    let mut seen = 0;
    while !signal.stopped() {
        match pool.upgrade() {
            Some(pool) => pool.service(),
            None => return,
        }
        signal.wait_for_nudge(&mut seen, RESIZE_POLL);
    }
}
