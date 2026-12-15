use super::*;
use std::sync::Weak;

/// A pool with host memory behind its pointers, which records what the host
/// asks of it.
struct FakePool {
    blocks: Vec<u8>,
    table: Mutex<Vec<u32>>,
    block_size_tokens: u32,
    max_blocks_per_sequence: u32,
    sequences: Mutex<HashMap<u64, (usize, u32)>>,
    uploads: Mutex<Vec<bool>>,
    commits: AtomicU64,
    panics: bool,
}

impl NativeKvPool for FakePool {
    fn device_base(&self) -> *mut c_void {
        self.blocks.as_ptr() as *mut c_void
    }

    fn addressable_blocks(&self) -> usize {
        self.blocks.len()
    }

    fn table_pointer(&self) -> *mut u32 {
        self.table.lock().unwrap().as_mut_ptr()
    }

    fn reserve(
        &self,
        sequence_id: u64,
        slot: usize,
        tokens_needed: u32,
        upload: bool,
    ) -> Result<u32, String> {
        assert!(!self.panics, "pool bug");
        let logical = tokens_needed.div_ceil(self.block_size_tokens);
        if logical > self.max_blocks_per_sequence {
            return Err(format!("{logical} blocks exceed the sequence limit"));
        }
        self.sequences
            .lock()
            .unwrap()
            .insert(sequence_id, (slot, logical));
        self.uploads.lock().unwrap().push(upload);
        Ok(logical)
    }

    fn commit_sequences(&self) -> Result<(), String> {
        self.commits.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn release(&self, sequence_id: u64) {
        self.sequences.lock().unwrap().remove(&sequence_id);
    }

    fn contains(&self, sequence_id: u64) -> bool {
        self.sequences.lock().unwrap().contains_key(&sequence_id)
    }

    fn bytes(&self) -> u64 {
        self.blocks.len() as u64 * 1024
    }
}

#[derive(Default)]
struct Made {
    pools: Mutex<Vec<Weak<FakePool>>>,
}

struct FakePools {
    device_id: usize,
    model_id: u32,
    replica_id: u32,
    fail: bool,
    panics: bool,
    made: Arc<Made>,
}

impl NativeKvPools for FakePools {
    fn device_id(&self) -> usize {
        self.device_id
    }

    fn model_id(&self) -> u32 {
        self.model_id
    }

    fn replica_id(&self) -> u32 {
        self.replica_id
    }

    fn create(&self, geometry: &KvPoolGeometry) -> Result<Arc<dyn NativeKvPool>, String> {
        if self.fail {
            return Err("no device memory".to_string());
        }
        let entries = geometry.sequence_stride().unwrap() * geometry.max_sequences;
        let pool = Arc::new(FakePool {
            blocks: vec![0; geometry.requested_blocks],
            table: Mutex::new(vec![0; entries]),
            block_size_tokens: geometry.block_size_tokens as u32,
            max_blocks_per_sequence: geometry.max_blocks_per_sequence as u32,
            sequences: Mutex::new(HashMap::new()),
            uploads: Mutex::new(Vec::new()),
            commits: AtomicU64::new(0),
            panics: self.panics,
        });
        self.made.pools.lock().unwrap().push(Arc::downgrade(&pool));
        Ok(pool)
    }
}

const DEVICE: u32 = 1;
const MODEL: u32 = 7;
const REPLICA: u32 = 2;

fn pools() -> FakePools {
    FakePools {
        device_id: DEVICE as usize,
        model_id: MODEL,
        replica_id: REPLICA,
        fail: false,
        panics: false,
        made: Arc::default(),
    }
}

fn host_of(pools: FakePools) -> NativeKvHost {
    NativeKvHost::new(Box::new(pools)).expect("native KV host")
}

fn table(host: &NativeKvHost) -> &KapslNativeKvHostV1 {
    // SAFETY: the host's own table, which lives as long as the host.
    unsafe { KapslNativeKvHostV1::from_ptr(host.table().cast()) }.expect("a well-formed table")
}

fn geometry() -> KapslKvGeometryV1 {
    KapslKvGeometryV1 {
        struct_size: std::mem::size_of::<KapslKvGeometryV1>() as u32,
        device_id: DEVICE,
        requested_blocks: 64,
        block_size_tokens: 16,
        num_layers: 4,
        num_kv_heads: 2,
        key_head_dim: 64,
        value_head_dim: 64,
        element_bytes: 2,
        max_sequences: 3,
        max_blocks_per_sequence: 8,
        model_fingerprint: 0,
        flags: 0,
        reserved: 0,
    }
}

fn empty_pool() -> KapslKvPoolV1 {
    KapslKvPoolV1 {
        struct_size: 0,
        reserved: 0,
        pool_id: 0,
        device_base: std::ptr::null_mut(),
        addressable_blocks: 0,
        block_table_device: std::ptr::null_mut(),
        block_table_layer_stride: 0,
        block_table_sequence_stride: 0,
        sequence_slots: 0,
        reserved_tail: 0,
    }
}

fn create(table: &KapslNativeKvHostV1, geometry: &KapslKvGeometryV1) -> (i32, KapslKvPoolV1) {
    let mut pool = empty_pool();
    // SAFETY: the host's table and live arguments.
    let status = unsafe { (table.create_pool.unwrap())(table.user_data, geometry, &mut pool) };
    (status, pool)
}

fn request(request_id: u64, sequence_id: u64, slot: u32, tokens: u32) -> KapslKvReserveRequestV1 {
    KapslKvReserveRequestV1 {
        struct_size: std::mem::size_of::<KapslKvReserveRequestV1>() as u32,
        flags: KAPSL_KV_RESERVE_UPLOAD,
        model_id: MODEL,
        replica_id: REPLICA,
        request_id,
        sequence_id,
        sequence_slot: slot,
        tokens_needed: tokens,
    }
}

fn reserve(
    table: &KapslNativeKvHostV1,
    pool_id: u64,
    request: &KapslKvReserveRequestV1,
) -> (i32, u32) {
    let mut out = KapslKvReservationV1 {
        struct_size: 0,
        logical_blocks: 0,
        block_table_device: std::ptr::null_mut(),
    };
    // SAFETY: the host's table and live arguments.
    let status = unsafe { (table.reserve.unwrap())(table.user_data, pool_id, request, &mut out) };
    if status == KAPSL_KV_STATUS_OK {
        assert!(!out.block_table_device.is_null());
    }
    (status, out.logical_blocks)
}

fn sequence_call(
    call: Option<KapslKvSequenceFn>,
    table: &KapslNativeKvHostV1,
    pool: u64,
    seq: u64,
) -> i32 {
    // SAFETY: the host's table.
    unsafe { (call.unwrap())(table.user_data, pool, seq) }
}

fn destroy(table: &KapslNativeKvHostV1, pool_id: u64) -> i32 {
    // SAFETY: the host's table.
    unsafe { (table.destroy_pool.unwrap())(table.user_data, pool_id) }
}

/// A pool made during a model call, with the call over.
fn made_pool(host: &NativeKvHost) -> KapslKvPoolV1 {
    let _load = host.begin_model_call();
    let (status, pool) = create(table(host), &geometry());
    assert_eq!(status, KAPSL_KV_STATUS_OK);
    pool
}

#[test]
fn the_table_names_the_replica_it_serves() {
    let host = host_of(pools());
    let table = table(&host);
    assert_eq!(table.abi_version, KAPSL_NATIVE_KV_VERSION);
    assert_eq!(
        (table.device_id, table.model_id, table.replica_id),
        (DEVICE, MODEL, REPLICA)
    );
}

#[test]
fn a_pool_is_made_only_while_the_engine_loads_the_model() {
    let host = host_of(pools());
    let (status, pool) = create(table(&host), &geometry());
    assert_eq!(status, KAPSL_KV_STATUS_INVALID_ARGUMENT);
    assert_eq!(pool.pool_id, 0, "a refused call leaves its output alone");

    let pool = made_pool(&host);
    assert!(pool.is_well_formed());
    assert_eq!(pool.addressable_blocks, 64);
    assert_eq!(pool.block_table_layer_stride, 8);
    assert_eq!(pool.block_table_sequence_stride, 4 * 8);
    assert_eq!(pool.sequence_slots, 3);

    let (status, _) = create(table(&host), &geometry());
    assert_eq!(
        status, KAPSL_KV_STATUS_INVALID_ARGUMENT,
        "the model call is over"
    );
}

#[test]
fn a_geometry_the_engine_cannot_serve_is_refused() {
    let host = host_of(pools());
    let _load = host.begin_model_call();
    let table = table(&host);

    let mut wide = geometry();
    wide.element_bytes = 4;
    assert_eq!(create(table, &wide).0, KAPSL_KV_STATUS_UNSUPPORTED);

    let mut uneven = geometry();
    uneven.value_head_dim = 128;
    assert_eq!(create(table, &uneven).0, KAPSL_KV_STATUS_UNSUPPORTED);

    let mut flagged = geometry();
    flagged.flags = 1;
    assert_eq!(create(table, &flagged).0, KAPSL_KV_STATUS_INVALID_ARGUMENT);

    let mut elsewhere = geometry();
    elsewhere.device_id = DEVICE + 1;
    assert_eq!(
        create(table, &elsewhere).0,
        KAPSL_KV_STATUS_INVALID_ARGUMENT
    );

    // SAFETY: null arguments are refused before they are read.
    let status = unsafe {
        (table.create_pool.unwrap())(table.user_data, std::ptr::null(), std::ptr::null_mut())
    };
    assert_eq!(status, KAPSL_KV_STATUS_INVALID_ARGUMENT);
}

#[test]
fn a_reservation_needs_a_request_in_flight_on_this_replica() {
    let host = host_of(pools());
    let pool = made_pool(&host);
    let table = table(&host);
    let id = pool.pool_id;

    assert_eq!(
        reserve(table, id, &request(11, 1, 0, 20)).0,
        KAPSL_KV_STATUS_INVALID_ARGUMENT,
        "no request in flight"
    );

    let cancellation = CancellationToken::new();
    {
        let _requests = host.begin_requests(&[(11, None), (12, Some(cancellation.clone()))]);
        assert_eq!(
            reserve(table, id, &request(11, 1, 0, 20)),
            (KAPSL_KV_STATUS_OK, 2)
        );
        assert_eq!(
            reserve(table, id, &request(12, 2, 1, 1)),
            (KAPSL_KV_STATUS_OK, 1)
        );

        let mut other_model = request(11, 3, 2, 1);
        other_model.model_id = MODEL + 1;
        assert_eq!(
            reserve(table, id, &other_model).0,
            KAPSL_KV_STATUS_INVALID_ARGUMENT
        );
        let mut other_replica = request(11, 3, 2, 1);
        other_replica.replica_id = REPLICA + 1;
        assert_eq!(
            reserve(table, id, &other_replica).0,
            KAPSL_KV_STATUS_INVALID_ARGUMENT
        );

        assert_eq!(
            reserve(table, id, &request(11, 3, 3, 1)).0,
            KAPSL_KV_STATUS_INVALID_ARGUMENT,
            "slot 3 of a pool with 3 slots"
        );
        assert_eq!(
            reserve(table, id + 1000, &request(11, 3, 2, 1)).0,
            KAPSL_KV_STATUS_INVALID_ARGUMENT,
            "a pool this replica does not hold"
        );
        assert_eq!(
            reserve(table, id, &request(11, 3, 2, 16 * 9)).0,
            KAPSL_KV_STATUS_BACKEND_ERROR,
            "the pool refuses"
        );

        cancellation.cancel();
        assert_eq!(
            reserve(table, id, &request(12, 2, 1, 40)).0,
            KAPSL_KV_STATUS_CANCELLED
        );
    }
    assert_eq!(
        reserve(table, id, &request(11, 1, 0, 40)).0,
        KAPSL_KV_STATUS_INVALID_ARGUMENT,
        "the requests are over"
    );
}

#[test]
fn requests_that_overlap_reserve_each_under_its_own_id() {
    let host = host_of(pools());
    let pool = made_pool(&host);
    let table = table(&host);
    let id = pool.pool_id;

    let first = host.begin_requests(&[(21, None)]);
    let second = host.begin_requests(&[(22, None)]);
    for (request_id, slot) in [(21, 0), (22, 1), (21, 0)] {
        assert_eq!(
            reserve(table, id, &request(request_id, request_id, slot, 1)),
            (KAPSL_KV_STATUS_OK, 1)
        );
    }

    drop(first);
    assert_eq!(
        reserve(table, id, &request(21, 21, 0, 1)).0,
        KAPSL_KV_STATUS_INVALID_ARGUMENT,
        "the first request is over"
    );
    assert_eq!(
        reserve(table, id, &request(22, 22, 1, 1)),
        (KAPSL_KV_STATUS_OK, 1),
        "the second request goes on"
    );
    drop(second);
}

#[test]
fn a_reservation_asks_for_an_upload_only_when_the_pack_does() {
    let pools = pools();
    let made = Arc::clone(&pools.made);
    let host = host_of(pools);
    let pool = made_pool(&host);
    let table = table(&host);
    let _requests = host.begin_requests(&[(5, None)]);

    let mut later = request(5, 1, 0, 16);
    later.flags = 0;
    assert_eq!(reserve(table, pool.pool_id, &later).0, KAPSL_KV_STATUS_OK);
    assert_eq!(
        reserve(table, pool.pool_id, &request(5, 1, 0, 32)).0,
        KAPSL_KV_STATUS_OK
    );

    let fake = made.pools.lock().unwrap()[0].upgrade().unwrap();
    assert_eq!(*fake.uploads.lock().unwrap(), vec![false, true]);

    let mut table_out = std::ptr::null_mut();
    // SAFETY: the host's table and a live output.
    let status = unsafe { (table.commit.unwrap())(table.user_data, pool.pool_id, &mut table_out) };
    assert_eq!(status, KAPSL_KV_STATUS_OK);
    assert_eq!(table_out, pool.block_table_device);
    assert_eq!(fake.commits.load(Ordering::Relaxed), 1);
}

#[test]
fn sequences_are_touched_and_released_and_pools_destroyed() {
    let host = host_of(pools());
    let pool = made_pool(&host);
    let table = table(&host);
    let id = pool.pool_id;
    {
        let _requests = host.begin_requests(&[(9, None)]);
        assert_eq!(
            reserve(table, id, &request(9, 4, 0, 1)).0,
            KAPSL_KV_STATUS_OK
        );
    }
    assert_eq!(sequence_call(table.touch, table, id, 4), KAPSL_KV_STATUS_OK);
    assert_eq!(
        sequence_call(table.touch, table, id, 5),
        KAPSL_KV_STATUS_INVALID_ARGUMENT
    );

    let mut bytes = 0;
    // SAFETY: the host's table and a live output.
    let status = unsafe { (table.pool_bytes.unwrap())(table.user_data, id, &mut bytes) };
    assert_eq!((status, bytes), (KAPSL_KV_STATUS_OK, 64 * 1024));

    assert_eq!(
        sequence_call(table.release, table, id, 4),
        KAPSL_KV_STATUS_OK
    );
    assert_eq!(
        sequence_call(table.touch, table, id, 4),
        KAPSL_KV_STATUS_INVALID_ARGUMENT
    );

    assert_eq!(destroy(table, id), KAPSL_KV_STATUS_OK);
    assert_eq!(destroy(table, id), KAPSL_KV_STATUS_INVALID_ARGUMENT);
    assert_eq!(
        sequence_call(table.release, table, id, 4),
        KAPSL_KV_STATUS_INVALID_ARGUMENT
    );
}

#[test]
fn pool_ids_are_never_reused() {
    let host = host_of(pools());
    let first = made_pool(&host).pool_id;
    assert_eq!(destroy(table(&host), first), KAPSL_KV_STATUS_OK);
    let second = made_pool(&host).pool_id;
    let other = host_of(pools());
    let third = made_pool(&other).pool_id;
    assert!(first != second && second != third && first != third);
}

#[test]
fn a_pool_the_engine_cannot_make_is_a_backend_error() {
    let mut failing = pools();
    failing.fail = true;
    let host = host_of(failing);
    let _load = host.begin_model_call();
    let (status, pool) = create(table(&host), &geometry());
    assert_eq!(status, KAPSL_KV_STATUS_BACKEND_ERROR);
    assert_eq!(pool.pool_id, 0);
}

#[test]
fn a_panic_in_the_engine_is_reported_not_unwound_into_the_pack() {
    let mut panicking = pools();
    panicking.panics = true;
    let host = host_of(panicking);
    let pool = made_pool(&host);
    let _requests = host.begin_requests(&[(3, None)]);
    assert_eq!(
        reserve(table(&host), pool.pool_id, &request(3, 1, 0, 1)).0,
        KAPSL_KV_STATUS_PANIC
    );
}

#[test]
fn the_host_releases_the_pools_a_pack_left_behind() {
    let pools = pools();
    let made = Arc::clone(&pools.made);
    let host = host_of(pools);
    made_pool(&host);
    made_pool(&host);
    assert!(made
        .pools
        .lock()
        .unwrap()
        .iter()
        .all(|pool| pool.strong_count() == 1));
    drop(host);
    assert!(made
        .pools
        .lock()
        .unwrap()
        .iter()
        .all(|pool| pool.strong_count() == 0));
}

#[test]
fn a_pack_finds_the_kv_of_its_replica_through_the_host_table() {
    use crate::native::allocator::NativeBackendHost;
    use kapsl_backend_abi::{KapslBackendHostExtensionsV1, KapslSlice};

    let host = NativeBackendHost::with_allocator(None, None, DEVICE, MODEL, REPLICA, false)
        .with_native_kv(Some(host_of(pools())));
    // SAFETY: the host's table lives as long as the host.
    let extensions = unsafe { KapslBackendHostExtensionsV1::from_base(host.table()) }
        .expect("an extension query");
    let query = extensions.query_extension.unwrap();
    let ask = |name: &[u8], version| {
        // SAFETY: the host's query, with a name that lives through the call.
        unsafe {
            query(
                extensions.extension_user_data,
                KapslSlice::from_bytes(name),
                version,
            )
        }
    };
    assert!(ask(b"kapsl-kv-native", 2).is_null());
    assert!(ask(b"kapsl-kv", 1).is_null());
    // SAFETY: a table the host returned, alive as long as the host.
    let kv = unsafe { KapslNativeKvHostV1::from_ptr(ask(KAPSL_NATIVE_KV_EXTENSION_NAME, 1)) }
        .expect("the kapsl-kv-native v1 table");
    assert_eq!((kv.model_id, kv.replica_id), (MODEL, REPLICA));

    assert_eq!(create(kv, &geometry()).0, KAPSL_KV_STATUS_INVALID_ARGUMENT);
    let pool = {
        let _load = host.begin_model_call().unwrap();
        let (status, pool) = create(kv, &geometry());
        assert_eq!(status, KAPSL_KV_STATUS_OK);
        pool
    };
    {
        let _request = host.begin_requests([(21, None)]).unwrap();
        assert_eq!(
            reserve(kv, pool.pool_id, &request(21, 1, 0, 1)).0,
            KAPSL_KV_STATUS_OK
        );
    }
    assert_eq!(
        reserve(kv, pool.pool_id, &request(21, 1, 0, 40)).0,
        KAPSL_KV_STATUS_INVALID_ARGUMENT,
        "the request is over"
    );

    let without = NativeBackendHost::with_allocator(None, None, DEVICE, MODEL, REPLICA, false);
    // SAFETY: as above.
    let extensions = unsafe { KapslBackendHostExtensionsV1::from_base(without.table()) }.unwrap();
    let name = KapslSlice::from_bytes(KAPSL_NATIVE_KV_EXTENSION_NAME);
    // SAFETY: the host's query.
    let found =
        unsafe { (extensions.query_extension.unwrap())(extensions.extension_user_data, name, 1) };
    assert!(
        found.is_null(),
        "a replica without engine-owned KV offers none"
    );
}
