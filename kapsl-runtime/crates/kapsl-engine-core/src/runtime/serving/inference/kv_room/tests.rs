use super::*;
use crate::runtime::memory::MemoryAuthority;
use kapsl_engine_api::{BinaryTensorPacket, TensorDtype};
use std::sync::atomic::{AtomicUsize, Ordering};

const MODEL: u32 = 7;

fn pools() -> Arc<ElasticKvPools> {
    Arc::new(ElasticKvPools::new(
        MemoryAuthority::with_host_budget_for_test(1 << 30),
    ))
}

fn refused() -> EngineError {
    EngineError::resource_exhausted("no room")
}

fn packet(byte: u8) -> BinaryTensorPacket {
    BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Uint8,
        data: vec![byte],
    }
}

/// Attempts that are refused `refusals` times and then succeed.
struct Attempts {
    refusals: usize,
    made: Arc<AtomicUsize>,
}

impl Attempts {
    fn new(refusals: usize) -> Self {
        Self {
            refusals,
            made: Arc::default(),
        }
    }

    fn attempt(&self) -> Result<u8, EngineError> {
        if self.made.fetch_add(1, Ordering::Relaxed) < self.refusals {
            Err(refused())
        } else {
            Ok(1)
        }
    }

    /// What a backend streams: the refusal is the first item.
    fn stream(&self) -> InferenceStream {
        let items = match self.attempt() {
            Ok(_) => vec![Ok(packet(1)), Ok(packet(2))],
            Err(error) => vec![Err(error)],
        };
        Box::pin(futures::stream::iter(items))
    }

    fn made(&self) -> usize {
        self.made.load(Ordering::Relaxed)
    }
}

fn wait(pools: &Arc<ElasticKvPools>, limit: Duration) -> Option<KvRoomWait> {
    KvRoomWait::new(Some(pools), MODEL, limit, None, &CancellationToken::new())
}

async fn bytes(stream: InferenceStream) -> Vec<Result<Vec<u8>, String>> {
    stream
        .map(|item| {
            item.map(|packet| packet.data)
                .map_err(|error| error.to_string())
        })
        .collect()
        .await
}

#[tokio::test]
async fn a_refused_request_runs_once_there_is_room() {
    let pools = pools();
    let _pool = pools.create_for_test(MODEL, 0, 64, 4);
    let wait = wait(&pools, KV_ROOM_WAIT);
    let attempts = Attempts::new(2);
    let result = KvRoomWait::run(wait.as_ref(), || async { attempts.attempt() }).await;
    assert_eq!(result.unwrap(), 1);
    assert_eq!(attempts.made(), 3);
    release(&_pool);
}

#[tokio::test]
async fn a_request_is_refused_when_its_wait_is_over() {
    let pools = pools();
    let pool = pools.create_for_test(MODEL, 0, 64, 4);
    let short = Duration::from_millis(20);
    let attempts = Attempts::new(usize::MAX);
    let result = KvRoomWait::run(wait(&pools, short).as_ref(), || async {
        attempts.attempt()
    })
    .await;
    assert!(matches!(result, Err(EngineError::ResourceExhausted { .. })));
    // Once at first and once more at the end of the wait.
    assert_eq!(attempts.made(), 2);

    // The request's own timeout is the limit when it is shorter.
    let timeout = KvRoomWait::new(
        Some(&pools),
        MODEL,
        KV_ROOM_WAIT,
        Some(20),
        &CancellationToken::new(),
    )
    .unwrap();
    assert!(timeout.until <= Instant::now() + short);
    release(&pool);
}

#[tokio::test]
async fn only_a_refusal_of_a_model_with_an_elastic_pool_is_waited_out() {
    let pools = pools();
    // No pool holds this model's KV.
    assert!(wait(&pools, KV_ROOM_WAIT).is_none());
    assert!(KvRoomWait::new(None, MODEL, KV_ROOM_WAIT, None, &CancellationToken::new()).is_none());
    let attempts = Attempts::new(1);
    assert!(KvRoomWait::run(None, || async { attempts.attempt() })
        .await
        .is_err());
    assert_eq!(attempts.made(), 1);

    let pool = pools.create_for_test(MODEL, 0, 64, 4);
    let made = AtomicUsize::new(0);
    let failed: Result<u8, _> = KvRoomWait::run(wait(&pools, KV_ROOM_WAIT).as_ref(), || async {
        made.fetch_add(1, Ordering::Relaxed);
        Err(EngineError::backend("broken"))
    })
    .await;
    assert!(matches!(failed, Err(EngineError::Backend { .. })));
    assert_eq!(made.load(Ordering::Relaxed), 1);

    // Nobody waits for a request its caller gave up.
    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let wait = KvRoomWait::new(Some(&pools), MODEL, KV_ROOM_WAIT, None, &cancelled);
    let attempts = Attempts::new(usize::MAX);
    assert!(
        KvRoomWait::run(wait.as_ref(), || async { attempts.attempt() })
            .await
            .is_err()
    );
    assert_eq!(attempts.made(), 1);
    release(&pool);
}

#[tokio::test]
async fn a_refused_stream_starts_again_and_loses_nothing() {
    let pools = pools();
    let pool = pools.create_for_test(MODEL, 0, 64, 4);
    let attempts = Arc::new(Attempts::new(2));
    let again = Arc::clone(&attempts);
    let stream = wait(&pools, KV_ROOM_WAIT)
        .unwrap()
        .relay(attempts.stream(), move || {
            let again = Arc::clone(&again);
            async move { Ok(again.stream()) }
        });
    assert_eq!(bytes(stream).await, [Ok(vec![1]), Ok(vec![2])]);
    assert_eq!(attempts.made(), 3);

    // A stream that started is relayed as it is, its errors too.
    let items = vec![Ok(packet(1)), Err(refused())];
    let stream = wait(&pools, KV_ROOM_WAIT)
        .unwrap()
        .relay(Box::pin(futures::stream::iter(items)), || async {
            panic!("a started stream is not started again")
        });
    assert_eq!(
        bytes(stream).await,
        [Ok(vec![1]), Err(refused().to_string())]
    );

    // A restart that fails for another reason says so.
    let refusal = || Box::pin(futures::stream::iter([Err(refused())])) as InferenceStream;
    let stream = wait(&pools, KV_ROOM_WAIT)
        .unwrap()
        .relay(refusal(), || async { Err(EngineError::backend("gone")) });
    assert_eq!(
        bytes(stream).await,
        [Err(EngineError::backend("gone").to_string())]
    );

    // And a wait that is over ends in the refusal.
    let stream = wait(&pools, Duration::from_millis(20))
        .unwrap()
        .relay(refusal(), move || async move { Ok(refusal()) });
    assert_eq!(bytes(stream).await, [Err(refused().to_string())]);
    release(&pool);
}

fn release(pool: &crate::runtime::memory::ElasticKvPool) {
    // SAFETY: the test pool maps nothing.
    unsafe { pool.release_after_fence() }.unwrap();
}
