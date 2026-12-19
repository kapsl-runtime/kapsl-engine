//! Requests that wait for KV memory.
//!
//! A model whose KV lives in an elastic pool of the engine can be refused
//! memory for a request: the device has no room beside the requests that run
//! and the other models. That passes, because requests end and reclaim asks
//! other models for memory. So the request waits for a while before its
//! caller is told, as it would in the queue of a backend that has its own.

use super::InferenceStream;
use crate::runtime::memory::ElasticKvPools;
use futures::StreamExt;
use kapsl_engine_api::{CancellationToken, EngineError};
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long a request waits for KV memory before it is refused.
pub(super) const KV_ROOM_WAIT: Duration = Duration::from_secs(30);

/// The wait of one request.
pub(super) struct KvRoomWait {
    pools: Arc<ElasticKvPools>,
    until: Instant,
    cancellation: CancellationToken,
}

impl KvRoomWait {
    /// A wait of at most `limit`, or of the request's own `timeout_ms` when
    /// that is shorter. `None` for a model whose KV is not in one of `pools`.
    pub(super) fn new(
        pools: Option<&Arc<ElasticKvPools>>,
        model_id: u32,
        limit: Duration,
        timeout_ms: Option<u64>,
        cancellation: &CancellationToken,
    ) -> Option<Self> {
        let pools = pools.filter(|pools| pools.serves(model_id))?;
        let limit = timeout_ms.map_or(limit, |timeout| limit.min(Duration::from_millis(timeout)));
        Some(Self {
            pools: Arc::clone(pools),
            until: Instant::now() + limit,
            cancellation: cancellation.clone(),
        })
    }

    /// After a request failed with `error`: wait for room and return `true`
    /// when it should be tried again. A request is refused memory before it
    /// starts, so trying again runs nothing twice.
    async fn should_try_again(&self, error: &EngineError) -> bool {
        if !matches!(error, EngineError::ResourceExhausted { .. }) {
            return false;
        }
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return false;
        }
        tokio::select! {
            () = self.pools.room_may_be_free() => {}
            () = tokio::time::sleep(left) => {}
        }
        !self.cancellation.is_cancelled()
    }

    /// Run `request` until it is not refused memory, or the wait is over.
    pub(super) async fn run<T, F>(
        wait: Option<&Self>,
        mut request: impl FnMut() -> F,
    ) -> Result<T, EngineError>
    where
        F: Future<Output = Result<T, EngineError>>,
    {
        loop {
            let result = request().await;
            if let (Err(error), Some(wait)) = (&result, wait) {
                if wait.should_try_again(error).await {
                    continue;
                }
            }
            return result;
        }
    }

    /// `stream`, started again with `restart` while its first item says that
    /// the request was refused memory.
    pub(super) fn relay<F>(
        self,
        stream: InferenceStream,
        mut restart: impl FnMut() -> F + Send + 'static,
    ) -> InferenceStream
    where
        F: Future<Output = Result<InferenceStream, EngineError>> + Send,
    {
        let started = async move {
            let mut stream = stream;
            loop {
                let first = stream.next().await;
                if let Some(Err(error)) = &first {
                    // The refused attempt gives back its place first.
                    stream = Box::pin(futures::stream::empty());
                    if self.should_try_again(error).await {
                        match restart().await {
                            Ok(restarted) => stream = restarted,
                            Err(error) => {
                                stream = Box::pin(futures::stream::iter([Err(error)]));
                            }
                        }
                        continue;
                    }
                }
                return futures::stream::iter(first).chain(stream);
            }
        };
        Box::pin(futures::stream::once(started).flatten())
    }
}

#[cfg(test)]
mod tests;
