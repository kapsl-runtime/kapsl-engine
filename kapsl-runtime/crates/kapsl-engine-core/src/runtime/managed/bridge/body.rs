//! Reading an upstream response body: raw chunks, the instrumented
//! stream, deadlines and cancellation, and bounded collection.

use crate::runtime::managed::bridge::{
    BodyCollectionTelemetry, ManagedVllmBridgeError, ManagedVllmBridgeTelemetry,
    ManagedVllmByteStream, CANCELLATION_POLL_INTERVAL,
};
use futures::Stream;
use hyper::body::{Bytes, HttpBody};
use hyper::Body;
use kapsl_engine_api::CancellationToken;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::time::Instant;

pub(super) fn decode_raw_body(
    body: Body,
    total_deadline: Instant,
    idle_body: Duration,
    cancellation: Option<CancellationToken>,
) -> ManagedVllmByteStream {
    Box::pin(futures::stream::try_unfold(
        (body, cancellation),
        move |(mut body, cancellation)| async move {
            next_body_chunk(&mut body, total_deadline, idle_body, cancellation.as_ref())
                .await
                .map(|chunk| chunk.map(|chunk| (chunk.to_vec(), (body, cancellation))))
        },
    ))
}

struct InstrumentedResponseStream {
    inner: ManagedVllmByteStream,
    telemetry: Option<Arc<ManagedVllmBridgeTelemetry>>,
    mode: &'static str,
    started: Instant,
    first_byte_seen: bool,
    terminal: bool,
}

impl Stream for InstrumentedResponseStream {
    type Item = Result<Vec<u8>, ManagedVllmBridgeError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Ok(bytes))) => {
                let received = Instant::now();
                if !self.first_byte_seen {
                    self.first_byte_seen = true;
                    if let Some(telemetry) = &self.telemetry {
                        telemetry.stage(self.mode, "first_upstream_byte", self.started.elapsed());
                        telemetry.stage(
                            self.mode,
                            "first_upstream_to_downstream",
                            received.elapsed(),
                        );
                    }
                }
                if let Some(telemetry) = &self.telemetry {
                    telemetry.relayed(self.mode, bytes.len());
                }
                Poll::Ready(Some(Ok(bytes)))
            }
            Poll::Ready(Some(Err(error))) => {
                self.terminal = true;
                if let Some(telemetry) = &self.telemetry {
                    telemetry.error(self.mode, &error);
                    if matches!(error, ManagedVllmBridgeError::Cancelled) {
                        telemetry.cancellation(self.mode);
                    }
                }
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                self.terminal = true;
                Poll::Ready(None)
            }
        }
    }
}

impl Drop for InstrumentedResponseStream {
    fn drop(&mut self) {
        if let Some(telemetry) = &self.telemetry {
            telemetry.stream_finished(self.mode);
            if !self.terminal {
                telemetry.cancellation(self.mode);
            }
        }
    }
}

pub(super) fn instrument_response_stream(
    inner: ManagedVllmByteStream,
    telemetry: Option<Arc<ManagedVllmBridgeTelemetry>>,
    mode: &'static str,
    started: Instant,
) -> ManagedVllmByteStream {
    if let Some(telemetry) = &telemetry {
        telemetry.stream_started(mode);
    }
    Box::pin(InstrumentedResponseStream {
        inner,
        telemetry,
        mode,
        started,
        first_byte_seen: false,
        terminal: false,
    })
}

pub(super) fn spawn_terminal_body_drain(
    mut body: Body,
    total_deadline: Instant,
    idle_body: Duration,
) {
    tokio::spawn(async move {
        loop {
            match next_body_chunk(&mut body, total_deadline, idle_body, None).await {
                Ok(Some(_)) => {}
                Ok(None) => return,
                Err(error) => {
                    log::debug!(
                        "managed vLLM terminal response-body drain stopped before EOF: {error}"
                    );
                    return;
                }
            }
        }
    });
}

pub(super) fn check_stream_control(
    total_deadline: Instant,
    cancellation: Option<&CancellationToken>,
) -> Result<(), ManagedVllmBridgeError> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(ManagedVllmBridgeError::Cancelled);
    }
    if Instant::now() >= total_deadline {
        return Err(ManagedVllmBridgeError::TotalTimeout);
    }
    Ok(())
}

pub(super) async fn next_body_chunk(
    body: &mut Body,
    total_deadline: Instant,
    idle_body: Duration,
    cancellation: Option<&CancellationToken>,
) -> Result<Option<Bytes>, ManagedVllmBridgeError> {
    check_stream_control(total_deadline, cancellation)?;
    let idle_deadline = (Instant::now() + idle_body).min(total_deadline);
    let next = body.data();
    tokio::pin!(next);
    loop {
        tokio::select! {
            result = &mut next => {
                return result
                    .transpose()
                    .map_err(|error| ManagedVllmBridgeError::Body(error.to_string()));
            }
            _ = tokio::time::sleep_until(idle_deadline) => {
                return if Instant::now() >= total_deadline {
                    Err(ManagedVllmBridgeError::TotalTimeout)
                } else {
                    Err(ManagedVllmBridgeError::IdleBodyTimeout)
                };
            }
            _ = tokio::time::sleep(CANCELLATION_POLL_INTERVAL), if cancellation.is_some() => {
                if cancellation.is_some_and(CancellationToken::is_cancelled) {
                    return Err(ManagedVllmBridgeError::Cancelled);
                }
            }
        }
    }
}

pub(super) async fn collect_body_bounded(
    mut body: Body,
    limit: usize,
    total_deadline: Instant,
    idle_body: Duration,
    cancellation: Option<CancellationToken>,
    metrics: BodyCollectionTelemetry,
) -> Result<Vec<u8>, ManagedVllmBridgeError> {
    let mut output = Vec::new();
    let mut first_byte_seen = false;
    while let Some(chunk) =
        next_body_chunk(&mut body, total_deadline, idle_body, cancellation.as_ref()).await?
    {
        if !first_byte_seen {
            first_byte_seen = true;
            if let Some(telemetry) = &metrics.telemetry {
                telemetry.stage(
                    metrics.mode,
                    "first_upstream_byte",
                    metrics.started.elapsed(),
                );
            }
        }
        let length = output
            .len()
            .checked_add(chunk.len())
            .ok_or(ManagedVllmBridgeError::ResponseBodyExceeded { limit })?;
        if length > limit {
            return Err(ManagedVllmBridgeError::ResponseBodyExceeded { limit });
        }
        output.extend_from_slice(&chunk);
    }
    Ok(output)
}
