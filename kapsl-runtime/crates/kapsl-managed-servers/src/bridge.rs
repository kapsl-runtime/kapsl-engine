//! Persistent HTTP clients and bounded SSE decoding for managed vLLM.
//!
//! The managed engine still has a synchronous one-shot inference contract, so
//! this bridge owns both a pooled blocking client for that compatibility path
//! and a pooled asynchronous client for readiness probes and streaming.  SSE
//! decoding directly polls the upstream Hyper body: there is deliberately no
//! intermediate task, channel, or thread, so downstream demand is the
//! backpressure mechanism.

use futures::Stream;
use hyper::client::HttpConnector;
use hyper::header::{HeaderMap, CONTENT_TYPE};
use hyper::http::uri::PathAndQuery;
use hyper::{Body, Client, Method, Request, StatusCode, Uri};
use kapsl_engine_api::CancellationToken;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;

mod body;
mod config;
mod connection;
mod error;
mod sse;
mod telemetry;
use body::*;
pub(crate) use config::*;
use connection::*;
pub(crate) use error::*;
use sse::*;
pub(crate) use telemetry::*;

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const DEFAULT_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(90);
const DEFAULT_MAX_SSE_BUFFER_BYTES: usize = 1024 * 1024;
const DEFAULT_MAX_ERROR_BODY_BYTES: usize = 1024 * 1024;
const CANCELLATION_POLL_INTERVAL: Duration = Duration::from_millis(25);

pub(crate) type ManagedVllmSseStream =
    Pin<Box<dyn Stream<Item = Result<Vec<u8>, ManagedVllmBridgeError>> + Send + 'static>>;

/// Raw HTTP response-body chunks. The stream polls Hyper directly, so dropping
/// it cancels the upstream body without an intermediate task or channel.
pub(crate) type ManagedVllmByteStream =
    Pin<Box<dyn Stream<Item = Result<Vec<u8>, ManagedVllmBridgeError>> + Send + 'static>>;

pub(crate) struct ManagedVllmBufferedResponse {
    pub(crate) status: StatusCode,
    pub(crate) headers: HeaderMap,
    pub(crate) body: Vec<u8>,
}

pub(crate) struct ManagedVllmRawResponse {
    pub(crate) status: StatusCode,
    pub(crate) headers: HeaderMap,
    pub(crate) body: ManagedVllmByteStream,
}

pub(crate) struct ManagedVllmSseResponse {
    pub(crate) status: StatusCode,
    pub(crate) headers: HeaderMap,
    pub(crate) events: ManagedVllmSseStream,
}

struct BodyCollectionTelemetry {
    telemetry: Option<Arc<ManagedVllmBridgeTelemetry>>,
    mode: &'static str,
    started: Instant,
}

/// Cloneable handle to two persistent connection pools for one managed child.
/// Cloning this type shares both pools; it does not construct new clients.
#[derive(Clone)]
pub(crate) struct ManagedVllmHttpBridge {
    origin: Arc<Uri>,
    blocking_client: ureq::Agent,
    async_client: Client<InstrumentedConnector, Body>,
    config: ManagedVllmBridgeConfig,
    telemetry: Option<Arc<ManagedVllmBridgeTelemetry>>,
}

impl ManagedVllmHttpBridge {
    fn record_request(&self, mode: &'static str, streaming: bool) {
        if let Some(telemetry) = &self.telemetry {
            telemetry.request(mode, streaming);
        }
    }

    fn record_stage(&self, mode: &'static str, stage: &'static str, elapsed: Duration) {
        if let Some(telemetry) = &self.telemetry {
            telemetry.stage(mode, stage, elapsed);
        }
    }

    fn record_error(&self, mode: &'static str, error: &ManagedVllmBridgeError) {
        if let Some(telemetry) = &self.telemetry {
            telemetry.error(mode, error);
            if matches!(error, ManagedVllmBridgeError::Cancelled) {
                telemetry.cancellation(mode);
            }
        }
    }

    pub(crate) fn new(endpoint: impl AsRef<str>) -> Result<Self, ManagedVllmBridgeError> {
        Self::with_config_and_telemetry(endpoint, ManagedVllmBridgeConfig::default(), None)
    }

    pub(crate) fn new_with_telemetry(
        endpoint: impl AsRef<str>,
        telemetry: Arc<ManagedVllmBridgeTelemetry>,
    ) -> Result<Self, ManagedVllmBridgeError> {
        Self::with_config_and_telemetry(
            endpoint,
            ManagedVllmBridgeConfig::default(),
            Some(telemetry),
        )
    }

    fn with_config_and_telemetry(
        endpoint: impl AsRef<str>,
        config: ManagedVllmBridgeConfig,
        telemetry: Option<Arc<ManagedVllmBridgeTelemetry>>,
    ) -> Result<Self, ManagedVllmBridgeError> {
        let config = config.validate()?;
        let origin = endpoint
            .as_ref()
            .parse::<Uri>()
            .map_err(|error| ManagedVllmBridgeError::InvalidEndpoint(error.to_string()))?;
        if origin.scheme_str() != Some("http") || origin.authority().is_none() {
            return Err(ManagedVllmBridgeError::InvalidEndpoint(
                "managed vLLM endpoint must be an absolute http:// origin".to_string(),
            ));
        }
        if origin.path() != "/" && !origin.path().is_empty() {
            return Err(ManagedVllmBridgeError::InvalidEndpoint(
                "managed vLLM endpoint must not contain a path".to_string(),
            ));
        }

        let blocking_client: ureq::Agent = ureq::Agent::config_builder()
            .max_idle_age(config.pool_idle_timeout)
            .max_idle_connections_per_host(16)
            .build()
            .into();

        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(config.connect_timeout));
        connector.set_nodelay(true);
        let async_client = Client::builder()
            .pool_idle_timeout(config.pool_idle_timeout)
            .pool_max_idle_per_host(16)
            .build(InstrumentedConnector {
                inner: connector,
                telemetry: telemetry.clone(),
            });

        Ok(Self {
            origin: Arc::new(origin),
            blocking_client,
            async_client,
            config,
            telemetry,
        })
    }

    /// Send a one-shot JSON request using the shared blocking connection pool.
    /// HTTP error statuses are returned to the caller as ordinary responses so
    /// the caller can preserve the upstream OpenAI error body.
    pub(crate) fn post_json_sync(
        &self,
        path: &str,
        body: &[u8],
        timeouts: ManagedVllmRequestTimeouts,
    ) -> Result<ureq::http::Response<ureq::Body>, ManagedVllmBridgeError> {
        const MODE: &str = "legacy";
        self.record_request(MODE, false);
        let started = Instant::now();
        let timeouts = timeouts.validate()?;
        let uri = self.uri(path)?;
        self.record_stage(MODE, "upstream_dispatch", started.elapsed());
        let response = self
            .blocking_client
            .post(uri.to_string())
            .header("content-type", "application/json")
            .config()
            .timeout_global(Some(timeouts.total))
            .timeout_per_call(Some(timeouts.total))
            .timeout_connect(Some(
                self.config
                    .connect_timeout
                    .min(timeouts.headers)
                    .min(timeouts.total),
            ))
            .timeout_recv_response(Some(timeouts.headers.min(timeouts.total)))
            .timeout_recv_body(Some(timeouts.idle_body.min(timeouts.total)))
            .http_status_as_error(false)
            .build()
            .send(body)
            .map_err(|error| map_ureq_error(error, false));
        match &response {
            Ok(response) => {
                self.record_stage(MODE, "upstream_headers", started.elapsed());
                if !response.status().is_success() {
                    self.record_error(
                        MODE,
                        &ManagedVllmBridgeError::UpstreamStatus {
                            status: StatusCode::from_u16(response.status().as_u16())
                                .expect("ureq returned a valid HTTP status"),
                            body: Vec::new(),
                        },
                    );
                }
            }
            Err(error) => self.record_error(MODE, error),
        }
        response
    }

    /// Probe an endpoint with the shared asynchronous client. Successful
    /// responses are drained so their connection can return to the pool.
    pub(crate) async fn check_health(
        &self,
        path: &str,
        timeouts: ManagedVllmRequestTimeouts,
        cancellation: Option<CancellationToken>,
    ) -> Result<(), ManagedVllmBridgeError> {
        const MODE: &str = "health";
        self.record_request(MODE, false);
        let timeouts = timeouts.validate()?;
        let started = Instant::now();
        let request = Request::builder()
            .method(Method::GET)
            .uri(self.uri(path)?)
            .body(Body::empty())
            .map_err(|error| ManagedVllmBridgeError::BuildRequest(error.to_string()))?;
        self.record_stage(MODE, "upstream_dispatch", started.elapsed());
        let response = self
            .send_async(request, timeouts, started, cancellation.as_ref(), MODE)
            .await?;
        let status = response.status();
        let body = collect_body_bounded(
            response.into_body(),
            self.config.max_error_body_bytes,
            started + timeouts.total,
            timeouts.idle_body,
            cancellation,
            BodyCollectionTelemetry {
                telemetry: self.telemetry.clone(),
                mode: MODE,
                started,
            },
        )
        .await;
        let body = match body {
            Ok(body) => body,
            Err(error) => {
                self.record_error(MODE, &error);
                return Err(error);
            }
        };
        if !status.is_success() {
            let error = ManagedVllmBridgeError::UpstreamStatus { status, body };
            self.record_error(MODE, &error);
            return Err(error);
        }
        Ok(())
    }

    /// Start an OpenAI-compatible SSE request. Only response headers are read
    /// eagerly. Each subsequent poll of `events` reads only enough upstream
    /// bytes to produce the next data event.
    pub(crate) async fn post_json_sse(
        &self,
        path: &str,
        body: Vec<u8>,
        timeouts: ManagedVllmRequestTimeouts,
        cancellation: Option<CancellationToken>,
    ) -> Result<ManagedVllmSseResponse, ManagedVllmBridgeError> {
        const MODE: &str = "async_translated";
        self.record_request(MODE, true);
        let timeouts = timeouts.validate()?;
        let started = Instant::now();
        let request = Request::builder()
            .method(Method::POST)
            .uri(self.uri(path)?)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .map_err(|error| ManagedVllmBridgeError::BuildRequest(error.to_string()))?;
        self.record_stage(MODE, "upstream_dispatch", started.elapsed());
        let response = self
            .send_async(request, timeouts, started, cancellation.as_ref(), MODE)
            .await?;
        let status = response.status();
        let headers = response.headers().clone();
        let body = response.into_body();
        let total_deadline = started + timeouts.total;

        if !status.is_success() {
            let body = collect_body_bounded(
                body,
                self.config.max_error_body_bytes,
                total_deadline,
                timeouts.idle_body,
                cancellation,
                BodyCollectionTelemetry {
                    telemetry: self.telemetry.clone(),
                    mode: MODE,
                    started,
                },
            )
            .await;
            let body = match body {
                Ok(body) => body,
                Err(error) => {
                    self.record_error(MODE, &error);
                    return Err(error);
                }
            };
            let error = ManagedVllmBridgeError::UpstreamStatus { status, body };
            self.record_error(MODE, &error);
            return Err(error);
        }

        Ok(ManagedVllmSseResponse {
            status,
            headers,
            events: instrument_response_stream(
                decode_sse_body(
                    body,
                    self.config.max_sse_buffer_bytes,
                    total_deadline,
                    timeouts.idle_body,
                    cancellation,
                ),
                self.telemetry.clone(),
                MODE,
                started,
            ),
        })
    }

    /// Send an OpenAI-compatible request and collect its body without treating
    /// non-success statuses as transport failures. This lets the caller relay
    /// the exact upstream status and JSON error shape. `maximum_body_bytes`
    /// bounds both successful and error responses.
    pub(crate) async fn post_json_buffered(
        &self,
        path: &str,
        body: Vec<u8>,
        timeouts: ManagedVllmRequestTimeouts,
        cancellation: Option<CancellationToken>,
        maximum_body_bytes: usize,
    ) -> Result<ManagedVllmBufferedResponse, ManagedVllmBridgeError> {
        const MODE: &str = "wire";
        self.record_request(MODE, false);
        if maximum_body_bytes == 0 {
            return Err(ManagedVllmBridgeError::InvalidLimit(
                "managed vLLM response body limit must be non-zero".to_string(),
            ));
        }
        let timeouts = timeouts.validate()?;
        let started = Instant::now();
        let request = Request::builder()
            .method(Method::POST)
            .uri(self.uri(path)?)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .map_err(|error| ManagedVllmBridgeError::BuildRequest(error.to_string()))?;
        self.record_stage(MODE, "upstream_dispatch", started.elapsed());
        let response = self
            .send_async(request, timeouts, started, cancellation.as_ref(), MODE)
            .await?;
        let status = response.status();
        let headers = response.headers().clone();
        let body = collect_body_bounded(
            response.into_body(),
            maximum_body_bytes,
            started + timeouts.total,
            timeouts.idle_body,
            cancellation,
            BodyCollectionTelemetry {
                telemetry: self.telemetry.clone(),
                mode: MODE,
                started,
            },
        )
        .await;
        let body = match body {
            Ok(body) => body,
            Err(error) => {
                self.record_error(MODE, &error);
                return Err(error);
            }
        };
        if let Some(telemetry) = &self.telemetry {
            telemetry.relayed(MODE, body.len());
        }
        if !status.is_success() {
            self.record_error(
                MODE,
                &ManagedVllmBridgeError::UpstreamStatus {
                    status,
                    body: Vec::new(),
                },
            );
        }
        Ok(ManagedVllmBufferedResponse {
            status,
            headers,
            body,
        })
    }

    /// Start a raw OpenAI-compatible response relay. Headers are returned
    /// eagerly for every HTTP status and body chunks remain demand-driven.
    pub(crate) async fn post_json_raw(
        &self,
        path: &str,
        body: Vec<u8>,
        timeouts: ManagedVllmRequestTimeouts,
        cancellation: Option<CancellationToken>,
    ) -> Result<ManagedVllmRawResponse, ManagedVllmBridgeError> {
        const MODE: &str = "wire";
        self.record_request(MODE, true);
        let timeouts = timeouts.validate()?;
        let started = Instant::now();
        let request = Request::builder()
            .method(Method::POST)
            .uri(self.uri(path)?)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .map_err(|error| ManagedVllmBridgeError::BuildRequest(error.to_string()))?;
        self.record_stage(MODE, "upstream_dispatch", started.elapsed());
        let response = self
            .send_async(request, timeouts, started, cancellation.as_ref(), MODE)
            .await?;
        let status = response.status();
        let headers = response.headers().clone();
        if !status.is_success() {
            self.record_error(
                MODE,
                &ManagedVllmBridgeError::UpstreamStatus {
                    status,
                    body: Vec::new(),
                },
            );
        }
        Ok(ManagedVllmRawResponse {
            status,
            headers,
            body: instrument_response_stream(
                decode_raw_body(
                    response.into_body(),
                    started + timeouts.total,
                    timeouts.idle_body,
                    cancellation,
                ),
                self.telemetry.clone(),
                MODE,
                started,
            ),
        })
    }

    fn uri(&self, path: &str) -> Result<Uri, ManagedVllmBridgeError> {
        let path_and_query = path
            .parse::<PathAndQuery>()
            .map_err(|error| ManagedVllmBridgeError::InvalidPath(error.to_string()))?;
        if !path_and_query.path().starts_with('/') {
            return Err(ManagedVllmBridgeError::InvalidPath(
                "managed vLLM request path must start with '/'".to_string(),
            ));
        }
        Uri::builder()
            .scheme(
                self.origin
                    .scheme()
                    .expect("validated managed vLLM origin has a scheme")
                    .clone(),
            )
            .authority(
                self.origin
                    .authority()
                    .expect("validated managed vLLM origin has an authority")
                    .clone(),
            )
            .path_and_query(path_and_query)
            .build()
            .map_err(|error| ManagedVllmBridgeError::InvalidPath(error.to_string()))
    }

    async fn send_async(
        &self,
        request: Request<Body>,
        timeouts: ManagedVllmRequestTimeouts,
        started: Instant,
        cancellation: Option<&CancellationToken>,
        mode: &'static str,
    ) -> Result<hyper::Response<Body>, ManagedVllmBridgeError> {
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            let error = ManagedVllmBridgeError::Cancelled;
            self.record_error(mode, &error);
            return Err(error);
        }
        let total_deadline = started + timeouts.total;
        let header_deadline = (started + timeouts.headers).min(total_deadline);
        let request = self.async_client.request(request);
        tokio::pin!(request);
        let result = loop {
            tokio::select! {
                result = &mut request => {
                    break result.map_err(|error| ManagedVllmBridgeError::Request(error.to_string()));
                }
                _ = tokio::time::sleep_until(header_deadline) => {
                    break if Instant::now() >= total_deadline {
                        Err(ManagedVllmBridgeError::TotalTimeout)
                    } else {
                        Err(ManagedVllmBridgeError::HeaderTimeout)
                    };
                }
                _ = tokio::time::sleep(CANCELLATION_POLL_INTERVAL), if cancellation.is_some() => {
                    if cancellation.is_some_and(CancellationToken::is_cancelled) {
                        break Err(ManagedVllmBridgeError::Cancelled);
                    }
                }
            }
        };
        match &result {
            Ok(_) => self.record_stage(mode, "upstream_headers", started.elapsed()),
            Err(error) => self.record_error(mode, error),
        }
        result
    }
}

#[cfg(test)]
mod tests;
