//! Timeouts and limits of the bridge and of one request.

use crate::runtime::managed::bridge::{
    ManagedVllmBridgeError, DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_ERROR_BODY_BYTES,
    DEFAULT_MAX_SSE_BUFFER_BYTES, DEFAULT_POOL_IDLE_TIMEOUT,
};
use std::time::Duration;
use tokio::time::Instant;

/// Per-call deadlines. The asynchronous header deadline also covers acquiring
/// or establishing the pooled connection. `idle_body` is reset after every
/// upstream body chunk, while `total` is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ManagedVllmRequestTimeouts {
    pub(crate) headers: Duration,
    pub(crate) idle_body: Duration,
    pub(crate) total: Duration,
}

impl ManagedVllmRequestTimeouts {
    pub(crate) fn new(headers: Duration, idle_body: Duration, total: Duration) -> Self {
        Self {
            headers,
            idle_body,
            total,
        }
    }

    pub(super) fn validate(self) -> Result<Self, ManagedVllmBridgeError> {
        if self.headers.is_zero() || self.idle_body.is_zero() || self.total.is_zero() {
            return Err(ManagedVllmBridgeError::InvalidTimeout(
                "managed vLLM HTTP timeouts must be non-zero".to_string(),
            ));
        }
        if Instant::now().checked_add(self.total).is_none() {
            return Err(ManagedVllmBridgeError::InvalidTimeout(
                "managed vLLM total HTTP timeout exceeds the platform deadline range".to_string(),
            ));
        }
        Ok(self)
    }
}

impl Default for ManagedVllmRequestTimeouts {
    fn default() -> Self {
        Self {
            headers: Duration::from_secs(30),
            idle_body: Duration::from_secs(30),
            total: Duration::from_secs(600),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ManagedVllmBridgeConfig {
    pub(crate) connect_timeout: Duration,
    pub(crate) pool_idle_timeout: Duration,
    pub(crate) max_sse_buffer_bytes: usize,
    pub(crate) max_error_body_bytes: usize,
}

impl Default for ManagedVllmBridgeConfig {
    fn default() -> Self {
        Self {
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            pool_idle_timeout: DEFAULT_POOL_IDLE_TIMEOUT,
            max_sse_buffer_bytes: DEFAULT_MAX_SSE_BUFFER_BYTES,
            max_error_body_bytes: DEFAULT_MAX_ERROR_BODY_BYTES,
        }
    }
}

impl ManagedVllmBridgeConfig {
    pub(super) fn validate(self) -> Result<Self, ManagedVllmBridgeError> {
        if self.connect_timeout.is_zero() || self.pool_idle_timeout.is_zero() {
            return Err(ManagedVllmBridgeError::InvalidTimeout(
                "managed vLLM connection and pool timeouts must be non-zero".to_string(),
            ));
        }
        if self.max_sse_buffer_bytes == 0 || self.max_error_body_bytes == 0 {
            return Err(ManagedVllmBridgeError::InvalidLimit(
                "managed vLLM HTTP buffer limits must be non-zero".to_string(),
            ));
        }
        Ok(self)
    }
}
