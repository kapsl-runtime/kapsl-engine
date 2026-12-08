//! The bridge's error type and how client errors map to it.

use hyper::StatusCode;
use std::error::Error;
use std::fmt;

#[derive(Debug)]
pub(crate) enum ManagedVllmBridgeError {
    InvalidEndpoint(String),
    InvalidPath(String),
    InvalidTimeout(String),
    InvalidLimit(String),
    BuildRequest(String),
    Request(String),
    HeaderTimeout,
    IdleBodyTimeout,
    TotalTimeout,
    Cancelled,
    Body(String),
    SseBufferExceeded { limit: usize },
    ResponseBodyExceeded { limit: usize },
    UpstreamStatus { status: StatusCode, body: Vec<u8> },
}

#[cfg(test)]
impl ManagedVllmBridgeError {
    pub(super) fn upstream_status(&self) -> Option<StatusCode> {
        match self {
            Self::UpstreamStatus { status, .. } => Some(*status),
            _ => None,
        }
    }

    pub(super) fn upstream_body(&self) -> Option<&[u8]> {
        match self {
            Self::UpstreamStatus { body, .. } => Some(body),
            _ => None,
        }
    }
}

impl fmt::Display for ManagedVllmBridgeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEndpoint(message)
            | Self::InvalidPath(message)
            | Self::InvalidTimeout(message)
            | Self::InvalidLimit(message)
            | Self::BuildRequest(message)
            | Self::Request(message)
            | Self::Body(message) => formatter.write_str(message),
            Self::HeaderTimeout => formatter.write_str("managed vLLM response headers timed out"),
            Self::IdleBodyTimeout => formatter.write_str("managed vLLM response body became idle"),
            Self::TotalTimeout => formatter.write_str("managed vLLM request timed out"),
            Self::Cancelled => formatter.write_str("managed vLLM request was cancelled"),
            Self::SseBufferExceeded { limit } => write!(
                formatter,
                "managed vLLM SSE event exceeded the {limit}-byte buffer limit"
            ),
            Self::ResponseBodyExceeded { limit } => write!(
                formatter,
                "managed vLLM response body exceeded the {limit}-byte buffer limit"
            ),
            Self::UpstreamStatus { status, .. } => {
                write!(formatter, "managed vLLM returned HTTP {status}")
            }
        }
    }
}

impl Error for ManagedVllmBridgeError {}

/// Preserve the timeout category reported by the blocking compatibility
/// client. Without this conversion, a request-scoped ureq timeout is flattened
/// into a generic backend error by the managed engine.
pub(crate) fn map_ureq_body_error(error: ureq::Error) -> ManagedVllmBridgeError {
    map_ureq_error(error, true)
}

pub(super) fn map_ureq_error(error: ureq::Error, reading_body: bool) -> ManagedVllmBridgeError {
    match error {
        ureq::Error::Timeout(timeout) => match timeout {
            ureq::Timeout::Global | ureq::Timeout::PerCall => ManagedVllmBridgeError::TotalTimeout,
            ureq::Timeout::RecvBody => ManagedVllmBridgeError::IdleBodyTimeout,
            // Resolution, connection, request upload, and response-header
            // deadlines all happen before a response body is available.
            _ => ManagedVllmBridgeError::HeaderTimeout,
        },
        ureq::Error::BodyExceedsLimit(limit) => ManagedVllmBridgeError::ResponseBodyExceeded {
            limit: usize::try_from(limit).unwrap_or(usize::MAX),
        },
        error if reading_body => ManagedVllmBridgeError::Body(error.to_string()),
        error => ManagedVllmBridgeError::Request(error.to_string()),
    }
}
