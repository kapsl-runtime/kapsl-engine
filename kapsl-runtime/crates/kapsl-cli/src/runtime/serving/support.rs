//! Shared serving-boundary helpers.

use crate::app::config::constants::PROVIDER_POLICY_ENV;
use crate::runtime::config::optional_env_var;
use crate::runtime::model::IdleReloadError;
use crate::DynError;
use kapsl_engine_api::{EngineError, InferenceRequest};
use kapsl_scheduler::{determine_priority, RequestMetadata as SchedulerRequestMetadata};
use std::net::IpAddr;
use warp::Reply;

pub(crate) fn env_flag(name: &str) -> bool {
    optional_env_var(name)
        .map(|value| {
            matches!(
                value.to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

pub(crate) fn provider_policy() -> String {
    optional_env_var(PROVIDER_POLICY_ENV)
        .unwrap_or_else(|| "fastest".to_string())
        .trim()
        .to_ascii_lowercase()
}

pub(crate) fn parse_bind_ip(raw: &str, fallback: IpAddr, field_name: &str) -> IpAddr {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return fallback;
    }
    match trimmed.parse::<IpAddr>() {
        Ok(addr) => addr,
        Err(error) => {
            log::warn!(
                "Invalid {} value `{}`: {}. Falling back to {}",
                field_name,
                trimmed,
                error,
                fallback
            );
            fallback
        }
    }
}

pub(crate) fn preflight_http_bind(http_bind: IpAddr, port: u16) -> Result<(), DynError> {
    use std::net::{SocketAddr, TcpListener};

    let addr = SocketAddr::new(http_bind, port);
    match TcpListener::bind(addr) {
        Ok(listener) => {
            drop(listener);
            Ok(())
        }
        Err(error) => {
            let mut message = format!("Failed to bind HTTP API on {}: {}", addr, error);
            if matches!(error.kind(), std::io::ErrorKind::AddrInUse) {
                message.push_str(
                    ". Another process is already using this port. Stop the other runtime or pick a different port with --metrics-port.",
                );
            }
            Err(message.into())
        }
    }
}

#[cfg(unix)]
pub(crate) fn preflight_ipc_socket(socket_path: &str) -> Result<(), DynError> {
    use std::os::unix::net::UnixStream;
    use std::path::Path;

    if !Path::new(socket_path).exists() {
        return Ok(());
    }

    if UnixStream::connect(socket_path).is_ok() {
        return Err(format!(
            "IPC socket path {} is already in use. Stop the other runtime or choose a different path with --socket.",
            socket_path
        )
        .into());
    }

    Ok(())
}

#[cfg(not(unix))]
pub(crate) fn preflight_ipc_socket(_socket_path: &str) -> Result<(), DynError> {
    Ok(())
}

pub(crate) fn redact_identifier_for_logs(raw: &str, expose_sensitive: bool) -> String {
    if expose_sensitive || raw == "-" || raw.is_empty() {
        return raw.to_string();
    }
    let prefix: String = raw.chars().take(4).collect();
    format!("{}...[redacted]", prefix)
}

pub(crate) fn reply_into_response<R: Reply>(reply: R) -> warp::reply::Response {
    reply.into_response()
}

pub(crate) fn status_code_for_engine_error(error: &EngineError) -> warp::http::StatusCode {
    use warp::http::StatusCode;

    match error {
        EngineError::InvalidInput { .. } => StatusCode::BAD_REQUEST,
        EngineError::ModelNotLoaded => StatusCode::SERVICE_UNAVAILABLE,
        EngineError::Overloaded { .. } | EngineError::ResourceExhausted { .. } => {
            StatusCode::TOO_MANY_REQUESTS
        }
        EngineError::TimeoutError { .. } => StatusCode::GATEWAY_TIMEOUT,
        EngineError::Cancelled { .. } => StatusCode::REQUEST_TIMEOUT,
        EngineError::Backend { .. }
        | EngineError::ModelLoadError { .. }
        | EngineError::InferenceError { .. } => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// HTTP status and JSON body for a request whose idle-unloaded model could
/// not be reloaded. Memory that is in use is a temporary condition, so it is
/// 503 with a retry hint rather than the 429 used for request shedding.
pub(crate) fn idle_reload_error_reply(
    error: &IdleReloadError,
) -> (warp::http::StatusCode, serde_json::Value) {
    use warp::http::StatusCode;

    let (status, reason) = match error {
        IdleReloadError::NotLoaded => (StatusCode::SERVICE_UNAVAILABLE, "model_not_loaded"),
        IdleReloadError::MemoryUnavailable { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            "idle_reload_memory_unavailable",
        ),
        IdleReloadError::Failed { .. } => (StatusCode::INTERNAL_SERVER_ERROR, "idle_reload_failed"),
    };
    let mut body = serde_json::json!({ "error": error.to_string(), "reason": reason });
    if let Some(seconds) = error.retry_after_seconds() {
        body["retry_after_seconds"] = seconds.into();
    }
    (status, body)
}

/// [`idle_reload_error_reply`] as a response that also carries the `Retry-After`
/// header when the refusal is temporary, as the OpenAI routes do. The JSON body
/// keeps its `retry_after_seconds` field.
pub(crate) fn idle_reload_error_response(error: &IdleReloadError) -> warp::reply::Response {
    use warp::http::{header::RETRY_AFTER, HeaderValue};
    use warp::Reply;

    let (status, body) = idle_reload_error_reply(error);
    let mut response = warp::reply::with_status(warp::reply::json(&body), status).into_response();
    if let Some(seconds) = error.retry_after_seconds() {
        response
            .headers_mut()
            .insert(RETRY_AFTER, HeaderValue::from(seconds));
    }
    response
}

pub(crate) fn inferred_batch_size(shape: &[i64]) -> usize {
    shape
        .first()
        .copied()
        .filter(|dim| *dim > 0)
        .map(|dim| dim as usize)
        .unwrap_or(1)
}

pub(crate) fn scheduler_priority_for_request(
    request: &InferenceRequest,
) -> kapsl_scheduler::Priority {
    let scheduler_metadata = SchedulerRequestMetadata {
        priority: request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.priority)
            .unwrap_or(1),
        sla_deadline: request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.timeout_ms),
        batch_size: inferred_batch_size(&request.input.shape),
        input_size_bytes: Some(request.input.data.len()),
        estimated_flops: None,
    };

    determine_priority(&scheduler_metadata)
}

pub(crate) fn scheduler_priority_for_openai_wire_parts(
    body_bytes: usize,
    metadata: Option<&kapsl_engine_api::OpenAiWireMetadata>,
) -> kapsl_scheduler::Priority {
    let scheduler_metadata = SchedulerRequestMetadata {
        priority: metadata.and_then(|metadata| metadata.priority).unwrap_or(1),
        sla_deadline: metadata.and_then(|metadata| metadata.timeout_ms),
        batch_size: 1,
        input_size_bytes: Some(body_bytes),
        estimated_flops: None,
    };

    determine_priority(&scheduler_metadata)
}
