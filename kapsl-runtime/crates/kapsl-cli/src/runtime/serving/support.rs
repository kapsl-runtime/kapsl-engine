//! Shared serving-boundary helpers.

use crate::app::config::constants::PROVIDER_POLICY_ENV;
use crate::runtime::config::optional_env_var;
use crate::DynError;
use kapsl_engine_api::InferenceRequest;
use kapsl_scheduler::{determine_priority, RequestMetadata as SchedulerRequestMetadata};
use std::net::IpAddr;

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
