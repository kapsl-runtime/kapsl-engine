//! Process-wide logging for runtime, transports, and dependency diagnostics.
//!
//! Libraries emit events; only the executable installs the subscriber. The
//! subscriber also bridges `log` records, so existing SDK logs use this sink.

use std::io;
use std::time::Duration;
use tracing_subscriber::{fmt, prelude::*, EnvFilter};

pub(crate) fn uses_json_format() -> bool {
    std::env::var("KAPSL_LOG_FORMAT").is_ok_and(|format| format == "json")
}

pub(crate) fn init() -> Result<(), crate::DynError> {
    let format = std::env::var("KAPSL_LOG_FORMAT").unwrap_or_else(|_| "text".to_string());
    let json = match format.as_str() {
        "text" => false,
        "json" => true,
        _ => return Err("KAPSL_LOG_FORMAT must be 'text' or 'json'".into()),
    };
    // Do not interpret field-value filter expressions as regular expressions.
    let filter = EnvFilter::builder()
        .with_regex(false)
        .with_default_directive(tracing::Level::WARN.into())
        .from_env()?;
    let registry = tracing_subscriber::registry().with(filter);
    let layer = fmt::layer().with_ansi(false).with_writer(io::stderr);
    if json {
        registry.with(layer.json()).try_init()?;
    } else {
        registry.with(layer).try_init()?;
    }
    Ok(())
}

/// Log completed ingress requests without headers, paths, query strings, or
/// payloads. Paths can contain user-controlled identifiers and secrets.
pub(crate) fn record_request(protocol: &'static str, method: &str, status: u16, elapsed: Duration) {
    tracing::info!(
        target: "kapsl::access",
        protocol,
        method,
        status,
        elapsed_us = elapsed.as_micros() as u64,
        "request completed"
    );
}
