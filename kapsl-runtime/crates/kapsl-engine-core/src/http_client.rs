//! Shared outbound HTTP client configuration.
//!
//! This module is intentionally independent from individual CLI features so
//! packaging, extensions, providers, and runtime support can use the same TLS
//! and error-handling policy without depending on one another. It lives in
//! `backend/` because pack downloads, which sit below the CLI features, use it.

/// Formats an outbound HTTP error without exposing `ureq` details to callers.
pub fn format_remote_http_error(error: ureq::Error) -> String {
    match error {
        ureq::Error::StatusCode(status) => format!("Remote backend returned HTTP {status}"),
        other => other.to_string(),
    }
}

/// Builds a native-TLS agent using the operating system's trusted roots.
pub fn native_tls_http_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                // Ureq's WebPki default disables Schannel's trusted roots on Windows.
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .build(),
        )
        .build()
        .into()
}

/// Builds an unbounded transfer agent suitable for large uploads/downloads.
///
/// Rustls avoids macOS native-TLS rejecting certificates with long validity
/// periods while the absent global timeout permits long artifact transfers.
pub fn http_agent_for_transfer() -> ureq::Agent {
    ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::Rustls)
                .build(),
        )
        .timeout_global(None)
        .build()
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_tls_http_agent_uses_platform_roots() {
        let agent = native_tls_http_agent();
        let tls_config = agent.config().tls_config();

        assert_eq!(tls_config.provider(), ureq::tls::TlsProvider::NativeTls);
        assert!(matches!(
            tls_config.root_certs(),
            ureq::tls::RootCerts::PlatformVerifier
        ));
    }
}
