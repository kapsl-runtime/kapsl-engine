//! Environment-variable names the application reads.
//!
//! A name that one feature or crate owns is defined there: the remote
//! registry's in `features/packaging/auth`, the extension marketplace's in
//! `features/extensions/marketplace.rs`, the runtime's in
//! `kapsl_engine_core::runtime::env`.

// HTTP and native transport authentication.
pub(crate) const LOG_SENSITIVE_IDS_ENV: &str = "KAPSL_LOG_SENSITIVE_IDS";
pub(crate) const ALLOW_INSECURE_HTTP_ENV: &str = "KAPSL_ALLOW_INSECURE_HTTP";
// Defined by the auth crate, which checks the tokens they hold.
pub(crate) use kapsl_auth::{
    API_ADMIN_TOKEN_ENV, API_READER_TOKEN_ENV, API_WRITER_TOKEN_ENV, TCP_AUTH_TOKEN_ENV,
};

// Model lifecycle.
pub(crate) const IDLE_UNLOAD_SECONDS_ENV: &str = "KAPSL_IDLE_UNLOAD_SECONDS";
pub(crate) const MODEL_IDLE_UNLOAD_SECONDS_ENV: &str = "KAPSL_MODEL_IDLE_UNLOAD_SECONDS";
pub(crate) const IDLE_RELOAD_ENV: &str = "KAPSL_IDLE_RELOAD";
pub(crate) const FAIL_FAST_ENV: &str = "KAPSL_FAIL_FAST";
pub(crate) const RECLAIM_IDLE_FLOOR_SECONDS_ENV: &str = "KAPSL_RECLAIM_IDLE_FLOOR_SECONDS";
pub(crate) const RECLAIM_ON_PRESSURE_ENV: &str = "KAPSL_RECLAIM_ON_PRESSURE";
pub(crate) const PREEMPT_GRACE_SECONDS_ENV: &str = "KAPSL_PREEMPT_GRACE_SECONDS";

// Questions at the terminal: `--yes` of `kapsl run` and `kapsl build`.
pub(crate) const YES_ENV: &str = "KAPSL_YES";
