//! Environment-variable names and application defaults.

// Hosted service defaults.
pub(crate) const DEFAULT_REMOTE_URL: &str = "https://api.kapsl.net/v1";
pub(crate) const EXTENSION_MARKETPLACE_URL: &str =
    "https://api.kapsl.net/api/v1/extensions/marketplace";

// HTTP and native transport authentication.
pub(crate) const API_READER_TOKEN_ENV: &str = "KAPSL_API_TOKEN_READER";
pub(crate) const API_WRITER_TOKEN_ENV: &str = "KAPSL_API_TOKEN_WRITER";
pub(crate) const API_ADMIN_TOKEN_ENV: &str = "KAPSL_API_TOKEN_ADMIN";
pub(crate) const LOG_SENSITIVE_IDS_ENV: &str = "KAPSL_LOG_SENSITIVE_IDS";
pub(crate) const ALLOW_INSECURE_HTTP_ENV: &str = "KAPSL_ALLOW_INSECURE_HTTP";
// Defined by the auth crate, which names it in an error message.
pub(crate) use kapsl_auth::TCP_AUTH_TOKEN_ENV;

// Runtime storage and external services.
pub(crate) const REMOTE_URL_ENV: &str = "KAPSL_REMOTE_URL";
pub(crate) const REMOTE_TOKEN_ENV: &str = "KAPSL_REMOTE_TOKEN";
pub(crate) const REMOTE_TOKEN_STORE_PATH_ENV: &str = "KAPSL_REMOTE_TOKEN_STORE_PATH";
pub(crate) const EXTENSION_MARKETPLACE_URL_ENV: &str = "KAPSL_EXTENSION_MARKETPLACE_URL";

// Inference backend tuning.
pub(crate) const ORT_MEMORY_PATTERN_ENV: &str = "KAPSL_ORT_MEMORY_PATTERN";
pub(crate) const ORT_DISABLE_CPU_MEM_ARENA_ENV: &str = "KAPSL_ORT_DISABLE_CPU_MEM_ARENA";
pub(crate) const ORT_SESSION_BUCKETS_ENV: &str = "KAPSL_ORT_SESSION_BUCKETS";
pub(crate) const ORT_BUCKET_DIM_GRANULARITY_ENV: &str = "KAPSL_ORT_BUCKET_DIM_GRANULARITY";
pub(crate) const ORT_BUCKET_MAX_DIMS_ENV: &str = "KAPSL_ORT_BUCKET_MAX_DIMS";
pub(crate) const MODEL_PEAK_CONCURRENCY_ENV: &str = "KAPSL_MODEL_PEAK_CONCURRENCY";
pub(crate) const ORT_INTRA_OP_THREADS_ENV: &str = "KAPSL_ORT_INTRA_OP_THREADS";
pub(crate) const IDLE_UNLOAD_SECONDS_ENV: &str = "KAPSL_IDLE_UNLOAD_SECONDS";
pub(crate) const MODEL_IDLE_UNLOAD_SECONDS_ENV: &str = "KAPSL_MODEL_IDLE_UNLOAD_SECONDS";
pub(crate) const IDLE_RELOAD_ENV: &str = "KAPSL_IDLE_RELOAD";
pub(crate) const FAIL_FAST_ENV: &str = "KAPSL_FAIL_FAST";
pub(crate) const RECLAIM_IDLE_FLOOR_SECONDS_ENV: &str = "KAPSL_RECLAIM_IDLE_FLOOR_SECONDS";
pub(crate) const RECLAIM_ON_PRESSURE_ENV: &str = "KAPSL_RECLAIM_ON_PRESSURE";
