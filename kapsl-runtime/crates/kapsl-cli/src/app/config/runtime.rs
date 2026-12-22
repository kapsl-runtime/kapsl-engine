//! Translation from CLI and environment input into immutable runtime configuration.

use crate::app::cli::{AppliedPerformanceTuning, Args, PerformanceProfile};
use crate::app::config::constants::{
    ALLOW_INSECURE_HTTP_ENV, API_ADMIN_TOKEN_ENV, API_READER_TOKEN_ENV, API_WRITER_TOKEN_ENV,
    FAIL_FAST_ENV, IDLE_RELOAD_ENV, IDLE_UNLOAD_SECONDS_ENV, LOG_SENSITIVE_IDS_ENV,
    MODEL_IDLE_UNLOAD_SECONDS_ENV, PREEMPT_GRACE_SECONDS_ENV, RECLAIM_IDLE_FLOOR_SECONDS_ENV,
    RECLAIM_ON_PRESSURE_ENV, RECLAIM_PRESSURE_IDLE_SECONDS_ENV, TCP_AUTH_TOKEN_ENV,
};
use crate::app::config::model_loading::ModelLoadingConfig;
use crate::app::config::performance::apply_performance_profile;
use crate::app::terminal::print_startup_banner;
use crate::DynError;
use clap::ArgMatches;
use kapsl_auth::{ApiRoleTokenConfig, AuthService};
use kapsl_backend_host::{configure_backend_packs, expand_run_bundles};
use kapsl_engine_core::runtime::config::{
    env_flag, optional_env_var, resolve_runtime_state_layout, RuntimeStateLayout,
};
use kapsl_engine_core::runtime::env::{ALLOW_CLIENT_FORCE_CPU_ENV, LATENCY_SLOTS_PER_CALLER_ENV};
use kapsl_engine_core::runtime::kv::KvControlConfig;
use kapsl_engine_core::runtime::memory::{
    DEFAULT_PREEMPT_GRACE, DEFAULT_PRESSURE_IDLE_FLOOR, DEFAULT_RECLAIM_IDLE_FLOOR,
};
use kapsl_engine_core::runtime::model::{IdleUnloadConfig, MemoryReclaimConfig, WorkerRunConfig};
use kapsl_engine_core::runtime::serving::{
    parse_bind_ip, RuntimeTransportConfig, RuntimeTransportMode, DEFAULT_LATENCY_SLOTS_PER_CALLER,
};
use kapsl_hal::device::DeviceInfo;
use std::collections::HashMap;
use std::net::IpAddr;
use std::path::PathBuf;
use std::time::Duration;

pub(crate) struct ResolvedRuntimeConfig {
    pub(crate) model_paths: Vec<PathBuf>,
    pub(crate) state_dir: Option<PathBuf>,
    pub(crate) state_layout: RuntimeStateLayout,
    pub(crate) auth: AuthService,
    pub(crate) log_sensitive_ids: bool,
    pub(crate) allow_client_force_cpu: bool,
    /// Latency-critical requests one caller with its own API credential may
    /// have in flight; 0 means no limit.
    pub(crate) latency_slots_per_caller: usize,
    pub(crate) http_bind_addr: IpAddr,
    pub(crate) http_port: u16,
    #[cfg(feature = "mcp-server")]
    pub(crate) mcp_port: Option<u16>,
    #[cfg(feature = "mcp-server")]
    pub(crate) mcp_allowed_hosts: Vec<String>,
    #[cfg(feature = "grpc-server")]
    pub(crate) grpc: Option<kapsl_grpc::GrpcServerConfig>,
    pub(crate) transport: RuntimeTransportConfig,
    pub(crate) kv_control: KvControlConfig,
    pub(crate) model_loading: ModelLoadingConfig,
    /// Idle unloading policy. The default keeps every model loaded until it
    /// is stopped explicitly.
    pub(crate) idle_unload: IdleUnloadConfig,
    /// What may be released when memory is short.
    pub(crate) reclaim: MemoryReclaimConfig,
    /// Stop when any startup model fails to load. The default keeps serving
    /// the models that loaded.
    pub(crate) startup_fail_fast: bool,
    worker: bool,
    worker_model_id: Option<u32>,
    startup_summary: RuntimeStartupSummary,
}

struct RuntimeStartupSummary {
    state_dir: Option<PathBuf>,
    performance_profile: PerformanceProfile,
    batch_size: usize,
    scheduler_queue_size: usize,
    scheduler_max_micro_batch: usize,
    scheduler_queue_delay_ms: u64,
    applied_tuning: AppliedPerformanceTuning,
}

impl ResolvedRuntimeConfig {
    /// Validate exposure policy after logging has been initialized, then emit
    /// the startup configuration summary from resolved values.
    pub(crate) fn validate_and_log(&self) -> Result<(), DynError> {
        let allow_insecure_http = env_flag(ALLOW_INSECURE_HTTP_ENV);
        if !self.http_bind_addr.is_loopback() && !allow_insecure_http {
            return Err(format!(
                "Refusing to bind HTTP API on non-loopback address {} without {}=1. Use a TLS-terminating reverse proxy if exposing runtime externally.",
                self.http_bind_addr, ALLOW_INSECURE_HTTP_ENV
            )
            .into());
        }
        if !self.http_bind_addr.is_loopback() {
            log::warn!(
                "HTTP API is bound to {}. Traffic is plaintext HTTP; place runtime behind TLS and network ACLs.",
                self.http_bind_addr
            );
        }
        #[cfg(feature = "mcp-server")]
        if self.mcp_port.is_some() && !self.http_bind_addr.is_loopback() && !allow_insecure_http {
            return Err(format!(
                "Refusing to bind MCP on non-loopback address {} without {}=1. Use a TLS-terminating reverse proxy if exposing runtime externally.",
                self.http_bind_addr, ALLOW_INSECURE_HTTP_ENV
            )
            .into());
        }
        self.model_loading.warn_deprecated();
        super::removed_settings::warn_about_removed_variables();
        self.transport.validate_tcp_exposure()?;
        #[cfg(feature = "grpc-server")]
        if let Some(grpc) = &self.grpc {
            if !grpc.bind_addr.ip().is_loopback() && !env_flag("KAPSL_ALLOW_INSECURE_GRPC") {
                return Err("Non-loopback gRPC requires KAPSL_ALLOW_INSECURE_GRPC=1 and a TLS-terminating HTTP/2 proxy".into());
            }
            if grpc.max_message_bytes == 0 {
                return Err("--grpc-max-message-bytes must be positive".into());
            }
        }

        let summary = &self.startup_summary;
        if let Some(rationale) = &summary.applied_tuning.auto_tune_rationale {
            log::info!("[auto-tune] {rationale}");
        }
        if let Some(state_dir) = summary.state_dir.as_ref() {
            log::info!("Runtime state directory: {}", state_dir.display());
        }
        print_startup_banner();
        log::info!("🚀 Starting kapsl-runtime...\n");
        log::info!(
            "Performance profile: {} (batch_size={}, transport={}, scheduler_queue_size={}, scheduler_max_micro_batch={}, scheduler_queue_delay_ms={})",
            summary.performance_profile.as_str(),
            summary.batch_size,
            self.transport.mode.as_str(),
            summary.scheduler_queue_size,
            summary.scheduler_max_micro_batch,
            summary.scheduler_queue_delay_ms
        );
        let tuning = &summary.applied_tuning;
        if tuning.batch_size.is_some()
            || tuning.transport.is_some()
            || tuning.scheduler_queue_size.is_some()
            || tuning.scheduler_max_micro_batch.is_some()
            || tuning.scheduler_queue_delay_ms.is_some()
            || tuning.media_preprocess.is_some()
            || tuning.rust_log.is_some()
        {
            log::info!(
                "Applied performance tuning overrides from profile: batch_size={:?}, transport={:?}, scheduler_queue_size={:?}, scheduler_max_micro_batch={:?}, scheduler_queue_delay_ms={:?}, media_preprocess={:?}, rust_log={:?}",
                tuning.batch_size,
                tuning.transport,
                tuning.scheduler_queue_size,
                tuning.scheduler_max_micro_batch,
                tuning.scheduler_queue_delay_ms,
                tuning.media_preprocess,
                tuning.rust_log
            );
        }
        let idle = &self.idle_unload;
        if let Some(timeout) = idle.default_timeout {
            log::info!(
                "Idle unload enabled: a model with no inference requests for {}s is stopped to release its memory",
                timeout.as_secs()
            );
        }
        if !idle.model_timeouts.is_empty() {
            let mut entries: Vec<_> = idle.model_timeouts.iter().collect();
            entries.sort_by_key(|(model_id, _)| **model_id);
            let entries: Vec<String> = entries
                .into_iter()
                .map(|(model_id, timeout)| match timeout {
                    Some(timeout) => format!("{model_id}={}s", timeout.as_secs()),
                    None => format!("{model_id}=never"),
                })
                .collect();
            log::info!("Per-model idle timeouts: {}", entries.join(", "));
        }
        if idle.reload_on_request {
            log::info!(
                "Idle reload enabled: a model stopped for being idle is loaded again by the next request for it"
            );
        }
        log_auth_configuration(&self.auth);
        if !self.log_sensitive_ids {
            log::info!(
                "Request identifiers are redacted in logs (set {}=1 to disable redaction); session identifiers are never logged",
                LOG_SENSITIVE_IDS_ENV
            );
        }
        Ok(())
    }

    pub(crate) fn expand_model_bundles(
        &mut self,
        device_info: &DeviceInfo,
    ) -> Result<(), DynError> {
        self.model_paths = expand_run_bundles(&self.model_paths, device_info)?;
        Ok(())
    }

    pub(crate) fn worker_config(&self) -> Result<Option<WorkerRunConfig>, String> {
        if !self.worker {
            return Ok(None);
        }
        let [model_path] = self.model_paths.as_slice() else {
            return Err("worker mode expects exactly one --model".to_string());
        };
        Ok(Some(WorkerRunConfig::new(
            self.worker_model_id.unwrap_or(0),
            model_path.clone(),
            self.transport.socket_path.clone(),
        )))
    }
}

pub(crate) fn resolve_runtime_config(
    mut args: Args,
    matches: &ArgMatches,
) -> Result<ResolvedRuntimeConfig, DynError> {
    args.model.extend(std::mem::take(&mut args.input));
    configure_backend_packs(args.offline);
    let applied_tuning = apply_performance_profile(&mut args, matches);
    propagate_kv_compression_bits(args.kv_compression_bits);

    let state_layout = resolve_runtime_state_layout(args.state_dir.as_deref());
    let auth =
        AuthService::from_store_path(state_layout.auth_store_path.clone(), role_tokens_from_env());
    let log_sensitive_ids = env_flag(LOG_SENSITIVE_IDS_ENV);
    let allow_client_force_cpu = env_flag(ALLOW_CLIENT_FORCE_CPU_ENV);
    let latency_slots_per_caller = resolve_latency_slots_per_caller(
        std::env::var(LATENCY_SLOTS_PER_CALLER_ENV).ok().as_deref(),
    )?;
    let http_bind_addr = parse_bind_ip(&args.http_bind, IpAddr::from([127, 0, 0, 1]), "http_bind");
    #[cfg(feature = "mcp-server")]
    let mcp_allowed_hosts = std::env::var("KAPSL_MCP_ALLOWED_HOSTS")
        .ok()
        .into_iter()
        .flat_map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|host| !host.is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .collect();
    let transport = RuntimeTransportConfig {
        mode: RuntimeTransportMode::parse(&args.transport)?,
        socket_path: args.socket.clone(),
        tcp_bind: args.bind.clone(),
        tcp_port: args.port,
        tcp_auth_token: optional_env_var(TCP_AUTH_TOKEN_ENV),
        shm_size_bytes: resolve_shm_size_bytes(
            args.shm_size_mb,
            std::env::var("KAPSL_SHM_SIZE_MB").ok().as_deref(),
        ),
    };
    let kv_control = KvControlConfig {
        socket_path: args.kv_control_socket.clone(),
        lease_ttl_ms: args.kv_control_lease_ttl_ms,
        shared_pool_profiles: args.kv_shared_pool_profile.clone(),
    };
    let model_loading = ModelLoadingConfig::from_args(&args)
        .map_err(|error| format!("Invalid model loading configuration: {error}"))?;
    let idle_unload = IdleUnloadConfig {
        default_timeout: resolve_idle_unload(
            args.idle_unload_seconds,
            std::env::var(IDLE_UNLOAD_SECONDS_ENV).ok().as_deref(),
        )?,
        model_timeouts: resolve_model_idle_timeouts(
            &args.idle_unload_model,
            std::env::var(MODEL_IDLE_UNLOAD_SECONDS_ENV).ok().as_deref(),
        )?,
        reload_on_request: args.idle_reload || env_flag(IDLE_RELOAD_ENV),
    };
    let reclaim = MemoryReclaimConfig {
        equal_weight_idle_floor: resolve_reclaim_idle_floor(
            args.reclaim_idle_floor_seconds,
            std::env::var(RECLAIM_IDLE_FLOOR_SECONDS_ENV)
                .ok()
                .as_deref(),
        )?,
        on_pressure: args.reclaim_on_pressure || env_flag(RECLAIM_ON_PRESSURE_ENV),
        preempt_grace: resolve_preempt_grace(
            args.preempt_grace_seconds,
            std::env::var(PREEMPT_GRACE_SECONDS_ENV).ok().as_deref(),
        )?,
        pressure_idle_floor: resolve_pressure_idle_floor(
            args.reclaim_pressure_idle_seconds,
            std::env::var(RECLAIM_PRESSURE_IDLE_SECONDS_ENV)
                .ok()
                .as_deref(),
        )?,
    };
    let startup_fail_fast = args.fail_fast || env_flag(FAIL_FAST_ENV);
    let startup_summary = RuntimeStartupSummary {
        state_dir: args.state_dir.clone(),
        performance_profile: args.performance_profile,
        batch_size: args.batch_size,
        scheduler_queue_size: args.scheduler_queue_size,
        scheduler_max_micro_batch: args.scheduler_max_micro_batch,
        scheduler_queue_delay_ms: args.scheduler_queue_delay_ms,
        applied_tuning,
    };

    Ok(ResolvedRuntimeConfig {
        model_paths: args.model,
        state_dir: args.state_dir,
        state_layout,
        auth,
        log_sensitive_ids,
        allow_client_force_cpu,
        latency_slots_per_caller,
        http_bind_addr,
        http_port: args.metrics_port,
        #[cfg(feature = "mcp-server")]
        mcp_port: args.mcp_port,
        #[cfg(feature = "mcp-server")]
        mcp_allowed_hosts,
        #[cfg(feature = "grpc-server")]
        grpc: args.grpc_port.map(|port| kapsl_grpc::GrpcServerConfig {
            bind_addr: std::net::SocketAddr::new(args.grpc_bind, port),
            max_message_bytes: args.grpc_max_message_bytes,
            server_version: env!("CARGO_PKG_VERSION").into(),
        }),
        transport,
        kv_control,
        model_loading,
        idle_unload,
        reclaim,
        startup_fail_fast,
        worker: args.worker,
        worker_model_id: args.worker_model_id,
        startup_summary,
    })
}

/// Shared-memory pool size in MiB when neither `--shm-size-mb` nor
/// `KAPSL_SHM_SIZE_MB` sets one.
const DEFAULT_SHM_SIZE_MB: usize = 256;

/// Resolve the shared-memory pool size in bytes. The CLI flag wins over the
/// environment; an unset or unparsable environment value falls back to
/// [`DEFAULT_SHM_SIZE_MB`].
fn resolve_shm_size_bytes(flag_mb: Option<usize>, env_value: Option<&str>) -> usize {
    flag_mb
        .or_else(|| env_value.and_then(|value| value.trim().parse::<usize>().ok()))
        .unwrap_or(DEFAULT_SHM_SIZE_MB)
        .saturating_mul(1024 * 1024)
}

/// Resolve how many latency-critical requests one caller with its own API
/// credential may have in flight: a whole number, 0 for no limit, and
/// [`DEFAULT_LATENCY_SLOTS_PER_CALLER`] when unset.
fn resolve_latency_slots_per_caller(env_value: Option<&str>) -> Result<usize, String> {
    match env_value.map(str::trim) {
        None | Some("") => Ok(DEFAULT_LATENCY_SLOTS_PER_CALLER),
        Some(raw) => raw.parse::<usize>().map_err(|_| {
            format!(
                "{LATENCY_SLOTS_PER_CALLER_ENV} must be a whole number (0 for no limit), got {raw:?}"
            )
        }),
    }
}

/// Resolve the opt-in idle unload timeout. The CLI flag wins over the
/// environment, and 0 from either source turns idle unloading off.
fn resolve_idle_unload(
    flag_seconds: Option<u64>,
    env_value: Option<&str>,
) -> Result<Option<Duration>, String> {
    let seconds = match (flag_seconds, env_value.map(str::trim)) {
        (Some(seconds), _) => seconds,
        (None, None | Some("")) => return Ok(None),
        (None, Some(raw)) => raw.parse::<u64>().map_err(|_| {
            format!("{IDLE_UNLOAD_SECONDS_ENV} must be a whole number of seconds, got {raw:?}")
        })?,
    };
    Ok((seconds > 0).then(|| Duration::from_secs(seconds)))
}

/// Resolve how long a model must be idle before it may be unloaded for
/// another model of the same priority weight. The flag wins over the
/// environment; 0 from either allows only lower weights.
fn resolve_reclaim_idle_floor(
    flag_seconds: Option<u64>,
    env_value: Option<&str>,
) -> Result<Option<Duration>, String> {
    resolve_reclaim_seconds(
        flag_seconds,
        env_value,
        RECLAIM_IDLE_FLOOR_SECONDS_ENV,
        DEFAULT_RECLAIM_IDLE_FLOOR,
    )
}

/// Resolve how long the running requests of a model get to finish when the
/// model is stopped for one of a higher priority weight. The flag wins over
/// the environment; 0 from either never stops a model that is serving.
fn resolve_preempt_grace(
    flag_seconds: Option<u64>,
    env_value: Option<&str>,
) -> Result<Option<Duration>, String> {
    resolve_reclaim_seconds(
        flag_seconds,
        env_value,
        PREEMPT_GRACE_SECONDS_ENV,
        DEFAULT_PREEMPT_GRACE,
    )
}

/// Resolve how long a model must have no request before a pressure release
/// may stop it. The flag wins over the environment; 0 from either stops a
/// model in any gap between requests.
fn resolve_pressure_idle_floor(
    flag_seconds: Option<u64>,
    env_value: Option<&str>,
) -> Result<Duration, String> {
    resolve_reclaim_seconds(
        flag_seconds,
        env_value,
        RECLAIM_PRESSURE_IDLE_SECONDS_ENV,
        DEFAULT_PRESSURE_IDLE_FLOOR,
    )
    .map(Option::unwrap_or_default)
}

/// A memory reclaim setting in whole seconds: the flag, else the value of
/// the environment variable `env_name`, else `default`. 0 turns it off.
fn resolve_reclaim_seconds(
    flag_seconds: Option<u64>,
    env_value: Option<&str>,
    env_name: &str,
    default: Duration,
) -> Result<Option<Duration>, String> {
    let seconds = match (flag_seconds, env_value.map(str::trim)) {
        (Some(seconds), _) => seconds,
        (None, None | Some("")) => return Ok(Some(default)),
        (None, Some(raw)) => raw
            .parse::<u64>()
            .map_err(|_| format!("{env_name} must be a whole number of seconds, got {raw:?}"))?,
    };
    Ok((seconds > 0).then(|| Duration::from_secs(seconds)))
}

/// Resolve per-model idle timeouts given as `MODEL_ID=SECONDS` entries,
/// separated by commas. A flag entry wins over the environment's entry for
/// the same model, and 0 keeps that model loaded.
fn resolve_model_idle_timeouts(
    flag_values: &[String],
    env_value: Option<&str>,
) -> Result<HashMap<u32, Option<Duration>>, String> {
    let sources = env_value
        .into_iter()
        .map(|raw| (MODEL_IDLE_UNLOAD_SECONDS_ENV, raw))
        .chain(
            flag_values
                .iter()
                .map(|raw| ("--idle-unload-model", raw.as_str())),
        );
    let mut timeouts = HashMap::new();
    for (source, raw) in sources {
        for entry in raw
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
        {
            let parsed = entry.split_once('=').and_then(|(model_id, seconds)| {
                Some((
                    model_id.trim().parse::<u32>().ok()?,
                    seconds.trim().parse::<u64>().ok()?,
                ))
            });
            let Some((model_id, seconds)) = parsed else {
                return Err(format!(
                    "{source} expects MODEL_ID=SECONDS entries, got {entry:?}"
                ));
            };
            timeouts.insert(
                model_id,
                (seconds > 0).then(|| Duration::from_secs(seconds)),
            );
        }
    }
    Ok(timeouts)
}

fn propagate_kv_compression_bits(bits: Option<u8>) {
    let Some(bits) = bits else {
        return;
    };
    if (2..=4).contains(&bits) {
        // SAFETY: runtime configuration is resolved before any worker threads
        // or serving tasks are started.
        unsafe { std::env::set_var("KAPSL_LLM_KV_COMPRESSION_BITS", bits.to_string()) };
    } else {
        eprintln!(
            "Warning: --kv-compression-bits {bits} is invalid (must be 2, 3, or 4); ignoring"
        );
    }
}

/// The role tokens the operator set in the environment. The runtime accepts
/// them; the client commands present them when `--auth-token` is not given.
pub(crate) fn role_tokens_from_env() -> ApiRoleTokenConfig {
    ApiRoleTokenConfig {
        reader_token: optional_env_var(API_READER_TOKEN_ENV),
        writer_token: optional_env_var(API_WRITER_TOKEN_ENV),
        admin_token: optional_env_var(API_ADMIN_TOKEN_ENV),
    }
}

fn log_auth_configuration(auth: &AuthService) {
    let auth_status = auth.status();
    if auth_status.auth_enabled {
        log::info!("API authentication is enabled for /api routes.");
        log::info!("   - Auth store: {}", auth_status.store_path);
        log::info!(
            "   - Users: {} (active keys={}, active admin keys={})",
            auth_status.user_count,
            auth_status.active_key_count,
            auth_status.active_admin_key_count
        );
        log::info!("   - Reader token env: {}", API_READER_TOKEN_ENV);
        log::info!("   - Writer token env: {}", API_WRITER_TOKEN_ENV);
        log::info!("   - Admin token env: {}", API_ADMIN_TOKEN_ENV);
    } else {
        log::warn!(
            "API authentication is disabled. /api routes are restricted to loopback clients only. Create an API key via /api/auth/access/* or set {} / {} / {}.",
            API_READER_TOKEN_ENV,
            API_WRITER_TOKEN_ENV,
            API_ADMIN_TOKEN_ENV
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_unload_is_off_unless_configured() {
        assert_eq!(resolve_idle_unload(None, None), Ok(None));
        assert_eq!(resolve_idle_unload(None, Some("  ")), Ok(None));
    }

    #[test]
    fn idle_unload_flag_wins_over_environment() {
        assert_eq!(
            resolve_idle_unload(None, Some(" 900 ")),
            Ok(Some(Duration::from_secs(900)))
        );
        assert_eq!(
            resolve_idle_unload(Some(60), Some("900")),
            Ok(Some(Duration::from_secs(60)))
        );
        assert_eq!(resolve_idle_unload(Some(0), Some("900")), Ok(None));
        assert_eq!(resolve_idle_unload(None, Some("0")), Ok(None));
        // An invalid environment value is ignored when the flag decides.
        assert_eq!(
            resolve_idle_unload(Some(60), Some("soon")),
            Ok(Some(Duration::from_secs(60)))
        );
    }

    #[test]
    fn per_model_idle_timeouts_merge_with_the_flag_winning() {
        let minutes = |n: u64| Some(Duration::from_secs(n * 60));
        assert_eq!(resolve_model_idle_timeouts(&[], None), Ok(HashMap::new()));
        assert_eq!(
            resolve_model_idle_timeouts(
                &["1=600".to_string(), " 2 = 0 , 3=60".to_string()],
                Some("0=300, 1=120,"),
            ),
            Ok(HashMap::from([
                (0, minutes(5)),
                (1, minutes(10)),
                (2, None),
                (3, minutes(1)),
            ]))
        );
    }

    #[test]
    fn malformed_per_model_idle_timeouts_name_their_source() {
        for bad in ["1", "one=60", "1=soon", "1=-5", "*=60"] {
            let error = resolve_model_idle_timeouts(&[bad.to_string()], None).unwrap_err();
            assert!(error.contains("--idle-unload-model"), "{error}");
            assert!(error.contains(bad), "{error}");
        }
        let error = resolve_model_idle_timeouts(&[], Some("1=60,x")).unwrap_err();
        assert!(error.contains(MODEL_IDLE_UNLOAD_SECONDS_ENV), "{error}");
    }

    #[test]
    fn the_reclaim_idle_floor_defaults_to_five_minutes_and_zero_turns_it_off() {
        assert_eq!(
            resolve_reclaim_idle_floor(None, None),
            Ok(Some(Duration::from_secs(300)))
        );
        assert_eq!(
            resolve_reclaim_idle_floor(None, Some(" 60 ")),
            Ok(Some(Duration::from_secs(60)))
        );
        assert_eq!(resolve_reclaim_idle_floor(Some(0), Some("60")), Ok(None));
        assert_eq!(resolve_reclaim_idle_floor(None, Some("0")), Ok(None));
        let error = resolve_reclaim_idle_floor(None, Some("5m")).unwrap_err();
        assert!(error.contains(RECLAIM_IDLE_FLOOR_SECONDS_ENV), "{error}");
    }

    #[test]
    fn the_preempt_grace_defaults_to_thirty_seconds_and_zero_turns_it_off() {
        assert_eq!(
            resolve_preempt_grace(None, None),
            Ok(Some(Duration::from_secs(30)))
        );
        assert_eq!(
            resolve_preempt_grace(None, Some("120")),
            Ok(Some(Duration::from_secs(120)))
        );
        assert_eq!(
            resolve_preempt_grace(Some(5), Some("120")),
            Ok(Some(Duration::from_secs(5)))
        );
        assert_eq!(resolve_preempt_grace(Some(0), Some("120")), Ok(None));
        assert_eq!(resolve_preempt_grace(None, Some("0")), Ok(None));
        let error = resolve_preempt_grace(None, Some("soon")).unwrap_err();
        assert!(error.contains(PREEMPT_GRACE_SECONDS_ENV), "{error}");
    }

    #[test]
    fn the_latency_budget_defaults_to_sixteen_and_zero_turns_it_off() {
        assert_eq!(
            resolve_latency_slots_per_caller(None),
            Ok(DEFAULT_LATENCY_SLOTS_PER_CALLER)
        );
        assert_eq!(DEFAULT_LATENCY_SLOTS_PER_CALLER, 16);
        assert_eq!(
            resolve_latency_slots_per_caller(Some(" ")),
            Ok(DEFAULT_LATENCY_SLOTS_PER_CALLER)
        );
        assert_eq!(resolve_latency_slots_per_caller(Some(" 4 ")), Ok(4));
        assert_eq!(resolve_latency_slots_per_caller(Some("0")), Ok(0));
        let error = resolve_latency_slots_per_caller(Some("-1")).unwrap_err();
        assert!(error.contains(LATENCY_SLOTS_PER_CALLER_ENV), "{error}");
        assert!(resolve_latency_slots_per_caller(Some("many")).is_err());
    }

    #[test]
    fn shm_size_flag_wins_then_environment_then_default() {
        const MIB: usize = 1024 * 1024;
        assert_eq!(resolve_shm_size_bytes(None, None), 256 * MIB);
        assert_eq!(resolve_shm_size_bytes(None, Some(" 512 ")), 512 * MIB);
        assert_eq!(resolve_shm_size_bytes(Some(64), Some("512")), 64 * MIB);
        assert_eq!(resolve_shm_size_bytes(None, Some("lots")), 256 * MIB);
    }

    #[test]
    fn an_invalid_idle_unload_environment_value_is_rejected() {
        let error = resolve_idle_unload(None, Some("10m")).unwrap_err();
        assert!(error.contains(IDLE_UNLOAD_SECONDS_ENV), "{error}");
        assert!(resolve_idle_unload(None, Some("-5")).is_err());
    }
}
