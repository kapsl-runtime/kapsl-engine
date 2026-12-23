//! Options for starting an inference runtime.

use std::path::PathBuf;

use clap::ValueEnum;
use kapsl_engine_core::runtime::resources::Placement;

#[derive(clap::Args, Debug)]
#[command(next_help_heading = "Run Options")]
pub(crate) struct Args {
    /// Model package or offline bundle to load. Positional paths may be mixed
    /// with the backward-compatible --model option.
    #[arg(value_name = "MODEL_OR_BUNDLE")]
    pub(crate) input: Vec<PathBuf>,

    /// Path to one or more .aimod model packages to load at startup (repeatable)
    #[arg(short, long)]
    pub(crate) model: Vec<PathBuf>,

    /// Disable network access. Required backend packs must already be cached or
    /// be carried by a .kapsl-bundle.
    #[arg(long)]
    pub(crate) offline: bool,

    /// IPC transport used between the runtime and clients.
    /// socket — Unix domain socket (lowest latency, same host only).
    /// tcp    — TCP socket (cross-host).
    /// shm    — Shared memory (highest throughput, same host only).
    /// hybrid — Unix socket control/data path with shared-memory tensor transfer.
    /// auto   — picks the best available transport automatically.
    #[arg(long, default_value = "socket")]
    pub(crate) transport: String,

    /// Unix socket path (used when --transport=socket)
    #[cfg_attr(unix, arg(short, long, default_value = "/tmp/kapsl.sock"))]
    #[cfg_attr(windows, arg(short, long, default_value = r"\\.\pipe\kapsl"))]
    pub(crate) socket: String,

    /// Unix socket for versioned external KV participants. Without it, a
    /// private socket is made when a model that starts with the runtime runs
    /// on a backend pack that takes its KV memory from Kapsl.
    #[arg(long, value_name = "PATH")]
    pub(crate) kv_control_socket: Option<PathBuf>,

    /// Maximum lifetime of an external KV lease without a participant heartbeat.
    #[arg(
        long,
        value_name = "MILLISECONDS",
        default_value_t = 30_000,
        value_parser = clap::value_parser!(u64).range(1000..)
    )]
    pub(crate) kv_control_lease_ttl_ms: u64,

    /// Exact conformance-tested shared-pool adapter profiles to allow.
    /// Format: adapter_id,adapter_version,backend_version,profile_id.
    #[arg(long, value_name = "PROFILE", action = clap::ArgAction::Append)]
    pub(crate) kv_shared_pool_profile: Vec<String>,

    /// Bind address for the TCP inference server (used when --transport=tcp).
    /// Non-loopback binds require KAPSL_TCP_AUTH_TOKEN.
    #[arg(long, default_value = "127.0.0.1")]
    pub(crate) bind: String,

    /// TCP port for the inference server
    #[arg(long, default_value_t = 9096)]
    pub(crate) port: u16,

    /// Maximum number of requests combined into a single inference batch
    #[arg(long, default_value_t = 4)]
    pub(crate) batch_size: usize,

    /// Maximum number of pending requests held in each scheduler priority queue
    #[arg(long, default_value_t = 256)]
    pub(crate) scheduler_queue_size: usize,

    /// Maximum requests combined into a throughput micro-batch before dispatch
    #[arg(long, default_value_t = 4)]
    pub(crate) scheduler_max_micro_batch: usize,

    /// How long (ms) the scheduler waits to accumulate a full micro-batch before flushing early
    #[arg(long, default_value_t = 2)]
    pub(crate) scheduler_queue_delay_ms: u64,

    /// Preset that tunes batch size, transport, and scheduler settings together.
    /// Individual flags (--batch-size etc.) override the preset when specified.
    /// auto       — chooses settings based on detected model size and hardware.
    /// standard   — conservative defaults suitable for most workloads.
    /// balanced   — moderate batching with a mix of latency and throughput.
    /// throughput — aggressive batching optimised for maximum tokens/second.
    /// latency    — batch-size 1, socket transport, minimal queue delay.
    #[arg(long, value_enum, default_value_t = PerformanceProfile::Auto)]
    pub(crate) performance_profile: PerformanceProfile,

    /// Port for the HTTP API, dashboard, and Prometheus metrics server
    #[arg(long, default_value_t = 9095)]
    pub(crate) metrics_port: u16,

    /// Enable the gRPC API on this port (requires the grpc-server build feature).
    #[cfg(feature = "grpc-server")]
    #[arg(long)]
    pub(crate) grpc_port: Option<u16>,

    /// gRPC listen address. Remote plaintext binds require KAPSL_ALLOW_INSECURE_GRPC=1.
    #[cfg(feature = "grpc-server")]
    #[arg(long, default_value = "127.0.0.1")]
    pub(crate) grpc_bind: std::net::IpAddr,

    /// Maximum encoded gRPC message size, applied to requests and responses.
    #[cfg(feature = "grpc-server")]
    #[arg(long, default_value_t = 16 * 1024 * 1024)]
    pub(crate) grpc_max_message_bytes: usize,

    /// Bind address for the HTTP API / dashboard / metrics server.
    /// Defaults to loopback; set to 0.0.0.0 only behind a TLS reverse proxy
    /// and with KAPSL_ALLOW_INSECURE_HTTP=1.
    #[arg(long, default_value = "127.0.0.1")]
    pub(crate) http_bind: String,

    /// Enable the MCP Streamable HTTP endpoint on this port.
    #[cfg(feature = "mcp-server")]
    #[arg(long, value_name = "PORT")]
    pub(crate) mcp_port: Option<u16>,

    /// Root directory for persistent runtime state (RAG data, extensions, auth store).
    /// Overrides KAPSL_RAG_STORAGE_ROOT, KAPSL_EXTENSIONS_ROOT, KAPSL_EXT_CONFIG_ROOT,
    /// and KAPSL_AUTH_STORE_PATH when set.
    #[arg(long, value_name = "DIR")]
    pub(crate) state_dir: Option<PathBuf>,

    /// Multi-device parallelism topology for loaded models.
    /// data-parallel     — each device holds a full model replica (default).
    /// tensor-parallel   — model weights are split across --tp-degree devices.
    /// pipeline-parallel — model layers are distributed across devices.
    /// mixed             — combines tensor and pipeline parallelism.
    #[arg(long, default_value = "data-parallel")]
    pub(crate) topology: String,

    /// Number of devices per tensor-parallel group (used when --topology=tensor-parallel or mixed)
    #[arg(long, default_value_t = 1)]
    pub(crate) tp_degree: usize,

    /// Backend to serve the models given here with, in place of the
    /// package's metadata.serving.backend: auto, llama_cpp, vllm, sglang, or
    /// another backend by pack id. It must suit the model (vllm and sglang
    /// need a safetensors causal-lm package and a CUDA build). Models added
    /// later with `kapsl add-model` or POST /api/models/start take their own.
    #[arg(long, value_name = "BACKEND", value_parser = super::ServingBackendArg::parse)]
    pub(crate) serving_backend: Option<super::ServingBackendArg>,

    /// Where the backends of the models given here run, in place of the
    /// package's metadata.serving.placement: native (inside the engine),
    /// process (a process of its own) or container. Without either, a
    /// backend runs where its pack is made to run. A pack that brings its
    /// own program does not run inside the engine, and a pack that takes its
    /// memory from the engine does not run outside it.
    #[arg(long, value_name = "PLACEMENT", value_parser = Placement::parse)]
    pub(crate) placement: Option<Placement>,

    /// Set one setting of the backend pack that serves the models given
    /// here, on top of the package's metadata.serving.<backend id>. A JSON
    /// value keeps its type, anything else is text, and null removes the
    /// setting. Repeat for more settings. Only a model served by a backend
    /// pack chosen from the pack manifests takes them.
    #[arg(long = "pack-setting", value_name = "KEY=VALUE")]
    pub(crate) pack_setting: Vec<kapsl_engine_core::runtime::model::SettingOverride>,

    /// Load shedding for the models given here: run only as many requests
    /// of a model at once as its backend serves together, and refuse one
    /// that waits longer than this many seconds for its turn, with HTTP 503
    /// and Retry-After. Replaces the package's
    /// metadata.scheduler.max_queue_wait_seconds; 0 turns it off. Off by
    /// default: requests wait until they are served.
    #[arg(long, value_name = "SECONDS", value_parser = parse_queue_wait_seconds)]
    pub(crate) max_queue_wait_seconds: Option<std::time::Duration>,

    /// Stop a model after it has served no inference requests for this many
    /// seconds, releasing its memory, for example so a training job on the
    /// same GPU can use it. Off by default; 0 also turns it off. A stopped
    /// model stays listed as inactive and can be started again with
    /// POST /api/models/start. Also read from KAPSL_IDLE_UNLOAD_SECONDS.
    #[arg(long, value_name = "SECONDS")]
    pub(crate) idle_unload_seconds: Option<u64>,

    /// Idle timeout for one model, as MODEL_ID=SECONDS (repeatable). It
    /// overrides --idle-unload-seconds for that model; 0 keeps the model
    /// loaded. Also read from KAPSL_MODEL_IDLE_UNLOAD_SECONDS as a
    /// comma-separated list.
    #[arg(long, value_name = "MODEL_ID=SECONDS")]
    pub(crate) idle_unload_model: Vec<String>,

    /// Reload a model that was stopped for being idle when the next request
    /// for it arrives. The request waits for the load. If the model's memory
    /// is in use (for example by a training job) the request fails with an
    /// error that says so and can be retried. Also read from
    /// KAPSL_IDLE_RELOAD.
    #[arg(long)]
    pub(crate) idle_reload: bool,

    /// Stop the runtime when any model given on the command line fails to
    /// load. Without it the runtime serves the models that did load, and
    /// lists a failed one as inactive with the reason in GET /api/models; it
    /// can be started again with POST /api/models/start. The runtime always
    /// stops when no model loads. Also read from KAPSL_FAIL_FAST.
    #[arg(long)]
    pub(crate) fail_fast: bool,

    /// When a model cannot load, or a backend's KV pool cannot grow, for
    /// lack of memory, Kapsl first trims idle KV pools, then unloads idle
    /// models with a lower priority weight. A model with the same weight is
    /// unloaded only once it has been idle this many seconds; a higher
    /// weight never is. Default 300; 0 allows only lower weights. Also read
    /// from KAPSL_RECLAIM_IDLE_FLOOR_SECONDS.
    #[arg(long, value_name = "SECONDS")]
    pub(crate) reclaim_idle_floor_seconds: Option<u64>,

    /// When a model cannot load for lack of memory and the idle models do
    /// not free enough, Kapsl also stops models with a lower priority
    /// weight that are serving: each takes no new requests, its running
    /// requests get this many seconds to finish and are then cancelled, and
    /// it is loaded again when there is room. Default 30; 0 never stops a
    /// model that is serving. Also read from KAPSL_PREEMPT_GRACE_SECONDS.
    #[arg(long, value_name = "SECONDS")]
    pub(crate) preempt_grace_seconds: Option<u64>,

    /// Release memory when a GPU is above 92% of its budget, or a process
    /// outside Kapsl (for example a training job) squeezes it: trim idle KV
    /// pools, then unload idle models, lowest priority weight first, until
    /// use is back at 85%. Off by default. Also read from
    /// KAPSL_RECLAIM_ON_PRESSURE.
    #[arg(long)]
    pub(crate) reclaim_on_pressure: bool,

    /// Run as isolated worker process (internal)
    #[arg(long, hide = true)]
    pub(crate) worker: bool,

    /// Model ID for isolated worker process (internal)
    #[arg(long, hide = true)]
    pub(crate) worker_model_id: Option<u32>,

    /// Deprecated, removed after 0.3.3: set the `onnx` pack's `onnx_tuning`
    /// instead (`--pack-setting 'onnx_tuning={...}'`).
    /// Enable ONNX Runtime memory-pattern optimisation for all ONNX models.
    /// Pre-allocates fixed-shape output buffers to reduce per-call overhead.
    /// Disable if your models have dynamic output shapes.
    #[arg(long, value_name = "BOOL")]
    pub(crate) onnx_memory_pattern: Option<bool>,

    /// Deprecated, removed after 0.3.3: set the `onnx` pack's `onnx_tuning`
    /// instead (`--pack-setting 'onnx_tuning={...}'`).
    /// Disable the ONNX Runtime CPU memory arena for all ONNX models.
    /// The arena pre-allocates a large block and sub-allocates from it; disabling
    /// can reduce peak RSS at the cost of more frequent allocator calls.
    #[arg(long, value_name = "BOOL")]
    pub(crate) onnx_disable_cpu_mem_arena: Option<bool>,

    /// Deprecated, removed after 0.3.3: set the `onnx` pack's `onnx_tuning`
    /// instead (`--pack-setting 'onnx_tuning={...}'`).
    /// Number of shape buckets for session reuse across requests with varying input sizes.
    /// Higher values reduce recompilation but increase memory usage.
    #[arg(long, value_name = "N")]
    pub(crate) onnx_session_buckets: Option<usize>,

    /// Deprecated, removed after 0.3.3: set the `onnx` pack's `onnx_tuning`
    /// instead (`--pack-setting 'onnx_tuning={...}'`).
    /// Rounding granularity (in elements) applied to non-batch dimensions when bucketing.
    /// Larger values create fewer buckets with more padding.
    #[arg(long, value_name = "N")]
    pub(crate) onnx_bucket_dim_granularity: Option<usize>,

    /// Deprecated, removed after 0.3.3: set the `onnx` pack's `onnx_tuning`
    /// instead (`--pack-setting 'onnx_tuning={...}'`).
    /// Number of leading input dimensions included in the bucket key (beyond batch).
    #[arg(long, value_name = "N")]
    pub(crate) onnx_bucket_max_dims: Option<usize>,

    /// Deprecated, removed after 0.3.3: set the `onnx` pack's `onnx_tuning`
    /// instead (`--pack-setting 'onnx_tuning={...}'`).
    /// Sessions the ONNX pack keeps for concurrent requests.
    #[arg(long, value_name = "N")]
    pub(crate) onnx_peak_concurrency_hint: Option<u32>,

    /// Deprecated, removed after 0.3.3: set the `onnx` pack's `onnx_tuning`
    /// instead (`--pack-setting 'onnx_tuning={...}'`).
    /// Intra-op threads of each ONNX Runtime session (env: KAPSL_ORT_INTRA_OP_THREADS).
    /// Default: ONNX Runtime's own, one thread per physical core.
    #[arg(long, value_name = "N")]
    pub(crate) onnx_intra_op_threads: Option<usize>,

    /// Shared-memory pool size in MiB for shm/hybrid/auto transports (env: KAPSL_SHM_SIZE_MB).
    /// Default: 256.
    #[arg(long, value_name = "MIB")]
    pub(crate) shm_size_mb: Option<usize>,

    /// Deprecated, removed after 0.3.3: set the `onnx` pack's `onnx_tuning`
    /// instead (`--pack-setting 'onnx_tuning={...}'`).
    /// Per-model ONNX tuning overrides. Repeat the flag for each model.
    /// Format: `<model_id|*>:key=value[,key=value...]`
    /// Use `*` to apply to all ONNX models.
    /// Keys: memory_pattern, disable_cpu_mem_arena, session_buckets,
    ///       bucket_dim_granularity, bucket_max_dims, peak_concurrency,
    ///       intra_op_threads
    /// Example: --onnx-model-tuning 1:memory_pattern=false,session_buckets=8
    #[arg(long, value_name = "SPEC")]
    pub(crate) onnx_model_tuning: Vec<String>,

    /// KV-cache compression bit-width for LLM models: 2, 3, or 4 bits.
    /// 3-bit reduces KV memory by ~2.7× with minimal quality loss.
    /// Omit or set to 0 to keep KV entries in full FP16 (no compression).
    /// Also configurable via KAPSL_LLM_KV_COMPRESSION_BITS.
    #[arg(long, value_name = "BITS")]
    pub(crate) kv_compression_bits: Option<u8>,
}

/// `--max-queue-wait-seconds`: a number of seconds, fractions allowed.
pub(crate) fn parse_queue_wait_seconds(value: &str) -> Result<std::time::Duration, String> {
    value
        .trim()
        .parse::<f64>()
        .ok()
        .and_then(|seconds| std::time::Duration::try_from_secs_f64(seconds).ok())
        .ok_or_else(|| format!("`{value}` is not a number of seconds, 0 or more"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum PerformanceProfile {
    /// Detect model size and hardware at startup and choose the best preset automatically
    Auto,
    /// Conservative defaults — a safe starting point for unknown workloads
    Standard,
    /// Moderate batching with a balance between throughput and response latency
    Balanced,
    /// Aggressive batching and larger queues optimised for maximum tokens/second
    Throughput,
    /// Batch size 1, socket transport, zero queue delay — minimises time-to-first-token
    Latency,
}

impl PerformanceProfile {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Standard => "standard",
            Self::Balanced => "balanced",
            Self::Throughput => "throughput",
            Self::Latency => "latency",
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct AppliedPerformanceTuning {
    pub(crate) batch_size: Option<usize>,
    pub(crate) transport: Option<String>,
    pub(crate) scheduler_queue_size: Option<usize>,
    pub(crate) scheduler_max_micro_batch: Option<usize>,
    pub(crate) scheduler_queue_delay_ms: Option<u64>,
    pub(crate) media_preprocess: Option<String>,
    pub(crate) rust_log: Option<String>,
    /// Populated when Auto profile is used; emitted after logging initialization.
    pub(crate) auto_tune_rationale: Option<String>,
}
