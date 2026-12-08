//! Running the planner process: its arguments, its failures and stopping
//! it.

#[cfg(unix)]
use crate::runtime::managed::process_group_alive;
use crate::runtime::managed::{
    parse_managed_vllm_planner_output, planner_policy_for_invocation,
    ManagedVllmConnectorCapabilities, ManagedVllmExactPlanTemplate, ManagedVllmLiveResizeSettings,
    ManagedVllmPlannerInvocation, MANAGED_VLLM_PLANNER_SCHEMA_VERSION,
};
use crate::runtime::memory::DeviceMemoryUnavailable;
#[cfg(any(test, feature = "test-util"))]
use crate::runtime::model::BackendLoadFailure;
#[cfg(any(test, feature = "test-util"))]
use crate::DynError;
use kapsl_engine_api::EngineError;
use serde::Deserialize;
use std::fs::OpenOptions;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Whether a live-resize replica runs with vLLM's default scheduling, which
/// is async scheduling with two model batches in flight. Kapsl leaves it on
/// only for a connector that declares it fences a KV tail retirement on those
/// batches. For any other connector the replica gets `--no-async-scheduling`.
///
/// The planner and the server launch both follow this one answer: the
/// scheduling mode is part of the cache geometry vLLM resolves.
pub(super) fn live_resize_keeps_async_scheduling(
    live_resize: Option<&ManagedVllmLiveResizeSettings>,
    capabilities: ManagedVllmConnectorCapabilities,
) -> bool {
    live_resize.is_some() && capabilities.live_resize_async_scheduling
}

pub(super) fn managed_vllm_planner_live_resize_arguments(
    invocation: &ManagedVllmPlannerInvocation,
) -> &'static [&'static str] {
    if invocation.live_resize.is_none() {
        &[]
    } else if live_resize_keeps_async_scheduling(
        invocation.live_resize.as_ref(),
        invocation.connector_capabilities,
    ) {
        &["--live-resize", "--live-resize-async-scheduling"]
    } else {
        &["--live-resize"]
    }
}

/// How much of the end of one planner run's log is searched for its error
/// document. The document is a single line; teardown may log after it.
const MANAGED_VLLM_PLANNER_ERROR_TAIL_BYTES: u64 = 64 * 1024;

/// Longest planner explanation copied into the load error.
pub(super) const MANAGED_VLLM_PLANNER_ERROR_MESSAGE_CHARS: usize = 1024;

/// Text PyTorch and the CUDA runtime put in the exception for a failed device
/// allocation: `torch.OutOfMemoryError` from the caching allocator, and
/// `cudaErrorMemoryAllocation` raised through a CUDA call.
const CUDA_OUT_OF_MEMORY_SIGNATURES: [&str; 2] =
    ["CUDA out of memory", "CUDA error: out of memory"];

/// The fail-closed document the connector planner prints as one stderr line
/// before it exits 2 (`planner_error_json_schema()` in
/// `kapsl_vllm_connector.planning`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManagedVllmPlannerErrorDocument {
    schema_version: u64,
    status: String,
    supported: bool,
    error: ManagedVllmPlannerErrorBody,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManagedVllmPlannerErrorBody {
    kind: String,
    message: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ManagedVllmPlannerErrorKind {
    /// The pinned runtime could not supply cache geometry: vLLM missing or
    /// without the planning APIs, no model directory, malformed cache specs,
    /// or any exception the executor-backed provider raised.
    RuntimeGeometryUnavailable,
    /// Arguments, sizing policy, or plan arithmetic were rejected.
    PlanningFailed,
}

impl ManagedVllmPlannerErrorKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::RuntimeGeometryUnavailable => "runtime_geometry_unavailable",
            Self::PlanningFailed => "planning_failed",
        }
    }
}

/// A planner run that exited unsuccessfully after reporting why in its error
/// document.
#[derive(Debug)]
pub(crate) struct ManagedVllmPlannerFailure {
    exit: String,
    kind: ManagedVllmPlannerErrorKind,
    message: String,
    log_path: PathBuf,
}

impl ManagedVllmPlannerFailure {
    /// The error document of this run, from the end of its log output. The
    /// last line that is a valid document wins; anything else (no document,
    /// malformed JSON, another schema, an unknown kind) gives `None`.
    pub(crate) fn from_log(
        exit: impl std::fmt::Display,
        log_path: &Path,
        log_tail: &str,
    ) -> Option<Self> {
        log_tail.lines().rev().find_map(|line| {
            let line = line.trim();
            if !line.starts_with('{') {
                return None;
            }
            let document: ManagedVllmPlannerErrorDocument = serde_json::from_str(line).ok()?;
            if document.schema_version != MANAGED_VLLM_PLANNER_SCHEMA_VERSION
                || document.status != "error"
                || document.supported
            {
                return None;
            }
            let kind = match document.error.kind.as_str() {
                "runtime_geometry_unavailable" => {
                    ManagedVllmPlannerErrorKind::RuntimeGeometryUnavailable
                }
                "planning_failed" => ManagedVllmPlannerErrorKind::PlanningFailed,
                _ => return None,
            };
            let message = document.error.message.trim();
            if message.is_empty() {
                return None;
            }
            Some(Self {
                exit: exit.to_string(),
                kind,
                message: message.to_string(),
                log_path: log_path.to_path_buf(),
            })
        })
    }

    /// Whether the planner failed only because its devices lacked the free
    /// memory to load the model at that moment, for example while a training
    /// job held it. The same load can then succeed later, so callers may
    /// answer "retry later" instead of reporting a broken model.
    ///
    /// The rule: the run's error document has kind
    /// `runtime_geometry_unavailable` *and* its message carries a CUDA
    /// out-of-memory signature from PyTorch or the CUDA runtime.
    /// - `runtime_geometry_unavailable` alone is not enough: the planner also
    ///   uses it for a missing vLLM or model directory, malformed cache specs,
    ///   and every other exception of the geometry provider.
    /// - `planning_failed` never qualifies: it rejects arguments, sizing
    ///   policy, or plan arithmetic, which fail the same way on every retry.
    /// - The document does not name the exception type, so the signature is
    ///   matched in the planner's own message, never in free-form log lines.
    ///
    /// A model too large for an empty device fails the same way. An idle
    /// reload repeats a placement that held the model before, so there the
    /// condition is the transient one.
    pub(crate) fn device_memory_unavailable(&self) -> bool {
        self.kind == ManagedVllmPlannerErrorKind::RuntimeGeometryUnavailable
            && CUDA_OUT_OF_MEMORY_SIGNATURES
                .iter()
                .any(|signature| self.message.contains(signature))
    }
}

impl std::fmt::Display for ManagedVllmPlannerFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self
            .message
            .char_indices()
            .nth(MANAGED_VLLM_PLANNER_ERROR_MESSAGE_CHARS)
        {
            Some((end, _)) => format!("{}…", &self.message[..end]),
            None => self.message.clone(),
        };
        write!(
            formatter,
            "managed vLLM geometry planner exited with {}: {message} (planner error {}; log: {})",
            self.exit,
            self.kind.as_str(),
            self.log_path.display()
        )
    }
}

impl std::error::Error for ManagedVllmPlannerFailure {}

/// The failure stays the source of the engine error. One caused by device
/// memory that is in use (see
/// [`ManagedVllmPlannerFailure::device_memory_unavailable`]) is marked as
/// [`DeviceMemoryUnavailable`], which is how the lifecycle recognizes it.
impl From<ManagedVllmPlannerFailure> for EngineError {
    fn from(failure: ManagedVllmPlannerFailure) -> Self {
        let message = failure.to_string();
        let source: Box<dyn std::error::Error + Send + Sync> =
            if failure.device_memory_unavailable() {
                Box::new(DeviceMemoryUnavailable::new(failure))
            } else {
                Box::new(failure)
            };
        EngineError::Backend {
            message,
            source: Some(source),
        }
    }
}

/// The load error a managed vLLM load returns when its planner reports
/// `kind` and `message`, wrapped the way the load transaction wraps it.
#[cfg(any(test, feature = "test-util"))]
pub fn managed_vllm_planner_load_error_for_tests(kind: &str, message: &str) -> DynError {
    let document = serde_json::json!({
        "error": {"kind": kind, "message": message},
        "schema_version": MANAGED_VLLM_PLANNER_SCHEMA_VERSION,
        "status": "error",
        "supported": false,
    });
    let failure = ManagedVllmPlannerFailure::from_log(
        "exit status: 2",
        Path::new("/tmp/kapsl-vllm-1/model-0-replica-0/kv-planner.log"),
        &document.to_string(),
    )
    .expect("a valid planner error document");
    Box::new(BackendLoadFailure::new(
        "Failed to load model 7 on device 0",
        EngineError::from(failure),
    ))
}

/// Why a planner run produced no plan.
#[derive(Debug)]
pub(super) enum ManagedVllmPlannerError {
    /// The planner exited after reporting its own failure.
    Reported(ManagedVllmPlannerFailure),
    /// Spawning, supervising, or validating the planner failed.
    Other(String),
}

impl From<String> for ManagedVllmPlannerError {
    fn from(message: String) -> Self {
        Self::Other(message)
    }
}

impl From<ManagedVllmPlannerError> for EngineError {
    fn from(error: ManagedVllmPlannerError) -> Self {
        match error {
            ManagedVllmPlannerError::Reported(failure) => failure.into(),
            ManagedVllmPlannerError::Other(message) => EngineError::backend(message),
        }
    }
}

/// The part of the planner log written after `run_start`, at most its last
/// [`MANAGED_VLLM_PLANNER_ERROR_TAIL_BYTES`].
pub(super) fn managed_vllm_planner_log_tail(log_path: &Path, run_start: u64) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};

    let mut file = std::fs::File::open(log_path).ok()?;
    let end = file.metadata().ok()?.len();
    let start = run_start.max(end.saturating_sub(MANAGED_VLLM_PLANNER_ERROR_TAIL_BYTES));
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut bytes = Vec::new();
    file.take(end.saturating_sub(start))
        .read_to_end(&mut bytes)
        .ok()?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

pub(super) fn run_managed_vllm_planner(
    python: &Path,
    invocation: &ManagedVllmPlannerInvocation,
) -> Result<ManagedVllmExactPlanTemplate, ManagedVllmPlannerError> {
    let expected_policy = planner_policy_for_invocation(
        &invocation.policy,
        invocation.resolved_target_concurrency,
        invocation.live_resize.as_ref(),
    )?;
    let output_file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&invocation.output_path)
        .map_err(|error| {
            format!(
                "create managed vLLM planner output {}: {error}",
                invocation.output_path.display()
            )
        })?;
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&invocation.log_path)
        .map_err(|error| {
            format!(
                "open managed vLLM planner log {}: {error}",
                invocation.log_path.display()
            )
        })?;
    // The log is appended across runs; only this run's lines count.
    let log_start = log_file
        .metadata()
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let mut command = Command::new(python);
    command
        .arg("-m")
        .arg("kapsl_vllm_connector.plan")
        .args(["--model", invocation.model_root.to_string_lossy().as_ref()])
        .args(["--model-fingerprint", &invocation.model_fingerprint])
        .args(["--max-model-len", &invocation.max_model_len.to_string()])
        .args([
            "--tensor-parallel-size",
            &invocation.tensor_parallel_size.to_string(),
        ])
        .args(["--attention-backend", "FLASH_ATTN"])
        .args([
            "--devices",
            &invocation
                .device_ids
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ])
        .args([
            "--target-concurrency",
            &expected_policy.target_concurrency.to_string(),
        ])
        .args([
            "--headroom-percent",
            &expected_policy.headroom_percent.to_string(),
        ])
        .args([
            "--prefix-blocks",
            &expected_policy.prefix_blocks.to_string(),
        ])
        .args([
            "--alignment-blocks",
            &expected_policy.alignment_blocks.to_string(),
        ])
        .env("CUDA_VISIBLE_DEVICES", &invocation.cuda_visible_devices)
        .env("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        .stdout(Stdio::from(output_file))
        .stderr(Stdio::from(log_file));
    if let Some(bytes) = expected_policy.min_bytes {
        command.args(["--min-bytes", &bytes.to_string()]);
    }
    if let Some(bytes) = expected_policy.max_bytes {
        command.args(["--max-bytes", &bytes.to_string()]);
    }
    if let Some(maximum_concurrency) = expected_policy.maximum_concurrency {
        command.args(["--maximum-concurrency", &maximum_concurrency.to_string()]);
    }
    command.args(managed_vllm_planner_live_resize_arguments(invocation));
    if expected_policy.strict_concurrency {
        command.arg("--strict-concurrency");
    }
    #[cfg(unix)]
    command.process_group(0);

    let mut child = command.spawn().map_err(|error| {
        format!(
            "start managed vLLM geometry planner with {}: {error}",
            python.display()
        )
    })?;
    #[cfg(unix)]
    let process_group = i32::try_from(child.id()).unwrap_or(i32::MAX);
    let deadline = Instant::now() + invocation.timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Ok(None) => {
                stop_managed_vllm_planner(&mut child);
                return Err(format!(
                    "managed vLLM geometry planner exceeded {}s; log: {}",
                    invocation.timeout.as_secs(),
                    invocation.log_path.display()
                )
                .into());
            }
            Err(error) => {
                stop_managed_vllm_planner(&mut child);
                return Err(format!("inspect managed vLLM geometry planner: {error}").into());
            }
        }
    };
    if !status.success() {
        let reported =
            managed_vllm_planner_log_tail(&invocation.log_path, log_start).and_then(|tail| {
                ManagedVllmPlannerFailure::from_log(status, &invocation.log_path, &tail)
            });
        return Err(match reported {
            Some(failure) => ManagedVllmPlannerError::Reported(failure),
            None => format!(
                "managed vLLM geometry planner exited with {status}; log: {}",
                invocation.log_path.display()
            )
            .into(),
        });
    }
    #[cfg(unix)]
    {
        let descendants_deadline = Instant::now() + Duration::from_secs(3);
        while process_group_alive(process_group) && Instant::now() < descendants_deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        if process_group_alive(process_group) {
            stop_managed_vllm_planner(&mut child);
            return Err(
                "managed vLLM planner parent exited but its process group remained alive; refusing to start the serving generation"
                    .to_string()
                    .into(),
            );
        }
    }
    let output = std::fs::read_to_string(&invocation.output_path).map_err(|error| {
        format!(
            "read managed vLLM planner output {}: {error}",
            invocation.output_path.display()
        )
    })?;
    let template = parse_managed_vllm_planner_output(&output, invocation)?;
    log::info!(
        "[vllm-memory] certified plan model={} desired_per_rank={} minimum_per_rank={} target_concurrency={} candidates={} geometry={} output={}",
        invocation.model_fingerprint,
        template.requested_bytes_per_rank,
        template.minimum_bytes_per_rank,
        template.target_concurrency,
        template.grant_request.candidates.len(),
        template.grant_request.geometry_digest,
        invocation.output_path.display(),
    );
    Ok(template)
}

fn stop_managed_vllm_planner(child: &mut Child) {
    #[cfg(unix)]
    {
        let process_group = i32::try_from(child.id()).unwrap_or(i32::MAX);
        unsafe {
            libc::kill(-process_group, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            let _ = child.try_wait();
            if !process_group_alive(process_group) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        unsafe {
            libc::kill(-process_group, libc::SIGKILL);
        }
    }
    #[cfg(not(unix))]
    let _ = child.kill();
    let _ = child.wait();
}
