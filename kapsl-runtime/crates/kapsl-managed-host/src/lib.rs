//! The managed backends of kapsl-engine: backends that run in processes of
//! their own, which the engine starts, watches and stops.
//!
//! [`ManagedPackHost`] is the host of managed backend packs. Such a pack
//! brings an adapter, an executable that speaks `kapsl-managed-v1` and owns
//! everything about its backend. The host knows no backend: it is the
//! core's `PackHost` for packs whose manifest says `execution_mode:
//! managed`.
//!
//! The rest of the crate is the managed servers from before the backend
//! contract: a serving backend (vLLM, SGLang) that Kapsl runs as a
//! supervised child process. For these the crate plans the launch, starts
//! and watches the server, sizes and resizes its KV pool with the
//! runtime's KV coordinator, and bridges inference requests to its HTTP
//! API. The model lifecycle reaches a deployment through the core's
//! `ManagedDeployment` port, which [`ManagedVllmDeployment`] and
//! `ManagedServerDeployment` implement, and asks [`ManagedVllmPreflight`]
//! before a deployment exists.
//!
//! The crate is built on `kapsl-engine-core`, which does not depend on it.
//! The process entry point builds the host and the deployments and
//! installs them in the runtime's resources.

use std::time::Duration;

mod adapter;
mod bridge;
mod child_output;
mod deployment;
mod engine;
mod environment;
mod inference;
mod kv_sizing;
mod launch;
mod memory_report;
mod planner;
mod planner_checks;
mod planner_grant;
mod planner_output;
mod planner_run;
mod process;
mod server;
mod settings;
mod sglang;
mod supervisor;
mod telemetry;
mod wire;

pub use self::sglang::{
    certified_managed_sglang_source, prepare_managed_sglang, validate_managed_sglang_launch_policy,
    CertifiedManagedSglangSource,
};
pub use adapter::{ManagedPackHost, PreparedManagedPackHost};
pub use deployment::*;
pub(crate) use engine::*;
pub use environment::*;
use inference::*;
pub use memory_report::ManagedVllmPreflight;
pub(crate) use memory_report::*;
#[cfg(any(test, feature = "test-util"))]
pub use planner_run::managed_vllm_planner_load_error_for_tests;
pub(crate) use planner_run::*;
pub(crate) use settings::*;

// The modules below hold nothing used outside this crate. Their
// re-exports let its files reach each other's items.
use launch::*;
use planner::*;
use planner_checks::*;
use planner_grant::*;
use planner_output::*;
use process::*;
use supervisor::*;
use telemetry::*;
use wire::*;

pub(crate) const MANAGED_VLLM_ADAPTER_ID: &str = "kapsl-vllm-connector";
pub(crate) const MANAGED_VLLM_ADAPTER_VERSION: &str = "0.7.3";
pub(crate) const MANAGED_VLLM_BACKEND_VERSION: &str = "0.26.1rc1.dev1130+g2ec6f0d71";
pub(crate) const MANAGED_VLLM_PROFILE_ID: &str = "vllm-v1-packed-cuda-ipc/flash-attn";
pub(crate) const MANAGED_VLLM_ELASTIC_PROFILE_ID: &str = "vllm-v1-packed-cuda-vmm/flash-attn-blnhc";
pub(crate) const MANAGED_VLLM_PYTHON_VERSION: &str = "3.12.3";
pub(crate) const MANAGED_VLLM_TORCH_VERSION: &str = "2.13.0+cu130";
pub(crate) const MANAGED_VLLM_TORCHVISION_VERSION: &str = "0.28.0+cu130";
pub(crate) const MANAGED_VLLM_TORCHAUDIO_VERSION: &str = "2.11.0+cu130";
pub(crate) const MANAGED_VLLM_CUDA_RUNTIME_VERSION: &str = "13.0";

const MANAGED_VLLM_PYTHON_ENV: &str = "KAPSL_VLLM_PYTHON";
const MANAGED_VLLM_BUNDLE_ENV: &str = "KAPSL_VLLM_BUNDLE";
const MANAGED_VLLM_MEMORY_MODE_ENV: &str = "KAPSL_VLLM_MEMORY_MODE";
const MANAGED_VLLM_VMM_CONFORMANCE_ENV: &str = "KAPSL_VLLM_VMM_CONFORMANCE";
const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(300);
/// Compiled launches also run `torch.compile` and capture CUDA graphs: about
/// 25 seconds per 1.5B model on an RTX 3090 with a cold compile cache, more
/// for larger models. An authored `startup_timeout_seconds` still wins.
const DEFAULT_COMPILED_STARTUP_TIMEOUT: Duration = Duration::from_secs(600);
/// CUDA graph memory charged per decoder layer on every device of a compiled
/// launch. Pinned vLLM, with the capture sizes it picks when Kapsl launches
/// it (51 sizes up to 512 tokens, full and piecewise graphs), took 0.40 GiB
/// for a 24-layer 0.5B model and 0.48 GiB for two 28-layer 1.5B models on an
/// RTX 3090: about 17.5 MiB per layer. The charge keeps a third on top.
const CUDA_GRAPH_BYTES_PER_LAYER: usize = 24 * 1024 * 1024;
const CUDA_GRAPH_MIN_BYTES: usize = 512 * 1024 * 1024;
/// Charge used when config.json does not say how many layers the model has.
const CUDA_GRAPH_UNKNOWN_DEPTH_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// GPU memory a vLLM process holds on each of its devices beyond weights, KV
/// cache, workspace and CUDA graphs: the CUDA context with the libraries
/// loaded into it, the allocator's reserve, and what `torch.compile` keeps.
/// With pinned vLLM on an RTX 4060 Ti, a 24-layer 0.5B model and a 28-layer
/// 1.5B model each used 0.66 to 0.68 GiB more than those four charges add up
/// to, so the amount does not follow the model size. Three such processes put
/// a 16 GB card 0.55 GB over its budget after admission had passed (#324).
/// The charge keeps about a tenth on top.
const PROCESS_OVERHEAD_BYTES: usize = 768 * 1024 * 1024;
/// Overrides `PROCESS_OVERHEAD_BYTES`: a byte count, or one with a k/m/g
/// suffix. `0` removes the charge.
const MANAGED_VLLM_PROCESS_OVERHEAD_ENV: &str = "KAPSL_VLLM_PROCESS_OVERHEAD_BYTES";
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);
const SUPERVISOR_INTERVAL: Duration = Duration::from_secs(2);
/// Pause after a growth check that unmet KV demand triggered. A connector
/// repeats a waiting reservation every 20 ms; this keeps the supervisor from
/// re-evaluating at that rate while the growth it started is being applied.
const KV_DEMAND_SUPERVISION_GAP: Duration = Duration::from_millis(100);
const SUPERVISOR_BACKOFF: Duration = Duration::from_secs(2);
const MAX_RESTARTS: u32 = 5;
const MAX_CONSECUTIVE_HEALTH_FAILURES: u8 = 15;
const DEFAULT_LEGACY_GPU_MEMORY_UTILIZATION: f64 = 0.5;
// Pinned vLLM applies gpu_memory_utilization as a whole-device free-memory
// startup guard even when kv_cache_memory_bytes is the sizing authority. A
// normal default (currently 0.92 upstream) prevents an independently admitted
// replica from starting beside an active one. Exact launches therefore pass a
// positive, negligible compatibility sentinel; MemoryAuthority admission and
// --kv-cache-memory-bytes remain the only sizing decisions.
const EXACT_MODE_GPU_MEMORY_UTILIZATION_SENTINEL: &str = "0.000000001";
const DEFAULT_KV_HEADROOM_PERCENT: usize = 20;
const MAX_KV_HEADROOM_PERCENT: usize = 100;
const DEFAULT_KV_GROW_UTILIZATION_PERCENT: usize = 80;
const DEFAULT_KV_SHRINK_UTILIZATION_PERCENT: usize = 25;
const DEFAULT_KV_SHRINK_IDLE_SECONDS: u64 = 60;
const BRIDGE_HEADER_TIMEOUT: Duration = Duration::from_secs(30);
const BRIDGE_IDLE_BODY_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_OPENAI_WIRE_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

const MANAGED_VLLM_PLANNER_SCHEMA_VERSION: u64 = 1;
pub(crate) const MANAGED_VLLM_KV_ABI_MAJOR: u64 = 1;
pub(crate) const MANAGED_VLLM_KV_ABI_MINOR: u64 = 5;

#[cfg(test)]
mod tests;
