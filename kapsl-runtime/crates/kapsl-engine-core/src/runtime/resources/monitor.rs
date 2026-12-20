//! Runtime telemetry sampling, pressure evaluation, and metrics export.

use crate::runtime::config::optional_env_var;
use crate::runtime::env::{
    PRESSURE_CONSERVE_MAX_TOKENS_ENV, PRESSURE_EMERGENCY_MAX_TOKENS_ENV,
    PRESSURE_GPU_MEM_CONSERVE_PCT_ENV, PRESSURE_GPU_MEM_EMERGENCY_PCT_ENV,
    PRESSURE_GPU_UTIL_CONSERVE_PCT_ENV, PRESSURE_GPU_UTIL_EMERGENCY_PCT_ENV,
    PRESSURE_MEMORY_CONSERVE_PCT_ENV, PRESSURE_MEMORY_EMERGENCY_PCT_ENV,
};
use crate::runtime::memory::{device_vram_cap_bytes, GpuRegionMetrics, MemorySnapshot};
use crate::runtime::model::ModelManager;
use crate::runtime::resources::gpu_sampler::{
    nvidia_smi_timeout, nvml_device_rows, run_blocking_with_timeout, run_command_with_timeout,
    sample_device_memory_blocking, GpuSample, GpuSampler, GPU_SAMPLE_BACKOFF,
};
use crate::runtime::resources::RuntimeResources;
use kapsl_hal::device::DeviceInfo;
use parking_lot::RwLock;
use prometheus::Registry;
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use sysinfo::{Pid, System};

mod exporters;
mod foreign_vram;
pub(crate) use exporters::*;
pub(crate) use foreign_vram::*;

#[derive(Debug, Clone, Default)]
pub struct RuntimeSamples {
    pub process_memory_bytes: usize,
    pub total_system_memory_bytes: Option<usize>,
    pub gpu_utilization: f64,
    pub gpu_memory_bytes: Option<usize>,
    pub gpu_memory_total_bytes: Option<usize>,
    /// VRAM held by co-tenant processes (summed across devices), from
    /// `sample_foreign_vram`. Subtracted from `gpu_memory_bytes` in the pressure
    /// calculation so a trainer sharing the GPU throttles kapsl's *concurrency*
    /// (via the KV ceiling) rather than tripping Conserve/Emergency and
    /// truncating every request's max_new_tokens. `None` when the co-tenancy
    /// probe is disabled or unavailable, which leaves pressure behavior exactly
    /// as before.
    pub foreign_gpu_memory_bytes: Option<usize>,
    pub collected_at_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimePressureState {
    Normal = 0,
    Conserve = 1,
    Emergency = 2,
}

impl RuntimePressureState {
    pub fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Conserve,
            2 => Self::Emergency,
            _ => Self::Normal,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Conserve => "conserve",
            Self::Emergency => "emergency",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RuntimePressureConfig {
    pub memory_conserve_ratio: f64,
    pub memory_emergency_ratio: f64,
    pub gpu_util_conserve_ratio: f64,
    /// `None` unless the operator set it: a busy GPU is the normal state of a
    /// serving engine, not a shortage, so utilization alone is no emergency.
    pub gpu_util_emergency_ratio: Option<f64>,
    pub gpu_mem_conserve_ratio: f64,
    pub gpu_mem_emergency_ratio: f64,
    pub conserve_max_new_tokens: Option<u32>,
    pub emergency_max_new_tokens: Option<u32>,
}

impl RuntimePressureConfig {
    pub(crate) fn from_env() -> Self {
        let memory_conserve_pct = optional_env_var(PRESSURE_MEMORY_CONSERVE_PCT_ENV)
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(80.0)
            .clamp(0.0, 100.0);
        let memory_emergency_pct = optional_env_var(PRESSURE_MEMORY_EMERGENCY_PCT_ENV)
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(90.0)
            .clamp(memory_conserve_pct, 100.0);
        let gpu_util_conserve_pct = optional_env_var(PRESSURE_GPU_UTIL_CONSERVE_PCT_ENV)
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(85.0)
            .clamp(0.0, 100.0);
        let gpu_util_emergency_pct = optional_env_var(PRESSURE_GPU_UTIL_EMERGENCY_PCT_ENV)
            .and_then(|v| v.parse::<f64>().ok())
            .map(|v| v.clamp(gpu_util_conserve_pct, 100.0));
        let gpu_mem_conserve_pct = optional_env_var(PRESSURE_GPU_MEM_CONSERVE_PCT_ENV)
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(85.0)
            .clamp(0.0, 100.0);
        let gpu_mem_emergency_pct = optional_env_var(PRESSURE_GPU_MEM_EMERGENCY_PCT_ENV)
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(95.0)
            .clamp(gpu_mem_conserve_pct, 100.0);
        let conserve_max_new_tokens = optional_env_var(PRESSURE_CONSERVE_MAX_TOKENS_ENV)
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|v| *v > 0);
        let emergency_max_new_tokens = optional_env_var(PRESSURE_EMERGENCY_MAX_TOKENS_ENV)
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|v| *v > 0)
            .or(Some(128));

        Self {
            memory_conserve_ratio: memory_conserve_pct / 100.0,
            memory_emergency_ratio: memory_emergency_pct / 100.0,
            gpu_util_conserve_ratio: gpu_util_conserve_pct / 100.0,
            gpu_util_emergency_ratio: gpu_util_emergency_pct.map(|pct| pct / 100.0),
            gpu_mem_conserve_ratio: gpu_mem_conserve_pct / 100.0,
            gpu_mem_emergency_ratio: gpu_mem_emergency_pct / 100.0,
            conserve_max_new_tokens,
            emergency_max_new_tokens,
        }
    }

    pub(crate) fn max_new_tokens_cap(&self, state: RuntimePressureState) -> Option<u32> {
        match state {
            RuntimePressureState::Normal => None,
            RuntimePressureState::Conserve => self.conserve_max_new_tokens,
            RuntimePressureState::Emergency => self.emergency_max_new_tokens,
        }
    }
}

/// Memory pressure is derived solely from the authority snapshot. Raw sampler
/// fields remain available for the system API, while only non-memory GPU
/// utilization is consumed directly here. A busy GPU alone stops at Conserve
/// unless the operator set an emergency threshold for it.
pub fn evaluate_authority_pressure_state(
    memory: &MemorySnapshot,
    gpu_utilization: f64,
    config: &RuntimePressureConfig,
) -> RuntimePressureState {
    let host_ratio = memory.max_host_ratio();
    let device_ratio = memory.max_device_ratio();
    let gpu_util_ratio = gpu_utilization.clamp(0.0, 1.0);

    if host_ratio.is_some_and(|ratio| ratio >= config.memory_emergency_ratio)
        || device_ratio.is_some_and(|ratio| ratio >= config.gpu_mem_emergency_ratio)
        || config
            .gpu_util_emergency_ratio
            .is_some_and(|ratio| gpu_util_ratio >= ratio)
    {
        return RuntimePressureState::Emergency;
    }
    if host_ratio.is_some_and(|ratio| ratio >= config.memory_conserve_ratio)
        || device_ratio.is_some_and(|ratio| ratio >= config.gpu_mem_conserve_ratio)
        || gpu_util_ratio >= config.gpu_util_conserve_ratio
    {
        return RuntimePressureState::Conserve;
    }
    RuntimePressureState::Normal
}

#[derive(Debug, Clone)]
pub struct ThroughputSample {
    pub(crate) last_total: u64,
    pub(crate) last_timestamp: Instant,
    pub(crate) throughput: f64,
}

/// Maximum number of recent latency observations retained per model.
pub(crate) const LATENCY_WINDOW_CAPACITY: usize = 256;

/// Bounded ring of recent end-to-end inference latencies (milliseconds) for a
/// single model. Surfaced as avg/p99 on `GET /api/models` so the enterprise
/// autoscaler can scale workers on latency SLOs, not just queue depth.
#[derive(Debug, Clone, Default)]
pub struct LatencyWindow {
    samples: std::collections::VecDeque<f64>,
}

impl LatencyWindow {
    pub(crate) fn record(&mut self, latency_ms: f64) {
        if !latency_ms.is_finite() || latency_ms < 0.0 {
            return;
        }
        if self.samples.len() >= LATENCY_WINDOW_CAPACITY {
            self.samples.pop_front();
        }
        self.samples.push_back(latency_ms);
    }

    pub fn average_ms(&self) -> f64 {
        if self.samples.is_empty() {
            return 0.0;
        }
        self.samples.iter().sum::<f64>() / self.samples.len() as f64
    }

    pub fn p99_ms(&self) -> f64 {
        self.percentile_ms(0.99)
    }

    /// Nearest-rank percentile over the current window; 0.0 when empty.
    pub(crate) fn percentile_ms(&self, quantile: f64) -> f64 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<f64> = self.samples.iter().copied().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let rank = (quantile.clamp(0.0, 1.0) * sorted.len() as f64)
            .ceil()
            .max(1.0) as usize;
        sorted[rank.min(sorted.len()) - 1]
    }
}

/// Shared model-level observations used by inference and model-status routes.
///
/// Keeping the related windows behind one injected object prevents callers from
/// constructing or wiring four independent lock-protected maps. The HTTP layer
/// still owns presentation, while inference owns latency recording.
#[derive(Default)]
pub struct ModelTelemetry {
    pub throughput_samples: RwLock<HashMap<u32, ThroughputSample>>,
    pub generated_token_samples: RwLock<HashMap<u32, ThroughputSample>>,
    pub total_token_samples: RwLock<HashMap<u32, ThroughputSample>>,
    pub latency_samples: RwLock<HashMap<u32, LatencyWindow>>,
}

pub fn update_throughput(
    samples: &mut HashMap<u32, ThroughputSample>,
    model_id: u32,
    total_inferences: u64,
    now: Instant,
) -> f64 {
    if let Some(entry) = samples.get_mut(&model_id) {
        let elapsed = now.duration_since(entry.last_timestamp).as_secs_f64();
        let delta = total_inferences.saturating_sub(entry.last_total);
        let throughput = if elapsed > 0.0 {
            delta as f64 / elapsed
        } else {
            entry.throughput
        };
        entry.last_total = total_inferences;
        entry.last_timestamp = now;
        entry.throughput = throughput;
        throughput
    } else {
        samples.insert(
            model_id,
            ThroughputSample {
                last_total: total_inferences,
                last_timestamp: now,
                throughput: 0.0,
            },
        );
        0.0
    }
}

/// Blocking GPU sample: NVML first (microseconds, no process spawn), then a
/// bounded `nvidia-smi` call. Callers must run this off the async runtime; see
/// [`GpuSampler`].
pub(crate) fn sample_gpu_blocking(smi_timeout: Duration) -> Option<GpuSample> {
    if let Some(rows) = nvml_device_rows() {
        if let Some(sample) = aggregate_gpu_rows(rows, device_vram_cap_bytes) {
            return Some(sample);
        }
    }
    let stdout = run_command_with_timeout(
        "nvidia-smi",
        &[
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        smi_timeout,
    )?;
    aggregate_gpu_samples(&stdout, device_vram_cap_bytes)
}

pub(crate) fn production_gpu_sampler() -> GpuSampler {
    let timeout = nvidia_smi_timeout();
    GpuSampler::new(
        Arc::new(move || sample_gpu_blocking(timeout)),
        timeout,
        GPU_SAMPLE_BACKOFF,
    )
}

/// Parse `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total` CSV
/// (one line per GPU, in device-index order) into average utilization plus
/// summed used/total VRAM bytes. `cap_for_device` supplies the cooperative
/// software-vGPU cap per device index: each GPU's reported *total* is clamped to
/// its cap so back-pressure and the enterprise admission guard reason about the
/// virtual slice, not the physical card. The cap never inflates the reported
/// total (it is a `min`), and a missing cap leaves the device unchanged. Split
/// out from the command invocation so the clamp is unit-testable without a GPU.
fn aggregate_gpu_samples(
    stdout: &str,
    cap_for_device: impl Fn(usize) -> Option<usize>,
) -> Option<GpuSample> {
    aggregate_gpu_rows(
        stdout.lines().map(|line| {
            let mut parts = line.split(',').map(str::trim);
            let (util, mem_mb, mem_total_mb) = (parts.next()?, parts.next()?, parts.next()?);
            Some((
                util.parse::<f64>().ok()?,
                (mem_mb.parse::<f64>().ok()? * 1024.0 * 1024.0) as usize,
                (mem_total_mb.parse::<f64>().ok()? * 1024.0 * 1024.0) as usize,
            ))
        }),
        cap_for_device,
    )
}

/// Shared aggregation for both telemetry sources. Each row is
/// `(utilization percent, used bytes, total bytes)` for the device at that
/// position (`None` for an unreadable device, which keeps later indices
/// aligned with the physical device index the cap lookup uses).
fn aggregate_gpu_rows(
    rows: impl IntoIterator<Item = Option<(f64, usize, usize)>>,
    cap_for_device: impl Fn(usize) -> Option<usize>,
) -> Option<GpuSample> {
    let mut total_util = 0.0;
    let mut total_mem_bytes: usize = 0;
    let mut total_mem_capacity_bytes: usize = 0;
    let mut count = 0.0;

    for (device_index, row) in rows.into_iter().enumerate() {
        let Some((util, used_bytes, total_bytes)) = row else {
            continue;
        };
        let capped_total =
            cap_for_device(device_index).map_or(total_bytes, |cap| total_bytes.min(cap));
        total_util += util;
        total_mem_bytes = total_mem_bytes.saturating_add(used_bytes);
        total_mem_capacity_bytes = total_mem_capacity_bytes.saturating_add(capped_total);
        count += 1.0;
    }

    if count == 0.0 {
        return None;
    }

    let avg_util = (total_util / count) / 100.0;
    Some((avg_util, total_mem_bytes, total_mem_capacity_bytes))
}

/// Dependencies consumed by the process-wide resource sampler.
pub struct RuntimeMonitorConfig {
    pub device_info: Arc<DeviceInfo>,
    pub resources: Arc<RuntimeResources>,
    pub models: Arc<ModelManager>,
    pub registry: Arc<Registry>,
}

/// Running process/resource monitor and the observations it publishes.
///
/// The handle owns its background task so the runtime supervisor can terminate
/// it together with the serving tasks instead of leaving detached work behind.
pub struct RuntimeMonitor {
    samples: Arc<RwLock<RuntimeSamples>>,
    telemetry: Arc<ModelTelemetry>,
    task: tokio::task::JoinHandle<()>,
}

impl RuntimeMonitor {
    pub fn start(config: RuntimeMonitorConfig) -> Self {
        let RuntimeMonitorConfig {
            device_info,
            resources,
            models,
            registry,
        } = config;
        let samples = Arc::new(RwLock::new(RuntimeSamples::default()));
        let telemetry = Arc::new(ModelTelemetry::default());
        let samples_for_task = samples.clone();
        let has_cuda = device_info.has_cuda;
        // The inventory already holds each GPU's UUID, so the co-tenancy probe
        // does not ask `nvidia-smi` for it on every sample.
        let gpu_index_by_uuid = Arc::new(gpu_uuid_index(&device_info.devices));
        let pressure_config = resources.pressure().config();
        let pressure_state = resources.pressure().state();
        let kv = resources.kv().clone();
        let memory = resources.memory().clone();
        let cotenancy_guard = cotenancy_guard_enabled();
        let mut cotenancy_exporter =
            cotenancy_guard.then(|| CotenancyCeilingExporter::new(&registry));
        let memory_exporter = MemorySnapshotExporter::new(&registry);
        if has_cuda {
            // From here on, observed GPU memory that stops refreshing is stale.
            memory.expect_cuda_sampling();
        }
        let gpu_region_metrics = GpuRegionMetrics::new(&registry);

        let task = tokio::spawn(async move {
            let pid = Pid::from_u32(std::process::id());
            let mut system = System::new();
            let mut interval = tokio::time::interval(Duration::from_secs(2));
            let mut gpu_sampler = production_gpu_sampler();
            let smi_timeout = nvidia_smi_timeout();
            system.refresh_memory();
            let total_system_memory_bytes = system_memory_bytes_from_sysinfo(system.total_memory());

            loop {
                interval.tick().await;

                // Reclaim KV block quota from engines whose health changed.
                kv.maybe_rebalance_for_health();
                // Backend-owned allocations may change after model loading.
                models.reconcile_memory_reports();

                system.refresh_process(pid);
                let process_memory_bytes = system
                    .process(pid)
                    .map(|process| process.memory() as usize)
                    .unwrap_or(0);

                let now = Instant::now();
                let (gpu_utilization, gpu_memory_bytes, gpu_memory_total_bytes) = if has_cuda {
                    match gpu_sampler.sample(now).await {
                        Some((utilization, used_bytes, total_bytes)) => {
                            (utilization, Some(used_bytes), Some(total_bytes))
                        }
                        None => (0.0, None, None),
                    }
                } else {
                    (0.0, None, None)
                };

                // Per-device figures for the memory authority: the device-wide total
                // cannot say which GPU holds the bytes.
                let device_memory = if has_cuda && gpu_memory_bytes.is_some() {
                    run_blocking_with_timeout(smi_timeout * 2, move || {
                        sample_device_memory_blocking(smi_timeout)
                    })
                    .await
                    .flatten()
                } else {
                    None
                };
                let mut foreign_by_device: HashMap<usize, usize> = HashMap::new();
                let foreign_gpu_memory_bytes =
                    if cotenancy_guard && has_cuda && !gpu_sampler.backing_off(now) {
                        let foreign =
                            sample_foreign_vram_async(gpu_index_by_uuid.clone(), smi_timeout).await;
                        foreign_by_device = foreign.clone();
                        let ceilings = memory.reconcile_external_device_memory(&foreign);
                        if ceilings
                            .iter()
                            .any(|sample| sample.smoothed_bytes != sample.previous_bytes)
                        {
                            kv.rebalance_kv_caps();
                        }
                        if let Some(exporter) = cotenancy_exporter.as_mut() {
                            exporter.observe(&ceilings);
                        }
                        Some(foreign.values().sum::<usize>())
                    } else {
                        None
                    };

                let snapshot = RuntimeSamples {
                    process_memory_bytes,
                    total_system_memory_bytes,
                    gpu_utilization,
                    gpu_memory_bytes,
                    gpu_memory_total_bytes,
                    foreign_gpu_memory_bytes,
                    collected_at_ms: SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis() as u64,
                };
                *samples_for_task.write() = snapshot.clone();

                // Admission sees the memory the kernel cannot drop; mapped model
                // files are page cache (#360). Stats and pressure keep RSS.
                memory.observe_process_memory(
                    crate::runtime::memory::host::process_unreclaimable_bytes()
                        .unwrap_or(process_memory_bytes),
                );
                if let Some(sample) = &device_memory {
                    // This process's own bytes on each device when NVML lists it,
                    // otherwise the device's used bytes minus other processes.
                    let per_device: HashMap<usize, usize> = sample
                        .used
                        .iter()
                        .map(|(&device_id, &used)| {
                            let bytes = match &sample.process {
                                Some(process) => process.get(&device_id).copied().unwrap_or(0),
                                None => used.saturating_sub(
                                    foreign_by_device.get(&device_id).copied().unwrap_or(0),
                                ),
                            };
                            (device_id, bytes)
                        })
                        .collect();
                    memory.observe_cuda_memory_by_device(&per_device);
                } else if let Some(gpu_bytes) = gpu_memory_bytes {
                    memory.observe_cuda_memory_total(
                        gpu_bytes.saturating_sub(foreign_gpu_memory_bytes.unwrap_or(0)),
                    );
                }
                let memory_snapshot = memory.snapshot();
                memory_exporter.observe(&memory_snapshot);
                gpu_region_metrics.observe(&memory.gpu_region_snapshots());
                let next_state = evaluate_authority_pressure_state(
                    &memory_snapshot,
                    snapshot.gpu_utilization,
                    &pressure_config,
                );
                let previous_raw = pressure_state.swap(next_state as u8, Ordering::Relaxed);
                let previous = RuntimePressureState::from_u8(previous_raw);
                if previous != next_state {
                    log::warn!(
                        "Runtime pressure state changed: {} -> {} (rss={}B total_mem={}B gpu_util={:.2} gpu_mem={:?}/{:?} foreign_gpu_mem={:?})",
                        previous.as_str(),
                        next_state.as_str(),
                        snapshot.process_memory_bytes,
                        snapshot.total_system_memory_bytes.unwrap_or(0),
                        snapshot.gpu_utilization,
                        snapshot.gpu_memory_bytes,
                        snapshot.gpu_memory_total_bytes,
                        snapshot.foreign_gpu_memory_bytes
                    );
                }
            }
        });

        Self {
            samples,
            telemetry,
            task,
        }
    }

    pub fn samples(&self) -> Arc<RwLock<RuntimeSamples>> {
        self.samples.clone()
    }

    pub fn telemetry(&self) -> Arc<ModelTelemetry> {
        self.telemetry.clone()
    }

    pub fn abort(&self) {
        self.task.abort();
    }
}

pub fn system_memory_bytes_from_sysinfo(bytes: u64) -> Option<usize> {
    // sysinfo 0.30 reports memory in bytes. Older releases used KiB.
    usize::try_from(bytes).ok()
}

#[cfg(test)]
mod latency_window_tests;

#[cfg(test)]
mod pressure_state_tests;

#[cfg(test)]
mod vram_clamp_tests;

#[cfg(test)]
mod foreign_vram_tests;

#[cfg(test)]
mod cotenancy_exporter_tests;
