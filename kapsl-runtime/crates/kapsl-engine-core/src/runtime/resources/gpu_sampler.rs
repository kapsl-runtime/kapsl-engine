//! Non-blocking GPU telemetry source for the runtime monitor.
//!
//! `nvidia-smi` can take 1-2 s on managed GPU platforms (Cloud Run L4 measured
//! 1.4-1.8 s), so it must never run inline on a tokio worker. Samples come from
//! NVML when it is available and fall back to a bounded `nvidia-smi` call on a
//! blocking thread, with a per-call timeout and a failure backoff.

use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Env var overriding the timeout applied to GPU telemetry probes.
pub(crate) const NVIDIA_SMI_TIMEOUT_ENV: &str = "KAPSL_NVIDIA_SMI_TIMEOUT_MS";
const DEFAULT_NVIDIA_SMI_TIMEOUT: Duration = Duration::from_millis(5000);
/// How long to stop sampling after a failed or timed-out probe.
pub(crate) const GPU_SAMPLE_BACKOFF: Duration = Duration::from_secs(30);

/// `(average utilization 0.0-1.0, used VRAM bytes, total VRAM bytes)`.
pub(crate) type GpuSample = (f64, usize, usize);
/// A blocking sample source. Runs on a blocking thread, never on the runtime.
pub(crate) type GpuSampleSource = Arc<dyn Fn() -> Option<GpuSample> + Send + Sync>;

pub(crate) fn parse_timeout_ms(raw: Option<&str>) -> Duration {
    raw.and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|ms| *ms > 0)
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_NVIDIA_SMI_TIMEOUT)
}

pub(crate) fn nvidia_smi_timeout() -> Duration {
    parse_timeout_ms(std::env::var(NVIDIA_SMI_TIMEOUT_ENV).ok().as_deref())
}

/// Run `program` and return its stdout, or `None` on spawn failure, non-zero
/// exit, or when `timeout` elapses (the child is killed so a wedged driver
/// call does not leave processes behind).
pub(crate) fn run_command_with_timeout(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut buf = String::new();
        let mut bytes = Vec::new();
        let _ = stdout.read_to_end(&mut bytes);
        buf.push_str(&String::from_utf8_lossy(&bytes));
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return None;
            }
        }
    };
    let out = reader.join().ok()?;
    status.success().then_some(out)
}

/// Run blocking `work` on the blocking pool, giving up after `timeout`. The
/// blocking thread cannot be cancelled, so callers keep a backoff to bound how
/// many abandoned threads can accumulate.
pub(crate) async fn run_blocking_with_timeout<T, F>(timeout: Duration, work: F) -> Option<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    match tokio::time::timeout(timeout, tokio::task::spawn_blocking(work)).await {
        Ok(Ok(value)) => Some(value),
        _ => None,
    }
}

/// Initialise NVML. nvml-wrapper loads `libnvidia-ml.so`, a development symlink
/// that container images with the driver libraries injected (Docker's NVIDIA
/// runtime, Vast.ai) do not carry: they only have `libnvidia-ml.so.1`. Try the
/// versioned name when the default fails, and report the default's error.
pub(crate) fn init_nvml() -> Result<nvml_wrapper::Nvml, nvml_wrapper::error::NvmlError> {
    nvml_wrapper::Nvml::init().or_else(|first| {
        nvml_wrapper::Nvml::builder()
            .lib_path(std::ffi::OsStr::new("libnvidia-ml.so.1"))
            .init()
            .map_err(|_| first)
    })
}

fn shared_nvml() -> Option<&'static nvml_wrapper::Nvml> {
    static NVML: OnceLock<Option<nvml_wrapper::Nvml>> = OnceLock::new();
    NVML.get_or_init(|| init_nvml().ok()).as_ref()
}

/// Format NVML's encoded CUDA driver version (`1000 * major + 10 * minor`,
/// e.g. 13000 -> "13.0") the way `nvidia-smi` prints it.
pub(crate) fn format_cuda_driver_version(encoded: i32) -> Option<String> {
    (encoded > 0).then(|| format!("{}.{}", encoded / 1000, (encoded % 1000) / 10))
}

/// Highest CUDA version the installed driver supports, via NVML.
pub(crate) fn nvml_cuda_version() -> Option<String> {
    format_cuda_driver_version(shared_nvml()?.sys_cuda_driver_version().ok()?)
}

/// NVIDIA kernel driver version string (`550.54.15`), via NVML.
pub(crate) fn nvml_driver_version() -> Option<String> {
    shared_nvml()?
        .sys_driver_version()
        .ok()
        .filter(|v| !v.trim().is_empty())
}

/// Fill CUDA versions that device detection left empty. `lookup` (NVML in
/// production) is only invoked when at least one entry is missing, and a
/// failed lookup leaves every entry untouched.
pub(crate) fn fill_cuda_versions<'a>(
    versions: impl IntoIterator<Item = &'a mut Option<String>>,
    lookup: impl FnOnce() -> Option<String>,
) {
    let mut missing: Vec<_> = versions.into_iter().filter(|v| v.is_none()).collect();
    if missing.is_empty() {
        return;
    }
    if let Some(version) = lookup() {
        for slot in &mut missing {
            **slot = Some(version.clone());
        }
    }
}

/// Whether this binary can run models on CUDA devices. Only a build with the
/// CUDA memory authority can (`gpu-device-pool`, which the `cuda` profile
/// turns on): every other build refuses any CUDA memory claim at admission.
pub const BUILD_USES_CUDA: bool = cfg!(feature = "gpu-device-pool");

/// Why a model that needs CUDA cannot have it, for an error message: on a
/// machine with a GPU, a build without CUDA must not report "no CUDA device".
pub fn no_cuda_reason(build_uses_cuda: bool) -> &'static str {
    if build_uses_cuda {
        "no CUDA device is available"
    } else {
        "this build of Kapsl has no CUDA support"
    }
}

/// Take the CUDA devices out of an inventory when the build cannot use them,
/// and return the devices taken out.
///
/// The load planner, provider selection and backend-pack selection all read
/// the inventory. Left alone, a CPU build on a machine with an NVIDIA GPU plans
/// every load for CUDA and is then refused at admission, and hiding the GPU
/// with `CUDA_VISIBLE_DEVICES` changes nothing because `nvidia-smi` and NVML
/// ignore it. With the devices gone the build sees the CPU-only host it can
/// actually serve from.
pub fn restrict_to_build(
    device_info: &mut kapsl_hal::device::DeviceInfo,
    build_uses_cuda: bool,
) -> Vec<kapsl_hal::device::Device> {
    if build_uses_cuda {
        return Vec::new();
    }
    let (ignored, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut device_info.devices)
        .into_iter()
        .partition(|device| matches!(device.backend, kapsl_hal::device::DeviceBackend::Cuda));
    device_info.devices = kept;
    device_info.has_cuda = false;
    ignored
}

/// What to tell the operator about the GPUs a build without CUDA leaves unused.
pub(crate) fn ignored_cuda_notice(ignored: &[kapsl_hal::device::Device]) -> String {
    let devices = if ignored.is_empty() {
        "the NVIDIA GPU on this machine is not used".to_string()
    } else {
        format!(
            "these NVIDIA devices are not used: {}",
            ignored
                .iter()
                .map(|device| format!("GPU {} ({})", device.id, device.name))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    // Only Linux x86_64 has a CUDA build to point to.
    let advice = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        ". Install the CUDA build of Kapsl (install-cuda.sh) to run models on the GPU"
    } else {
        ""
    };
    format!("this build of Kapsl has no CUDA support: models run on the CPU, and {devices}{advice}")
}

/// Detect devices the way every `kapsl` command should see them.
///
/// kapsl-hal reads the CUDA version from `nvidia-smi`, which can exceed its
/// probe timeout (Cloud Run L4: 1.4 s). Without a version, manifests with
/// `min_cuda_version` reject the device and backend packs resolve against a
/// different target, so fill missing versions from NVML. Use this instead of
/// `DeviceInfo::probe()` so `run`, `bundle`, `backend ensure` and
/// `backend-plan` agree on the host. It lists the host's devices whether or
/// not this process can use them; see [`probe_usable_devices`].
pub fn probe_devices() -> kapsl_hal::device::DeviceInfo {
    let mut device_info = kapsl_hal::device::DeviceInfo::probe();
    let found_cuda = device_info.has_cuda;
    let ignored = restrict_to_build(&mut device_info, BUILD_USES_CUDA);
    if !BUILD_USES_CUDA {
        if found_cuda || !ignored.is_empty() {
            log::warn!("{}", ignored_cuda_notice(&ignored));
        }
        return device_info;
    }
    fill_cuda_versions(
        device_info
            .devices
            .iter_mut()
            .filter(|device| matches!(device.backend, kapsl_hal::device::DeviceBackend::Cuda))
            .map(|device| &mut device.cuda_version),
        nvml_cuda_version,
    );
    device_info
}

/// [`probe_devices`] as this process can use the host: with no CUDA when the
/// CUDA runtime shows this process none of the host's CUDA devices (for
/// example `CUDA_VISIBLE_DEVICES=""`).
///
/// `kapsl run` judges its devices this way at startup. A command that says
/// what `kapsl run` would do here, such as `backend-plan` and
/// `backend ensure`, has to judge them the same way, or it names the CUDA
/// pack on a host whose GPUs the process cannot use (#487).
pub fn probe_usable_devices() -> kapsl_hal::device::DeviceInfo {
    let device_info = probe_devices();
    #[cfg(feature = "gpu-device-pool")]
    {
        let map = kapsl_hal::cuda_ordinal::installed()
            .or_else(|| crate::runtime::memory::install_cuda_ordinal_map(&device_info));
        if let Some(cpu_only) =
            crate::runtime::config::without_cuda_when_none_usable(&device_info, map.as_deref())
        {
            log::warn!(
                "no CUDA device on this machine is usable by this process (CUDA_VISIBLE_DEVICES={:?}); planning for the CPU",
                std::env::var("CUDA_VISIBLE_DEVICES").ok()
            );
            return cpu_only;
        }
    }
    device_info
}

/// Per-device `(utilization percent, used bytes, total bytes)` rows read
/// through NVML, in device-index order. `None` when NVML cannot be loaded or
/// no device could be read, so the caller falls back to `nvidia-smi`.
pub(crate) fn nvml_device_rows() -> Option<Vec<Option<(f64, usize, usize)>>> {
    let nvml = shared_nvml()?;
    let count = nvml.device_count().ok()?;
    let rows: Vec<_> = (0..count)
        .map(|index| {
            let device = nvml.device_by_index(index).ok()?;
            let util = device.utilization_rates().ok()?.gpu as f64;
            let mem = device.memory_info().ok()?;
            let used = mem.used.saturating_sub(driver_reserved_bytes(&device));
            Some((util, used as usize, mem.total as usize))
        })
        .collect();
    rows.iter().any(Option::is_some).then_some(rows)
}

/// Bytes the driver sets aside on a device for itself (NVML's `reserved`).
///
/// The classic `nvmlDeviceGetMemoryInfo` that nvml-wrapper exposes counts them
/// as used (453 MiB per RTX 3090 on driver 610), while `nvidia-smi`'s
/// `memory.used` and the per-process figures do not. Summed over the devices
/// that inflated the engine's observed CUDA bytes by the reserve of every GPU
/// whenever NVML loaded, and did not when the `nvidia-smi` fallback ran. Read
/// them with the v2 call; 0 (the v1 behaviour) when the driver lacks it.
fn driver_reserved_bytes(device: &nvml_wrapper::Device<'_>) -> u64 {
    use nvml_wrapper_sys::bindings::{nvmlMemory_v2_t, NvmlLib};
    static LIB: OnceLock<Option<NvmlLib>> = OnceLock::new();
    // NVML_STRUCT_VERSION(Memory, 2): struct size | (version << 24).
    const MEMORY_V2: u32 = std::mem::size_of::<nvmlMemory_v2_t>() as u32 | (2 << 24);
    let lib = LIB.get_or_init(|| {
        // SAFETY: loading the driver's NVML library, which `shared_nvml` has already
        // loaded and initialised in this process; dlopen returns the same instance.
        unsafe {
            NvmlLib::new("libnvidia-ml.so.1")
                .or_else(|_| NvmlLib::new("libnvidia-ml.so"))
                .ok()
        }
    });
    let Some(query) = lib
        .as_ref()
        .and_then(|lib| lib.nvmlDeviceGetMemoryInfo_v2.as_ref().ok())
    else {
        return 0;
    };
    let mut info = nvmlMemory_v2_t {
        version: MEMORY_V2,
        total: 0,
        reserved: 0,
        free: 0,
        used: 0,
    };
    // SAFETY: `info` is a valid, initialised `nvmlMemory_v2_t` with its version
    // set; the handle belongs to the initialised NVML instance.
    let status = unsafe { query(device.handle(), &mut info) };
    if status == 0 {
        info.reserved
    } else {
        0
    }
}

/// GPU memory per device, keyed by NVML index (the engine's CUDA device id).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct DeviceMemorySample {
    /// Device-wide used bytes, driver-reserved memory excluded.
    pub(crate) used: std::collections::HashMap<usize, usize>,
    /// This process's own bytes per device, when NVML lists the process (it
    /// does not inside some PID namespaces); `None` otherwise.
    pub(crate) process: Option<std::collections::HashMap<usize, usize>>,
}

fn nvml_device_memory() -> Option<DeviceMemorySample> {
    use nvml_wrapper::enums::device::UsedGpuMemory;
    let nvml = shared_nvml()?;
    let count = nvml.device_count().ok()?;
    let pid = std::process::id();
    let mut sample = DeviceMemorySample::default();
    let mut process = std::collections::HashMap::new();
    let mut listed = false;
    for index in 0..count {
        let Ok(device) = nvml.device_by_index(index) else {
            continue;
        };
        let Ok(memory) = device.memory_info() else {
            continue;
        };
        let id = index as usize;
        sample.used.insert(
            id,
            memory.used.saturating_sub(driver_reserved_bytes(&device)) as usize,
        );
        let mut ours = 0usize;
        if let Ok(processes) = device.running_compute_processes() {
            for entry in processes.iter().filter(|entry| entry.pid == pid) {
                listed = true;
                if let UsedGpuMemory::Used(bytes) = entry.used_gpu_memory {
                    ours = ours.saturating_add(usize::try_from(bytes).unwrap_or(0));
                }
            }
        }
        process.insert(id, ours);
    }
    if sample.used.is_empty() {
        return None;
    }
    sample.process = listed.then_some(process);
    Some(sample)
}

/// Parse `nvidia-smi --query-gpu=index,memory.used` (MiB, no units) CSV.
fn parse_smi_device_used(stdout: &str) -> std::collections::HashMap<usize, usize> {
    stdout
        .lines()
        .filter_map(|line| {
            let mut parts = line.split(',').map(str::trim);
            let index = parts.next()?.parse::<usize>().ok()?;
            let mib = parts.next()?.parse::<f64>().ok()?;
            Some((index, (mib * 1024.0 * 1024.0) as usize))
        })
        .collect()
}

/// Per-device GPU memory: NVML first (device-wide and per-process), then a
/// bounded `nvidia-smi` call (device-wide only).
pub(crate) fn sample_device_memory_blocking(smi_timeout: Duration) -> Option<DeviceMemorySample> {
    if let Some(sample) = nvml_device_memory() {
        return Some(sample);
    }
    let stdout = run_command_with_timeout(
        "nvidia-smi",
        &[
            "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits",
        ],
        smi_timeout,
    )?;
    let used = parse_smi_device_used(&stdout);
    (!used.is_empty()).then_some(DeviceMemorySample {
        used,
        process: None,
    })
}

/// Samples GPU telemetry off the async runtime, with a timeout and a backoff
/// after failure.
pub(crate) struct GpuSampler {
    source: GpuSampleSource,
    timeout: Duration,
    backoff: Duration,
    retry_after: Option<Instant>,
}

impl GpuSampler {
    pub(crate) fn new(source: GpuSampleSource, timeout: Duration, backoff: Duration) -> Self {
        Self {
            source,
            timeout,
            backoff,
            retry_after: None,
        }
    }

    /// True while a previous failure's backoff window is still open at `now`.
    pub(crate) fn backing_off(&self, now: Instant) -> bool {
        self.retry_after
            .is_some_and(|retry_after| now < retry_after)
    }

    /// One sample, or `None` while backing off or when the source fails or
    /// exceeds the timeout (which opens a new backoff window).
    pub(crate) async fn sample(&mut self, now: Instant) -> Option<GpuSample> {
        if self.backing_off(now) {
            return None;
        }
        let source = self.source.clone();
        let sample = run_blocking_with_timeout(self.timeout, move || source())
            .await
            .flatten();
        self.retry_after = match sample {
            Some(_) => None,
            None => Some(now + self.backoff),
        };
        sample
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const SAMPLE: GpuSample = (0.5, 1024, 4096);

    fn counting_source(
        calls: Arc<AtomicUsize>,
        delay: Duration,
        result: Option<GpuSample>,
    ) -> GpuSampleSource {
        Arc::new(move || {
            calls.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(delay);
            result
        })
    }

    #[tokio::test(flavor = "current_thread")]
    async fn slow_source_does_not_block_the_async_runtime() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut sampler = GpuSampler::new(
            counting_source(calls, Duration::from_millis(300), Some(SAMPLE)),
            Duration::from_secs(5),
            Duration::from_secs(30),
        );
        let ticks = Arc::new(AtomicUsize::new(0));
        let ticker = {
            let ticks = ticks.clone();
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    ticks.fetch_add(1, Ordering::SeqCst);
                }
            })
        };
        let sampled = sampler.sample(Instant::now()).await;
        ticker.abort();
        assert_eq!(sampled, Some(SAMPLE));
        // A blocking call on this single-threaded runtime would starve the ticker.
        assert!(ticks.load(Ordering::SeqCst) >= 5, "runtime was blocked");
    }

    #[tokio::test]
    async fn timeout_is_honored_and_triggers_backoff() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut sampler = GpuSampler::new(
            counting_source(calls, Duration::from_secs(3), Some(SAMPLE)),
            Duration::from_millis(50),
            Duration::from_secs(30),
        );
        let start = Instant::now();
        assert_eq!(sampler.sample(start).await, None);
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "timeout not honored"
        );
        assert!(sampler.backing_off(start + Duration::from_secs(1)));
    }

    #[tokio::test]
    async fn failure_backs_off_without_calling_source_then_retries() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut sampler = GpuSampler::new(
            counting_source(calls.clone(), Duration::ZERO, None),
            Duration::from_secs(5),
            Duration::from_secs(30),
        );
        let t0 = Instant::now();
        assert_eq!(sampler.sample(t0).await, None);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Inside the 30 s window the source is not touched.
        assert!(sampler.backing_off(t0 + Duration::from_secs(29)));
        assert_eq!(sampler.sample(t0 + Duration::from_secs(29)).await, None);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // After the window it is retried.
        assert!(!sampler.backing_off(t0 + Duration::from_secs(31)));
        assert_eq!(sampler.sample(t0 + Duration::from_secs(31)).await, None);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn success_clears_backoff() {
        let ok = Arc::new(AtomicUsize::new(0));
        let flip = ok.clone();
        let source: GpuSampleSource =
            Arc::new(move || (flip.load(Ordering::SeqCst) == 1).then_some(SAMPLE));
        let mut sampler = GpuSampler::new(source, Duration::from_secs(5), Duration::from_secs(30));
        let t0 = Instant::now();
        assert_eq!(sampler.sample(t0).await, None);
        ok.store(1, Ordering::SeqCst);
        let t1 = t0 + Duration::from_secs(31);
        assert_eq!(sampler.sample(t1).await, Some(SAMPLE));
        assert!(!sampler.backing_off(t1));
    }

    // Programs of the system itself. On Windows `sleep`, `echo` and `false`
    // exist only where Git's tools are on the PATH, and a program that does
    // not start gives `None` like one that fails or is killed.
    #[cfg(windows)]
    const HANGS: (&str, &[&str]) = ("ping", &["-n", "6", "127.0.0.1"]);
    #[cfg(not(windows))]
    const HANGS: (&str, &[&str]) = ("sleep", &["5"]);
    #[cfg(windows)]
    const PRINTS_HELLO: (&str, &[&str]) = ("cmd", &["/C", "echo", "hello"]);
    #[cfg(not(windows))]
    const PRINTS_HELLO: (&str, &[&str]) = ("echo", &["hello"]);
    #[cfg(windows)]
    const FAILS: (&str, &[&str]) = ("cmd", &["/C", "exit", "1"]);
    #[cfg(not(windows))]
    const FAILS: (&str, &[&str]) = ("false", &[]);

    #[test]
    fn command_runner_kills_a_hung_child_at_the_deadline() {
        let timeout = Duration::from_millis(100);
        let start = Instant::now();
        let out = run_command_with_timeout(HANGS.0, HANGS.1, timeout);
        let elapsed = start.elapsed();
        assert!(out.is_none());
        // A child that never started also gives `None`, but at once.
        assert!(elapsed >= timeout, "the child did not run: {elapsed:?}");
        assert!(elapsed < Duration::from_secs(2));
    }

    #[test]
    fn command_runner_returns_stdout_on_success() {
        let out = run_command_with_timeout(PRINTS_HELLO.0, PRINTS_HELLO.1, Duration::from_secs(5));
        assert_eq!(out.as_deref().map(str::trim), Some("hello"));
    }

    #[test]
    fn command_runner_none_on_failure_or_missing_binary() {
        assert!(run_command_with_timeout(FAILS.0, FAILS.1, Duration::from_secs(5)).is_none());
        assert!(
            run_command_with_timeout("definitely-not-a-binary", &[], Duration::from_secs(5))
                .is_none()
        );
    }

    #[test]
    fn timeout_env_parsing_defaults_on_missing_zero_or_garbage() {
        assert_eq!(parse_timeout_ms(None), Duration::from_millis(5000));
        assert_eq!(parse_timeout_ms(Some("0")), Duration::from_millis(5000));
        assert_eq!(parse_timeout_ms(Some("abc")), Duration::from_millis(5000));
        assert_eq!(
            parse_timeout_ms(Some(" 1200 ")),
            Duration::from_millis(1200)
        );
    }

    #[test]
    fn cuda_driver_version_formats_as_major_minor() {
        assert_eq!(format_cuda_driver_version(13000).as_deref(), Some("13.0"));
        assert_eq!(format_cuda_driver_version(12060).as_deref(), Some("12.6"));
        assert_eq!(format_cuda_driver_version(12040).as_deref(), Some("12.4"));
        assert_eq!(format_cuda_driver_version(11080).as_deref(), Some("11.8"));
        assert_eq!(format_cuda_driver_version(0), None);
        assert_eq!(format_cuda_driver_version(-1), None);
    }

    #[test]
    fn fill_cuda_versions_sets_only_missing_entries() {
        let mut versions = [None, Some("12.1".to_string()), None];
        fill_cuda_versions(versions.iter_mut(), || Some("13.0".to_string()));
        assert_eq!(
            versions,
            [
                Some("13.0".to_string()),
                Some("12.1".to_string()),
                Some("13.0".to_string())
            ]
        );
    }

    #[test]
    fn fill_cuda_versions_leaves_none_when_nvml_unavailable() {
        let mut versions = [None, None];
        fill_cuda_versions(versions.iter_mut(), || None);
        assert_eq!(versions, [None, None]);
    }

    #[test]
    fn fill_cuda_versions_does_not_query_nvml_when_nothing_is_missing() {
        let mut versions = [Some("12.1".to_string())];
        fill_cuda_versions(versions.iter_mut(), || panic!("NVML must not be queried"));
        assert_eq!(versions, [Some("12.1".to_string())]);
    }
}

#[cfg(test)]
mod device_memory_tests {
    use super::*;

    #[test]
    fn nvidia_smi_device_rows_are_keyed_by_index() {
        let used = parse_smi_device_used("0, 1769\n1, 12\nnot a row\n");
        assert_eq!(used.get(&0), Some(&(1769 * 1024 * 1024)));
        assert_eq!(used.get(&1), Some(&(12 * 1024 * 1024)));
        assert_eq!(used.len(), 2);
    }
}
