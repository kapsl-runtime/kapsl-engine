//! The managed vLLM child process: spawning it, its readiness state,
//! health probes and stopping it.

use crate::runtime::kv::ManagedKvReadinessFence;
use crate::runtime::managed::bridge::{
    ManagedVllmBridgeTelemetry, ManagedVllmHttpBridge, ManagedVllmRequestTimeouts,
};
use crate::runtime::managed::{
    bridge_error_to_engine, ManagedVllmConnectorCapabilities, ManagedVllmDeployment,
    ManagedVllmExactPlanTemplate, ManagedVllmPlannerInvocation, ManagedVllmReplicaState,
    ManagedVllmSettings, ManagedVllmTelemetry, HEALTH_TIMEOUT,
};
use kapsl_engine_api::EngineError;
use parking_lot::Mutex;
use std::path::PathBuf;
use std::process::{Child, ExitStatus};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub(super) struct ManagedVllmProcessSpec {
    pub(super) python: PathBuf,
    pub(super) model_root: PathBuf,
    pub(super) served_model_name: String,
    pub(super) endpoint: String,
    pub(super) port: u16,
    pub(super) log_path: PathBuf,
    pub(super) settings: ManagedVllmSettings,
    pub(super) connector_capabilities: ManagedVllmConnectorCapabilities,
    pub(super) tensor_parallel_size: usize,
    pub(super) cuda_visible_devices: String,
    pub(super) planner_invocation: Option<ManagedVllmPlannerInvocation>,
}

#[derive(Clone, Debug)]
pub(super) enum ManagedVllmMemoryArgument {
    LegacyFraction(f64),
    ExactBytes(u64),
}

#[derive(Clone, Debug)]
pub(super) struct ManagedVllmLaunchSpec {
    pub(super) kv_transfer_config: String,
    pub(super) memory_argument: ManagedVllmMemoryArgument,
}

pub(super) struct ManagedVllmProcess {
    pub(super) spec: ManagedVllmProcessSpec,
    pub(super) launch: Mutex<ManagedVllmLaunchSpec>,
    pub(super) exact_plan: Mutex<Option<ManagedVllmExactPlanTemplate>>,
    pub(super) launch_preparation: tokio::sync::Mutex<()>,
    pub(super) bridge: ManagedVllmHttpBridge,
    lifecycle: Mutex<()>,
    pub(super) child: Mutex<Option<Child>>,
    pub(super) shutdown: AtomicBool,
    pub(super) restarts: AtomicU32,
    pub(super) readiness: AtomicU8,
    pub(super) readiness_epoch: AtomicU64,
    pub(super) kv_readiness_fence: Arc<ManagedKvReadinessFence>,
    pub(super) published_kv_readiness_epoch: AtomicU64,
    pub(super) generation: AtomicU64,
    pub(super) initial_kv_blocks: AtomicU64,
    pub(super) telemetry: Option<Arc<ManagedVllmTelemetry>>,
}

impl Drop for ManagedVllmProcess {
    fn drop(&mut self) {
        let _ = self.terminate();
    }
}

#[cfg(unix)]
pub(super) fn process_group_alive(process_group: i32) -> bool {
    let result = unsafe { libc::kill(-process_group, 0) };
    if result != 0 && std::io::Error::last_os_error().raw_os_error() != Some(libc::EPERM) {
        return false;
    }

    // kill(2) reports a process group as present while its only remaining
    // members are zombies. Those processes have no address space, file
    // descriptors, or CUDA mappings, so they cannot retain an imported pool.
    // This matters in containers whose PID 1 does not promptly reap orphaned
    // vLLM multiprocessing children. Fail closed if procfs cannot prove the
    // group contains only dead members.
    #[cfg(target_os = "linux")]
    {
        linux_process_group_has_live_members(process_group).unwrap_or(true)
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

#[cfg(target_os = "linux")]
pub(super) fn parse_linux_proc_stat(stat: &str) -> std::io::Result<(i32, u8)> {
    let invalid = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "malformed Linux /proc process stat",
        )
    };
    // The command field is parenthesized and may itself contain spaces or
    // parentheses, so fields after it must be located from the final ')'.
    let command_end = stat.rfind(')').ok_or_else(invalid)?;
    let mut fields = stat
        .get(command_end + 1..)
        .ok_or_else(invalid)?
        .split_whitespace();
    let state = fields
        .next()
        .and_then(|value| value.as_bytes().first().copied())
        .ok_or_else(invalid)?;
    let _parent_pid = fields.next().ok_or_else(invalid)?;
    let process_group = fields
        .next()
        .ok_or_else(invalid)?
        .parse::<i32>()
        .map_err(|_| invalid())?;
    Ok((process_group, state))
}

#[cfg(target_os = "linux")]
pub(super) fn linux_proc_stat_is_live_group_member(
    stat: &str,
    process_group: i32,
) -> std::io::Result<bool> {
    let (member_group, state) = parse_linux_proc_stat(stat)?;
    Ok(member_group == process_group && !matches!(state, b'Z' | b'X' | b'x'))
}

#[cfg(target_os = "linux")]
fn linux_process_group_has_live_members(process_group: i32) -> std::io::Result<bool> {
    for entry in std::fs::read_dir("/proc")? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().parse::<u32>().is_err() {
            continue;
        }
        let stat_path = entry.path().join("stat");
        let stat = match std::fs::read_to_string(&stat_path) {
            Ok(stat) => stat,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        if linux_proc_stat_is_live_group_member(&stat, process_group)? {
            return Ok(true);
        }
    }
    Ok(false)
}

impl ManagedVllmProcess {
    pub(super) fn new(
        spec: ManagedVllmProcessSpec,
        launch: ManagedVllmLaunchSpec,
        telemetry: Option<Arc<ManagedVllmTelemetry>>,
    ) -> Self {
        let bridge = match telemetry.as_ref() {
            Some(telemetry) => ManagedVllmHttpBridge::new_with_telemetry(
                &spec.endpoint,
                ManagedVllmBridgeTelemetry::new(
                    telemetry.metrics.clone(),
                    telemetry.model.clone(),
                    telemetry.replica.clone(),
                ),
            ),
            None => ManagedVllmHttpBridge::new(&spec.endpoint),
        }
        .expect("managed vLLM process specs always use a private HTTP origin");
        Self {
            spec,
            launch: Mutex::new(launch),
            exact_plan: Mutex::new(None),
            launch_preparation: tokio::sync::Mutex::new(()),
            bridge,
            lifecycle: Mutex::new(()),
            child: Mutex::new(None),
            shutdown: AtomicBool::new(false),
            restarts: AtomicU32::new(0),
            readiness: AtomicU8::new(ManagedVllmReplicaState::Planned as u8),
            readiness_epoch: AtomicU64::new(0),
            kv_readiness_fence: Arc::new(ManagedKvReadinessFence::new()),
            published_kv_readiness_epoch: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            initial_kv_blocks: AtomicU64::new(0),
            telemetry,
        }
    }

    pub(super) fn spawn_child(&self) -> Result<(), EngineError> {
        // Serialize spawn with termination. Otherwise terminate() can observe
        // no child while Command::spawn is in progress and leave the process
        // installed after shutdown.
        let _lifecycle = self.lifecycle.lock();
        if self.shutdown.load(Ordering::Acquire) {
            return Err(EngineError::backend(
                "managed vLLM process has been shut down".to_string(),
            ));
        }
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(telemetry) = &self.telemetry {
            telemetry.set_generation(generation);
        }
        self.readiness
            .store(ManagedVllmReplicaState::Starting as u8, Ordering::Release);
        self.readiness_epoch.fetch_add(1, Ordering::AcqRel);
        let mut command = match self.build_command() {
            Ok(command) => command,
            Err(error) => {
                self.mark_suspect_locked();
                return Err(error);
            }
        };
        let child = match crate::runtime::managed::child_output::spawn_logged_child(
            &mut command,
            &self.spec.log_path,
            "vllm",
        ) {
            Ok(child) => child,
            Err(error) => {
                self.mark_suspect_locked();
                return Err(EngineError::backend(format!(
                    "launch managed vLLM with {}: {error}",
                    self.spec.python.display()
                )));
            }
        };
        log::info!(
            "Managed vLLM process started: pid={} endpoint={} log={}",
            child.id(),
            self.spec.endpoint,
            self.spec.log_path.display()
        );
        *self.child.lock() = Some(child);
        Ok(())
    }

    pub(super) fn state(&self) -> ManagedVllmReplicaState {
        ManagedVllmReplicaState::from_u8(self.readiness.load(Ordering::Acquire))
    }

    pub(super) fn mark_suspect(&self) {
        let _lifecycle = self.lifecycle.lock();
        self.mark_suspect_locked();
    }

    fn mark_suspect_locked(&self) {
        if self.state() != ManagedVllmReplicaState::Stopped {
            self.readiness
                .store(ManagedVllmReplicaState::Suspect as u8, Ordering::Release);
            // Increment even for Suspect -> Suspect so a transport failure
            // that races an in-flight health probe fences that stale result.
            self.readiness_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub(super) fn readiness_snapshot(&self) -> (u64, u64, u64) {
        let _lifecycle = self.lifecycle.lock();
        (
            self.generation.load(Ordering::Acquire),
            self.readiness_epoch.load(Ordering::Acquire),
            self.kv_readiness_fence.snapshot(),
        )
    }

    pub(super) fn mark_routable(
        &self,
        generation: u64,
        readiness_epoch: u64,
        kv_readiness_epoch: u64,
    ) -> bool {
        let _lifecycle = self.lifecycle.lock();
        if self.shutdown.load(Ordering::Acquire)
            || self.generation.load(Ordering::Acquire) != generation
            || self.readiness_epoch.load(Ordering::Acquire) != readiness_epoch
            || self.kv_readiness_fence.snapshot() != kv_readiness_epoch
        {
            return false;
        }
        match self.state() {
            ManagedVllmReplicaState::Starting
            | ManagedVllmReplicaState::Suspect
            | ManagedVllmReplicaState::Routable => {
                if self.state() == ManagedVllmReplicaState::Routable
                    && self.published_kv_readiness_epoch.load(Ordering::Acquire)
                        == kv_readiness_epoch
                {
                    return true;
                }
                self.published_kv_readiness_epoch
                    .store(kv_readiness_epoch, Ordering::Release);
                self.readiness
                    .store(ManagedVllmReplicaState::Routable as u8, Ordering::Release);
                // Detach advances the shared epoch before changing coordinator
                // state. Recheck after publication so a detach that overlaps
                // this critical section cannot leave a usable Routable state.
                if self.kv_readiness_fence.snapshot() != kv_readiness_epoch {
                    self.mark_suspect_locked();
                    return false;
                }
                self.readiness_epoch.fetch_add(1, Ordering::AcqRel);
                true
            }
            ManagedVllmReplicaState::Planned | ManagedVllmReplicaState::Stopped => false,
        }
    }

    pub(super) fn ensure_routable(&self) -> Result<(), EngineError> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err(EngineError::backend(
                "managed vLLM process has been shut down".to_string(),
            ));
        }
        let state = self.state();
        let published_kv_epoch = self.published_kv_readiness_epoch.load(Ordering::Acquire);
        let current_kv_epoch = self.kv_readiness_fence.snapshot();
        if state != ManagedVllmReplicaState::Routable || published_kv_epoch != current_kv_epoch {
            if state == ManagedVllmReplicaState::Routable && published_kv_epoch != current_kv_epoch
            {
                self.mark_suspect();
            }
            return Err(EngineError::backend(format!(
                "managed vLLM replica is not routable (state={:?}, generation={}, kv_readiness_epoch={current_kv_epoch}, published_kv_readiness_epoch={published_kv_epoch})",
                self.state(),
                self.generation.load(Ordering::Acquire),
            )));
        }
        if let Some(status) = self.try_wait()? {
            self.mark_suspect();
            return Err(EngineError::backend(format!(
                "managed vLLM process exited with {status}; log: {}",
                self.spec.log_path.display()
            )));
        }
        Ok(())
    }

    pub(super) fn try_wait(&self) -> Result<Option<ExitStatus>, EngineError> {
        let mut child = self.child.lock();
        let Some(child) = child.as_mut() else {
            return Err(EngineError::backend(
                "managed vLLM process has not been started".to_string(),
            ));
        };
        child
            .try_wait()
            .map_err(|error| EngineError::backend(format!("inspect managed vLLM process: {error}")))
    }

    pub(super) async fn probe_health(&self) -> Result<(), EngineError> {
        if let Some(status) = self.try_wait()? {
            self.mark_suspect();
            return Err(EngineError::backend(format!(
                "managed vLLM process exited with {status}; log: {}",
                self.spec.log_path.display()
            )));
        }
        self.bridge
            .check_health(
                "/health",
                ManagedVllmRequestTimeouts::new(HEALTH_TIMEOUT, HEALTH_TIMEOUT, HEALTH_TIMEOUT),
                None,
            )
            .await
            .map_err(|error| bridge_error_to_engine(error, "managed vLLM health check"))
    }

    pub(super) async fn wait_ready(
        &self,
        deployment: &ManagedVllmDeployment,
        participant_base: &str,
    ) -> Result<(), EngineError> {
        let deadline = Instant::now() + self.spec.settings.startup_timeout;
        let generation = self.generation.load(Ordering::Acquire);
        loop {
            if let Some(status) = self.try_wait()? {
                self.mark_suspect();
                return Err(EngineError::backend(format!(
                    "managed vLLM exited before readiness with {status}; log: {}",
                    self.spec.log_path.display()
                )));
            }
            let (probe_generation, readiness_epoch, kv_readiness_epoch) = self.readiness_snapshot();
            if probe_generation != generation {
                return Err(EngineError::backend(
                    "managed vLLM readiness observed a different process generation".to_string(),
                ));
            }
            if self.probe_health().await.is_ok()
                && deployment
                    .participant_is_active(participant_base)
                    .map_err(|error| {
                        EngineError::backend(format!(
                            "inspect managed vLLM KV activation readiness: {error}"
                        ))
                    })?
            {
                if self.mark_routable(generation, readiness_epoch, kv_readiness_epoch) {
                    if let Some(telemetry) = &self.telemetry {
                        telemetry.mark_active();
                    }
                    return Ok(());
                }
                // A concurrent lifecycle transition fenced this probe. A
                // shutdown or new generation is terminal; a same-generation
                // suspect transition gets a fresh health probe.
                if self.shutdown.load(Ordering::Acquire)
                    || self.generation.load(Ordering::Acquire) != generation
                {
                    return Err(EngineError::backend(
                        "managed vLLM readiness completed for a stale process generation"
                            .to_string(),
                    ));
                }
            }
            if Instant::now() >= deadline {
                self.mark_suspect();
                return Err(EngineError::timeout(format!(
                    "timed out after {}s waiting for managed vLLM; log: {}",
                    self.spec.settings.startup_timeout.as_secs(),
                    self.spec.log_path.display()
                )));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    pub(super) fn stop_child(&self) -> bool {
        self.mark_suspect();
        let mut child_guard = self.child.lock();
        let Some(child) = child_guard.as_mut() else {
            return true;
        };
        #[cfg(unix)]
        {
            let process_group = child.id() as i32;
            let _ = child.try_wait();
            if !process_group_alive(process_group) {
                return true;
            }
            unsafe {
                let _ = libc::kill(-process_group, libc::SIGTERM);
            }

            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                let _ = child.try_wait();
                if !process_group_alive(process_group) {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            unsafe {
                let _ = libc::kill(-process_group, libc::SIGKILL);
            }
            let _ = child.kill();
            let _ = child.wait();

            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                if !process_group_alive(process_group) {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            log::error!(
                "managed vLLM process group {} still exists after forced termination; retaining its Kapsl-owned shared pool",
                process_group,
            );
            false
        }
        #[cfg(not(unix))]
        {
            if child.try_wait().ok().flatten().is_some() {
                return true;
            }
            let _ = child.kill();
            let _ = child.wait();
            true
        }
    }

    pub(super) fn terminate(&self) -> bool {
        {
            let _lifecycle = self.lifecycle.lock();
            self.shutdown.store(true, Ordering::Release);
            self.readiness
                .store(ManagedVllmReplicaState::Stopped as u8, Ordering::Release);
            self.readiness_epoch.fetch_add(1, Ordering::AcqRel);
        }
        self.stop_child()
    }
}
