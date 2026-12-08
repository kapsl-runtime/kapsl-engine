//! One managed server process: its launch, the health and KV readiness
//! gate, and its shutdown.

use crate::runtime::kv::ManagedKvReadinessFence;
use crate::runtime::managed::bridge::{
    ManagedVllmBridgeError, ManagedVllmHttpBridge, ManagedVllmRequestTimeouts,
};
#[cfg(unix)]
use crate::runtime::managed::process_group_alive;
use crate::runtime::managed::server::{
    ManagedKvStatus, ManagedServerDeployment, ManagedServerDriver,
};
use crate::runtime::managed::{
    bridge_error_is_transport_failure, ManagedVllmReplicaState, HEALTH_TIMEOUT,
};
use kapsl_engine_api::EngineError;
use parking_lot::Mutex;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ExitStatus};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Identity and limits of one supervised server process.
#[derive(Clone, Debug)]
pub(in crate::runtime::managed) struct ManagedServerSpec {
    pub(in crate::runtime::managed) served_model_name: String,
    /// Base of the KV participant ID the server registers under.
    pub(in crate::runtime::managed) participant_base: String,
    pub(in crate::runtime::managed) replica_id: u32,
    /// Private `http://127.0.0.1:<port>` origin of the server.
    pub(in crate::runtime::managed) endpoint: String,
    pub(in crate::runtime::managed) log_path: PathBuf,
    pub(in crate::runtime::managed) startup_timeout: Duration,
    pub(in crate::runtime::managed) target_concurrency: usize,
}

pub(in crate::runtime::managed) struct ManagedServerProcess {
    pub(super) driver: Box<dyn ManagedServerDriver>,
    pub(super) spec: ManagedServerSpec,
    pub(super) bridge: ManagedVllmHttpBridge,
    lifecycle: Mutex<()>,
    child: Mutex<Option<Child>>,
    pub(super) shutdown: AtomicBool,
    pub(super) restarts: AtomicU32,
    pub(super) readiness: AtomicU8,
    pub(super) readiness_epoch: AtomicU64,
    pub(super) kv_readiness_fence: Arc<ManagedKvReadinessFence>,
    pub(super) published_kv_readiness_epoch: AtomicU64,
    /// Participant registration that made the current process generation
    /// routable; zero until the first publication of a generation.
    pub(super) published_kv_revision: AtomicU64,
    pub(super) generation: AtomicU64,
}

impl ManagedServerProcess {
    pub(in crate::runtime::managed) fn new(
        driver: Box<dyn ManagedServerDriver>,
        spec: ManagedServerSpec,
    ) -> Result<Self, String> {
        let bridge = ManagedVllmHttpBridge::new(&spec.endpoint).map_err(|error| {
            format!(
                "managed {} endpoint {} is not usable: {error}",
                driver.name(),
                spec.endpoint
            )
        })?;
        Ok(Self {
            driver,
            spec,
            bridge,
            lifecycle: Mutex::new(()),
            child: Mutex::new(None),
            shutdown: AtomicBool::new(false),
            restarts: AtomicU32::new(0),
            readiness: AtomicU8::new(ManagedVllmReplicaState::Planned as u8),
            readiness_epoch: AtomicU64::new(0),
            kv_readiness_fence: Arc::new(ManagedKvReadinessFence::new()),
            published_kv_readiness_epoch: AtomicU64::new(0),
            published_kv_revision: AtomicU64::new(0),
            generation: AtomicU64::new(0),
        })
    }

    pub(super) fn name(&self) -> &'static str {
        self.driver.name()
    }

    pub(super) fn spawn_child(&self) -> Result<(), EngineError> {
        // Serialize spawn with termination, so terminate() cannot observe no
        // child while Command::spawn is in progress and leave it running.
        let _lifecycle = self.lifecycle.lock();
        if self.shutdown.load(Ordering::Acquire) {
            return Err(EngineError::backend(format!(
                "managed {} process has been shut down",
                self.name()
            )));
        }
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.published_kv_revision.store(0, Ordering::Release);
        self.readiness
            .store(ManagedVllmReplicaState::Starting as u8, Ordering::Release);
        self.readiness_epoch.fetch_add(1, Ordering::AcqRel);
        let mut command = match self.driver.command() {
            Ok(command) => command,
            Err(error) => {
                self.mark_suspect_locked();
                return Err(error);
            }
        };
        #[cfg(unix)]
        command.process_group(0);
        let child = match crate::runtime::managed::child_output::spawn_logged_child(
            &mut command,
            &self.spec.log_path,
            self.driver.log_label(),
        ) {
            Ok(child) => child,
            Err(error) => {
                self.mark_suspect_locked();
                return Err(EngineError::backend(format!(
                    "launch managed {} with {}: {error}",
                    self.name(),
                    command.get_program().to_string_lossy()
                )));
            }
        };
        log::info!(
            "Managed {} process started: pid={} endpoint={} log={}",
            self.name(),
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

    /// Publish Routable for the lifecycle revision a probe observed.
    ///
    /// A generation stays bound to the first participant registration that
    /// made it routable. A different registration under the same generation
    /// means a second process registered without a supervised restart.
    pub(super) fn mark_routable(
        &self,
        generation: u64,
        readiness_epoch: u64,
        kv_readiness_epoch: u64,
        kv_revision: u64,
    ) -> bool {
        let _lifecycle = self.lifecycle.lock();
        if self.shutdown.load(Ordering::Acquire)
            || self.generation.load(Ordering::Acquire) != generation
            || self.readiness_epoch.load(Ordering::Acquire) != readiness_epoch
            || self.kv_readiness_fence.snapshot() != kv_readiness_epoch
        {
            return false;
        }
        let published_revision = self.published_kv_revision.load(Ordering::Acquire);
        if published_revision != 0 && published_revision != kv_revision {
            self.mark_suspect_locked();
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
                self.published_kv_revision
                    .store(kv_revision, Ordering::Release);
                self.published_kv_readiness_epoch
                    .store(kv_readiness_epoch, Ordering::Release);
                self.readiness
                    .store(ManagedVllmReplicaState::Routable as u8, Ordering::Release);
                // Retirement advances the shared epoch before it changes
                // coordinator state. Recheck after publication so one that
                // overlaps this critical section cannot leave Routable usable.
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
            return Err(EngineError::backend(format!(
                "managed {} process has been shut down",
                self.name()
            )));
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
                "managed {} replica is not routable (state={:?}, generation={})",
                self.name(),
                self.state(),
                self.generation.load(Ordering::Acquire),
            )));
        }
        if let Some(status) = self.try_wait()? {
            self.mark_suspect();
            return Err(EngineError::backend(format!(
                "managed {} process exited with {status}; log: {}",
                self.name(),
                self.spec.log_path.display()
            )));
        }
        Ok(())
    }

    pub(super) fn try_wait(&self) -> Result<Option<ExitStatus>, EngineError> {
        let mut child = self.child.lock();
        let Some(child) = child.as_mut() else {
            return Err(EngineError::backend(format!(
                "managed {} process has not been started",
                self.name()
            )));
        };
        child.try_wait().map_err(|error| {
            EngineError::backend(format!("inspect managed {} process: {error}", self.name()))
        })
    }

    pub(super) async fn probe_health(&self) -> Result<(), EngineError> {
        if let Some(status) = self.try_wait()? {
            self.mark_suspect();
            return Err(EngineError::backend(format!(
                "managed {} process exited with {status}; log: {}",
                self.name(),
                self.spec.log_path.display()
            )));
        }
        self.bridge
            .check_health(
                self.driver.health_path(),
                ManagedVllmRequestTimeouts::new(HEALTH_TIMEOUT, HEALTH_TIMEOUT, HEALTH_TIMEOUT),
                None,
            )
            .await
            .map_err(|error| self.bridge_error(error, "health check"))
    }

    pub(super) fn kv_status(
        &self,
        deployment: &ManagedServerDeployment,
    ) -> Result<Option<ManagedKvStatus>, String> {
        let coordinator = deployment.coordinator()?;
        self.driver
            .kv_status(&coordinator, &self.spec.participant_base)
    }

    /// Run the driver's KV policy once, and pass a growth it could not get
    /// on to reclaim. Policy work can map or unmap device memory, so it runs
    /// on the blocking pool.
    pub(super) async fn supervise_kv(
        self: &Arc<Self>,
        deployment: &ManagedServerDeployment,
    ) -> Result<(), String> {
        if !self.driver.supervises_kv() {
            return Ok(());
        }
        let coordinator = deployment.coordinator()?;
        let process = self.clone();
        let refused_blocks = tokio::task::spawn_blocking(move || {
            process
                .driver
                .supervise_kv(&coordinator, &process.spec.participant_base)
        })
        .await
        .map_err(|error| format!("KV supervision task failed: {error}"))??;
        if let Some(blocks) = refused_blocks {
            deployment.report_kv_growth_refused(&self.spec.participant_base, blocks);
        }
        Ok(())
    }

    pub(super) async fn wait_ready(
        &self,
        deployment: &ManagedServerDeployment,
    ) -> Result<(), EngineError> {
        let deadline = Instant::now() + self.spec.startup_timeout;
        let generation = self.generation.load(Ordering::Acquire);
        loop {
            if let Some(status) = self.try_wait()? {
                self.mark_suspect();
                return Err(EngineError::backend(format!(
                    "managed {} exited before readiness with {status}; log: {}",
                    self.name(),
                    self.spec.log_path.display()
                )));
            }
            let (probe_generation, readiness_epoch, kv_readiness_epoch) = self.readiness_snapshot();
            if probe_generation != generation {
                return Err(EngineError::backend(format!(
                    "managed {} readiness observed a different process generation",
                    self.name()
                )));
            }
            if self.probe_health().await.is_ok() {
                let status = self.kv_status(deployment).map_err(|error| {
                    self.mark_suspect();
                    EngineError::backend(format!(
                        "managed {} KV participant is not acceptable: {error}; log: {}",
                        self.name(),
                        self.spec.log_path.display()
                    ))
                })?;
                if let Some(status) = status {
                    if self.mark_routable(
                        generation,
                        readiness_epoch,
                        kv_readiness_epoch,
                        status.revision,
                    ) {
                        return Ok(());
                    }
                    // A concurrent lifecycle transition fenced this probe. A
                    // shutdown or new generation is terminal; a same-generation
                    // suspect transition gets a fresh probe.
                    if self.shutdown.load(Ordering::Acquire)
                        || self.generation.load(Ordering::Acquire) != generation
                    {
                        return Err(EngineError::backend(format!(
                            "managed {} readiness completed for a stale process generation",
                            self.name()
                        )));
                    }
                }
            }
            if Instant::now() >= deadline {
                self.mark_suspect();
                return Err(EngineError::timeout(format!(
                    "timed out after {}s waiting for managed {} to answer {} and register its KV participant; log: {}",
                    self.spec.startup_timeout.as_secs(),
                    self.name(),
                    self.driver.health_path(),
                    self.spec.log_path.display()
                )));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    /// Stop the whole process group. `false` means it could not be proved
    /// dead, so its KV participant must not be retired.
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
                "managed {} process group {} still exists after forced termination; retaining its KV participant",
                self.name(),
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

    fn bridge_error(&self, error: ManagedVllmBridgeError, action: &str) -> EngineError {
        managed_server_bridge_error(self.name(), action, error)
    }

    /// Map a bridge failure of a client request, fencing the replica when the
    /// transport itself failed.
    pub(super) fn request_error(&self, error: ManagedVllmBridgeError, action: &str) -> EngineError {
        if bridge_error_is_transport_failure(&error) {
            self.mark_suspect();
        }
        self.bridge_error(error, action)
    }
}

impl Drop for ManagedServerProcess {
    fn drop(&mut self) {
        let _ = self.terminate();
    }
}

/// Describe a bridge failure without the bridge's own vLLM wording.
pub(super) fn managed_server_bridge_error(
    name: &str,
    action: &str,
    error: ManagedVllmBridgeError,
) -> EngineError {
    let context = format!("managed {name} {action}");
    match error {
        ManagedVllmBridgeError::Cancelled => {
            EngineError::cancelled(format!("{context}: request was cancelled"))
        }
        ManagedVllmBridgeError::HeaderTimeout => {
            EngineError::timeout(format!("{context}: response headers timed out"))
        }
        ManagedVllmBridgeError::IdleBodyTimeout => {
            EngineError::timeout(format!("{context}: response body became idle"))
        }
        ManagedVllmBridgeError::TotalTimeout => {
            EngineError::timeout(format!("{context}: request timed out"))
        }
        ManagedVllmBridgeError::UpstreamStatus { status, body } => EngineError::backend(format!(
            "{context}: upstream HTTP {status}: {}",
            String::from_utf8_lossy(&body),
        )),
        ManagedVllmBridgeError::SseBufferExceeded { limit } => EngineError::backend(format!(
            "{context}: SSE event exceeded the {limit}-byte buffer limit"
        )),
        ManagedVllmBridgeError::ResponseBodyExceeded { limit } => EngineError::backend(format!(
            "{context}: response body exceeded the {limit}-byte buffer limit"
        )),
        error => EngineError::backend(format!("{context}: {error}")),
    }
}
