//! One adapter process and the calls the engine makes on it.
//!
//! A session starts the adapter, asks it to describe itself and refuses it
//! unless the answer makes the claims of the pack's signed manifest. After
//! that every protocol method is a call with a deadline.

use super::channel::{ChannelError, ManagedChannel};
use super::launcher::{AdapterLauncher, LaunchedAdapter, RunningAdapter};
use super::process::AdapterProcessSpec;
use kapsl_engine_api::{
    BatchingPolicy, EngineError, EngineMetrics, EngineModelInfo, KvBackendCapabilities, KvTopology,
    MemoryReport,
};
use kapsl_managed_abi::{
    Admission, Command, Descriptor, ElasticAllocation, ErrorCode, Initialize, InstanceIdentity,
    Request, Response,
};
use kapsl_pack_manifest::PackManifest;
use std::collections::BTreeSet;
use std::io;
use std::path::Path;
use std::process::ExitStatus;
use std::time::Duration;
use tokio::runtime::{Handle, RuntimeFlavor};

/// Describe, initialize, cancel and the plan of one request: the adapter
/// answers them from what it already knows.
pub(crate) const CONTROL_DEADLINE: Duration = Duration::from_secs(30);
/// The adapter may run its backend's planner for a model's memory plan.
const PLAN_DEADLINE: Duration = Duration::from_secs(300);
/// A backstop. The adapter has its own startup limit and answers before it.
const LOAD_DEADLINE: Duration = Duration::from_secs(1800);
const UNLOAD_DEADLINE: Duration = Duration::from_secs(60);
const SHUTDOWN_DEADLINE: Duration = Duration::from_secs(10);
/// The reports the engine samples while the model serves.
const REPORT_DEADLINE: Duration = Duration::from_secs(2);
/// For a smaller grant the adapter first waits for the device work that
/// uses the memory.
const RESIZE_DEADLINE: Duration = Duration::from_secs(30);

/// Run work that waits for the adapter. On a worker of a multi-threaded
/// runtime the runtime is told, so its other tasks keep running.
pub(crate) fn blocking<T>(work: impl FnOnce() -> T) -> T {
    match Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}

/// A running adapter that described itself as its signed manifest does.
pub(crate) struct AdapterSession {
    label: String,
    adapter: Box<dyn RunningAdapter>,
    channel: ManagedChannel,
    descriptor: Descriptor,
}

impl AdapterSession {
    /// Start the pack's adapter and check what it says it is.
    /// `elastic_memory` is whether the pack has elastic memory: the manifest
    /// format this engine reads cannot say so.
    pub(crate) fn start(
        launcher: &dyn AdapterLauncher,
        spec: &AdapterProcessSpec,
        owner: InstanceIdentity,
        manifest: &PackManifest,
        elastic_memory: bool,
    ) -> Result<Self, String> {
        let label = spec.label.clone();
        let LaunchedAdapter {
            adapter,
            answers,
            commands,
        } = launcher.launch(spec).map_err(|error| {
            format!(
                "start the adapter of {label} ({}): {error}",
                spec.entrypoint.display()
            )
        })?;
        // From here on an error drops `adapter`, which stops it.
        let channel = ManagedChannel::start(owner, answers, commands)
            .map_err(|error| format!("connect to the adapter of {label}: {error}"))?;
        let descriptor = match blocking(|| channel.call(Command::Describe, CONTROL_DEADLINE)) {
            Ok(Response::Descriptor { descriptor }) => descriptor,
            Ok(_) => return Err(format!("the adapter of {label} did not describe itself")),
            Err(error) => {
                return Err(format!(
                    "the adapter of {label} did not describe itself: {error}; its log is {}",
                    spec.log_path.display()
                ))
            }
        };
        check_descriptor(&descriptor, manifest, elastic_memory).map_err(|reason| {
            format!("the adapter of {label} does not match its signed manifest: {reason}")
        })?;
        Ok(Self {
            label,
            adapter,
            channel,
            descriptor,
        })
    }

    pub(crate) fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    pub(crate) fn channel(&self) -> &ManagedChannel {
        &self.channel
    }

    /// The adapter's exit status, if it has exited.
    pub(crate) fn exit_status(&self) -> io::Result<Option<ExitStatus>> {
        self.adapter.try_wait()
    }

    /// The engine's error for a command that did not get its answer.
    pub(crate) fn engine_error(&self, error: ChannelError) -> EngineError {
        let message = format!("{}: {error}", self.label);
        match &error {
            ChannelError::Invalid(_) => EngineError::invalid_input(message),
            ChannelError::Failed(failure) => match failure.code {
                ErrorCode::InvalidArgument => EngineError::invalid_input(message),
                ErrorCode::ResourceExhausted => EngineError::resource_exhausted(message),
                ErrorCode::Cancelled => EngineError::cancelled(message),
                ErrorCode::IncompatibleProtocol
                | ErrorCode::Unsupported
                | ErrorCode::NotReady
                | ErrorCode::BackendError => EngineError::backend(message),
            },
            ChannelError::TimedOut { .. } => EngineError::timeout(message),
            ChannelError::Closed(_) => EngineError::backend(message),
        }
    }

    /// The channel checks that an answer has the kind of its command, so
    /// this is not reached; it keeps the callers free of panics.
    pub(crate) fn wrong_answer(&self) -> EngineError {
        EngineError::backend(format!(
            "{}: the adapter answered with another kind of response",
            self.label
        ))
    }

    fn ask(&self, command: Command, deadline: Duration) -> Result<Response, EngineError> {
        blocking(|| self.channel.call(command, deadline)).map_err(|error| self.engine_error(error))
    }

    /// Bind the adapter to its devices, the model package and the pack's
    /// settings.
    pub(crate) fn initialize(&self, config: Initialize) -> Result<(), String> {
        let command = Command::Initialize { config };
        command
            .validate_capabilities(&self.descriptor)
            .map_err(|reason| format!("initialize the adapter of {}: {reason}", self.label))?;
        match blocking(|| self.channel.call(command, CONTROL_DEADLINE)) {
            Ok(_) => Ok(()),
            Err(error) => Err(format!("{} refused to initialize: {error}", self.label)),
        }
    }

    pub(crate) fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        let model_path = self.model_path(model_path)?;
        match self.ask(Command::PlannedMemory { model_path }, PLAN_DEADLINE)? {
            Response::Memory { report } => Ok(report),
            _ => Err(self.wrong_answer()),
        }
    }

    /// Load the model inside the memory of `admission`.
    pub(crate) async fn load(
        &self,
        model_path: &Path,
        admission: Admission,
    ) -> Result<(), EngineError> {
        let command = Command::Load {
            model_path: self.model_path(model_path)?,
            admission,
        };
        self.channel
            .call_async(command, LOAD_DEADLINE, None)
            .await
            .map(|_| ())
            .map_err(|error| self.engine_error(error))
    }

    /// [`Self::load`] for a thread that may wait.
    pub(crate) fn load_blocking(
        &self,
        model_path: &Path,
        admission: Admission,
    ) -> Result<(), EngineError> {
        let command = Command::Load {
            model_path: self.model_path(model_path)?,
            admission,
        };
        self.ask(command, LOAD_DEADLINE).map(|_| ())
    }

    /// What the adapter needs while it serves `request`.
    pub(crate) fn planned_request_memory(
        &self,
        request: Request,
    ) -> Result<MemoryReport, ChannelError> {
        let command = Command::PlannedRequestMemory { request };
        match blocking(|| self.channel.call(command, CONTROL_DEADLINE))? {
            Response::Memory { report } => Ok(report),
            _ => Err(ChannelError::Closed(self.wrong_answer().to_string())),
        }
    }

    /// [`Self::planned_request_memory`] for a caller that must not block.
    pub(crate) async fn planned_request_memory_async(
        &self,
        request: Request,
    ) -> Result<MemoryReport, ChannelError> {
        let command = Command::PlannedRequestMemory { request };
        match self
            .channel
            .call_async(command, CONTROL_DEADLINE, None)
            .await?
        {
            Response::Memory { report } => Ok(report),
            _ => Err(ChannelError::Closed(self.wrong_answer().to_string())),
        }
    }

    pub(crate) fn actual_memory(&self) -> Result<MemoryReport, EngineError> {
        match self.ask(Command::ActualMemory, REPORT_DEADLINE)? {
            Response::Memory { report } => Ok(report),
            _ => Err(self.wrong_answer()),
        }
    }

    /// What the elastic allocations of the loaded model hold and could use.
    /// Only for a pack with elastic memory.
    pub(crate) fn memory_demand(&self) -> Result<Vec<ElasticAllocation>, EngineError> {
        match self.ask(Command::MemoryDemand, REPORT_DEADLINE)? {
            Response::MemoryDemand { allocations } => Ok(allocations),
            _ => Err(self.wrong_answer()),
        }
    }

    /// Replace the model's grant. The adapter answers with the memory it
    /// holds then, which is inside the new grant. Only for a pack with
    /// elastic memory.
    pub(crate) fn resize_memory(&self, admission: Admission) -> Result<MemoryReport, ChannelError> {
        let command = Command::ResizeMemory { admission };
        match blocking(|| self.channel.call(command, RESIZE_DEADLINE))? {
            Response::Memory { report } => Ok(report),
            _ => Err(ChannelError::Closed(self.wrong_answer().to_string())),
        }
    }

    pub(crate) fn metrics(&self) -> Result<EngineMetrics, EngineError> {
        match self.ask(Command::Metrics, REPORT_DEADLINE)? {
            Response::Metrics { metrics } => Ok(metrics),
            _ => Err(self.wrong_answer()),
        }
    }

    pub(crate) fn model_info(&self) -> Result<EngineModelInfo, EngineError> {
        match self.ask(Command::ModelInfo, CONTROL_DEADLINE)? {
            Response::ModelInfo { model_info } => Ok(model_info),
            _ => Err(self.wrong_answer()),
        }
    }

    pub(crate) fn batching_policy(&self) -> Result<BatchingPolicy, EngineError> {
        match self.ask(Command::BatchingPolicy, CONTROL_DEADLINE)? {
            Response::BatchingPolicy { policy } => BatchingPolicy::try_from(policy)
                .map_err(|reason| EngineError::backend(format!("{}: {reason}", self.label))),
            _ => Err(self.wrong_answer()),
        }
    }

    /// How the backend takes part in the engine's KV memory. Only for a
    /// pack that declares it does.
    pub(crate) fn kv_capabilities(&self) -> Result<KvBackendCapabilities, EngineError> {
        match self.ask(Command::KvCapabilities, CONTROL_DEADLINE)? {
            Response::KvCapabilities { capabilities } => Ok(capabilities),
            _ => Err(self.wrong_answer()),
        }
    }

    /// The loaded model's cache groups. `None` from a backend that keeps
    /// the layout of its cache to itself.
    pub(crate) fn kv_topology(&self) -> Result<Option<KvTopology>, EngineError> {
        match blocking(|| self.channel.call(Command::KvTopology, CONTROL_DEADLINE)) {
            Ok(Response::KvTopology { topology }) => Ok(Some(topology)),
            Ok(_) => Err(self.wrong_answer()),
            Err(ChannelError::Failed(failure)) if failure.code == ErrorCode::Unsupported => {
                Ok(None)
            }
            Err(error) => Err(self.engine_error(error)),
        }
    }

    /// `Err` says why the adapter is not healthy: it says so itself, or it
    /// does not answer.
    pub(crate) fn health(&self) -> Result<(), String> {
        match blocking(|| self.channel.call(Command::Health, REPORT_DEADLINE)) {
            Ok(Response::Health { healthy: true, .. }) => Ok(()),
            Ok(Response::Health { details, .. }) => Err(format!(
                "{} reports that it is not healthy: {details}",
                self.label
            )),
            Ok(_) => Err(format!(
                "{}: the adapter answered health with another kind of response",
                self.label
            )),
            Err(error) => Err(format!("{}: {error}", self.label)),
        }
    }

    /// Ask the adapter to stop working on these requests, without waiting.
    /// Each of them still ends with its own answer. A pack without
    /// cancellation runs them to the end.
    pub(crate) fn cancel(&self, request_ids: Vec<u64>) {
        if self.descriptor.capabilities.cancellation {
            let _ = self.channel.begin(Command::Cancel { request_ids }, None);
        }
    }

    /// Release the model. The adapter answers when its memory is free.
    pub(crate) fn unload(&self) -> Result<(), EngineError> {
        log::info!(
            "{}: unloading the model; the adapter answers once its running requests end, \
             within {}s",
            self.label,
            UNLOAD_DEADLINE.as_secs()
        );
        let started = std::time::Instant::now();
        self.ask(Command::Unload, UNLOAD_DEADLINE)?;
        log::info!(
            "{}: the model was unloaded in {:.1}s",
            self.label,
            started.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Ask the adapter to shut down, then stop it and everything it started.
    ///
    /// Returns whether all of it is proven gone. `false` means something may
    /// still hold the replica's memory.
    pub(crate) fn stop(&self) -> bool {
        let running = matches!(self.adapter.try_wait(), Ok(None));
        if running && self.channel.closed_reason().is_none() {
            // An adapter that answers releases what it owns and exits by
            // itself. Stopping it below covers one that does not.
            if let Err(error) = blocking(|| self.channel.call(Command::Shutdown, SHUTDOWN_DEADLINE))
            {
                log::warn!(
                    "adapter {} did not shut down when asked: {error}",
                    self.label
                );
            }
        }
        self.adapter.stop()
    }

    fn model_path(&self, model_path: &Path) -> Result<String, EngineError> {
        model_path.to_str().map(str::to_owned).ok_or_else(|| {
            EngineError::invalid_input(format!(
                "{}: the model path {} is not UTF-8",
                self.label,
                model_path.display()
            ))
        })
    }
}

/// Compare what the adapter says it is with the pack's signed manifest. The
/// manifest is what the engine selected the pack by, so every claim has to
/// agree.
pub(super) fn check_descriptor(
    descriptor: &Descriptor,
    manifest: &PackManifest,
    elastic_memory: bool,
) -> Result<(), String> {
    descriptor.validate()?;
    for (key, described, signed) in [
        ("backend", &descriptor.backend, &manifest.backend),
        ("profile", &descriptor.profile, &manifest.profile),
        (
            "pack_version",
            &descriptor.pack_version,
            &manifest.pack_version,
        ),
    ] {
        if described != signed {
            return Err(format!(
                "`{key}` is `{described}`, the manifest says `{signed}`"
            ));
        }
    }
    let normalized = |values: &[String]| -> BTreeSet<String> {
        values
            .iter()
            .map(|value| value.trim().to_ascii_lowercase())
            .collect()
    };
    for (key, described, signed) in [
        ("formats", &descriptor.formats, &manifest.formats),
        (
            "model_types",
            &descriptor.model_types,
            &manifest.model_types,
        ),
        ("tasks", &descriptor.tasks, &manifest.tasks),
    ] {
        if normalized(described) != normalized(signed) {
            return Err(format!(
                "`{key}` is {described:?}, the manifest says {signed:?}"
            ));
        }
    }
    let (described, signed) = (&descriptor.capabilities, &manifest.capabilities);
    for (key, described, signed) in [
        ("batching", described.batching, signed.batching),
        ("streaming", described.streaming, signed.streaming),
        ("cancellation", described.cancellation, signed.cancellation),
        (
            "memory_reporting",
            described.memory_reporting,
            signed.memory_reporting,
        ),
        (
            "concurrent_inference",
            described.concurrent_inference,
            signed.concurrent_inference,
        ),
        (
            "kv_participation",
            described.kv_participation,
            signed.kv_participation,
        ),
        ("openai_wire", described.openai_wire, signed.openai_wire),
    ] {
        if described != signed {
            return Err(format!(
                "capability `{key}` is {described}, the manifest says {signed}"
            ));
        }
    }
    // The manifest format this engine reads cannot declare elastic memory,
    // so the host says whether the pack has it.
    if described.elastic_memory != elastic_memory {
        return Err(format!(
            "capability `elastic_memory` is {}, the manifest says {elastic_memory}",
            described.elastic_memory
        ));
    }
    Ok(())
}
