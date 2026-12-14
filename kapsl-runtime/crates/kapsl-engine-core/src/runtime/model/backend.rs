use crate::runtime::memory::{MemoryAdmissionFailure, MemoryDomain, MemoryOwner};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::load_plan::llama_cpp_kv_is_elastic;
use crate::runtime::model::load_plan::raise_onnx_arena_claims_to_peak;
use crate::runtime::model::{OnnxBackendRoute, OnnxRuntimeTuning};
use crate::runtime::resources::RuntimeResources;
use crate::DynError;
use kapsl_core::loader::Manifest;
use kapsl_core::EngineKind;
use kapsl_engine_api::{EngineError, EngineHandle};
use kapsl_hal::device::DeviceInfo;
use kapsl_hal::pool_backend::PoolBackend;
use kapsl_monitor::middleware::MonitoringMiddleware;
use std::path::Path;
use std::sync::Arc;

mod isolated_worker;
mod tracked;

// The rest of `runtime::model` reaches the isolated-worker items through this
// module, as before the split. `tracked` is used only here and in the tests.
pub(super) use isolated_worker::*;
use tracked::*;

/// A backend built for one device and not yet loaded. Dropping it unloads the
/// engine.
pub(super) struct PreparedBackend {
    inner: Box<dyn kapsl_engine_api::Engine>,
    /// Whether the backend allocates from the device pool, so its load must
    /// admit the model there, with a guarantee (a quarter of the pool unless
    /// set). Routes known to take nothing from the pool clear it; every
    /// other route keeps it, as every load did before (#443).
    uses_device_pool: bool,
    /// The label of a backend pack that draws from the device pool. Its
    /// model is admitted to the pool under it, and only when its plan
    /// leaves device memory to the runtime. `None` for the routes that
    /// predate backend packs, which are labelled by their engine kind.
    pool_backend: Option<PoolBackend>,
}

impl PreparedBackend {
    /// Mark a backend whose route takes nothing from the device pool: its
    /// load reserves its memory on the device but holds no share of the pool.
    pub(super) fn without_device_pool(mut self) -> Self {
        self.uses_device_pool = false;
        self
    }

    /// Mark a backend pack that draws from the device pool under `label`.
    pub(super) fn with_pack_pool(mut self, label: PoolBackend) -> Self {
        self.uses_device_pool = true;
        self.pool_backend = Some(label);
        self
    }
}

impl From<Box<dyn kapsl_engine_api::Engine>> for PreparedBackend {
    fn from(inner: Box<dyn kapsl_engine_api::Engine>) -> Self {
        Self {
            inner,
            uses_device_pool: true,
            pool_backend: None,
        }
    }
}

impl<T: kapsl_engine_api::Engine + 'static> From<Box<T>> for PreparedBackend {
    fn from(inner: Box<T>) -> Self {
        Self::from(inner as Box<dyn kapsl_engine_api::Engine>)
    }
}

impl std::ops::Deref for PreparedBackend {
    type Target = dyn kapsl_engine_api::Engine;

    fn deref(&self) -> &Self::Target {
        self.inner.as_ref()
    }
}

impl std::ops::DerefMut for PreparedBackend {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.inner.as_mut()
    }
}

impl Drop for PreparedBackend {
    fn drop(&mut self) {
        self.inner.unload();
    }
}

#[derive(Debug, Clone, Copy)]
struct EstimatedModelMemory {
    serialized_bytes: usize,
    session_bytes: usize,
    workspace_bytes: usize,
}

fn estimated_model_memory(model_path: &Path) -> Result<EstimatedModelMemory, String> {
    let serialized = std::fs::metadata(model_path)
        .map_err(|error| format!("stat model {}: {error}", model_path.display()))?
        .len() as usize;
    // Account for decoded/aligned weights and a bounded execution workspace.
    Ok(EstimatedModelMemory {
        serialized_bytes: serialized,
        session_bytes: serialized.saturating_mul(5).saturating_div(4),
        workspace_bytes: (serialized / 4).max(256 * 1024 * 1024),
    })
}

/// Build the backend for one device from the model's signed pack: llama.cpp
/// for GGUF, ONNX Runtime for ONNX models along their verified route.
#[allow(clippy::too_many_arguments)]
pub(super) fn create_runtime_backend_for_device(
    manifest: &Manifest,
    onnx_route: Option<&OnnxBackendRoute>,
    device_id: usize,
    device_info: &DeviceInfo,
    tuning: Option<&OnnxRuntimeTuning>,
    resources: &RuntimeResources,
    model_id: u32,
    replica_id: u32,
) -> Result<PreparedBackend, String> {
    let engine_kind = EngineKind::resolve(manifest);

    if engine_kind.is_gguf() {
        if let Some(backend) = resources.backend_packs().create_llama_cpp_engine(
            manifest,
            device_info,
            resources,
            device_id,
            model_id,
            replica_id,
        )? {
            let backend = PreparedBackend::from(backend);
            // A model with its own elastic KV pool keeps its blocks and their
            // table there, and takes nothing from the device pool.
            #[cfg(feature = "gpu-device-pool")]
            if llama_cpp_kv_is_elastic(engine_kind, manifest) {
                return Ok(backend.without_device_pool());
            }
            return Ok(backend);
        }
    }

    if engine_kind.uses_onnx_session() {
        let OnnxBackendRoute { identity, reason } = onnx_route.ok_or_else(|| {
            format!(
                "ONNX model `{}` reached backend construction without an immutable route decision",
                manifest.project_name
            )
        })?;
        log::info!(
            "Activating signed backend route {}/{} version {} for model `{}`: {}",
            identity.backend,
            identity.profile,
            identity.pack_version,
            manifest.project_name,
            reason
        );
        return resources
            .backend_packs()
            .create_onnx_engine(
                identity, manifest, resources, device_id, model_id, replica_id, tuning,
            )
            .map(PreparedBackend::from);
    } else if onnx_route.is_some() {
        return Err(format!(
            "non-ONNX model `{}` received an ONNX backend route",
            manifest.project_name
        ));
    }

    // Kapsl has no backend of its own: GGUF and ONNX models run on signed
    // backend packs, other formats on managed servers.
    Err(if engine_kind.is_gguf() {
        format!(
            "no signed llama.cpp pack serves GGUF model `{}`: the packs are published for \
             linux-x86_64, linux-aarch64, macos-aarch64 and windows-x86_64",
            manifest.project_name
        )
    } else {
        format!(
            "model `{}` ({}) has no backend in Kapsl",
            manifest.project_name,
            engine_kind.label()
        )
    })
}

/// A backend's own load failure behind the load context. The backend's error
/// stays the source, so callers can still tell why the load failed.
#[derive(Debug)]
pub struct BackendLoadFailure {
    context: String,
    source: EngineError,
}

impl BackendLoadFailure {
    pub fn new(context: impl Into<String>, source: EngineError) -> Self {
        Self {
            context: context.into(),
            source,
        }
    }
}

impl std::fmt::Display for BackendLoadFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.context, self.source)
    }
}

impl std::error::Error for BackendLoadFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Whether `report` plans device memory that the runtime allocates for the
/// backend: memory a pack takes from the device pool.
fn leaves_device_memory_to_runtime(report: &kapsl_engine_api::MemoryReport) -> bool {
    report.allocations.iter().any(|allocation| {
        allocation.source == kapsl_engine_api::MemoryAllocationSource::RuntimeManaged
            && matches!(
                allocation.domain,
                kapsl_engine_api::MemoryDomain::Cuda { .. }
            )
    })
}

/// Execute the runtime-owned backend load transaction.
///
/// One backend-neutral plan is admitted before the backend can allocate,
/// reconciled against the backend's cross-domain report plus observed CUDA/RSS
/// deltas after a successful load, and committed into one lease owned by the
/// returned engine.
#[allow(clippy::too_many_arguments)]
pub(super) async fn load_runtime_backend(
    mut backend: PreparedBackend,
    model_file_path: &Path,
    admission_domains: &[MemoryDomain],
    resources: &Arc<RuntimeResources>,
    model_id: u32,
    replica_id: u32,
    engine_kind: EngineKind,
    priority_weight: u32,
    load_context: &str,
) -> Result<Box<dyn kapsl_engine_api::Engine>, DynError> {
    let owner = MemoryOwner::new(model_id, replica_id);
    let estimate = estimated_model_memory(model_file_path)?;
    let mut planned_report = backend
        .planned_memory(model_file_path)
        .map_err(|error| format!("backend memory plan failed: {error}"))?;
    // A pack draws from the device pool only for the device memory its
    // plan leaves to the runtime.
    let uses_device_pool = backend.uses_device_pool
        && (backend.pool_backend.is_none() || leaves_device_memory_to_runtime(&planned_report));
    if engine_kind.uses_onnx_session() {
        // ORT's own arena grows with busy sessions (ResNet-50 loads at 950 MB
        // and reaches 1758 MB), so reserve the peak, not the load-time figure.
        let model_bytes = std::fs::metadata(model_file_path)
            .map(|metadata| metadata.len() as usize)
            .unwrap_or(0);
        raise_onnx_arena_claims_to_peak(&mut planned_report, model_bytes);
    }
    let plan = resources.memory().model_load_plan_with_report(
        admission_domains,
        owner,
        estimate.session_bytes,
        estimate.workspace_bytes,
        &planned_report,
    )?;
    resources
        .memory()
        .check_cuda_load_sampling(&plan)
        .map_err(|error| {
            MemoryAdmissionFailure::new(owner, priority_weight, &plan, error).unreclaimable()
        })?;
    let priority_lease = resources.priority().register(owner, priority_weight);
    let mut admission = resources
        .memory()
        .begin_load(&plan, engine_kind, uses_device_pool, backend.pool_backend)
        .await
        .map_err(|error| MemoryAdmissionFailure::new(owner, priority_weight, &plan, error))?;

    if let Err(error) = backend.load(model_file_path).await {
        backend.unload();
        return Err(Box::new(BackendLoadFailure::new(load_context, error)));
    }

    let actual_report = backend.actual_memory();
    if let Err(error) = admission.reconcile(&actual_report) {
        backend.unload();
        return Err(Box::new(MemoryAdmissionFailure::new(
            owner,
            priority_weight,
            &plan,
            error,
        )));
    }
    let lease = admission.commit();
    if !lease.is_empty() {
        log::info!(
            "[memory-authority] committed {} claims for {}",
            lease.claims().len(),
            owner
        );
    }
    Ok(Box::new(MemoryTrackedEngine::new(
        backend,
        lease,
        resources.clone(),
        owner,
        engine_kind,
        priority_lease,
    )))
}

pub(super) fn monitor_runtime_backend(
    backend: Box<dyn kapsl_engine_api::Engine>,
    model_id: u32,
    model_version: &str,
    shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
) -> EngineHandle {
    let monitored_backend = MonitoringMiddleware::new_with_metrics(
        backend,
        model_id.to_string(),
        model_version.to_owned(),
        shared_metrics.clone(),
    );
    let engine_box: Box<dyn kapsl_engine_api::Engine> = Box::new(monitored_backend);
    Arc::from(engine_box)
}

#[cfg(test)]
mod tests;
