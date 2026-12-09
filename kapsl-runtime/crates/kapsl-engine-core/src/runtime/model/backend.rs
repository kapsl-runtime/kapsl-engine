#[cfg(feature = "embedded-backends")]
use crate::runtime::memory::ElasticKvPolicy;
#[cfg(any(feature = "gpu-device-pool", test))]
use crate::runtime::memory::PoolClientLease;
use crate::runtime::memory::{MemoryAdmissionFailure, MemoryDomain, MemoryOwner};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::load_plan::llama_cpp_kv_is_elastic;
use crate::runtime::model::load_plan::raise_onnx_arena_claims_to_peak;
#[cfg(all(feature = "gpu-device-pool", feature = "embedded-backends"))]
use crate::runtime::model::load_plan::{onnx_cuda_pool_opt_in, ort_pool_registration_wanted};
#[cfg(feature = "embedded-backends")]
use crate::runtime::model::ResolvedServingBackend;
use crate::runtime::model::{OnnxBackendRoute, OnnxRuntimeTuning};
use crate::runtime::resources::RuntimeResources;
use crate::DynError;
#[cfg(feature = "embedded-backends")]
use kapsl_backends::BackendFactory;
use kapsl_core::loader::Manifest;
use kapsl_core::EngineKind;
use kapsl_engine_api::{EngineError, EngineHandle};
use kapsl_hal::device::DeviceInfo;
#[cfg(feature = "embedded-backends")]
use kapsl_llm::llm_backend::LLMBackend;
use kapsl_monitor::middleware::MonitoringMiddleware;
use std::path::Path;
use std::sync::Arc;

mod isolated_worker;
mod tracked;

// The rest of `runtime::model` reaches the isolated-worker items through this
// module, as before the split. `tracked` is used only here and in the tests.
pub(super) use isolated_worker::*;
use tracked::*;

/// A backend and the pool registrations it needs from planning through final
/// destruction. Drop the engine before releasing allocator callback storage.
pub(super) struct PreparedBackend {
    inner: Box<dyn kapsl_engine_api::Engine>,
    /// Whether the backend allocates from the device pool, so its load must
    /// admit the model there, with a guarantee (a quarter of the pool unless
    /// set). Routes known to take nothing from the pool clear it; every
    /// other route keeps it, as every load did before (#443).
    uses_device_pool: bool,
    #[cfg(any(feature = "gpu-device-pool", test))]
    _pool_clients: Vec<PoolClientLease>,
}

impl PreparedBackend {
    #[cfg(any(all(feature = "gpu-device-pool", feature = "embedded-backends"), test))]
    pub(super) fn with_pool_clients(mut self, clients: Vec<PoolClientLease>) -> Self {
        self._pool_clients.extend(clients);
        self
    }

    /// Mark a backend whose route takes nothing from the device pool: its
    /// load reserves its memory on the device but holds no share of the pool.
    pub(super) fn without_device_pool(mut self) -> Self {
        self.uses_device_pool = false;
        self
    }
}

impl From<Box<dyn kapsl_engine_api::Engine>> for PreparedBackend {
    fn from(inner: Box<dyn kapsl_engine_api::Engine>) -> Self {
        Self {
            inner,
            uses_device_pool: true,
            #[cfg(any(feature = "gpu-device-pool", test))]
            _pool_clients: Vec::new(),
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
        // Fields drop in declaration order: engine first, then client leases.
    }
}

#[cfg(all(feature = "gpu-device-pool", feature = "embedded-backends"))]
pub(super) fn acquire_embedded_ort_pool_clients(
    resources: &RuntimeResources,
    provider: &str,
    device_ids: &[usize],
) -> Result<Vec<PoolClientLease>, String> {
    // ONNX models use ORT's own arena unless the pool is opted into
    // (KAPSL_ONNX_CUDA_POOL=1); see `onnx_cuda_pool_opt_in`.
    if !ort_pool_registration_wanted(provider, onnx_cuda_pool_opt_in()) {
        return Ok(Vec::new());
    }
    let mut clients = Vec::new();
    for &device_id in device_ids {
        // ORT identifies the device by CUDA ordinal; the pool is keyed by the
        // inventory id, so register the allocator under the mapped ordinal.
        let device = kapsl_llm::cuda_ordinal::to_cuda_ordinal(device_id)
            .map_err(|error| error.to_string())
            .and_then(|ordinal| {
                i32::try_from(ordinal).map_err(|_| "ORT device ID exceeds i32".to_string())
            })?;
        if let Some(client) =
            resources
                .memory()
                .acquire_cuda_pool_client(device_id, "embedded-ort", |pool| {
                    kapsl_backends::ort_pool_allocator::register_pool_allocator(device, pool)?;
                    let pool = pool.clone();
                    Ok(Box::new(move || {
                        kapsl_backends::ort_pool_allocator::unregister_pool_allocator(device, &pool)
                    }))
                })?
        {
            clients.push(client);
        }
    }
    Ok(clients)
}

/// An embedded backend gets no handle on the device pool. Only ORT's
/// environment allocator draws from it, through the clients registered for
/// the pool opt-in; without them the backend takes nothing from the pool.
#[cfg(any(all(feature = "gpu-device-pool", feature = "embedded-backends"), test))]
fn embedded_backend(
    backend: PreparedBackend,
    pool_clients: Vec<PoolClientLease>,
) -> PreparedBackend {
    if pool_clients.is_empty() {
        backend.without_device_pool()
    } else {
        backend.with_pool_clients(pool_clients)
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

#[allow(clippy::too_many_arguments)]
pub(super) fn create_runtime_backend_for_device(
    manifest: &Manifest,
    onnx_route: Option<&OnnxBackendRoute>,
    provider: &str,
    device_id: usize,
    device_info: &DeviceInfo,
    tuning: Option<&OnnxRuntimeTuning>,
    resources: &RuntimeResources,
    model_id: u32,
    replica_id: u32,
) -> Result<PreparedBackend, String> {
    create_runtime_backend_for_device_with_pool(
        manifest,
        onnx_route,
        provider,
        device_id,
        device_info,
        tuning,
        resources,
        model_id,
        replica_id,
        true,
    )
}

/// As [`create_runtime_backend_for_device`]; `allow_pool: false` builds the
/// backend as a process without a runtime device pool would (an isolated worker
/// has none unless the operator gave it an explicit GPU boundary), so a GGUF
/// then plans llama.cpp's native KV instead of a pool-owned one.
#[allow(clippy::too_many_arguments)]
pub(super) fn create_runtime_backend_for_device_with_pool(
    manifest: &Manifest,
    onnx_route: Option<&OnnxBackendRoute>,
    provider: &str,
    device_id: usize,
    device_info: &DeviceInfo,
    tuning: Option<&OnnxRuntimeTuning>,
    resources: &RuntimeResources,
    model_id: u32,
    replica_id: u32,
    allow_pool: bool,
) -> Result<PreparedBackend, String> {
    #[cfg(not(feature = "gguf-cuda-shared-kv"))]
    let _ = allow_pool;
    let engine_kind = EngineKind::resolve(manifest);

    if engine_kind.is_gguf() {
        // The built-in llama.cpp constructors take no device list; give the
        // GGUF placement code the inventory so it can map this engine device to
        // a llama.cpp CUDA device by PCI bus id.
        #[cfg(feature = "embedded-backends")]
        BackendFactory::register_gguf_engine_devices(device_info);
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
            if llama_cpp_kv_is_elastic(engine_kind, manifest, true) {
                return Ok(backend.without_device_pool());
            }
            return Ok(backend);
        }
        // No pack serves this model, so the llama.cpp built into this binary
        // does, and elastic KV exists only on the pack's runtime-owned pool.
        #[cfg(feature = "embedded-backends")]
        if ElasticKvPolicy::from_manifest(manifest, ResolvedServingBackend::LlamaCpp.as_str())?
            .is_some()
        {
            log::warn!(
                "metadata.serving.llama_cpp.live_resize is set for model `{}`, but it applies only to the llama.cpp CUDA backend pack; ignored",
                manifest.project_name
            );
        }
    }

    // The shared-KV GGUF backend serves generation only; pooled GGUF tasks
    // fall through to the SDK factory's llama.cpp pooled backend.
    #[cfg(feature = "gguf-cuda-shared-kv")]
    if engine_kind.is_gguf_generate() {
        let backend = if let Some(pool) = allow_pool
            .then(|| resources.device_pool(device_id))
            .flatten()
        {
            BackendFactory::create_gguf_cuda_device_pool_for_replica(
                device_id as i32,
                pool,
                model_id,
                replica_id,
            )?
        } else {
            BackendFactory::create_gguf_cuda_shared_kv(device_id as i32, None)?
        };
        return Ok(Box::new(backend).into());
    }

    if engine_kind.uses_onnx_session() {
        match onnx_route.ok_or_else(|| {
            format!(
                "ONNX model `{}` reached backend construction without an immutable route decision",
                manifest.project_name
            )
        })? {
            OnnxBackendRoute::SignedPack { identity, reason } => {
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
            }
            OnnxBackendRoute::EmbeddedRollback { reason } => {
                #[cfg(not(feature = "embedded-backends"))]
                return Err(format!(
                    "ONNX model `{}` was routed to the embedded ONNX Runtime ({reason}), which \
                     this build of Kapsl does not have; it serves ONNX models only from signed \
                     backend packs",
                    manifest.project_name
                ));
                #[cfg(feature = "embedded-backends")]
                log::warn!(
                    "Activating embedded ORT rollback route for model `{}`: {}",
                    manifest.project_name,
                    reason
                );
            }
        }
    } else if onnx_route.is_some() {
        return Err(format!(
            "non-ONNX model `{}` received an ONNX backend route",
            manifest.project_name
        ));
    }

    create_built_in_backend(
        manifest,
        engine_kind,
        provider,
        device_id,
        device_info,
        tuning,
        resources,
        model_id,
        replica_id,
    )
}

/// The backend compiled into this binary, for a model no pack serves.
#[cfg(feature = "embedded-backends")]
#[allow(clippy::too_many_arguments)]
fn create_built_in_backend(
    manifest: &Manifest,
    engine_kind: EngineKind,
    provider: &str,
    device_id: usize,
    device_info: &DeviceInfo,
    tuning: Option<&OnnxRuntimeTuning>,
    resources: &RuntimeResources,
    model_id: u32,
    replica_id: u32,
) -> Result<PreparedBackend, String> {
    #[cfg(not(feature = "gpu-device-pool"))]
    let _ = resources;
    #[cfg(feature = "gpu-device-pool")]
    let pool_clients = if engine_kind.uses_onnx_session() {
        // Signed packs returned above. Only the explicit embedded route can
        // register the legacy environment allocator, before memory planning.
        acquire_embedded_ort_pool_clients(resources, provider, &[device_id])?
    } else {
        Vec::new()
    };

    if engine_kind.is_onnx_generate() {
        // The SDK's automatic ONNX-generate constructor may fall back to CPU.
        // Bind the exact provider chosen by Kapsl policy so a missing CUDA or
        // TensorRT pack fails closed just like the tensor-pipeline path.
        let backend = LLMBackend::with_device(provider.to_owned(), device_id as i32)
            .with_memory_owner(model_id, replica_id);
        #[cfg(feature = "gpu-device-pool")]
        let backend = backend.with_env_allocators(
            onnx_cuda_pool_opt_in() && resources.uses_env_allocators(device_id),
        );
        let backend = PreparedBackend::from(Box::new(backend));
        #[cfg(feature = "gpu-device-pool")]
        let backend = embedded_backend(backend, pool_clients);
        return Ok(backend);
    }

    let default_tuning = OnnxRuntimeTuning::default();
    let tuning = match tuning {
        Some(tuning) => tuning,
        None if engine_kind.uses_onnx_session() => {
            return Err(format!(
                "missing ONNX runtime tuning for {} backend",
                engine_kind.label()
            ));
        }
        // The SDK factory still accepts an ONNX tuning reference at its
        // backend-neutral boundary. Non-ONNX branches ignore this default.
        None => &default_tuning,
    };

    let backend = BackendFactory::create_backend_for_device_with_tuning_and_owner(
        manifest,
        provider,
        device_id,
        device_info,
        &tuning.into(),
        model_id,
        replica_id,
    )?;
    let backend = PreparedBackend::from(backend);
    #[cfg(feature = "gpu-device-pool")]
    let backend = embedded_backend(backend, pool_clients);
    Ok(backend)
}

/// A build without `embedded-backends` has no backend of its own: GGUF and
/// ONNX models are served only from signed backend packs.
#[cfg(not(feature = "embedded-backends"))]
#[allow(clippy::too_many_arguments)]
fn create_built_in_backend(
    manifest: &Manifest,
    engine_kind: EngineKind,
    _provider: &str,
    _device_id: usize,
    _device_info: &DeviceInfo,
    _tuning: Option<&OnnxRuntimeTuning>,
    _resources: &RuntimeResources,
    _model_id: u32,
    _replica_id: u32,
) -> Result<PreparedBackend, String> {
    Err(if engine_kind.is_gguf() {
        format!(
            "no llama.cpp backend pack serves GGUF model `{}`, and this build of Kapsl has no \
             built-in llama.cpp; the packs exist for linux-x86_64 and are used unless \
             KAPSL_LAZY_BACKENDS or KAPSL_LAZY_LLAMA_CPP_PACKS turns them off",
            manifest.project_name
        )
    } else {
        format!(
            "model `{}` ({}) needs a built-in backend, and this build of Kapsl has none",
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
        .begin_load(&plan, engine_kind, backend.uses_device_pool)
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
