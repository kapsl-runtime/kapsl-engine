use crate::runtime::memory::{MemoryAdmissionFailure, MemoryDomain, MemoryOwner};
use crate::runtime::resources::RuntimeResources;
use crate::DynError;
use kapsl_engine_api::{EngineError, EngineHandle};
use kapsl_hal::pool_backend::PoolBackend;
use kapsl_monitor::middleware::MonitoringMiddleware;
use std::path::Path;
use std::sync::Arc;

mod tracked;

// `tracked` is used only here and in the tests.
use tracked::*;

/// A backend built for one device and not yet loaded. Dropping it unloads the
/// engine.
pub(super) struct PreparedBackend {
    inner: Box<dyn kapsl_engine_api::Engine>,
    /// The label of the backend pack in the device pool, and when its loads
    /// are admitted there. `None`: the backend takes nothing from the pool.
    pool: Option<(PoolBackend, PoolUse)>,
    /// All device memory of the backend comes from elastic pools of its own,
    /// which its pack host made.
    elastic_memory: bool,
}

/// Whether a load admits its model to the device pool, with a guarantee there
/// (a quarter of the pool unless set). The pool refuses every allocation of a
/// model it did not admit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoolUse {
    /// The backend takes nothing from the pool: its load reserves its memory
    /// on the device but holds no share of the pool.
    Never,
    /// Only when the backend's memory plan leaves device memory to the
    /// runtime: its other device memory does not come from the pool.
    AsPlanned,
    /// Whatever the memory plan says. All device memory of the backend comes
    /// from the pool, and a plan may name host memory only.
    Always,
}

impl PreparedBackend {
    /// Mark a backend pack that uses the device pool as `pool_use` says,
    /// under `label`.
    pub(super) fn with_pack_pool(mut self, label: PoolBackend, pool_use: PoolUse) -> Self {
        self.pool = Some((label, pool_use));
        self
    }

    /// Mark a backend whose device memory its pack host holds in elastic
    /// pools.
    pub(super) fn with_elastic_memory(mut self) -> Self {
        self.elastic_memory = true;
        self
    }

    /// The label under which a load with the memory plan `planned` admits
    /// the model to the device pool. `None` when it does not admit it.
    fn pool_admission(&self, planned: &kapsl_engine_api::MemoryReport) -> Option<PoolBackend> {
        let (label, pool_use) = self.pool?;
        let admitted = match pool_use {
            PoolUse::Never => false,
            PoolUse::AsPlanned => leaves_device_memory_to_runtime(planned),
            PoolUse::Always => true,
        };
        admitted.then_some(label)
    }
}

impl From<Box<dyn kapsl_engine_api::Engine>> for PreparedBackend {
    fn from(inner: Box<dyn kapsl_engine_api::Engine>) -> Self {
        Self {
            inner,
            pool: None,
            elastic_memory: false,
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
    session_bytes: usize,
    workspace_bytes: usize,
}

fn estimated_model_memory(model_path: &Path) -> Result<EstimatedModelMemory, String> {
    let serialized = std::fs::metadata(model_path)
        .map_err(|error| format!("stat model {}: {error}", model_path.display()))?
        .len() as usize;
    // Account for decoded/aligned weights and a bounded execution workspace.
    Ok(EstimatedModelMemory {
        session_bytes: serialized.saturating_mul(5).saturating_div(4),
        workspace_bytes: (serialized / 4).max(256 * 1024 * 1024),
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
    priority_weight: u32,
    load_context: &str,
) -> Result<Box<dyn kapsl_engine_api::Engine>, DynError> {
    let owner = MemoryOwner::new(model_id, replica_id);
    let estimate = estimated_model_memory(model_file_path)?;
    let planned_report = backend
        .planned_memory(model_file_path)
        .map_err(|error| format!("backend memory plan failed: {error}"))?;
    let pool_backend = backend.pool_admission(&planned_report);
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
    // Elastic pools charge what they map themselves. So what the plan has
    // for them is reserved in the pools and not in the model's lease.
    let elastic = if backend.elastic_memory {
        let memory = resources
            .elastic_kv()
            .replica(owner)
            .ok_or_else(|| format!("the pack host made no elastic device memory for {owner}"))?;
        Some(memory)
    } else {
        None
    };
    let (leased, reserve) = match &elastic {
        Some(memory) => {
            let (rest, reserve) = memory.split_load_plan(&plan);
            (Some(rest), reserve)
        }
        None => (None, Default::default()),
    };
    let priority_lease = resources.priority().register(owner, priority_weight);
    let mut admission = resources
        .memory()
        .begin_load(leased.as_ref().unwrap_or(&plan), pool_backend)
        .await
        .map_err(|error| MemoryAdmissionFailure::new(owner, priority_weight, &plan, error))?;
    // Only now: the admission has noted what the device's ledger held before
    // the load, and counts what the pools charge from here on as known.
    if let Some(memory) = &elastic {
        memory
            .reserve(reserve)
            .map_err(|error| MemoryAdmissionFailure::new(owner, priority_weight, &plan, error))?;
    }

    if let Err(error) = backend.load(model_file_path).await {
        // A backend that takes its KV or all its device memory from the
        // engine asks for it while it loads. What it was refused is read
        // before the unload ends what its host knows of the replica.
        let refused = matches!(error, EngineError::ResourceExhausted { .. })
            .then(|| match &elastic {
                Some(memory) => memory.take_refused(),
                None => resources.take_refused_kv_grant(model_id, replica_id),
            })
            .flatten();
        backend.unload();
        let failure = BackendLoadFailure::new(load_context, error);
        let Some(refused) = refused else {
            return Err(Box::new(failure));
        };
        // The engine itself refused the memory, so this is a denial like
        // one of the load's own plan: the lifecycle can make room for the
        // plan and what was refused together, and load again (#485).
        return Err(Box::new(
            MemoryAdmissionFailure::new(owner, priority_weight, &plan, failure.to_string())
                .needing(&refused),
        ));
    }

    if let Some(memory) = &elastic {
        // Before the reconciliation, which takes the growth of the ledger
        // for memory that is really there.
        memory.end_reserve();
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

/// Feeds `kapsl_queue_wait_seconds{model}` with every wait in a model's
/// scheduler queues. The scheduler reports them, but nothing listened, so
/// Kapsl's own queue time was missing from `/metrics` (issue #576).
struct QueueWaitMetrics(prometheus::Histogram);

impl kapsl_scheduler::SchedulerObserver for QueueWaitMetrics {
    fn observe_queue_wait(
        &self,
        _priority: kapsl_scheduler::Priority,
        _operation: &'static str,
        elapsed: std::time::Duration,
    ) {
        self.0.observe(elapsed.as_secs_f64());
    }
}

/// The observer that exports the queue waits of model `model_id`.
pub(super) fn queue_wait_observer(
    model_id: u32,
    shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
) -> Arc<dyn kapsl_scheduler::SchedulerObserver> {
    Arc::new(QueueWaitMetrics(
        shared_metrics
            .queue_wait_hist
            .with_label_values(&[&model_id.to_string()]),
    ))
}

#[cfg(test)]
mod tests;
