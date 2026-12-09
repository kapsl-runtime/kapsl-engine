//! Memory of an isolated worker process: its report, the planned GGUF
//! report and the reservation made for it.

use crate::runtime::memory::{
    MemoryAdmissionFailure, MemoryDomain, MemoryLease, MemoryOwner, ModelPriorityLease,
};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::backend::create_runtime_backend_for_device_with_pool;
use crate::runtime::model::backend::estimated_model_memory;
use crate::runtime::model::load_plan::{
    onnx_arena_claims_held, onnx_arena_workspace_per_session_bytes,
};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::OnnxBackendRoute;
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::OnnxRuntimeTuning;
use crate::runtime::resources::RuntimeResources;
use crate::DynError;
#[cfg(feature = "gpu-device-pool")]
use kapsl_core::loader::Manifest;
use kapsl_core::EngineKind;
use kapsl_engine_api::MemoryReport;
#[cfg(feature = "gpu-device-pool")]
use kapsl_hal::device::DeviceInfo;
use std::path::Path;
use std::sync::Arc;

/// The parent's memory reservation for an isolated worker. Dropping it
/// releases the lease and the priority registration.
pub(in crate::runtime::model) struct IsolatedWorkerMemory {
    _lease: MemoryLease,
    _priority: ModelPriorityLease,
}

/// Planned memory of an isolated worker in the parent's authority (MEM-08).
///
/// The worker is a separate process with its own ledger, so nothing in the
/// parent charged its weights: N workers could each be admitted against the
/// whole card. This reports the load-time estimate (the same one an in-process
/// load starts from) as one backend-managed allocation per selected domain,
/// charged against the budget outside the pool, before the child is spawned.
///
/// An ONNX model on ORT's own arena (the default) is the exception on CUDA: its
/// worker grows to the same peak an in-process load is admitted at (weights and
/// workspace for every busy session), so the lease is that peak plan, split
/// the way `raise_onnx_arena_claims_to_peak` splits it (for a pipeline mesh the
/// model is shared out over the CUDA devices, as the bootstrap plan does). The estimate would
/// charge a ResNet-50 worker 0.38 GB where its arena reaches 1.8 GB, and
/// the lease is never reconciled upward (the parent gets no report from the
/// child), so the hold has nothing to raise it later.
pub(in crate::runtime::model) fn isolated_worker_memory_report(
    model_file_path: &Path,
    domains: &[MemoryDomain],
    model_id: u32,
    replica_id: u32,
    engine_kind: EngineKind,
    onnx_sessions: usize,
    pipeline: bool,
) -> Result<MemoryReport, String> {
    use kapsl_engine_api::{
        MemoryAllocation, MemoryAllocationClass as EngineClass,
        MemoryAllocationSource as EngineSource, MemoryDomain as EngineDomain,
    };
    let estimate = estimated_model_memory(model_file_path)?;
    let cuda_devices = domains
        .iter()
        .filter(|domain| matches!(domain, MemoryDomain::Cuda { .. }))
        .count()
        .max(1);
    let arena_peak = onnx_arena_claims_held(engine_kind).then(|| {
        let model_bytes = if pipeline {
            estimate.serialized_bytes.saturating_add(cuda_devices - 1) / cuda_devices
        } else {
            estimate.serialized_bytes
        };
        let sessions = onnx_sessions.max(1);
        (
            model_bytes.saturating_mul(sessions),
            onnx_arena_workspace_per_session_bytes(model_bytes).saturating_mul(sessions),
        )
    });
    let mut allocations = Vec::new();
    for domain in domains {
        let (engine_domain, weights_class) = match domain {
            MemoryDomain::Cuda { device_id } => (
                EngineDomain::Cuda {
                    device_id: *device_id,
                },
                EngineClass::PersistentWeights,
            ),
            MemoryDomain::Host => (EngineDomain::Host, EngineClass::ModelSession),
            // Other providers are planned from the plain estimate below.
            _ => continue,
        };
        let (weights_bytes, workspace_bytes) = match (&domain, arena_peak) {
            (MemoryDomain::Cuda { .. }, Some(peak)) => peak,
            _ => (estimate.session_bytes, estimate.workspace_bytes),
        };
        for (suffix, class, bytes) in [
            ("weights", weights_class, weights_bytes),
            (
                "workspace",
                EngineClass::TransientWorkspace,
                workspace_bytes,
            ),
        ] {
            allocations.push(MemoryAllocation {
                allocation_id: format!("isolated-worker:{model_id}:{replica_id}:{domain}:{suffix}"),
                domain: engine_domain.clone(),
                class,
                source: EngineSource::BackendManaged,
                bytes,
            });
        }
    }
    Ok(MemoryReport { allocations })
}

/// What an in-process load of a GGUF model would plan for the devices an
/// isolated worker uses: the backend's own `planned_memory` (weights, compute
/// buffers and, with llama.cpp-owned KV, the KV), from a backend built the way the
/// in-process load builds it and never loaded. One backend per CUDA device; a
/// worker with no CUDA domain (a CPU host) is planned once on the host. Run 9
/// (check m): the file-size estimate held 882,685,496 B for a model whose
/// in-process plan asked for 2,030,401,376 B.
/// `Err(reason)` for other kinds, or when a backend cannot be built or planned
/// (the caller then keeps the estimate and says why: planning must never block
/// isolation).
#[cfg(feature = "gpu-device-pool")]
#[allow(clippy::too_many_arguments)]
pub(in crate::runtime::model) fn planned_gguf_report_for_worker(
    manifest: &Manifest,
    onnx_route: Option<&OnnxBackendRoute>,
    domains: &[MemoryDomain],
    device_info: &DeviceInfo,
    tuning: Option<&OnnxRuntimeTuning>,
    resources: &RuntimeResources,
    model_id: u32,
    replica_id: u32,
    model_file_path: &Path,
) -> Result<MemoryReport, String> {
    if !EngineKind::resolve(manifest).is_gguf() {
        return Err("not a GGUF model: the worker keeps the file-size estimate".to_string());
    }
    let mut targets: Vec<(&'static str, usize)> = domains
        .iter()
        .filter_map(|domain| match domain {
            MemoryDomain::Cuda { device_id } => Some(("cuda", *device_id)),
            _ => None,
        })
        .collect();
    if targets.is_empty() {
        targets.push(("cpu", 0));
    }
    let mut merged = MemoryReport {
        allocations: Vec::new(),
    };
    for (provider, device_id) in targets {
        let planned = create_runtime_backend_for_device_with_pool(
            manifest,
            onnx_route,
            provider,
            device_id,
            device_info,
            tuning,
            resources,
            model_id,
            replica_id,
            crate::runtime::serving::isolated_worker_gpu_pool_allowed(),
        )
        .and_then(|backend| {
            backend
                .planned_memory(model_file_path)
                .map_err(|error| error.to_string())
        });
        match planned {
            Ok(report) => merged.allocations.extend(report.allocations),
            Err(error) => {
                let reason = format!("planning on {provider}:{device_id} failed ({error})");
                log::warn!(
                    "[memory-authority] could not plan the isolated worker of model {model_id} replica {replica_id} from its backend: {reason}; using the file-size estimate"
                );
                return Err(reason);
            }
        }
    }
    if merged.allocations.is_empty() {
        let reason = "the backend planned nothing".to_string();
        log::warn!(
            "[memory-authority] the isolated worker of model {model_id} replica {replica_id} got an empty plan from its backend; using the file-size estimate"
        );
        return Err(reason);
    }
    Ok(merged)
}

/// The parent's reservation for an isolated worker from a backend's in-process
/// plan: every backend-managed allocation on the worker's domains, summed per
/// (domain, class) under the isolated-worker ids. Runtime-managed rows (a pool
/// KV the child owns itself) are not the parent's to charge.
///
/// A worker domain the plan leaves without a model row or a workspace row (the
/// backend placed nothing there: another ordinal, `KAPSL_GGUF_N_GPU_LAYERS=0`)
/// takes that row from `estimate`, the file-size report. Left empty, the
/// authority would fill it with a runtime-managed claim, and a runtime-managed
/// CUDA claim is refused without an admitted pool workload. Returns the report and
/// a note per row that fell back.
pub(in crate::runtime::model) fn isolated_worker_report_from_plan(
    planned: &MemoryReport,
    estimate: &MemoryReport,
    domains: &[MemoryDomain],
    model_id: u32,
    replica_id: u32,
) -> (MemoryReport, Vec<String>) {
    use kapsl_engine_api::{
        MemoryAllocation, MemoryAllocationClass as EngineClass,
        MemoryAllocationSource as EngineSource, MemoryDomain as EngineDomain,
    };
    let wanted = |domain: &EngineDomain| {
        domains.iter().any(|candidate| match (candidate, domain) {
            (MemoryDomain::Cuda { device_id }, EngineDomain::Cuda { device_id: other }) => {
                device_id == other
            }
            (MemoryDomain::Host, EngineDomain::Host) => true,
            _ => false,
        })
    };
    let label_of = |domain: &EngineDomain| match domain {
        EngineDomain::Cuda { device_id } => format!("cuda:{device_id}"),
        EngineDomain::Host => "host".to_string(),
        other => format!("{other:?}").to_ascii_lowercase(),
    };
    let mut rows: Vec<MemoryAllocation> = Vec::new();
    for allocation in &planned.allocations {
        if allocation.source != EngineSource::BackendManaged
            || allocation.bytes == 0
            || !wanted(&allocation.domain)
        {
            continue;
        }
        if let Some(row) = rows
            .iter_mut()
            .find(|row| row.domain == allocation.domain && row.class == allocation.class)
        {
            row.bytes = row.bytes.saturating_add(allocation.bytes);
            continue;
        }
        rows.push(MemoryAllocation {
            allocation_id: format!(
                "isolated-worker:{model_id}:{replica_id}:{}:{}",
                label_of(&allocation.domain),
                format!("{:?}", allocation.class).to_ascii_lowercase()
            ),
            domain: allocation.domain.clone(),
            class: allocation.class,
            source: EngineSource::BackendManaged,
            bytes: allocation.bytes,
        });
    }
    let mut notes = Vec::new();
    let is_model = |class: EngineClass| {
        matches!(
            class,
            EngineClass::PersistentWeights | EngineClass::ModelSession
        )
    };
    for domain in estimate
        .allocations
        .iter()
        .map(|row| row.domain.clone())
        .fold(Vec::<EngineDomain>::new(), |mut seen, domain| {
            if !seen.contains(&domain) {
                seen.push(domain);
            }
            seen
        })
    {
        if !wanted(&domain) {
            continue;
        }
        for (what, covered) in [
            (
                "model",
                rows.iter()
                    .any(|row| row.domain == domain && is_model(row.class)),
            ),
            (
                "workspace",
                rows.iter().any(|row| {
                    row.domain == domain && row.class == EngineClass::TransientWorkspace
                }),
            ),
        ] {
            if covered {
                continue;
            }
            for row in estimate.allocations.iter().filter(|row| {
                row.domain == domain
                    && if what == "model" {
                        is_model(row.class)
                    } else {
                        row.class == EngineClass::TransientWorkspace
                    }
            }) {
                notes.push(format!(
                    "{} {what} from the file-size estimate",
                    label_of(&domain)
                ));
                rows.push(row.clone());
            }
        }
    }
    (MemoryReport { allocations: rows }, notes)
}

/// The one line that says what an isolated worker's parent reservation is made of
/// (the harness reads it: `claude/gpu-verify/lib/gv9.py`, `RE_ISOLATED_RESERVATION`).
pub(in crate::runtime::model) fn isolated_reservation_line(
    model_id: u32,
    replica_id: u32,
    source: &str,
    report: &MemoryReport,
    notes: &[String],
) -> String {
    use kapsl_engine_api::MemoryDomain as EngineDomain;
    let rows: Vec<String> = report
        .allocations
        .iter()
        .map(|row| {
            let domain = match &row.domain {
                EngineDomain::Cuda { device_id } => format!("cuda:{device_id}"),
                EngineDomain::Host => "host".to_string(),
                other => format!("{other:?}").to_ascii_lowercase(),
            };
            format!(
                "{domain}:{}={}",
                format!("{:?}", row.class).to_ascii_lowercase(),
                row.bytes
            )
        })
        .collect();
    let total: usize = report.allocations.iter().map(|row| row.bytes).sum();
    format!(
        "[memory-authority] isolated worker {model_id}/{replica_id} reservation: source={source} total={total} rows=[{}] notes=[{}]",
        rows.join(", "),
        notes.join("; ")
    )
}

/// Admit and commit the parent-side reservation for an isolated worker. Runs
/// before the child process is spawned; a denial is the same typed
/// [`MemoryAdmissionFailure`] an in-process load would produce.
#[allow(clippy::too_many_arguments)]
pub(in crate::runtime::model) async fn reserve_isolated_worker_memory(
    model_file_path: &Path,
    domains: &[MemoryDomain],
    resources: &Arc<RuntimeResources>,
    model_id: u32,
    replica_id: u32,
    engine_kind: EngineKind,
    onnx_sessions: usize,
    pipeline: bool,
    priority_weight: u32,
    planned: Result<&MemoryReport, &str>,
) -> Result<IsolatedWorkerMemory, DynError> {
    let owner = MemoryOwner::new(model_id, replica_id);
    let estimate = estimated_model_memory(model_file_path)?;
    let estimate_report = isolated_worker_memory_report(
        model_file_path,
        domains,
        model_id,
        replica_id,
        engine_kind,
        onnx_sessions,
        pipeline,
    )?;
    let (report, source, notes) = match planned {
        Ok(planned) => {
            let (report, notes) = isolated_worker_report_from_plan(
                planned,
                &estimate_report,
                domains,
                model_id,
                replica_id,
            );
            let source = if notes.is_empty() {
                "planned"
            } else {
                "planned+estimate"
            };
            (report, source, notes)
        }
        Err(reason) => (estimate_report, "estimate", vec![reason.to_string()]),
    };
    if !matches!(source, "planned") && planned.is_ok() {
        log::warn!(
            "[memory-authority] the plan of the isolated worker of model {model_id} replica {replica_id} left rows empty; the file-size estimate fills them: {}",
            notes.join("; ")
        );
    }
    log::info!(
        "{}",
        isolated_reservation_line(model_id, replica_id, source, &report, &notes)
    );
    let plan = resources.memory().model_load_plan_with_report(
        domains,
        owner,
        estimate.session_bytes,
        estimate.workspace_bytes,
        &report,
    )?;
    resources
        .memory()
        .check_cuda_load_sampling(&plan)
        .map_err(|error| {
            MemoryAdmissionFailure::new(owner, priority_weight, &plan, error).unreclaimable()
        })?;
    let priority = resources.priority().register(owner, priority_weight);
    // The worker allocates in its own process, which has no share of this
    // process's device pool.
    let mut admission = resources
        .memory()
        .begin_load(&plan, engine_kind, false)
        .await
        .map_err(|error| MemoryAdmissionFailure::new(owner, priority_weight, &plan, error))?;
    admission
        .reconcile(&report)
        .map_err(|error| MemoryAdmissionFailure::new(owner, priority_weight, &plan, error))?;
    Ok(IsolatedWorkerMemory {
        _lease: admission.commit(),
        _priority: priority,
    })
}
