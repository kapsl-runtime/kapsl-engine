//! Loading a replica that a backend pack serves.
//!
//! The plan names the pack ([`PackRoute`]) and where the replica runs. The
//! catalog makes the pack ready, the host of that placement spins the
//! replica up on it and gives the engine through which it is served, and from
//! there the load is the one every backend gets: the engine's memory plan is
//! admitted, the model is loaded, and the engine goes behind a scheduler.
//! Nothing here names a backend.

use crate::runtime::config::select_mesh_devices;
use crate::runtime::memory::MemoryDomain;
use crate::runtime::model::backend::{
    load_runtime_backend, monitor_runtime_backend, reserve_isolated_worker_memory, PoolUse,
    PreparedBackend,
};
use crate::runtime::model::load_plan::{
    pack_workspace_bytes, start_isolated_worker, ModelLoadPlan,
};
use crate::runtime::model::replica::{model_info_for_plan, LoadedReplica, ReplicaLoadRole};
use crate::runtime::model::{select_replica_device_ids, PackRoute};
use crate::runtime::resources::{PackReplicaRequest, Placement, RuntimeResources};
use crate::runtime::serving::RemoteEngine;
use crate::DynError;
use kapsl_core::EngineKind;
use kapsl_engine_api::MemoryReport;
use kapsl_hal::device::DeviceInfo;
use kapsl_hal::pool_backend::PoolBackend;
use kapsl_pack_manifest::{AcceleratorProfile, ExecutionMode, KvMode, PackManifest};
use kapsl_scheduler::Scheduler;
use std::num::NonZeroU32;
use std::sync::Arc;

/// Where one replica of a pack runs.
#[derive(Debug, Eq, PartialEq)]
struct PackPlacement {
    /// The devices of the replica's ranks, in rank order. A replica on the
    /// CPU has the one device `0`.
    device_ids: Vec<usize>,
    domains: Vec<MemoryDomain>,
    /// What the replica reports as its device.
    provider: &'static str,
}

/// Turn the plan of a load that a backend pack serves into a running
/// replica.
pub(super) async fn load_pack_replica(
    plan: ModelLoadPlan,
    role: ReplicaLoadRole,
    device_info: &DeviceInfo,
    resources: Arc<RuntimeResources>,
    shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
) -> Result<LoadedReplica, DynError> {
    let route = &plan.pack;
    let pack = route.pack();
    let name = route.pack_name();
    let model = &plan.loader.manifest.project_name;

    if plan.use_pipeline_backend {
        return Err(format!(
            "model `{model}` asks for the multi-device pipeline executor, which backend pack \
             {name} does not provide"
        )
        .into());
    }
    // The replica runs where its load asks, or where its pack is made to
    // run. The host of that placement spins it up, whatever the pack brings.
    let runs_in = plan.runs_in();
    let in_worker = plan.in_isolated_worker();
    if plan.isolate_process && !in_worker {
        log::info!(
            "Ignoring the process-isolation request of model {}: its replica on backend pack \
             {name} runs {}",
            plan.base_model_id,
            runs_in.described()
        );
    }
    let host = resources.pack_host_in(runs_in).ok_or_else(|| {
        format!(
            "backend pack {name} cannot run {} here: this engine has no host for that placement",
            runs_in.described()
        )
    })?;
    let placement = place_pack_replica(&plan, role, device_info, route, plan.replica_id)?;
    let installed = route.install()?;
    // An in-process pack asked to run apart runs in an isolated worker: a
    // Kapsl process of its own that plans the same load on the same pack.
    if in_worker {
        if let Some(replica) =
            load_in_worker(&plan, role, device_info, route, &resources, shared_metrics).await?
        {
            return Ok(replica);
        }
    }

    let backend = host.spin_up(
        &resources,
        PackReplicaRequest {
            pack: &installed,
            settings: &route.settings,
            kv: route.kv,
            manifest: &plan.loader.manifest,
            model_path: &plan.model_file_path,
            model_id: plan.base_model_id,
            replica_id: plan.replica_id,
            device_ids: &placement.device_ids,
            tensor_parallel_size: placement.device_ids.len(),
            target_concurrency: plan.batch_size.max(1),
            metrics: shared_metrics,
        },
    )?;
    let elastic_kv = placement.device_ids.first().is_some_and(|device_id| {
        resources
            .memory()
            .engine_kv_resize(route.kv.live_resize, &pack.backend, *device_id)
            .is_some()
    });
    let prepared = PreparedBackend::from(backend).with_pack_pool(
        PoolBackend::named(&route.pack().backend),
        // A backend out of the engine process takes nothing from the pool
        // of this process, whatever its pack does inside it.
        if runs_in == Placement::Native {
            pack_pool_use(pack, elastic_kv)
        } else {
            PoolUse::Never
        },
    );
    let backend = load_runtime_backend(
        prepared,
        &plan.model_file_path,
        &placement.domains,
        &resources,
        plan.base_model_id,
        plan.replica_id,
        EngineKind::Native,
        plan.priority_weight,
        &role.load_context(&plan, placement.device_ids.first().copied()),
    )
    .await?;
    let engine = monitor_runtime_backend(
        backend,
        plan.base_model_id,
        &plan.loader.manifest.version,
        shared_metrics,
    );
    let swap_handles = vec![engine.clone()];
    let scheduler = Scheduler::new_with_cpu_pool(
        vec![engine],
        resources.cpu_pool().clone(),
        1,
        plan.scheduler_queue_size,
        plan.scheduler_max_micro_batch,
        plan.scheduler_queue_delay_ms,
        None,
    )
    .with_queue_overflow_policy(plan.queue_overflow_policy)
    .with_observer(super::backend::queue_wait_observer(
        plan.base_model_id,
        shared_metrics,
    ));
    log::info!(
        "✓ Loaded model {} replica {} on backend pack {name} version {}",
        plan.base_model_id,
        plan.replica_id,
        pack.pack_version
    );
    Ok(LoadedReplica {
        scheduler: Arc::new(scheduler),
        swap_handles,
        model_info: model_info_for_plan(&plan, role, placement.provider),
    })
}

/// Load a replica of a native pack in an isolated worker: a Kapsl process of
/// its own that plans the same model on the same pack, with the settings
/// planned here, and serves it over a socket. The worker's memory is
/// reserved here first, from the pack's estimate. `None` when the worker
/// could not start and the plan lets the load run in this process instead.
async fn load_in_worker(
    plan: &ModelLoadPlan,
    role: ReplicaLoadRole,
    device_info: &DeviceInfo,
    route: &PackRoute,
    resources: &Arc<RuntimeResources>,
    shared_metrics: &kapsl_monitor::metrics::KapslMetrics,
) -> Result<Option<LoadedReplica>, DynError> {
    let pack = route.pack();
    // The worker plans its model as replica 0 of its own process.
    let placement = place_pack_replica(plan, role, device_info, route, 0)?;
    let planned = std::fs::metadata(&plan.model_file_path)
        .map_err(|error| format!("stat model {}: {error}", plan.model_file_path.display()))
        .and_then(|metadata| {
            pack_memory_report(
                pack,
                metadata.len(),
                &placement.domains,
                plan.base_model_id,
                plan.replica_id,
            )
        });
    let memory = reserve_isolated_worker_memory(
        &plan.model_file_path,
        &placement.domains,
        resources,
        plan.base_model_id,
        plan.replica_id,
        EngineKind::Native,
        plan.priority_weight,
        planned.as_ref().map_err(String::as_str),
    )
    .await?;
    let settings = route
        .settings
        .worker_overrides(&plan.loader.manifest, pack)
        .iter()
        .map(ToString::to_string)
        .collect();
    let Some(worker) = start_isolated_worker(
        plan,
        Some(memory),
        resources.backend_packs().offline(),
        route.decision.load_request().cloned(),
        settings,
    )
    .await?
    else {
        return Ok(None);
    };
    let engine = monitor_runtime_backend(
        Box::new(RemoteEngine::new(plan.runtime_model_id, worker)),
        plan.base_model_id,
        &plan.loader.manifest.version,
        shared_metrics,
    );
    let swap_handles = vec![engine.clone()];
    let scheduler = Scheduler::new_with_cpu_pool(
        vec![engine],
        resources.cpu_pool().clone(),
        1,
        plan.scheduler_queue_size,
        plan.scheduler_max_micro_batch,
        plan.scheduler_queue_delay_ms,
        None,
    )
    .with_queue_overflow_policy(plan.queue_overflow_policy);
    log::info!(
        "✓ Model {} replica {} is served by an isolated worker (backend pack {} version {})",
        plan.base_model_id,
        plan.replica_id,
        route.pack_name(),
        pack.pack_version
    );
    Ok(Some(LoadedReplica {
        scheduler: Arc::new(scheduler),
        swap_handles,
        model_info: model_info_for_plan(plan, role, placement.provider),
    }))
}

/// What a replica on `pack` uses on `domains`, from the pack's memory
/// estimate for a model of `model_bytes`: on a CUDA device the pack's fixed
/// accelerator bytes and the weights, on the host its fixed host bytes and
/// the weights, and on each the workspace for them. `Err` when the pack
/// estimates nothing; the caller then keeps the file-size estimate.
fn pack_memory_report(
    pack: &PackManifest,
    model_bytes: u64,
    domains: &[MemoryDomain],
    model_id: u32,
    replica_id: u32,
) -> Result<MemoryReport, String> {
    use kapsl_engine_api::{
        MemoryAllocation, MemoryAllocationClass as Class, MemoryAllocationSource as Source,
        MemoryDomain as EngineDomain,
    };
    let memory = &pack.memory;
    if *memory == kapsl_pack_manifest::MemoryEstimate::default() {
        return Err(format!(
            "backend pack {}/{} estimates no memory",
            pack.backend, pack.profile
        ));
    }
    let bytes = |value: u64| usize::try_from(value).unwrap_or(usize::MAX);
    let workspace = bytes(pack_workspace_bytes(memory, model_bytes));
    let mut allocations = Vec::new();
    for domain in domains {
        let (engine_domain, weights, fixed) = match domain {
            MemoryDomain::Cuda { device_id } => (
                EngineDomain::Cuda {
                    device_id: *device_id,
                },
                Class::PersistentWeights,
                memory.accelerator_bytes,
            ),
            MemoryDomain::Host => (EngineDomain::Host, Class::ModelSession, memory.host_bytes),
            // Other domains are planned from the file-size estimate.
            _ => continue,
        };
        let weights_bytes = bytes(fixed.unwrap_or(0).saturating_add(model_bytes));
        for (suffix, class, size) in [
            ("weights", weights, weights_bytes),
            ("workspace", Class::TransientWorkspace, workspace),
        ] {
            allocations.push(MemoryAllocation {
                allocation_id: format!(
                    "pack:{}:{model_id}:{replica_id}:{domain}:{suffix}",
                    pack.backend
                ),
                domain: engine_domain.clone(),
                class,
                source: Source::BackendManaged,
                bytes: size,
            });
        }
    }
    Ok(MemoryReport { allocations })
}

/// The most replicas of one model `pack` runs (`limits.replicas` in its
/// manifest). `None` when the pack sets no limit.
pub(super) fn pack_replica_limit(pack: &PackManifest) -> Option<u32> {
    pack.limits
        .and_then(|limits| limits.replicas)
        .map(NonZeroU32::get)
}

/// Whether `pack` draws its device memory from the runtime's device pool: a
/// native pack on an accelerator that takes the runtime's device allocator.
/// A managed pack runs in its own process and never does.
pub(super) fn takes_device_pool(pack: &PackManifest) -> bool {
    pack.execution_mode == ExecutionMode::Native
        && pack.accelerator_profile != AcceleratorProfile::Cpu
        && pack.capabilities.governed_device_allocator
}

/// Whether `pack` takes its KV memory from the engine's device memory: a
/// native pack on an accelerator whose manifest says so
/// (`kv_mode: shared_pool`). The pack's host gives it the pools.
pub(super) fn takes_engine_kv(pack: &PackManifest) -> bool {
    pack.execution_mode == ExecutionMode::Native
        && pack.accelerator_profile != AcceleratorProfile::Cpu
        && pack.kv_mode == Some(KvMode::SharedPool)
}

/// How a model of `pack` uses the device pool.
///
/// A pack that takes the runtime's device allocator gets all its device
/// memory from the pool. The KV of a pack that takes its KV memory from the
/// engine comes from the pool too, unless the model's KV is elastic and lives
/// in a pool of its own; such a pack allocates the rest itself, and may need
/// no KV at all. Any other pack takes nothing from the pool.
fn pack_pool_use(pack: &PackManifest, elastic_kv: bool) -> PoolUse {
    if takes_device_pool(pack) {
        PoolUse::Always
    } else if takes_engine_kv(pack) && !elastic_kv {
        PoolUse::AsPlanned
    } else {
        PoolUse::Never
    }
}

/// Choose the devices of one replica from what its pack is built for.
///
/// A pack built for the CPU runs on the CPU whatever the package prefers. A
/// pack built for an accelerator gets CUDA devices from the package's
/// placement: one per rank for a managed pack, which runs its own ranks, and
/// one for a native pack. Replicas take the devices in turn, and
/// `replica_id` is the replica's place in that turn.
fn place_pack_replica(
    plan: &ModelLoadPlan,
    role: ReplicaLoadRole,
    device_info: &DeviceInfo,
    route: &PackRoute,
    replica_id: u32,
) -> Result<PackPlacement, String> {
    let pack: &PackManifest = route.pack();
    if pack.accelerator_profile == AcceleratorProfile::Cpu {
        return Ok(PackPlacement {
            device_ids: vec![0],
            domains: vec![MemoryDomain::Host],
            provider: "cpu",
        });
    }
    let name = route.pack_name();
    let context = role.selection_context(plan);
    let ranks = match pack.execution_mode {
        ExecutionMode::Managed => plan.worker_tp_degree.max(1),
        ExecutionMode::Native => 1,
    };
    let selection = select_mesh_devices(&plan.loader.manifest.hardware_requirements, device_info)
        .map_err(|error| format!("Failed to select a device for {context}: {error}"))?;
    let cuda = selection
        .devices
        .iter()
        .filter(|device| device.backend.to_string().eq_ignore_ascii_case("cuda"))
        .count();
    if cuda < ranks {
        return Err(format!(
            "backend pack {name} needs {ranks} CUDA device(s) for {context}, and placement \
             selected {cuda}"
        ));
    }
    let device_ids = select_replica_device_ids(&selection.devices, ranks, replica_id)?;
    Ok(PackPlacement {
        domains: device_ids
            .iter()
            .map(|&device_id| MemoryDomain::Cuda { device_id })
            .collect(),
        device_ids,
        provider: "cuda",
    })
}

#[cfg(test)]
mod tests;
