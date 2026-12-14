//! Loading a replica that a backend pack serves.
//!
//! The plan names the pack ([`PackRoute`]). The catalog makes it ready, the
//! host of its execution mode builds the replica's engine on it, and from
//! there the load is the one every backend gets: the engine's memory plan is
//! admitted, the model is loaded, and the engine goes behind a scheduler.
//! Nothing here names a backend.

use crate::runtime::config::select_mesh_devices;
use crate::runtime::memory::MemoryDomain;
use crate::runtime::model::backend::{
    load_runtime_backend, monitor_runtime_backend, PreparedBackend,
};
use crate::runtime::model::load_plan::ModelLoadPlan;
use crate::runtime::model::replica::{model_info_for_plan, LoadedReplica, ReplicaLoadRole};
use crate::runtime::model::{select_managed_server_device_ids, PackRoute};
use crate::runtime::resources::{PackReplicaRequest, RuntimeResources};
use crate::DynError;
use kapsl_core::EngineKind;
use kapsl_hal::device::DeviceInfo;
use kapsl_hal::pool_backend::PoolBackend;
use kapsl_pack_manifest::{AcceleratorProfile, ExecutionMode, PackManifest};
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
    let route = plan
        .pack
        .as_ref()
        .ok_or("this load is not served by a backend pack")?;
    let pack = route.pack();
    let name = route.pack_name();
    let model = &plan.loader.manifest.project_name;
    let mode = pack.execution_mode;

    if plan.use_pipeline_backend {
        return Err(format!(
            "model `{model}` asks for the multi-device pipeline executor, which backend pack \
             {name} does not provide"
        )
        .into());
    }
    if plan.isolate_process {
        match mode {
            ExecutionMode::Managed => log::info!(
                "Ignoring the process-isolation request of model {}: backend pack {name} \
                 already runs in a process of its own",
                plan.base_model_id
            ),
            ExecutionMode::Native => {
                return Err(format!(
                    "model `{model}` asks for process isolation, which is not available for a \
                     model on the in-process backend pack {name}"
                )
                .into());
            }
        }
    }
    // Such a pack allocates from the device pool, where a model is admitted
    // by its backend family, and a pack has none.
    if pack.capabilities.governed_device_allocator {
        return Err(format!(
            "backend pack {name} takes its device memory from the engine's device pool, which \
             a model on a backend pack cannot use"
        )
        .into());
    }
    let host = resources.pack_host(mode).ok_or_else(|| {
        format!(
            "backend pack {name} is a {} pack, and this engine runs no {} packs",
            mode.as_str(),
            mode.as_str()
        )
    })?;
    let placement = place_pack_replica(&plan, role, device_info, route)?;
    let installed = route.install()?;

    let backend = host.create_engine(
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
    // A pack that takes the runtime's device allocator draws from the device
    // pool under its own id; any other pack takes nothing from that pool.
    let prepared = PreparedBackend::from(backend);
    let prepared = if takes_device_pool(route.pack()) {
        prepared.with_pack_pool(PoolBackend::named(&route.pack().backend))
    } else {
        prepared.without_device_pool()
    };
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
    .with_queue_overflow_policy(plan.queue_overflow_policy);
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

/// The most replicas of one model `pack` runs (`limits.replicas` in its
/// manifest). `None` when the pack sets no limit.
pub(super) fn pack_replica_limit(pack: &PackManifest) -> Option<u32> {
    pack.limits
        .and_then(|limits| limits.replicas)
        .map(NonZeroU32::get)
}

/// Choose the devices of one replica from what its pack is built for.
///
/// A pack built for the CPU runs on the CPU whatever the package prefers. A
/// pack built for an accelerator gets CUDA devices from the package's
/// placement: one per rank for a managed pack, which runs its own ranks, and
/// one for a native pack. Replicas take the devices in turn.
/// Whether `pack` draws its device memory from the runtime's device pool: a
/// native pack on an accelerator that takes the runtime's device allocator.
/// A managed pack runs in its own process and never does.
pub(super) fn takes_device_pool(pack: &PackManifest) -> bool {
    pack.execution_mode == ExecutionMode::Native
        && pack.accelerator_profile != AcceleratorProfile::Cpu
        && pack.capabilities.governed_device_allocator
}

fn place_pack_replica(
    plan: &ModelLoadPlan,
    role: ReplicaLoadRole,
    device_info: &DeviceInfo,
    route: &PackRoute,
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
    let device_ids = select_managed_server_device_ids(&selection.devices, ranks, plan.replica_id)?;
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
