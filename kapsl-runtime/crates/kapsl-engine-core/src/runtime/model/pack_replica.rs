//! Loading a replica that a backend pack serves.
//!
//! The plan names the pack ([`PackRoute`]) and where the replica runs. The
//! catalog makes the pack ready, the host of that placement spins the
//! replica up on it and gives the engine through which it is served, and from
//! there the load is the one every backend gets: the engine's memory plan is
//! admitted, the model is loaded, and the engine goes behind a scheduler.
//! Nothing here names a backend.

use crate::runtime::config::select_mesh_devices;
use crate::runtime::memory::{ElasticKvPolicy, KvLiveResize, MemoryDomain};
use crate::runtime::model::backend::{
    load_runtime_backend, monitor_runtime_backend, PoolUse, PreparedBackend,
};
use crate::runtime::model::load_plan::{concurrent_runs, ModelLoadPlan};
use crate::runtime::model::replica::{model_info_for_plan, LoadedReplica, ReplicaLoadRole};
use crate::runtime::model::{select_replica_device_ids, PackRoute, PackSettings};
use crate::runtime::resources::{PackHost, PackReplicaRequest, Placement, RuntimeResources};
use crate::DynError;
use kapsl_core::loader::Manifest;
use kapsl_core::model_contract::effective_task;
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
    // A replica that process isolation without `strict` placed in a process
    // runs inside the engine when no process can be started for it.
    let mut runs_in = plan.runs_in();
    let host = match pack_host_in(&resources, runs_in, &name) {
        Err(error) if plan.isolation_may_drop => {
            drop_isolation(&plan, &error);
            runs_in = Placement::Native;
            pack_host_in(&resources, runs_in, &name)?
        }
        found => found?,
    };
    let placement = place_pack_replica(&plan, role, device_info, route, plan.replica_id)?;
    let installed = route.install()?;
    let request = || PackReplicaRequest {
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
    };
    let backend = match host.spin_up(&resources, request()) {
        Err(error) if plan.isolation_may_drop && runs_in != Placement::Native => {
            drop_isolation(&plan, &error);
            runs_in = Placement::Native;
            pack_host_in(&resources, runs_in, &name)?.spin_up(&resources, request())?
        }
        spun_up => spun_up?,
    };
    let live_resize = placement.device_ids.first().and_then(|device_id| {
        resources
            .memory()
            .engine_kv_resize(route.kv.live_resize, &pack.backend, *device_id)
    });
    let elastic_memory =
        elastic_device_memory(pack, &plan.loader.manifest, &route.settings, live_resize).is_some();
    let in_process = runs_in == Placement::Native;
    if elastic_memory && !in_process && route.kv.live_resize.on().is_some() {
        log::warn!(
            "metadata.serving.kv.live_resize is set for model `{model}`, but its backend runs {}, \
             where backend pack {name} takes no device memory from the engine; ignored",
            runs_in.described()
        );
    }
    let mut prepared = PreparedBackend::from(backend).with_pack_pool(
        PoolBackend::named(&route.pack().backend),
        // A backend out of the engine process takes nothing from the pool
        // of this process, whatever its pack does inside it.
        // Neither does one whose device memory is elastic.
        if in_process && !elastic_memory {
            pack_pool_use(pack, live_resize.is_some())
        } else {
            PoolUse::Never
        },
    );
    if in_process && elastic_memory {
        prepared = prepared.with_elastic_memory();
    }
    let backend = load_runtime_backend(
        prepared,
        &plan.model_file_path,
        &placement.domains,
        &resources,
        plan.base_model_id,
        plan.replica_id,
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

/// The host of this engine that runs replicas in `runs_in`.
fn pack_host_in(
    resources: &RuntimeResources,
    runs_in: Placement,
    name: &str,
) -> Result<Arc<dyn PackHost>, String> {
    resources.pack_host_in(runs_in).ok_or_else(|| {
        format!(
            "backend pack {name} cannot run {} here: this engine has no host for that placement",
            runs_in.described()
        )
    })
}

/// Say that a replica placed in a process of its own by process isolation
/// without `strict` runs inside the engine instead, because of `error`.
fn drop_isolation(plan: &ModelLoadPlan, error: &str) {
    log::warn!(
        "Model {} replica {} asked for process isolation, but no process could be started for \
         it; it runs inside the engine (ISOLATION GUARANTEE DROPPED): {error}",
        plan.base_model_id,
        plan.replica_id
    );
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

/// Device memory of a model's backend that grows and shrinks while the model
/// runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElasticDeviceMemory {
    /// The most runs the backend has at once.
    pub max_runs: usize,
    pub policy: ElasticKvPolicy,
    /// Whether the package turned it on (`metadata.serving.kv.live_resize`),
    /// and not the engine's default for the device. For messages only.
    /// [`elastic_device_memory`] leaves it `false`: it does not know.
    pub declared_by_package: bool,
}

/// Whether the device memory of the model of `manifest` on `pack` can be
/// elastic as a whole.
///
/// It takes a pack that gets its device memory from the runtime's device
/// allocator and whose memory is that of its runs. These stay on the device
/// pool:
/// - TensorRT, where a refused allocation does not end only its run;
/// - a model that generates text, or a pack with KV in the engine's care:
///   KV outlives a run, and is resized by other means.
pub(crate) fn device_memory_can_be_elastic(pack: &PackManifest, manifest: &Manifest) -> bool {
    takes_device_pool(pack)
        && pack.accelerator_profile == AcceleratorProfile::Cuda
        && !pack.capabilities.kv_participation
        && effective_task(manifest) != "generate"
}

/// How the device memory of the model of `manifest` on `pack` is resized, or
/// `None` when it has a fixed size. `live_resize` is what
/// [`MemoryAuthority::engine_kv_resize`] says for the model's device; of its
/// settings only `shrink_idle` counts here.
///
/// [`MemoryAuthority::engine_kv_resize`]: crate::runtime::memory::MemoryAuthority::engine_kv_resize
pub fn elastic_device_memory(
    pack: &PackManifest,
    manifest: &Manifest,
    settings: &PackSettings,
    live_resize: Option<KvLiveResize>,
) -> Option<ElasticDeviceMemory> {
    let live_resize = live_resize?;
    device_memory_can_be_elastic(pack, manifest).then(|| ElasticDeviceMemory {
        max_runs: concurrent_runs(pack, settings).map_or(usize::MAX, |runs| {
            usize::try_from(runs).unwrap_or(usize::MAX)
        }),
        policy: ElasticKvPolicy {
            shrink_idle: live_resize.shrink_idle,
        },
        declared_by_package: false,
    })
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
