use super::device_budget::DeviceBudgetLedger;
use super::gpu_pool::{GpuDevicePool, GpuRegionLease};
use super::gpu_regions::{GpuRegionOwnerUsage, GpuRegionSource, GpuRegionUsage};
use crate::runtime::config::env_flag;
use crate::runtime::env::{
    GPU_DEVICE_POOL_DISABLED_ENV, GPU_DEVICE_POOL_UNPOOLED_RESERVE_BYTES_ENV,
};
use crate::runtime::memory::device_limits::effective_ceiling_bytes;
use crate::runtime::memory::gpu_regions::GpuRegionSnapshot;
#[cfg(test)]
use crate::runtime::memory::MemoryAllocationClass;
use crate::runtime::memory::{MemoryClaim, MemoryDomain, MemoryOwner};
use cudarc::driver::{CudaContext, CudaStream};
use kapsl_hal::cuda_ordinal::CudaMatch;
use kapsl_hal::device::DeviceInfo;
use kapsl_hal::gpu_arena::{PoolBackend, PoolOwner};
use kapsl_hal::gpu_arena_region::GpuArenaRegion;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::sync::Mutex as AsyncMutex;

mod admission;
mod admit;
mod bootstrap;
mod config;
mod cuda;
mod lease;
mod pool_owner;
mod pools;
mod quota;
mod release;

pub(crate) use admission::*;
pub use bootstrap::*;
pub use cuda::*;
pub(crate) use lease::*;
pub(crate) use quota::pack_quota_is_set;

// These three hold nothing used outside `memory::device`. Their re-exports
// let the files of this directory reach each other's items.
use config::*;
use pool_owner::*;
use quota::*;

/// The three groups device-pool owners fall into. A group has its quota
/// settings and its metric label. They stand until the pool is labelled by
/// the backend pack that serves a model.
pub const ONNX_POOL_BACKEND: PoolBackend = PoolBackend::from_static("onnx");
pub const GGUF_POOL_BACKEND: PoolBackend = PoolBackend::from_static("gguf");
pub const NATIVE_POOL_BACKEND: PoolBackend = PoolBackend::from_static("native");

const RELEASE_RETRY_INTERVAL: Duration = Duration::from_millis(25);
const RELEASE_RETRY_ATTEMPTS: usize = 400;

struct DeviceAuthority {
    cuda: Arc<CudaStream>,
    regions: Arc<GpuDevicePool>,
    load_lock: Arc<AsyncMutex<()>>,
    pool_init_lock: Mutex<()>,
    pool_mode: DevicePoolMode,
    unpooled_reserve_bytes: Option<usize>,
    auto_driver_reserve_bytes: usize,
    implicit_auto_attempted: AtomicBool,
    /// Whether the device can hold elastic KV pools, once it was tried.
    holds_elastic_kv: OnceLock<bool>,
}

impl DeviceAuthority {
    /// Whether a model gets an elastic KV pool of its own on this device
    /// when its package does not say. Not where the operator set the device
    /// pool up: that pool was sized for the models that draw from it.
    fn elastic_kv_by_default(&self) -> bool {
        elastic_kv_by_default(self.pool_mode, || {
            *self
                .holds_elastic_kv
                .get_or_init(|| match super::elastic_kv::try_device(&self.regions) {
                    Ok(()) => true,
                    Err(reason) => {
                        log::info!(
                            "[device-memory] models on this device take their KV from a pool of a fixed size, because it cannot hold elastic ones: {reason}"
                        );
                        false
                    }
                })
        })
    }
}

/// See [`DeviceAuthority::elastic_kv_by_default`]. `device_can` is asked only
/// when its answer matters.
fn elastic_kv_by_default(pool_mode: DevicePoolMode, device_can: impl FnOnce() -> bool) -> bool {
    matches!(pool_mode, DevicePoolMode::Auto { explicit: false }) && device_can()
}

impl GpuRegionSource for GpuArenaRegion {
    fn region_usage(&self) -> Option<GpuRegionUsage> {
        Some(arena_region_usage(self.snapshot()))
    }
}

fn arena_region_usage(snapshot: kapsl_hal::gpu_arena::GpuDevicePoolSnapshot) -> GpuRegionUsage {
    GpuRegionUsage {
        committed_bytes: snapshot.capacity_bytes,
        mapped_bytes: snapshot.capacity_bytes,
        virtual_reserved_bytes: 0,
        logical_allocated_bytes: Some(snapshot.allocated_bytes),
        reusable_bytes: Some(snapshot.free_bytes),
        largest_free_range_bytes: Some(snapshot.largest_free_range_bytes),
        owners: snapshot
            .owners
            .into_iter()
            .map(|entry| GpuRegionOwnerUsage {
                owner: entry
                    .owner
                    .model_id()
                    .zip(entry.owner.replica_id())
                    .map(|(model, replica)| MemoryOwner::new(model, replica)),
                backend: entry.owner.backend().name(),
                class: memory_class(entry.owner.class()),
                logical_bytes: entry.usage_bytes,
            })
            .collect(),
    }
}

#[derive(Debug)]
struct ExternalReservation {
    allocation_id: String,
    memory_owner: MemoryOwner,
    owns_charge: bool,
}

struct ManagedDevicePool {
    region: GpuRegionLease,
}

impl std::ops::Deref for ManagedDevicePool {
    type Target = GpuArenaRegion;

    fn deref(&self) -> &Self::Target {
        self.region
            .arena()
            .expect("managed arena remains registered")
    }
}

/// Runtime memory authority for each CUDA device.
///
/// Backends receive cloned elastic-pool handles where available, while this
/// manager retains the global device budget and accounts allocations that
/// cannot yet live in that pool (notably llama.cpp weights and compute scratch).
pub(crate) struct DeviceMemoryManager {
    devices: HashMap<usize, DeviceAuthority>,
    pools: Mutex<HashMap<usize, Arc<ManagedDevicePool>>>,
    budget: Mutex<DeviceBudgetLedger>,
    admission_refs: Mutex<HashMap<(usize, PoolOwner), usize>>,
    next_fallback_allocation: AtomicU64,
    metrics: Mutex<Option<kapsl_monitor::metrics::KapslMetrics>>,
    /// Driver-reported per-process footprint per device, sampled right after
    /// the CUDA context was created and before any pool or model.
    runtime_overhead: HashMap<usize, usize>,
}

impl DeviceMemoryManager {
    /// Create one authority for every CUDA device. Fixed and model-aware
    /// automatic pools are built before any model session is constructed.
    /// Backend registrations are acquired separately by their consumers;
    /// external-memory accounting remains active when
    /// no physical pool is materialized.
    pub(crate) fn from_env_with_plan(
        device_info: &DeviceInfo,
        bootstrap: &DeviceMemoryBootstrapPlan,
    ) -> Result<Option<Arc<Self>>, String> {
        let mut devices = HashMap::new();
        let mut runtime_overhead = HashMap::new();
        let mut budget = DeviceBudgetLedger::default();
        let pooling_disabled = env_flag(GPU_DEVICE_POOL_DISABLED_ENV);
        if pooling_disabled {
            log::info!(
                "[device-memory] physical CUDA pooling disabled for this process by {} (admission accounting remains enabled)",
                GPU_DEVICE_POOL_DISABLED_ENV
            );
        }
        // Startup installs the map before models are planned (so a request for a
        // hidden device is denied at admission); build it here only if it is absent.
        let cuda_map =
            kapsl_hal::cuda_ordinal::installed().or_else(|| install_cuda_ordinal_map(device_info));
        for device in &device_info.devices {
            if !device.backend.to_string().eq_ignore_ascii_case("cuda") {
                continue;
            }
            // The inventory id (NVML) is the key for budgets, pools and leases; the
            // CUDA runtime numbers the same GPU differently, so open it by the
            // ordinal the PCI-bus-id mapping gives. A device this process cannot see
            // or cannot match is left unmanaged, never opened under another GPU's
            // number.
            let ordinal = match cuda_map.as_ref().map(|map| map.status(device.id)) {
                Some(Some(CudaMatch::Visible { ordinal })) => *ordinal,
                Some(Some(CudaMatch::Hidden)) => {
                    log::info!(
                        "[device-memory] CUDA device {} is not visible to this process; not managed",
                        device.id
                    );
                    continue;
                }
                Some(Some(CudaMatch::Unmatched(reason))) => {
                    log::warn!(
                        "[device-memory] CUDA device {} could not be matched to a CUDA ordinal ({reason}); not managed",
                        device.id
                    );
                    continue;
                }
                _ => device.id,
            };
            let physical_bytes = (device.memory_mb as usize).saturating_mul(1024 * 1024);
            // Read the device before and after the context exists so a host
            // that hides this PID from NVML still gets a runtime row.
            let (cuda, overhead) = super::runtime_overhead::probe_runtime_overhead(
                device.id,
                device.pci_bus_id.as_deref(),
                || {
                    // The device's handle is the default stream of its
                    // context, as kapsl-hal's pools take it.
                    CudaContext::new(ordinal)
                        .map(|context| context.default_stream())
                        .map_err(|error| {
                            format!(
                                "failed to open CUDA device {} (ordinal {ordinal}): {error}",
                                device.id
                            )
                        })
                },
                |cuda| super::runtime_overhead::sample_process_gpu_bytes(cuda),
            )?;
            if let Err(error) = super::runtime_overhead::verify_cuda_identity(
                device.id,
                device.pci_bus_id.as_deref(),
                super::runtime_overhead::cuda_pci_bus_id(&cuda).as_deref(),
            ) {
                // Defensive: the mapping should make this impossible.
                log::error!("[device-memory] {error}; not managed");
                continue;
            }
            // The context now exists but no pool or model does: whatever the
            // driver attributes to this process here is the runtime's own
            // overhead, independent of every lease taken later.
            match overhead {
                Ok(overhead) => {
                    log::info!("[device-memory] {}", overhead.log_line(device.id));
                    runtime_overhead.insert(device.id, overhead.bytes);
                }
                Err(reason) => log::warn!(
                    "[device-memory] CUDA device {}: per-process overhead unavailable ({reason}); no runtime row",
                    device.id
                ),
            }
            let pool_mode = resolve_device_pool_mode(device.id, pooling_disabled)?;
            let unpooled_reserve_bytes = if matches!(pool_mode, DevicePoolMode::Auto { .. }) {
                configured_nonnegative_bytes(GPU_DEVICE_POOL_UNPOOLED_RESERVE_BYTES_ENV, device.id)?
            } else {
                None
            };
            let (safe_budget, auto_driver_reserve_bytes) =
                if matches!(pool_mode, DevicePoolMode::Auto { .. }) {
                    auto_safe_budget(device.id, physical_bytes, &cuda)?
                } else {
                    (effective_ceiling_bytes(device.id, physical_bytes, 0), 0)
                };
            budget.insert_device(device.id, safe_budget, 0)?;
            log::info!(
                "[device-memory] CUDA device {}: runtime authority enabled, safe_budget={} bytes pool_mode={:?}",
                device.id,
                safe_budget,
                pool_mode,
            );
            devices.insert(
                device.id,
                DeviceAuthority {
                    regions: GpuDevicePool::new(cuda.clone(), device.id),
                    cuda,
                    load_lock: Arc::new(AsyncMutex::new(())),
                    pool_init_lock: Mutex::new(()),
                    pool_mode,
                    unpooled_reserve_bytes,
                    auto_driver_reserve_bytes,
                    implicit_auto_attempted: AtomicBool::new(false),
                    holds_elastic_kv: OnceLock::new(),
                },
            );
        }

        if devices.is_empty() {
            return Ok(None);
        }
        let manager = Arc::new(Self {
            devices,
            pools: Mutex::new(HashMap::new()),
            budget: Mutex::new(budget),
            admission_refs: Mutex::new(HashMap::new()),
            next_fallback_allocation: AtomicU64::new(1),
            metrics: Mutex::new(None),
            runtime_overhead,
        });
        manager.materialize_configured_pools(bootstrap)?;
        if manager.pools.lock().unwrap().is_empty() {
            log::info!(
                "[device-memory] no physical GPU pool materialized; external-memory accounting remains enabled"
            );
        }
        Ok(Some(manager))
    }

    pub(crate) fn attach_metrics(&self, metrics: kapsl_monitor::metrics::KapslMetrics) {
        *self.metrics.lock().unwrap() = Some(metrics);
        let snapshots: Vec<_> = {
            let budget = self.budget.lock().unwrap();
            self.devices
                .keys()
                .filter_map(|&device_id| {
                    budget
                        .snapshot(device_id)
                        .map(|snapshot| (device_id, snapshot))
                })
                .collect()
        };
        for (device_id, snapshot) in snapshots {
            self.publish_metrics(device_id, snapshot);
        }
        self.refresh_pool_metrics();
    }

    /// Refresh inference-time allocator metrics immediately before a
    /// Prometheus scrape. Budget metrics are event-driven, but backend and KV
    /// suballocations can change on every inference, so they must be sampled
    /// from the live pool instead of waiting for another model lifecycle event.
    pub(crate) fn refresh_pool_metrics(&self) {
        let metrics = self.metrics.lock().unwrap().clone();
        let Some(metrics) = metrics else {
            return;
        };
        let pools: Vec<_> = self
            .pools
            .lock()
            .unwrap()
            .iter()
            .map(|(&device_id, pool)| (device_id, pool.snapshot()))
            .collect();
        for (device_id, snapshot) in pools {
            metrics.set_gpu_device_pool_metrics(
                &device_id.to_string(),
                &pool_snapshot_metrics(snapshot),
            );
        }
    }

    #[cfg(feature = "gpu-device-pool")]
    pub(crate) fn pool(&self, device_id: usize) -> Option<Arc<GpuArenaRegion>> {
        self.pools
            .lock()
            .unwrap()
            .get(&device_id)
            .map(|pool| pool.region.arena().expect("managed arena is live").clone())
    }

    pub(crate) fn has_pool(&self, device_id: usize) -> bool {
        self.pools.lock().unwrap().contains_key(&device_id)
    }

    /// Bytes the device ledger would still grant a new allocation on one
    /// device: its budget minus the whole pool backing (idle part included) and
    /// every external charge. `None` for a device the ledger does not manage.
    pub(crate) fn ledger_available_bytes(&self, device_id: usize) -> Option<usize> {
        self.budget
            .lock()
            .unwrap()
            .snapshot(device_id)
            .map(|snapshot| snapshot.available_bytes())
    }

    /// Physical CUDA backing reserved up front by the central pool. Raw
    /// process VRAM includes this whole allocation even while its suballocator
    /// is empty, so the authority subtracts it before adding exact pool usage.
    pub(crate) fn pool_capacity_bytes(&self, device_id: usize) -> usize {
        self.pools
            .lock()
            .unwrap()
            .get(&device_id)
            .map(|pool| pool.capacity_bytes())
            .unwrap_or(0)
    }

    /// CUDA context retained by the authority for allocations that must live
    /// outside the process-wide suballocator (for example exportable CUDA IPC
    /// regions). Callers still reserve those bytes through `MemoryAuthority`.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn cuda_device(&self, device_id: usize) -> Result<Arc<CudaStream>, String> {
        self.devices
            .get(&device_id)
            .map(|authority| Arc::clone(&authority.cuda))
            .ok_or_else(|| format!("CUDA device {device_id} is not managed by this runtime"))
    }

    /// Per-process overhead measured once after CUDA init, by device id.
    pub(crate) fn runtime_overhead(&self) -> Vec<(usize, usize)> {
        self.runtime_overhead
            .iter()
            .map(|(&device_id, &bytes)| (device_id, bytes))
            .collect()
    }

    pub(crate) fn domain_budgets(&self) -> Vec<(usize, usize)> {
        let budget = self.budget.lock().unwrap();
        self.devices
            .keys()
            .filter_map(|&device_id| {
                budget
                    .snapshot(device_id)
                    .map(|snapshot| (device_id, snapshot.budget_bytes))
            })
            .collect()
    }

    /// See [`DeviceAuthority::elastic_kv_by_default`].
    pub(crate) fn elastic_kv_by_default(&self, device_id: usize) -> bool {
        self.devices
            .get(&device_id)
            .is_some_and(DeviceAuthority::elastic_kv_by_default)
    }

    pub(crate) fn device_pool(&self, device_id: usize) -> Option<Arc<GpuDevicePool>> {
        self.devices
            .get(&device_id)
            .map(|authority| authority.regions.clone())
    }

    pub(crate) fn region_snapshots(&self) -> Vec<GpuRegionSnapshot> {
        let mut snapshots: Vec<_> = self
            .devices
            .values()
            .flat_map(|authority| authority.regions.snapshots())
            .collect();
        snapshots.sort_by_key(|region| (region.device_id, region.id));
        snapshots
    }

    pub(crate) fn observed_pool_claims(&self) -> Vec<MemoryClaim> {
        let pools: Vec<_> = self
            .pools
            .lock()
            .unwrap()
            .iter()
            .map(|(&device_id, pool)| (device_id, pool.snapshot()))
            .collect();
        let mut claims = Vec::new();
        for (device_id, snapshot) in pools {
            for owner in snapshot.owners {
                let (Some(model_id), Some(replica_id)) =
                    (owner.owner.model_id(), owner.owner.replica_id())
                else {
                    continue;
                };
                if owner.usage_bytes == 0 {
                    continue;
                }
                claims.push(MemoryClaim::runtime(
                    MemoryDomain::Cuda { device_id },
                    MemoryOwner::new(model_id, replica_id),
                    memory_class(owner.owner.class()),
                    owner.usage_bytes,
                ));
            }
        }
        claims
    }

    /// Remaining physical/quota capacity for an already-admitted pool
    /// workload. `None` is expected while model-load admission is establishing
    /// the workload for the first time.
    pub(crate) fn runtime_allocatable(&self, claim: &MemoryClaim) -> Result<Option<usize>, String> {
        let MemoryDomain::Cuda { device_id } = claim.domain else {
            return Err(format!(
                "device memory manager cannot inspect a {} claim",
                claim.domain
            ));
        };
        let pool = self.pools.lock().unwrap().get(&device_id).cloned();
        let Some(pool) = pool else {
            // Pooling disabled (`KAPSL_GPU_DEVICE_POOL_DISABLED`, as every isolated worker
            // runs): the device keeps its ledger but has no workload quota to bound a request
            // by, so a running model's request is bounded by the authority's own rows alone.
            // Only a device this manager does not account at all is an error.
            if self.budget.lock().unwrap().snapshot(device_id).is_some() {
                return Ok(None);
            }
            return Err(format!(
                "runtime-managed CUDA claim for {} targets device {} without a physical pool",
                claim.owner, device_id
            ));
        };
        let snapshot = pool.snapshot();
        let representative = snapshot
            .owners
            .iter()
            .find(|owner| {
                owner.owner.model_id() == Some(claim.owner.model_id)
                    && owner.owner.replica_id() == Some(claim.owner.replica_id)
                    && owner.admitted
            })
            .map(|owner| owner.owner);
        let Some(representative) = representative else {
            return Ok(None);
        };
        Ok(Some(pool.max_allocatable(
            representative.with_class(pool_class(claim.class)),
            1,
            1,
        )))
    }
}

/// Ledger-only stand-ins for a CUDA device, so the lease's reconcile paths can be
/// exercised without a GPU: `admit_transient`, `reconcile_external` and the
/// lease's release only ever touch the device budget ledger.
#[cfg(test)]
impl DeviceMemoryManager {
    pub(crate) fn for_ledger_tests(device_id: usize, budget: usize, pooled: usize) -> Arc<Self> {
        let mut ledger = DeviceBudgetLedger::default();
        ledger.insert_device(device_id, budget, pooled).unwrap();
        Arc::new(Self {
            devices: HashMap::new(),
            pools: Mutex::new(HashMap::new()),
            budget: Mutex::new(ledger),
            admission_refs: Mutex::new(HashMap::new()),
            next_fallback_allocation: AtomicU64::new(0),
            metrics: Mutex::new(None),
            runtime_overhead: HashMap::new(),
        })
    }

    pub(crate) fn reserve_for_tests(
        &self,
        device_id: usize,
        allocation_id: &str,
        bytes: usize,
        owner: MemoryOwner,
        class: MemoryAllocationClass,
    ) -> Result<(), String> {
        self.budget
            .lock()
            .unwrap()
            .reserve_external(device_id, allocation_id, bytes, owner, class)
            .map(|_| ())
    }

    pub(crate) fn reconcile_for_tests(
        &self,
        device_id: usize,
        allocation_id: &str,
        bytes: usize,
    ) -> Result<(), String> {
        self.reconcile_external(device_id, allocation_id, bytes)
    }

    pub(crate) fn ledger_used_for_tests(&self, device_id: usize) -> usize {
        self.budget
            .lock()
            .unwrap()
            .snapshot(device_id)
            .map_or(0, |snapshot| snapshot.used_bytes())
    }
}

#[cfg(test)]
impl DeviceMemoryLease {
    /// A lease that owns the ledger charges of `allocation_ids` (already
    /// reserved in the manager's ledger).
    pub(crate) fn for_ledger_tests(
        manager: &Arc<DeviceMemoryManager>,
        device_id: usize,
        owner: MemoryOwner,
        allocation_ids: &[&str],
    ) -> Self {
        Self {
            manager: Arc::clone(manager),
            device_id,
            memory_owner: owner,
            // Ledger charges only: never admitted to a device pool.
            pool_owner: None,
            reservations: allocation_ids
                .iter()
                .map(|id| ExternalReservation {
                    allocation_id: (*id).to_string(),
                    memory_owner: owner,
                    owns_charge: true,
                })
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests;
