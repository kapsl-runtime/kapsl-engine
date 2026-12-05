use super::device_budget::{
    choose_auto_pool_capacity, AutoPoolSizingDecision, AutoPoolSizingInput, DeviceBudgetLedger,
};
use super::gpu_pool::{GpuDevicePool, GpuRegionLease};
use super::gpu_regions::{GpuRegionOwnerUsage, GpuRegionSource, GpuRegionUsage};
use crate::app::config::constants::{
    CUDA_DEVICE_MEMORY_LIMIT_ENV, GPU_DEVICE_POOL_BYTES_ENV, GPU_DEVICE_POOL_DISABLED_ENV,
    GPU_DEVICE_POOL_MODE_ENV, GPU_DEVICE_POOL_UNPOOLED_RESERVE_BYTES_ENV,
    GPU_GGUF_GUARANTEED_BYTES_ENV, GPU_GGUF_MAX_BYTES_ENV, GPU_NATIVE_GUARANTEED_BYTES_ENV,
    GPU_NATIVE_MAX_BYTES_ENV, GPU_ONNX_GUARANTEED_BYTES_ENV, GPU_ONNX_MAX_BYTES_ENV,
    KAPSL_GPU_MEMORY_LIMIT_MB_ENV,
};
use crate::runtime::config::optional_env_var;
use crate::runtime::memory::device_limits::{effective_ceiling_bytes, parse_cuda_memory_limit};
use crate::runtime::memory::gpu_regions::GpuRegionSnapshot;
use crate::runtime::memory::pool_clients::{PoolClientCleanup, PoolClientLease, PoolClients};
use crate::runtime::memory::{
    classify_external_allocation, DevicePoolError, MemoryAllocationClass, MemoryClaim,
    MemoryClaimSource, MemoryDomain, MemoryOwner,
};
use crate::runtime::serving::env_flag;
use cudarc::driver::{result as cuda_result, CudaDevice};
use kapsl_core::EngineKind;
use kapsl_engine_api::{ExternalDeviceMemory, ExternalDeviceMemoryReport};
use kapsl_hal::device::DeviceInfo;
use kapsl_hal::gpu_arena::{PoolAllocationClass, PoolBackend, PoolOwner};
use kapsl_hal::gpu_arena_region::GpuArenaRegion;
use kapsl_llm::cuda_ordinal::CudaMatch;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

const RELEASE_RETRY_INTERVAL: Duration = Duration::from_millis(25);
const RELEASE_RETRY_ATTEMPTS: usize = 400;

struct DeviceAuthority {
    cuda: Arc<CudaDevice>,
    regions: Arc<GpuDevicePool>,
    load_lock: Arc<AsyncMutex<()>>,
    pool_init_lock: Mutex<()>,
    pool_mode: DevicePoolMode,
    unpooled_reserve_bytes: Option<usize>,
    auto_driver_reserve_bytes: usize,
    implicit_auto_attempted: AtomicBool,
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
                backend: match entry.owner.backend() {
                    PoolBackend::Onnx => "onnx",
                    PoolBackend::Gguf => "gguf",
                    PoolBackend::Native => "native",
                },
                class: memory_class(entry.owner.class()),
                logical_bytes: entry.usage_bytes,
            })
            .collect(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DevicePoolMode {
    Off,
    Fixed(usize),
    Auto { explicit: bool },
}

#[derive(Debug, Clone, Default)]
struct DeviceBootstrapDemand {
    wants_pool: bool,
    has_isolated_worker: bool,
    external_allocations: HashMap<String, usize>,
    pooled_allocations: HashMap<String, usize>,
}

impl DeviceBootstrapDemand {
    fn planned_external_bytes(&self) -> usize {
        self.external_allocations
            .values()
            .copied()
            .fold(0usize, usize::saturating_add)
    }

    fn minimum_pool_bytes(&self) -> usize {
        self.pooled_allocations
            .values()
            .copied()
            .fold(0usize, usize::saturating_add)
    }

    /// Whether automatic mode the operator did not request explicitly
    /// provisions a pool: some model's route allocates from it, and no
    /// isolated worker on the device would compete with a parent backing.
    fn wants_implicit_pool(&self) -> bool {
        self.wants_pool && !self.has_isolated_worker
    }
}

/// Why a dynamic load that needs a bigger pool than the one already admitted is refused. The harness
/// (`claude/gpu-verify/lib/gv.py`, check e on the pool opt-in path) parses exactly this text.
pub(crate) fn pool_floor_refusal(
    device_id: usize,
    current_capacity: usize,
    required_capacity: usize,
    cause: &str,
) -> String {
    format!(
        "automatic CUDA pool on device {device_id} is {current_capacity} bytes but the dynamic load requires at least {required_capacity} bytes; {cause} and cannot be rematerialized"
    )
}

fn auto_pool_requires_rematerialization(
    current_capacity_bytes: usize,
    required_capacity_bytes: usize,
) -> bool {
    required_capacity_bytes > current_capacity_bytes
}

/// What the pool and the ledger could offer a dynamic load that the pool
/// cannot hold. Message only: it does not change when a load is refused. It
/// follows the harness-parsed `pool_floor_refusal` text, never replaces it.
#[derive(Debug, Clone, Copy)]
struct PoolRefusal {
    capacity_bytes: usize,
    free_bytes: usize,
    budget_bytes: Option<usize>,
    available_bytes: Option<usize>,
}

impl PoolRefusal {
    fn refuse(&self, device_id: usize, required_bytes: usize, cause: &str) -> String {
        let ledger = match (self.budget_bytes, self.available_bytes) {
            (Some(budget), Some(available)) => format!(
                "; the device ledger budget is {budget} bytes with {available} bytes available"
            ),
            _ => String::new(),
        };
        format!(
            "{} (the pool has {} of {} bytes free; this model plans {} pooled bytes, weights plus workspace{ledger})",
            pool_floor_refusal(device_id, self.capacity_bytes, required_bytes, cause),
            self.free_bytes,
            self.capacity_bytes,
            required_bytes,
        )
    }
}

/// Host-only demand summary built before a physical CUDA backing allocation is
/// chosen. Allocation IDs let duplicate immutable GGUF weights be counted once.
#[derive(Debug, Clone, Default)]
pub(crate) struct DeviceMemoryBootstrapPlan {
    devices: HashMap<usize, DeviceBootstrapDemand>,
}

impl DeviceMemoryBootstrapPlan {
    pub(crate) fn mark_pool_consumer(&mut self, device_id: usize) {
        self.devices.entry(device_id).or_default().wants_pool = true;
    }

    pub(crate) fn mark_isolated_worker(&mut self, device_id: usize) {
        self.devices
            .entry(device_id)
            .or_default()
            .has_isolated_worker = true;
    }

    pub(crate) fn add_external_allocation(
        &mut self,
        device_id: usize,
        allocation_id: impl Into<String>,
        bytes: usize,
    ) {
        let allocations = &mut self
            .devices
            .entry(device_id)
            .or_default()
            .external_allocations;
        allocations
            .entry(allocation_id.into())
            .and_modify(|current| *current = (*current).max(bytes))
            .or_insert(bytes);
    }

    pub(crate) fn add_pooled_allocation(
        &mut self,
        device_id: usize,
        allocation_id: impl Into<String>,
        bytes: usize,
    ) {
        let allocations = &mut self
            .devices
            .entry(device_id)
            .or_default()
            .pooled_allocations;
        allocations
            .entry(allocation_id.into())
            .and_modify(|current| *current = (*current).max(bytes))
            .or_insert(bytes);
    }

    fn demand(&self, device_id: usize) -> DeviceBootstrapDemand {
        self.devices.get(&device_id).cloned().unwrap_or_default()
    }

    /// `(minimum pooled, planned external)` bytes on a device whose demand
    /// makes automatic mode provision a pool; `None` when it would not.
    #[cfg(test)]
    pub(crate) fn implicit_pool_demand(&self, device_id: usize) -> Option<(usize, usize)> {
        let demand = self.demand(device_id);
        demand
            .wants_implicit_pool()
            .then(|| (demand.minimum_pool_bytes(), demand.planned_external_bytes()))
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
    clients: Arc<PoolClients>,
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

/// Whether a failed `cuInit` is the driver saying that this process sees no
/// device. With every GPU hidden (`CUDA_VISIBLE_DEVICES=""`, or a value that
/// matches nothing) `cuInit` does not succeed with a device count of zero: it
/// fails with `CUDA_ERROR_NO_DEVICE`. That is an answer to the question, not a
/// failure to ask it.
fn init_error_means_no_visible_device(code: cudarc::driver::sys::CUresult) -> bool {
    code == cudarc::driver::sys::CUresult::CUDA_ERROR_NO_DEVICE
}

/// Read the PCI bus id the CUDA driver reports for each visible ordinal. Empty
/// when the driver reports that this process sees no device.
fn enumerate_cuda_pci_ids() -> Result<Vec<Option<String>>, String> {
    use cudarc::driver::{result, sys};
    if let Err(error) = result::init() {
        if init_error_means_no_visible_device(error.0) {
            return Ok(Vec::new());
        }
        return Err(format!("CUDA init failed: {error}"));
    }
    let count =
        result::device::get_count().map_err(|error| format!("CUDA device count: {error}"))?;
    (0..count)
        .map(|ordinal| {
            let handle = result::device::get(ordinal)
                .map_err(|error| format!("CUDA device {ordinal}: {error}"))?;
            let mut buffer = [0 as std::os::raw::c_char; 32];
            // SAFETY: the buffer outlives the call and its length is passed.
            let status = unsafe {
                sys::lib().cuDeviceGetPCIBusId(
                    buffer.as_mut_ptr(),
                    buffer.len() as std::os::raw::c_int,
                    handle,
                )
            };
            if status != sys::CUresult::CUDA_SUCCESS {
                return Ok(None);
            }
            // SAFETY: the driver NUL-terminates the id within the buffer.
            Ok(Some(
                unsafe { std::ffi::CStr::from_ptr(buffer.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
            ))
        })
        .collect()
}

/// Join the inventory's CUDA devices to the CUDA runtime's visible ordinals by
/// PCI bus id, install the result for every library call that converts between
/// the two, and log the full mapping. `None` when there are no CUDA devices or
/// the runtime cannot be enumerated (then the historical id == ordinal behavior
/// applies and a failure to open a device is reported as before).
pub(crate) fn install_cuda_ordinal_map(
    device_info: &DeviceInfo,
) -> Option<std::sync::Arc<kapsl_llm::cuda_ordinal::CudaOrdinalMap>> {
    let engine: Vec<_> = device_info
        .devices
        .iter()
        .filter(|device| device.backend.to_string().eq_ignore_ascii_case("cuda"))
        .map(|device| kapsl_llm::cuda_ordinal::EngineCudaDevice {
            id: device.id,
            pci_bus_id: device.pci_bus_id.clone(),
        })
        .collect();
    if engine.is_empty() {
        return None;
    }
    // This module only builds with `gpu-device-pool`, so the CUDA runtime is
    // always enumerable here. An empty enumeration is a real answer (for example
    // `CUDA_VISIBLE_DEVICES=""`, which the driver reports as a failed `cuInit`)
    // and marks every engine device hidden; any other failure installs no map
    // rather than a map that would hide every device.
    let ordinal_pci = match enumerate_cuda_pci_ids() {
        Ok(ids) => ids,
        Err(error) => {
            log::warn!("[device-memory] cannot enumerate CUDA devices ({error}); assuming inventory id == CUDA ordinal");
            return None;
        }
    };
    let map = kapsl_llm::cuda_ordinal::install(kapsl_llm::cuda_ordinal::CudaOrdinalMap::build(
        &engine,
        &ordinal_pci,
    ));
    log::info!(
        "[device-memory] CUDA_VISIBLE_DEVICES={:?} CUDA_DEVICE_ORDER={:?}",
        std::env::var("CUDA_VISIBLE_DEVICES").ok(),
        std::env::var("CUDA_DEVICE_ORDER").ok()
    );
    for line in map.describe() {
        log::info!("[device-memory] {line}");
    }
    Some(map)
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
            kapsl_llm::cuda_ordinal::installed().or_else(|| install_cuda_ordinal_map(device_info));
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
                    CudaDevice::new(ordinal).map_err(|error| {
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

    fn materialize_configured_pools(
        &self,
        bootstrap: &DeviceMemoryBootstrapPlan,
    ) -> Result<(), String> {
        for (&device_id, authority) in &self.devices {
            let demand = bootstrap.demand(device_id);
            if matches!(
                authority.pool_mode,
                DevicePoolMode::Auto { explicit: false }
            ) && demand.has_isolated_worker
            {
                // A parent-owned backing allocation would compete with the
                // child before it can load weights. Keep the existing worker
                // isolation contract: only an explicit operator pool policy
                // may override this conservative suppression.
                authority
                    .implicit_auto_attempted
                    .store(true, Ordering::Release);
                log::info!(
                    "[device-memory] implicit parent CUDA pool suppressed on device {} because an isolated model worker targets that device",
                    device_id
                );
            }
        }

        // Validate every deterministic sizing decision before allocating the
        // first device pool. Physical allocation failures can still happen
        // later if live free VRAM changes, but a bad configuration cannot leave
        // startup partially allocated across devices.
        for (&device_id, authority) in &self.devices {
            let demand = bootstrap.demand(device_id);
            match authority.pool_mode {
                DevicePoolMode::Fixed(capacity) => {
                    self.validate_fixed_pool(device_id, capacity, &demand)?;
                }
                DevicePoolMode::Auto { explicit } if explicit || demand.wants_implicit_pool() => {
                    let (_, decision) = self.auto_pool_sizing_decision(device_id, &demand)?;
                    if explicit && decision.capacity_bytes.is_none() {
                        return Err(format!(
                            "automatic CUDA pool sizing failed on device {device_id}: {}",
                            decision
                                .reason
                                .unwrap_or_else(|| "no viable capacity".to_string())
                        ));
                    }
                }
                DevicePoolMode::Off | DevicePoolMode::Auto { .. } => {}
            }
        }

        for (&device_id, authority) in &self.devices {
            let demand = bootstrap.demand(device_id);
            match authority.pool_mode {
                DevicePoolMode::Off => {}
                DevicePoolMode::Fixed(capacity) => {
                    self.materialize_pool(device_id, capacity, false)?;
                }
                DevicePoolMode::Auto { explicit } if explicit || demand.wants_implicit_pool() => {
                    self.materialize_auto_pool(device_id, &demand, explicit)?;
                }
                DevicePoolMode::Auto { .. } => {}
            }
        }
        Ok(())
    }

    fn validate_fixed_pool(
        &self,
        device_id: usize,
        capacity: usize,
        demand: &DeviceBootstrapDemand,
    ) -> Result<(), String> {
        let planned = demand.planned_external_bytes();
        let minimum_pool = demand.minimum_pool_bytes();
        let safe_budget = self
            .budget
            .lock()
            .unwrap()
            .snapshot(device_id)
            .map(|snapshot| snapshot.budget_bytes)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        if capacity.saturating_add(planned) > safe_budget {
            return Err(format!(
                "fixed CUDA pool on device {device_id} ({capacity} bytes) plus planned external weights ({planned} bytes) exceeds the {safe_budget}-byte safe budget"
            ));
        }
        if capacity < minimum_pool {
            return Err(format!(
                "fixed CUDA pool on device {device_id} ({capacity} bytes) is smaller than the {minimum_pool}-byte planned pooled model footprint"
            ));
        }
        Ok(())
    }

    /// Materialize a deferred implicit-auto pool before constructing the first
    /// backend/session targeting that device. Existing pools remain immutable.
    pub(crate) fn ensure_pools_for_plan(
        &self,
        bootstrap: &DeviceMemoryBootstrapPlan,
    ) -> Result<(), DevicePoolError> {
        for (&device_id, demand) in &bootstrap.devices {
            if !demand.wants_implicit_pool() {
                continue;
            }
            let Some(authority) = self.devices.get(&device_id) else {
                continue;
            };
            match authority.pool_mode {
                DevicePoolMode::Fixed(capacity) => {
                    self.validate_fixed_pool(device_id, capacity, demand)?;
                    if !self.has_pool(device_id) {
                        self.materialize_pool(device_id, capacity, false)?;
                    }
                }
                DevicePoolMode::Auto { explicit } => {
                    let current_capacity = self.pool_capacity_bytes(device_id);
                    if current_capacity == 0 {
                        self.materialize_auto_pool(device_id, demand, explicit)?;
                    } else if auto_pool_requires_rematerialization(
                        current_capacity,
                        demand.minimum_pool_bytes(),
                    ) {
                        self.grow_idle_auto_pool(device_id, demand, explicit)?;
                    }
                }
                DevicePoolMode::Off => {}
            }
        }
        Ok(())
    }

    fn materialize_auto_pool(
        &self,
        device_id: usize,
        demand: &DeviceBootstrapDemand,
        explicit: bool,
    ) -> Result<(), DevicePoolError> {
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        // Serialize the sizing decision as well as allocation/registration.
        // Concurrent first model starts must not size competing immutable
        // pools from different demand snapshots.
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        self.materialize_auto_pool_locked(device_id, demand, explicit)
    }

    /// Materialize an automatic pool while the caller holds this device's
    /// `pool_init_lock`.
    fn materialize_auto_pool_locked(
        &self,
        device_id: usize,
        demand: &DeviceBootstrapDemand,
        explicit: bool,
    ) -> Result<(), DevicePoolError> {
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        if self.has_pool(device_id) {
            return Ok(());
        }
        if !explicit
            && authority
                .implicit_auto_attempted
                .swap(true, Ordering::AcqRel)
        {
            // An implicit-auto decision is process-lifetime. In particular,
            // do not retry a declined aggregate startup decision later with a
            // smaller single-model view that omits its peers' weights.
            return Ok(());
        }
        let (safe_budget, decision) = self.auto_pool_sizing_decision(device_id, demand)?;
        let Some(capacity) = decision.capacity_bytes else {
            let reason = decision
                .reason
                .unwrap_or_else(|| "no viable capacity".to_string());
            if explicit {
                return Err(DevicePoolError::capacity_refused(format!(
                    "automatic CUDA pool sizing failed on device {device_id}: {reason}"
                )));
            }
            log::warn!(
                "[device-memory] automatic CUDA pool disabled on device {}: {} (safe_budget={} planned_external={} unpooled_reserve={})",
                device_id,
                reason,
                safe_budget,
                decision.planned_external_bytes,
                decision.unpooled_reserve_bytes,
            );
            return Ok(());
        };
        log::info!(
            "[device-memory] automatic CUDA pool sizing on device {}: safe_budget={} planned_external={} minimum_pooled={} unpooled_reserve={} pooled={} bytes",
            device_id,
            safe_budget,
            decision.planned_external_bytes,
            demand.minimum_pool_bytes(),
            decision.unpooled_reserve_bytes,
            capacity,
        );
        self.materialize_pool_locked(device_id, capacity, !explicit)
    }

    /// Replace an idle automatic pool when a later dynamic model load has a
    /// larger pooled-memory floor than the process-start demand. CUDA backing
    /// is immutable, so growth is safe only before any workload admission and
    /// while every byte in the existing pool is free.
    fn grow_idle_auto_pool(
        &self,
        device_id: usize,
        demand: &DeviceBootstrapDemand,
        explicit: bool,
    ) -> Result<(), DevicePoolError> {
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        let Some(pool) = self.pools.lock().unwrap().get(&device_id).cloned() else {
            return self.materialize_auto_pool_locked(device_id, demand, explicit);
        };
        let current_capacity = pool.capacity_bytes();
        let required_capacity = demand.minimum_pool_bytes();
        if !auto_pool_requires_rematerialization(current_capacity, required_capacity) {
            return Ok(());
        }
        let refusal = {
            let snapshot = self.budget.lock().unwrap().snapshot(device_id);
            PoolRefusal {
                capacity_bytes: current_capacity,
                free_bytes: pool.free_bytes(),
                budget_bytes: snapshot.map(|snapshot| snapshot.budget_bytes),
                available_bytes: snapshot.map(|snapshot| snapshot.available_bytes()),
            }
        };
        if self
            .admission_refs
            .lock()
            .unwrap()
            .keys()
            .any(|(candidate, _)| *candidate == device_id)
        {
            return Err(DevicePoolError::capacity_refused(refusal.refuse(
                device_id,
                required_capacity,
                "the pool has admitted workloads",
            )));
        }
        if pool.free_bytes() != current_capacity {
            return Err(DevicePoolError::capacity_refused(refusal.refuse(
                device_id,
                required_capacity,
                "the pool still has live allocations",
            )));
        }
        if !pool.clients.retire().map_err(|error| {
            format!("cannot rematerialize automatic CUDA pool on device {device_id}: {error}")
        })? {
            return Err(format!(
                "cannot rematerialize automatic CUDA pool on device {device_id}: backend clients are still live"
            )
            .into());
        }
        {
            let mut pools = self.pools.lock().unwrap();
            if Arc::strong_count(&pool) != 2 {
                return Err("arena still has a runtime observer; retry capacity change".into());
            }
            pools.remove(&device_id);
        }
        match authority.regions.retire_arena(&pool.region) {
            Ok(true) => {}
            result => {
                self.pools.lock().unwrap().insert(device_id, pool);
                return Err(result
                    .err()
                    .unwrap_or_else(|| "arena still has live region or compatibility leases".into())
                    .into());
            }
        }
        if let Some(metrics) = self.metrics.lock().unwrap().clone() {
            metrics.remove_gpu_device_pool_metrics(&device_id.to_string());
        }
        drop(pool);
        authority
            .implicit_auto_attempted
            .store(false, Ordering::Release);
        let snapshot = self.budget.lock().unwrap().set_pooled_bytes(device_id, 0)?;
        self.publish_metrics(device_id, snapshot);
        log::info!(
            "[device-memory] rematerializing idle automatic CUDA pool on device {}: previous={} required_at_least={} bytes",
            device_id,
            current_capacity,
            required_capacity,
        );
        self.materialize_auto_pool_locked(device_id, demand, explicit)
    }

    fn auto_pool_sizing_decision(
        &self,
        device_id: usize,
        demand: &DeviceBootstrapDemand,
    ) -> Result<(usize, AutoPoolSizingDecision), String> {
        let snapshot = self
            .budget
            .lock()
            .unwrap()
            .snapshot(device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        let already_charged = snapshot
            .planned_external_bytes
            .saturating_add(snapshot.external_bytes);
        let planned_external = already_charged.saturating_add(demand.planned_external_bytes());
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        // A no-model process may defer allocation for hours. Refresh physical
        // availability at the one-time materialization point, while adding
        // already-ledgered bytes back before applying the same accounting so
        // they are not subtracted twice.
        let current_free = self.free_device_bytes(device_id)?;
        let live_adjusted_budget = current_free
            .saturating_sub(authority.auto_driver_reserve_bytes)
            .saturating_add(already_charged);
        let sizing_budget = snapshot.budget_bytes.min(live_adjusted_budget);
        let decision = choose_auto_pool_capacity(AutoPoolSizingInput {
            safe_budget_bytes: sizing_budget,
            planned_external_bytes: planned_external,
            minimum_pool_bytes: demand.minimum_pool_bytes(),
            unpooled_reserve_bytes: authority.unpooled_reserve_bytes,
        });
        Ok((sizing_budget, decision))
    }

    fn materialize_pool(
        &self,
        device_id: usize,
        capacity: usize,
        allow_allocation_fallback: bool,
    ) -> Result<(), DevicePoolError> {
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        self.materialize_pool_locked(device_id, capacity, allow_allocation_fallback)
    }

    /// Materialize while the caller holds this device's `pool_init_lock`.
    fn materialize_pool_locked(
        &self,
        device_id: usize,
        capacity: usize,
        allow_allocation_fallback: bool,
    ) -> Result<(), DevicePoolError> {
        if self.has_pool(device_id) {
            return Ok(());
        }
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;

        let previous = self
            .budget
            .lock()
            .unwrap()
            .snapshot(device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        let charged = self
            .budget
            .lock()
            .unwrap()
            .set_pooled_bytes(device_id, capacity)
            .map_err(DevicePoolError::capacity_refused)?;
        let pool = match GpuArenaRegion::new(Arc::clone(&authority.cuda), capacity) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                let _ = self
                    .budget
                    .lock()
                    .unwrap()
                    .set_pooled_bytes(device_id, previous.pooled_bytes);
                if allow_allocation_fallback {
                    log::warn!(
                        "[device-memory] automatic {}-byte CUDA pool allocation failed on device {}; continuing without a runtime-owned pool: {}",
                        capacity,
                        device_id,
                        error
                    );
                    return Ok(());
                }
                return Err(DevicePoolError::capacity_refused(format!(
                    "failed to create {capacity}-byte device pool on CUDA device {device_id}: {error}"
                )));
            }
        };
        let region = match authority.regions.install_arena(pool) {
            Ok(region) => region,
            Err(error) => {
                // install_arena consumes and drops rejected backing before its
                // physical charge can be rolled back.
                self.budget
                    .lock()
                    .unwrap()
                    .set_pooled_bytes(device_id, previous.pooled_bytes)?;
                return Err(error.into());
            }
        };
        self.pools.lock().unwrap().insert(
            device_id,
            Arc::new(ManagedDevicePool {
                region,
                clients: Arc::new(PoolClients::default()),
            }),
        );
        self.publish_metrics(device_id, charged);
        Ok(())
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

    pub(crate) fn acquire_pool_client(
        self: &Arc<Self>,
        device_id: usize,
        client: &'static str,
        register: impl FnOnce(&Arc<GpuArenaRegion>) -> Result<PoolClientCleanup, String>,
    ) -> Result<Option<PoolClientLease>, String> {
        let Some(authority) = self.devices.get(&device_id) else {
            return Ok(None);
        };
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        let Some(pool) = self.pools.lock().unwrap().get(&device_id).cloned() else {
            return Ok(None);
        };
        let manager = Arc::downgrade(self);
        pool.clients
            .acquire(client, || register(pool.region.arena()?))
            .map(|lease| {
                Some(lease.on_release(move || {
                    if let Some(manager) = manager.upgrade() {
                        manager.try_reclaim_pool(device_id);
                    }
                }))
            })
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
    pub(crate) fn cuda_device(&self, device_id: usize) -> Result<Arc<CudaDevice>, String> {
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

    /// Admit one request-lifetime CUDA claim without taking the model-load
    /// sampling lock. Backend-managed rows receive a unique ledger ID;
    /// runtime-managed rows are bounded by their pool workload quota.
    pub(crate) fn admit_transient(
        self: &Arc<Self>,
        claim: &MemoryClaim,
    ) -> Result<Option<DeviceMemoryTransientLease>, String> {
        let MemoryDomain::Cuda { device_id } = claim.domain else {
            return Err(format!(
                "device memory manager cannot admit a {} claim",
                claim.domain
            ));
        };
        if claim.bytes == 0 {
            return Ok(None);
        }
        if matches!(claim.source, MemoryClaimSource::Runtime { .. }) {
            if !self.has_pool(device_id) && self.runtime_allocatable(claim)?.is_none() {
                // An accounted device with no pool: nothing here to bound or charge.
                return Ok(None);
            }
            let allocatable = self.runtime_allocatable(claim)?.ok_or_else(|| {
                format!(
                    "runtime-managed CUDA claim for {} targets device {} without an admitted pool workload",
                    claim.owner, device_id
                )
            })?;
            if claim.bytes > allocatable {
                return Err(format!(
                    "CUDA memory admission rejected for {} class={}: requested={} allocatable={} device={} bytes",
                    claim.owner, claim.class, claim.bytes, allocatable, device_id
                ));
            }
            return Ok(None);
        }

        let reported_id = match &claim.source {
            MemoryClaimSource::External { allocation_id } => allocation_id.as_str(),
            MemoryClaimSource::Runtime { .. } => unreachable!("handled above"),
        };
        let allocation_id = format!(
            "request:{}:{}:{}:{}:{}",
            claim.owner.model_id,
            claim.owner.replica_id,
            device_id,
            self.next_fallback_allocation
                .fetch_add(1, Ordering::Relaxed),
            reported_id
        );
        let snapshot = {
            let mut budget = self.budget.lock().unwrap();
            let (snapshot, owns_charge) = budget.reserve_external(
                device_id,
                &allocation_id,
                claim.bytes,
                claim.owner,
                claim.class,
            )?;
            debug_assert!(owns_charge, "request allocation IDs are unique");
            snapshot
        };
        self.publish_metrics(device_id, snapshot);
        Ok(Some(DeviceMemoryTransientLease {
            manager: Arc::clone(self),
            device_id,
            reservation: ExternalReservation {
                allocation_id,
                memory_owner: claim.owner,
                owns_charge: true,
            },
            class: claim.class,
            bytes: claim.bytes,
        }))
    }

    /// Reserve this workload's planned external weight bytes and protect its
    /// configured elastic-pool guarantee during model load. Loads are
    /// serialized per device so the before/after CUDA samples can be attributed
    /// to one backend. The returned guard rolls both reservations back if load
    /// fails before `commit` is called.
    pub(crate) async fn begin_admission(
        self: &Arc<Self>,
        device_id: usize,
        memory_owner: MemoryOwner,
        kind: EngineKind,
        planned_report: &ExternalDeviceMemoryReport,
    ) -> Result<Option<DeviceMemoryAdmission>, String> {
        let Some(authority) = self.devices.get(&device_id) else {
            return Ok(None);
        };
        let load_guard = Arc::clone(&authority.load_lock).lock_owned().await;
        let pool_owner = pool_owner_for(kind, memory_owner);
        let mut planned_allocations: Vec<_> = planned_report
            .allocations
            .iter()
            .filter(|allocation| allocation.device_id == device_id)
            .cloned()
            .collect();
        if planned_allocations.is_empty() {
            planned_allocations.push(ExternalDeviceMemory {
                allocation_id: format!(
                    "runtime-fallback:{device_id}:{}",
                    self.next_fallback_allocation
                        .fetch_add(1, Ordering::Relaxed)
                ),
                device_id,
                bytes: 0,
            });
        }
        let mut reservations = Vec::with_capacity(planned_allocations.len());
        let snapshot = {
            let mut budget = self.budget.lock().unwrap();
            let mut current = budget.snapshot(device_id).ok_or_else(|| {
                format!("CUDA device {device_id} has no runtime memory authority")
            })?;
            for allocation in &planned_allocations {
                match budget.reserve_external(
                    device_id,
                    &allocation.allocation_id,
                    allocation.bytes,
                    memory_owner,
                    classify_external_allocation(&allocation.allocation_id),
                ) {
                    Ok((snapshot, owns_charge)) => {
                        current = snapshot;
                        reservations.push(ExternalReservation {
                            allocation_id: allocation.allocation_id.clone(),
                            memory_owner,
                            owns_charge,
                        });
                    }
                    Err(error) => {
                        for reservation in &reservations {
                            budget.release_external(
                                device_id,
                                &reservation.allocation_id,
                                reservation.memory_owner,
                            );
                        }
                        return Err(error);
                    }
                }
            }
            current
        };
        self.publish_metrics(device_id, snapshot);
        if let Err(error) = self.admit_pool(device_id, pool_owner) {
            self.release_external_reservations(device_id, &reservations);
            return Err(error);
        }
        let free_before_load = match self.free_device_bytes(device_id) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.release_external_reservations(device_id, &reservations);
                self.release_pool_one(device_id, pool_owner);
                return Err(error);
            }
        };
        let planned_external_bytes = planned_allocations
            .iter()
            .map(|allocation| allocation.bytes)
            .sum::<usize>();
        log::info!(
            "[device-memory] admitted {} ({:?}) on CUDA device {}: planned_external={} global_used={} global_available={} bytes",
            memory_owner,
            pool_owner,
            device_id,
            planned_external_bytes,
            snapshot.used_bytes(),
            snapshot.available_bytes()
        );
        Ok(Some(DeviceMemoryAdmission {
            manager: Arc::clone(self),
            device_id,
            memory_owner,
            pool_owner,
            reservations,
            free_before_load,
            ledger_used_before_load: snapshot.used_bytes(),
            _load_guard: Some(load_guard),
            reconciled: false,
            committed: false,
        }))
    }

    /// Reserve the target model's full external footprint while a hot-swap
    /// uploads it alongside the active model. The temporary allocation IDs
    /// intentionally differ from the backend's stable weight IDs: during
    /// activation both copies are live, so shared-allocation de-duplication
    /// must not hide the peak.
    pub(crate) async fn begin_swap_admission(
        self: &Arc<Self>,
        device_id: usize,
        memory_owner: MemoryOwner,
        planned_report: &ExternalDeviceMemoryReport,
    ) -> Result<Option<DeviceMemorySwapAdmission>, String> {
        let Some(authority) = self.devices.get(&device_id) else {
            return Ok(None);
        };
        let planned_allocations: Vec<_> = planned_report
            .allocations
            .iter()
            .filter(|allocation| allocation.device_id == device_id)
            .collect();
        if planned_allocations.is_empty() {
            return Ok(None);
        }

        let load_guard = Arc::clone(&authority.load_lock).lock_owned().await;
        let swap_id = self
            .next_fallback_allocation
            .fetch_add(1, Ordering::Relaxed);
        let mut reservations = Vec::with_capacity(planned_allocations.len());
        let snapshot = {
            let mut budget = self.budget.lock().unwrap();
            let mut current = budget.snapshot(device_id).ok_or_else(|| {
                format!("CUDA device {device_id} has no runtime memory authority")
            })?;
            for (index, allocation) in planned_allocations.iter().enumerate() {
                let allocation_id = format!(
                    "runtime-swap-peak:{}:{}:{device_id}:{swap_id}:{index}",
                    memory_owner.model_id, memory_owner.replica_id
                );
                match budget.reserve_external(
                    device_id,
                    &allocation_id,
                    allocation.bytes,
                    memory_owner,
                    classify_external_allocation(&allocation.allocation_id),
                ) {
                    Ok((snapshot, owns_charge)) => {
                        debug_assert!(owns_charge);
                        current = snapshot;
                        reservations.push(ExternalReservation {
                            allocation_id,
                            memory_owner,
                            owns_charge,
                        });
                    }
                    Err(error) => {
                        for reservation in &reservations {
                            budget.release_external(
                                device_id,
                                &reservation.allocation_id,
                                reservation.memory_owner,
                            );
                        }
                        return Err(format!(
                            "hot-swap memory admission for {memory_owner} failed: {error}"
                        ));
                    }
                }
            }
            current
        };
        self.publish_metrics(device_id, snapshot);
        log::info!(
            "[device-memory] admitted hot-swap peak for {} on CUDA device {}: target_external={} global_used={} global_available={} bytes",
            memory_owner,
            device_id,
            planned_allocations
                .iter()
                .map(|allocation| allocation.bytes)
                .sum::<usize>(),
            snapshot.used_bytes(),
            snapshot.available_bytes()
        );
        Ok(Some(DeviceMemorySwapAdmission {
            manager: Arc::clone(self),
            device_id,
            reservations,
            _load_guard: load_guard,
        }))
    }

    fn admit_pool(&self, device_id: usize, owner: PoolOwner) -> Result<(), String> {
        let Some(authority) = self.devices.get(&device_id) else {
            return Ok(());
        };
        // Admission must retain the same backing that it protects. Serialize
        // pool lookup and owner admission with retirement and replacement.
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        let Some(pool) = self.pools.lock().unwrap().get(&device_id).cloned() else {
            return Ok(());
        };
        let (guaranteed, max) = configured_quota(&pool, owner, device_id)?;
        let key = (device_id, owner);
        let mut refs = self.admission_refs.lock().unwrap();
        let count = refs.entry(key).or_default();
        if *count == 0 {
            pool.set_owner_quota(owner, guaranteed, max)
                .map_err(|error| format!("device-pool quota for {owner:?}: {error}"))?;
            pool.set_owner_admitted(owner, true)
                .map_err(|error| format!("device-pool admission for {owner:?}: {error}"))?;
        }
        *count += 1;
        log::info!(
            "[device-memory] elastic quota for {:?} on CUDA device {}: guaranteed={} max={} currently_allocatable={} bytes",
            owner,
            device_id,
            guaranteed,
            max,
            pool.max_allocatable(owner, 1, 1)
        );
        Ok(())
    }

    fn free_device_bytes(&self, device_id: usize) -> Result<usize, String> {
        let authority = self
            .devices
            .get(&device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        authority
            .cuda
            .bind_to_thread()
            .map_err(|error| format!("failed to bind CUDA device {device_id}: {error}"))?;
        cuda_result::mem_get_info()
            .map(|(free, _total)| free)
            .map_err(|error| format!("failed to query CUDA device {device_id} memory: {error}"))
    }

    fn reconcile_external(
        &self,
        device_id: usize,
        allocation_id: &str,
        actual_bytes: usize,
    ) -> Result<(), String> {
        let result =
            self.budget
                .lock()
                .unwrap()
                .reconcile_external(device_id, allocation_id, actual_bytes);
        let snapshot = self
            .budget
            .lock()
            .unwrap()
            .snapshot(device_id)
            .ok_or_else(|| format!("CUDA device {device_id} has no runtime memory authority"))?;
        self.publish_metrics(device_id, snapshot);
        log::info!(
            "[device-memory] CUDA device {} backend allocation `{}`: actual_external={} global_used={} global_available={} bytes",
            device_id,
            allocation_id,
            actual_bytes,
            snapshot.used_bytes(),
            snapshot.available_bytes()
        );
        result.map(|_| ())
    }

    fn release_external_reservations(
        &self,
        device_id: usize,
        reservations: &[ExternalReservation],
    ) {
        let snapshot = {
            let mut budget = self.budget.lock().unwrap();
            for reservation in reservations {
                budget.release_external(
                    device_id,
                    &reservation.allocation_id,
                    reservation.memory_owner,
                );
            }
            budget.snapshot(device_id)
        };
        if let Some(snapshot) = snapshot {
            self.publish_metrics(device_id, snapshot);
        }
    }

    fn release_one(
        self: &Arc<Self>,
        device_id: usize,
        owner: PoolOwner,
        reservations: &[ExternalReservation],
    ) {
        self.release_external_reservations(device_id, reservations);
        self.release_pool_one(device_id, owner);
    }

    fn publish_metrics(
        &self,
        device_id: usize,
        snapshot: super::device_budget::DeviceBudgetSnapshot,
    ) {
        let metrics = self.metrics.lock().unwrap().clone();
        let Some(metrics) = metrics else {
            return;
        };
        let device = device_id.to_string();
        let labels = &[device.as_str()];
        let to_i64 = |bytes: usize| i64::try_from(bytes).unwrap_or(i64::MAX);
        metrics
            .device_memory_budget_bytes
            .with_label_values(labels)
            .set(to_i64(snapshot.budget_bytes));
        metrics
            .device_memory_pooled_bytes
            .with_label_values(labels)
            .set(to_i64(snapshot.pooled_bytes));
        metrics
            .device_memory_planned_external_bytes
            .with_label_values(labels)
            .set(to_i64(snapshot.planned_external_bytes));
        metrics
            .device_memory_external_bytes
            .with_label_values(labels)
            .set(to_i64(snapshot.external_bytes));
        metrics
            .device_memory_available_bytes
            .with_label_values(labels)
            .set(to_i64(snapshot.available_bytes()));
    }

    fn release_pool_one(self: &Arc<Self>, device_id: usize, owner: PoolOwner) {
        let key = (device_id, owner);
        let should_unadmit = {
            let mut refs = self.admission_refs.lock().unwrap();
            let Some(count) = refs.get_mut(&key) else {
                return;
            };
            *count = count.saturating_sub(1);
            *count == 0
        };
        if !should_unadmit {
            return;
        }

        if self.try_finish_release(device_id, owner) {
            return;
        }

        let usage = self
            .pools
            .lock()
            .unwrap()
            .get(&device_id)
            .map(|pool| pool.workload_usage_bytes(owner))
            .unwrap_or(0);
        log::info!(
            "[device-memory] deferring {:?} admission release on CUDA device {} until {} live bytes are freed",
            owner,
            device_id,
            usage
        );
        let manager = Arc::clone(self);
        std::thread::spawn(move || {
            for _ in 0..RELEASE_RETRY_ATTEMPTS {
                std::thread::sleep(RELEASE_RETRY_INTERVAL);
                if manager.try_finish_release(device_id, owner) {
                    return;
                }
            }
            let usage = manager
                .pools
                .lock()
                .unwrap()
                .get(&device_id)
                .map(|pool| pool.workload_usage_bytes(owner))
                .unwrap_or(0);
            log::warn!(
                "[device-memory] timed out releasing {:?} admission on CUDA device {}; {} bytes remain live",
                owner,
                device_id,
                usage
            );
        });
    }

    /// Complete a pending release once backend teardown has returned every
    /// allocation. The admission-ref lock serializes this with re-admission of
    /// the same model ID, preventing a delayed cleanup from unprotecting a
    /// newly started workload.
    fn try_finish_release(&self, device_id: usize, owner: PoolOwner) -> bool {
        let key = (device_id, owner);
        let mut refs = self.admission_refs.lock().unwrap();
        if refs.get(&key).copied().unwrap_or(0) != 0 {
            return true;
        }
        let Some(pool) = self.pools.lock().unwrap().get(&device_id).cloned() else {
            refs.remove(&key);
            return true;
        };
        if pool.workload_usage_bytes(owner) != 0 {
            return false;
        }
        match pool.set_owner_admitted(owner, false) {
            Ok(()) => {
                refs.remove(&key);
                log::info!(
                    "[device-memory] released {:?} admission on CUDA device {}",
                    owner,
                    device_id
                );
                drop(refs);
                drop(pool);
                self.try_reclaim_pool(device_id);
                true
            }
            Err(error) => {
                log::warn!(
                    "[device-memory] failed to release {:?} admission on CUDA device {}: {}",
                    owner,
                    device_id,
                    error
                );
                false
            }
        }
    }

    /// Drop an idle backing allocation after the final admitted consumer has
    /// torn down. Backend clients must retire their registrations before the
    /// backing allocation and its accounting can be released.
    fn try_reclaim_pool(&self, device_id: usize) {
        let Some(authority) = self.devices.get(&device_id) else {
            return;
        };
        let _init_guard = authority.pool_init_lock.lock().unwrap();
        if self
            .admission_refs
            .lock()
            .unwrap()
            .keys()
            .any(|(candidate, _)| *candidate == device_id)
        {
            return;
        }
        let Some(pool) = self.pools.lock().unwrap().get(&device_id).cloned() else {
            return;
        };
        if pool.free_bytes() != pool.capacity_bytes() {
            return;
        }
        match pool.clients.retire() {
            Ok(true) => {}
            Ok(false) => return,
            Err(error) => {
                log::warn!(
                    "[device-memory] cannot reclaim idle CUDA pool on device {}: {}",
                    device_id,
                    error
                );
                return;
            }
        }
        {
            let mut pools = self.pools.lock().unwrap();
            if Arc::strong_count(&pool) != 2 {
                return;
            }
            pools.remove(&device_id);
        }
        if !matches!(authority.regions.retire_arena(&pool.region), Ok(true)) {
            self.pools.lock().unwrap().insert(device_id, pool);
            return;
        }
        // Physical Drop and trimming complete before the authority charge is removed.
        drop(pool);
        if let Some(metrics) = self.metrics.lock().unwrap().clone() {
            metrics.remove_gpu_device_pool_metrics(&device_id.to_string());
        }
        authority
            .implicit_auto_attempted
            .store(false, Ordering::Release);
        let snapshot = self.budget.lock().unwrap().set_pooled_bytes(device_id, 0);
        if let Ok(snapshot) = snapshot {
            self.publish_metrics(device_id, snapshot);
        }
        log::info!(
            "[device-memory] reclaimed idle CUDA pool backing on device {}",
            device_id
        );
    }
}

#[must_use = "commit the admission after model load succeeds"]
pub(crate) struct DeviceMemoryAdmission {
    manager: Arc<DeviceMemoryManager>,
    device_id: usize,
    memory_owner: MemoryOwner,
    pool_owner: PoolOwner,
    reservations: Vec<ExternalReservation>,
    free_before_load: usize,
    ledger_used_before_load: usize,
    _load_guard: Option<OwnedMutexGuard<()>>,
    reconciled: bool,
    committed: bool,
}

impl DeviceMemoryAdmission {
    /// Sample the backend's actual external footprint, reconcile the planned
    /// reservation, and retain the resulting charge in this guard. Multi-device
    /// loads reconcile every guard before committing any of them, so one device
    /// rejecting the load rolls the whole set back.
    pub(crate) fn reconcile(
        &mut self,
        actual_report: &ExternalDeviceMemoryReport,
    ) -> Result<(), String> {
        let free_after_load = self.manager.free_device_bytes(self.device_id)?;
        let observed_external_bytes = self.free_before_load.saturating_sub(free_after_load);
        // A supervised backend can ask Kapsl to provision runtime-owned memory
        // while it is loading. Managed vLLM does exactly that when its
        // connector registers and Kapsl allocates the isolated CUDA IPC KV
        // pool. Those bytes are already charged by MemoryAuthority, but they
        // also appear in the device-wide before/after free-memory sample. Keep
        // the sample useful for unreported backend overhead without charging
        // newly-authorized runtime allocations a second time.
        let ledger_used_after_load = self
            .manager
            .budget
            .lock()
            .unwrap()
            .snapshot(self.device_id)
            .ok_or_else(|| {
                format!(
                    "CUDA device {} has no runtime memory authority",
                    self.device_id
                )
            })?
            .used_bytes();
        let newly_authorized_bytes =
            ledger_used_after_load.saturating_sub(self.ledger_used_before_load);
        let mut actual_by_id = HashMap::<String, usize>::new();
        for allocation in actual_report
            .allocations
            .iter()
            .filter(|allocation| allocation.device_id == self.device_id)
        {
            let bytes = actual_by_id
                .entry(allocation.allocation_id.clone())
                .or_default();
            *bytes = bytes.saturating_add(allocation.bytes);
        }
        let mut newly_charged_reported_bytes = 0usize;

        // Decide per planned reservation how this report applies (see
        // `reservation_outcome`). The classes of reported allocations that match
        // no reservation tell us which unreported reservations were renamed or
        // migrated rather than omitted.
        let planned_ids: std::collections::HashSet<&str> = self
            .reservations
            .iter()
            .map(|reservation| reservation.allocation_id.as_str())
            .collect();
        let unmatched_report_classes: Vec<MemoryAllocationClass> = actual_by_id
            .keys()
            .filter(|id| !planned_ids.contains(id.as_str()))
            .map(|id| classify_external_allocation(id))
            .collect();
        let report_has_device_allocations = !actual_by_id.is_empty();
        // Bytes of reservations kept despite not being reported. They stay
        // charged until unload and come out of the residual below, since the
        // load-time free-memory sample already contains them.
        let mut retained_unreported_bytes = 0usize;
        for reservation in &self.reservations {
            let reported = actual_by_id.remove(&reservation.allocation_id);
            if !reservation.owns_charge {
                continue;
            }
            let outcome = reservation_outcome(
                reported,
                report_has_device_allocations,
                unmatched_report_classes
                    .contains(&classify_external_allocation(&reservation.allocation_id)),
            );
            let reconcile_to = match outcome {
                ReservationOutcome::Reconcile(bytes) => Some(bytes),
                ReservationOutcome::Release => Some(0),
                ReservationOutcome::Retain => None,
            };
            match reconcile_to {
                Some(actual_bytes) => {
                    newly_charged_reported_bytes =
                        newly_charged_reported_bytes.saturating_add(actual_bytes);
                    self.manager.reconcile_external(
                        self.device_id,
                        &reservation.allocation_id,
                        actual_bytes,
                    )?;
                }
                None => {
                    let retained = self
                        .manager
                        .budget
                        .lock()
                        .unwrap()
                        .external_bytes(self.device_id, &reservation.allocation_id);
                    retained_unreported_bytes = retained_unreported_bytes.saturating_add(retained);
                }
            }
        }
        for (allocation_id, actual_bytes) in actual_by_id {
            let (_, owns_charge) = self.manager.budget.lock().unwrap().reserve_external(
                self.device_id,
                &allocation_id,
                0,
                self.memory_owner,
                classify_external_allocation(&allocation_id),
            )?;
            self.reservations.push(ExternalReservation {
                allocation_id: allocation_id.clone(),
                memory_owner: self.memory_owner,
                owns_charge,
            });
            if owns_charge {
                newly_charged_reported_bytes =
                    newly_charged_reported_bytes.saturating_add(actual_bytes);
                self.manager
                    .reconcile_external(self.device_id, &allocation_id, actual_bytes)?;
            }
        }

        let residual_bytes = untracked_observed_bytes(
            observed_external_bytes,
            newly_charged_reported_bytes.saturating_add(retained_unreported_bytes),
            newly_authorized_bytes,
        );
        if newly_authorized_bytes > 0 {
            log::info!(
                "[device-memory] CUDA device {} load sample excluded {} bytes newly authorized elsewhere by the runtime",
                self.device_id,
                newly_authorized_bytes,
            );
        }
        if residual_bytes > 0 {
            let allocation_id = format!(
                "runtime-observed:{}:{}",
                self.device_id,
                self.manager
                    .next_fallback_allocation
                    .fetch_add(1, Ordering::Relaxed)
            );
            let (_, owns_charge) = self.manager.budget.lock().unwrap().reserve_external(
                self.device_id,
                &allocation_id,
                0,
                self.memory_owner,
                MemoryAllocationClass::ExternallyOwned,
            )?;
            debug_assert!(owns_charge);
            self.reservations.push(ExternalReservation {
                allocation_id: allocation_id.clone(),
                memory_owner: self.memory_owner,
                owns_charge,
            });
            self.manager
                .reconcile_external(self.device_id, &allocation_id, residual_bytes)?;
        }
        self.reconciled = true;
        Ok(())
    }

    pub(crate) fn commit(mut self) -> DeviceMemoryLease {
        assert!(
            self.reconciled,
            "device memory admission must be reconciled before commit"
        );
        self.committed = true;
        self._load_guard.take();
        DeviceMemoryLease {
            manager: Arc::clone(&self.manager),
            device_id: self.device_id,
            memory_owner: self.memory_owner,
            pool_owner: self.pool_owner,
            reservations: std::mem::take(&mut self.reservations),
        }
    }
}

/// How a load-time backend report applies to one planned reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReservationOutcome {
    /// The backend reported this allocation: charge exactly the reported bytes.
    Reconcile(usize),
    /// Not reported, but the backend reported nothing on this device, or
    /// reported the same class under a different id (renamed or migrated):
    /// release it. The measured residual is then attributed separately.
    Release,
    /// Not reported while the rest of the report is partial: the backend simply
    /// omitted it (for example a transient workspace it cannot attribute), so
    /// the admitted bytes stay charged until unload.
    Retain,
}

fn reservation_outcome(
    reported: Option<usize>,
    report_has_device_allocations: bool,
    class_reported_under_another_id: bool,
) -> ReservationOutcome {
    match reported {
        Some(bytes) => ReservationOutcome::Reconcile(bytes),
        // An empty per-device report is the "no telemetry" signal (legacy and
        // shared-allocator ONNX wrappers): behave exactly as before.
        None if !report_has_device_allocations => ReservationOutcome::Release,
        None if class_reported_under_another_id => ReservationOutcome::Release,
        None => ReservationOutcome::Retain,
    }
}

fn untracked_observed_bytes(
    observed_bytes: usize,
    reported_bytes: usize,
    newly_authorized_bytes: usize,
) -> usize {
    observed_bytes.saturating_sub(reported_bytes.saturating_add(newly_authorized_bytes))
}

impl Drop for DeviceMemoryAdmission {
    fn drop(&mut self) {
        if !self.committed {
            self.manager
                .release_one(self.device_id, self.pool_owner, &self.reservations);
        }
    }
}

/// Short-lived reservation for the second set of weights that exists during
/// hot-swap activation. Dropping it releases both the peak charge and the
/// per-device load/swap serialization guard.
#[must_use = "hold the swap admission until backend activation finishes"]
pub(crate) struct DeviceMemorySwapAdmission {
    manager: Arc<DeviceMemoryManager>,
    device_id: usize,
    reservations: Vec<ExternalReservation>,
    _load_guard: OwnedMutexGuard<()>,
}

impl Drop for DeviceMemorySwapAdmission {
    fn drop(&mut self) {
        self.manager
            .release_external_reservations(self.device_id, &self.reservations);
    }
}

pub(crate) struct DeviceMemoryLease {
    manager: Arc<DeviceMemoryManager>,
    device_id: usize,
    memory_owner: MemoryOwner,
    pool_owner: PoolOwner,
    reservations: Vec<ExternalReservation>,
}

/// Request-lifetime reservation for CUDA memory allocated outside the pool.
pub(crate) struct DeviceMemoryTransientLease {
    manager: Arc<DeviceMemoryManager>,
    device_id: usize,
    reservation: ExternalReservation,
    class: MemoryAllocationClass,
    bytes: usize,
}

impl DeviceMemoryTransientLease {
    pub(crate) fn matches(&self, claim: &MemoryClaim) -> bool {
        self.device_id
            == match claim.domain {
                MemoryDomain::Cuda { device_id } => device_id,
                _ => return false,
            }
            && self.reservation.memory_owner == claim.owner
            && self.class == claim.class
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn resize(&mut self, target_bytes: usize) -> Result<(), String> {
        let manager = Arc::clone(&self.manager);
        manager.reconcile_external(
            self.device_id,
            &self.reservation.allocation_id,
            target_bytes,
        )?;
        self.bytes = target_bytes;
        Ok(())
    }
}

impl Drop for DeviceMemoryTransientLease {
    fn drop(&mut self) {
        self.manager
            .release_external_reservations(self.device_id, std::slice::from_ref(&self.reservation));
    }
}

impl DeviceMemoryLease {
    pub(crate) fn owner(&self) -> MemoryOwner {
        self.memory_owner
    }

    /// Whether the device ledger already carries this backend allocation as a
    /// charge owned by this lease. `reconcile_report` sets such a charge to the
    /// reported bytes (absolute), so a row made of these allocations must not
    /// be charged again when the authority's own row grows to match.
    pub(crate) fn charges_allocation(&self, allocation_id: &str) -> bool {
        self.reservations.iter().any(|reservation| {
            reservation.owns_charge && reservation.allocation_id == allocation_id
        })
    }

    pub(crate) fn reconcile_report(
        &mut self,
        report: &ExternalDeviceMemoryReport,
    ) -> Result<(), String> {
        let actual_by_id: HashMap<_, _> = report
            .allocations
            .iter()
            .filter(|allocation| allocation.device_id == self.device_id)
            .map(|allocation| (allocation.allocation_id.as_str(), allocation.bytes))
            .collect();
        for reservation in &self.reservations {
            if !reservation.owns_charge {
                continue;
            }
            if let Some(&actual_bytes) = actual_by_id.get(reservation.allocation_id.as_str()) {
                self.manager.reconcile_external(
                    self.device_id,
                    &reservation.allocation_id,
                    actual_bytes,
                )?;
            }
        }
        Ok(())
    }
}

impl Drop for DeviceMemoryLease {
    fn drop(&mut self) {
        self.manager
            .release_one(self.device_id, self.pool_owner, &self.reservations);
    }
}

fn pool_owner_for(kind: EngineKind, owner: MemoryOwner) -> PoolOwner {
    if kind.is_gguf() {
        PoolOwner::gguf(
            owner.model_id,
            owner.replica_id,
            PoolAllocationClass::PersistentWeights,
        )
    } else if kind == EngineKind::Native {
        PoolOwner::native(
            owner.model_id,
            owner.replica_id,
            PoolAllocationClass::PersistentWeights,
        )
    } else {
        PoolOwner::onnx(
            owner.model_id,
            owner.replica_id,
            PoolAllocationClass::PersistentWeights,
        )
    }
}

fn pool_class(class: MemoryAllocationClass) -> PoolAllocationClass {
    match class {
        MemoryAllocationClass::PersistentWeights | MemoryAllocationClass::ModelSession => {
            PoolAllocationClass::PersistentWeights
        }
        MemoryAllocationClass::KvCache => PoolAllocationClass::KvCache,
        MemoryAllocationClass::TransientWorkspace => PoolAllocationClass::TransientWorkspace,
        MemoryAllocationClass::BlockTable => PoolAllocationClass::BlockTable,
        MemoryAllocationClass::RequestTransient => PoolAllocationClass::RequestTransient,
        // Runtime overhead is attribution only and is never admitted through an
        // adapter; the closest pool class keeps the match total.
        MemoryAllocationClass::ExternallyOwned | MemoryAllocationClass::RuntimeOverhead => {
            PoolAllocationClass::ExternallyOwned
        }
    }
}

fn memory_class(class: PoolAllocationClass) -> MemoryAllocationClass {
    match class {
        PoolAllocationClass::PersistentWeights => MemoryAllocationClass::PersistentWeights,
        PoolAllocationClass::KvCache => MemoryAllocationClass::KvCache,
        PoolAllocationClass::TransientWorkspace => MemoryAllocationClass::TransientWorkspace,
        PoolAllocationClass::BlockTable => MemoryAllocationClass::BlockTable,
        PoolAllocationClass::RequestTransient => MemoryAllocationClass::RequestTransient,
        PoolAllocationClass::ExternallyOwned => MemoryAllocationClass::ExternallyOwned,
    }
}

fn pool_owner_metric_label(owner: PoolOwner) -> String {
    let backend = match owner.backend() {
        PoolBackend::Onnx => "onnx",
        PoolBackend::Gguf => "gguf",
        PoolBackend::Native => "native",
    };
    let class = match owner.class() {
        PoolAllocationClass::PersistentWeights => "persistent-weights",
        PoolAllocationClass::KvCache => "kv-cache",
        PoolAllocationClass::TransientWorkspace => "transient-workspace",
        PoolAllocationClass::BlockTable => "block-table",
        PoolAllocationClass::RequestTransient => "request-transient",
        PoolAllocationClass::ExternallyOwned => "externally-owned",
    };
    match (owner.model_id(), owner.replica_id()) {
        (Some(model_id), Some(replica_id)) => {
            format!("{backend}:{model_id}:{replica_id}:{class}")
        }
        _ => format!("{backend}:unattributed:{class}"),
    }
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn pool_snapshot_metrics(
    snapshot: kapsl_hal::gpu_arena::GpuDevicePoolSnapshot,
) -> kapsl_monitor::metrics::GpuDevicePoolMetrics {
    let owners = snapshot
        .owners
        .into_iter()
        .map(|owner| kapsl_monitor::metrics::GpuDevicePoolOwnerMetrics {
            owner: pool_owner_metric_label(owner.owner),
            usage_bytes: usize_to_u64(owner.usage_bytes),
            guaranteed_bytes: usize_to_u64(owner.guaranteed_bytes),
            max_bytes: usize_to_u64(owner.max_bytes),
            admitted: owner.admitted,
            allocatable_bytes: usize_to_u64(owner.allocatable_bytes),
        })
        .collect();
    kapsl_monitor::metrics::GpuDevicePoolMetrics {
        allocated_bytes: usize_to_u64(snapshot.allocated_bytes),
        live_allocations: usize_to_u64(snapshot.live_allocation_count),
        free_bytes: usize_to_u64(snapshot.free_bytes),
        free_ranges: usize_to_u64(snapshot.free_range_count),
        largest_free_range_bytes: usize_to_u64(snapshot.largest_free_range_bytes),
        fragmentation_ratio: snapshot.fragmentation_ratio,
        owners,
    }
}

fn configured_quota(
    pool: &GpuArenaRegion,
    owner: PoolOwner,
    device_id: usize,
) -> Result<(usize, usize), String> {
    let (guaranteed_name, max_name) = match owner.backend() {
        PoolBackend::Onnx => (GPU_ONNX_GUARANTEED_BYTES_ENV, GPU_ONNX_MAX_BYTES_ENV),
        PoolBackend::Gguf => (GPU_GGUF_GUARANTEED_BYTES_ENV, GPU_GGUF_MAX_BYTES_ENV),
        PoolBackend::Native => (GPU_NATIVE_GUARANTEED_BYTES_ENV, GPU_NATIVE_MAX_BYTES_ENV),
    };
    let max = configured_bytes(max_name, device_id)?.unwrap_or(pool.capacity_bytes());
    // Protect a useful share for each admitted backend by default. Four-way
    // sharing covers backend sessions plus multiple KV owners while
    // explicit per-owner settings retain full control (including zero).
    let guaranteed = configured_bytes(guaranteed_name, device_id)?
        .unwrap_or_else(|| (pool.capacity_bytes() / 4).min(max));
    if guaranteed > max || max > pool.capacity_bytes() {
        return Err(format!(
            "invalid quota for {owner:?} on device {device_id}: guaranteed={guaranteed}, max={max}, pool_capacity={}",
            pool.capacity_bytes()
        ));
    }
    Ok((guaranteed, max))
}

fn configured_bytes(name: &str, device_id: usize) -> Result<Option<usize>, String> {
    let per_device_name = format!("{name}_{device_id}");
    let Some(raw) = optional_env_var(&per_device_name).or_else(|| optional_env_var(name)) else {
        return Ok(None);
    };
    parse_cuda_memory_limit(&raw).map(Some).ok_or_else(|| {
        format!("invalid byte size `{raw}` for {name}; use a positive byte count or a k/m/g suffix")
    })
}

fn configured_value(name: &str, device_id: usize) -> Option<(String, String)> {
    let per_device_name = format!("{name}_{device_id}");
    if let Some(value) = optional_env_var(&per_device_name) {
        return Some((per_device_name, value));
    }
    optional_env_var(name).map(|value| (name.to_string(), value))
}

fn parse_nonnegative_cuda_bytes(raw: &str) -> Option<usize> {
    let lowered = raw.trim().to_ascii_lowercase();
    if lowered.is_empty() {
        return None;
    }
    let digits = lowered.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let multiplier = match &lowered[digits.len()..] {
        "" | "b" => 1usize,
        "k" | "kb" => 1024,
        "m" | "mb" => 1024 * 1024,
        "g" | "gb" => 1024 * 1024 * 1024,
        _ => return None,
    };
    digits
        .parse::<usize>()
        .ok()
        .and_then(|amount| amount.checked_mul(multiplier))
}

fn configured_nonnegative_bytes(name: &str, device_id: usize) -> Result<Option<usize>, String> {
    let Some((resolved_name, raw)) = configured_value(name, device_id) else {
        return Ok(None);
    };
    parse_nonnegative_cuda_bytes(&raw).map(Some).ok_or_else(|| {
        format!(
            "invalid byte size `{raw}` for {resolved_name}; use a non-negative byte count or a k/m/g suffix"
        )
    })
}

fn resolve_device_pool_mode(
    device_id: usize,
    pooling_disabled: bool,
) -> Result<DevicePoolMode, String> {
    if pooling_disabled {
        return Ok(DevicePoolMode::Off);
    }
    let bytes = configured_bytes(GPU_DEVICE_POOL_BYTES_ENV, device_id)?;
    let configured_mode = configured_value(GPU_DEVICE_POOL_MODE_ENV, device_id);
    resolve_device_pool_mode_values(
        pooling_disabled,
        bytes,
        configured_mode
            .as_ref()
            .map(|(name, value)| (name.as_str(), value.as_str())),
        cfg!(feature = "gguf-cuda-shared-kv"),
    )
}

fn resolve_device_pool_mode_values(
    pooling_disabled: bool,
    bytes: Option<usize>,
    configured_mode: Option<(&str, &str)>,
    implicit_auto_enabled: bool,
) -> Result<DevicePoolMode, String> {
    if pooling_disabled {
        return Ok(DevicePoolMode::Off);
    }
    let Some((resolved_name, raw_mode)) = configured_mode else {
        return Ok(match bytes {
            Some(capacity) => DevicePoolMode::Fixed(capacity),
            None if implicit_auto_enabled => DevicePoolMode::Auto { explicit: false },
            None => DevicePoolMode::Off,
        });
    };

    match raw_mode.trim().to_ascii_lowercase().as_str() {
        "off" | "disabled" => {
            if bytes.is_some() {
                return Err(format!(
                    "{resolved_name}=off conflicts with {GPU_DEVICE_POOL_BYTES_ENV}; remove the byte override or select fixed mode"
                ));
            }
            Ok(DevicePoolMode::Off)
        }
        "fixed" => bytes.map(DevicePoolMode::Fixed).ok_or_else(|| {
            format!("{resolved_name}=fixed requires {GPU_DEVICE_POOL_BYTES_ENV}[_<device>]")
        }),
        "auto" => {
            if bytes.is_some() {
                return Err(format!(
                    "{resolved_name}=auto conflicts with {GPU_DEVICE_POOL_BYTES_ENV}; automatic sizing does not silently resize an explicit override"
                ));
            }
            Ok(DevicePoolMode::Auto { explicit: true })
        }
        _ => Err(format!(
            "invalid `{raw_mode}` for {resolved_name}; expected auto, fixed, or off"
        )),
    }
}

fn strict_device_vram_cap_bytes(device_id: usize) -> Result<Option<usize>, String> {
    if let Some((name, raw)) = configured_value(CUDA_DEVICE_MEMORY_LIMIT_ENV, device_id) {
        return parse_cuda_memory_limit(&raw).map(Some).ok_or_else(|| {
            format!(
                "invalid CUDA memory cap `{raw}` in {name}; automatic pool sizing requires a positive byte count or k/m/g suffix"
            )
        });
    }
    let Some(raw_mb) = optional_env_var(KAPSL_GPU_MEMORY_LIMIT_MB_ENV) else {
        return Ok(None);
    };
    raw_mb
        .parse::<usize>()
        .ok()
        .filter(|value| *value > 0)
        .and_then(|value| value.checked_mul(1024 * 1024))
        .map(Some)
        .ok_or_else(|| {
            format!(
                "invalid CUDA memory cap `{raw_mb}` in {KAPSL_GPU_MEMORY_LIMIT_MB_ENV}; expected a positive MiB count"
            )
        })
}

fn auto_safe_budget(
    device_id: usize,
    physical_bytes: usize,
    cuda: &Arc<CudaDevice>,
) -> Result<(usize, usize), String> {
    let declared_bytes = strict_device_vram_cap_bytes(device_id)?
        .map_or(physical_bytes, |cap| physical_bytes.min(cap));
    cuda.bind_to_thread()
        .map_err(|error| format!("failed to bind CUDA device {device_id}: {error}"))?;
    let (free_bytes, _total_bytes) = cuda_result::mem_get_info()
        .map_err(|error| format!("failed to query CUDA device {device_id} memory: {error}"))?;
    let (safe_budget, driver_reserve) =
        auto_safe_budget_from_inputs(physical_bytes, Some(declared_bytes), free_bytes);
    log::info!(
        "[device-memory] CUDA device {} automatic sizing inputs: physical={} declared={} free={} driver_reserve={} safe_budget={} bytes",
        device_id,
        physical_bytes,
        declared_bytes,
        free_bytes,
        driver_reserve,
        safe_budget,
    );
    Ok((safe_budget, driver_reserve))
}

fn auto_safe_budget_from_inputs(
    physical_bytes: usize,
    configured_cap_bytes: Option<usize>,
    free_bytes: usize,
) -> (usize, usize) {
    const DRIVER_RESERVE_FLOOR_BYTES: usize = 512 * 1024 * 1024;
    let declared_bytes = configured_cap_bytes.map_or(physical_bytes, |cap| physical_bytes.min(cap));
    let live_ceiling = declared_bytes.min(free_bytes);
    let driver_reserve = (declared_bytes / 10).max(DRIVER_RESERVE_FLOOR_BYTES);
    (live_ceiling.saturating_sub(driver_reserve), driver_reserve)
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
            pool_owner: PoolOwner::onnx(
                owner.model_id,
                owner.replica_id,
                PoolAllocationClass::PersistentWeights,
            ),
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
mod tests {
    use super::*;

    #[test]
    fn a_process_that_sees_no_device_gets_an_empty_enumeration_that_hides_every_device() {
        use cudarc::driver::sys::CUresult;
        use kapsl_llm::cuda_ordinal::{CudaOrdinalMap, EngineCudaDevice};

        // `CUDA_VISIBLE_DEVICES=""`: `cuInit` fails with this code.
        assert!(init_error_means_no_visible_device(
            CUresult::CUDA_ERROR_NO_DEVICE
        ));
        // Every other failure leaves the question unanswered.
        for code in [
            CUresult::CUDA_ERROR_OUT_OF_MEMORY,
            CUresult::CUDA_ERROR_NOT_INITIALIZED,
            CUresult::CUDA_ERROR_SYSTEM_DRIVER_MISMATCH,
            CUresult::CUDA_ERROR_UNKNOWN,
        ] {
            assert!(!init_error_means_no_visible_device(code), "{code:?}");
        }

        let engine = [0, 1].map(|id| EngineCudaDevice {
            id,
            pci_bus_id: Some(format!("00000000:0{}:00.0", id + 2)),
        });
        let map = CudaOrdinalMap::build(&engine, &[]);
        for device in &engine {
            assert_eq!(map.status(device.id), Some(&CudaMatch::Hidden));
        }
    }

    #[test]
    fn internal_disable_wins_over_every_public_pool_setting() {
        assert_eq!(
            resolve_device_pool_mode_values(true, Some(8), Some(("MODE", "auto")), true).unwrap(),
            DevicePoolMode::Off
        );
    }

    #[test]
    fn implicit_auto_is_application_profile_specific() {
        assert_eq!(
            resolve_device_pool_mode_values(false, None, None, true).unwrap(),
            DevicePoolMode::Auto { explicit: false }
        );
        assert_eq!(
            resolve_device_pool_mode_values(false, None, None, false).unwrap(),
            DevicePoolMode::Off
        );
    }

    #[test]
    fn exact_bytes_remain_a_fixed_override() {
        assert_eq!(
            resolve_device_pool_mode_values(false, Some(4096), None, true).unwrap(),
            DevicePoolMode::Fixed(4096)
        );
        assert_eq!(
            resolve_device_pool_mode_values(
                false,
                Some(4096),
                Some(("KAPSL_GPU_DEVICE_POOL_MODE", "fixed")),
                true,
            )
            .unwrap(),
            DevicePoolMode::Fixed(4096)
        );
    }

    #[test]
    fn mode_conflicts_are_rejected_instead_of_silently_resizing() {
        let error = resolve_device_pool_mode_values(
            false,
            Some(4096),
            Some(("KAPSL_GPU_DEVICE_POOL_MODE", "auto")),
            true,
        )
        .unwrap_err();
        assert!(error.contains("conflicts"), "{error}");

        let error = resolve_device_pool_mode_values(
            false,
            None,
            Some(("KAPSL_GPU_DEVICE_POOL_MODE", "fixed")),
            true,
        )
        .unwrap_err();
        assert!(error.contains("requires"), "{error}");

        let error = resolve_device_pool_mode_values(
            false,
            Some(4096),
            Some(("KAPSL_GPU_DEVICE_POOL_MODE_0", "off")),
            true,
        )
        .unwrap_err();
        assert!(error.contains("conflicts"), "{error}");
    }

    #[test]
    fn explicit_mode_is_case_insensitive_and_invalid_values_fail() {
        assert_eq!(
            resolve_device_pool_mode_values(
                false,
                None,
                Some(("KAPSL_GPU_DEVICE_POOL_MODE", " AuTo ")),
                false,
            )
            .unwrap(),
            DevicePoolMode::Auto { explicit: true }
        );
        assert_eq!(
            resolve_device_pool_mode_values(
                false,
                None,
                Some(("KAPSL_GPU_DEVICE_POOL_MODE", "off")),
                true,
            )
            .unwrap(),
            DevicePoolMode::Off
        );
        assert!(resolve_device_pool_mode_values(
            false,
            None,
            Some(("KAPSL_GPU_DEVICE_POOL_MODE", "elastic")),
            true,
        )
        .unwrap_err()
        .contains("expected auto, fixed, or off"));
    }

    #[test]
    fn unpooled_reserve_parser_accepts_zero_and_binary_suffixes() {
        assert_eq!(parse_nonnegative_cuda_bytes("0"), Some(0));
        assert_eq!(
            parse_nonnegative_cuda_bytes("2g"),
            Some(2 * 1024 * 1024 * 1024)
        );
        assert_eq!(parse_nonnegative_cuda_bytes("8Gi"), None);
    }

    #[test]
    fn bootstrap_deduplicates_stable_external_allocations() {
        let mut bootstrap = DeviceMemoryBootstrapPlan::default();
        bootstrap.mark_pool_consumer(2);
        bootstrap.add_external_allocation(2, "weights:model", 100);
        bootstrap.add_external_allocation(2, "weights:model", 80);
        bootstrap.add_external_allocation(2, "weights:other", 50);
        bootstrap.add_pooled_allocation(2, "onnx:model", 400);
        bootstrap.add_pooled_allocation(2, "onnx:model", 300);

        let demand = bootstrap.demand(2);
        assert!(demand.wants_pool);
        assert_eq!(demand.planned_external_bytes(), 150);
        assert_eq!(demand.minimum_pool_bytes(), 400);
    }

    #[test]
    fn dynamic_auto_pool_growth_is_demand_driven_and_never_shrinks() {
        const MIB: usize = 1024 * 1024;
        assert!(auto_pool_requires_rematerialization(
            512 * MIB,
            5 * 1024 * MIB
        ));
        assert!(!auto_pool_requires_rematerialization(
            5 * 1024 * MIB,
            512 * MIB
        ));
        assert!(!auto_pool_requires_rematerialization(
            5 * 1024 * MIB,
            5 * 1024 * MIB
        ));
    }

    #[test]
    fn partial_report_retains_unreported_reservations() {
        // Weights reported, scratch omitted, nothing else of that class: keep.
        assert_eq!(
            reservation_outcome(None, true, false),
            ReservationOutcome::Retain
        );
    }

    #[test]
    fn reported_reservation_reconciles_to_the_reported_bytes() {
        assert_eq!(
            reservation_outcome(Some(7), true, false),
            ReservationOutcome::Reconcile(7)
        );
        // A reported zero still reconciles (and so shrinks) the row.
        assert_eq!(
            reservation_outcome(Some(0), true, true),
            ReservationOutcome::Reconcile(0)
        );
    }

    #[test]
    fn empty_report_releases_every_reservation_as_before() {
        // The "no telemetry" signal: legacy behaviour is unchanged.
        assert_eq!(
            reservation_outcome(None, false, false),
            ReservationOutcome::Release
        );
    }

    #[test]
    fn renamed_allocation_of_the_same_class_releases_the_planned_one() {
        // Planned `gguf-kv:<key>` vs reported `gguf:active-kv`: the report
        // carries a KV allocation under another id, so the planned row would
        // otherwise be charged on top of the reported one.
        assert_eq!(
            reservation_outcome(None, true, true),
            ReservationOutcome::Release
        );
        assert_eq!(
            classify_external_allocation("gguf-kv:/m.gguf"),
            classify_external_allocation("gguf:active-kv")
        );
        assert_ne!(
            classify_external_allocation("gguf-scratch:/m.gguf"),
            classify_external_allocation("gguf:active-kv")
        );
    }

    #[test]
    fn retained_unreported_reservation_is_not_double_counted_as_residual() {
        const MIB: usize = 1024 * 1024;
        // The load grew device usage by 1,000 MiB: 400 weights reported, 600
        // transient workspace admitted but not reported. Keeping the workspace
        // reservation means it must come out of the residual, or the same
        // bytes would be charged twice (once planned, once as runtime-observed).
        let reported = 400 * MIB;
        let retained_unreported = 600 * MIB;
        assert_eq!(
            untracked_observed_bytes(1_000 * MIB, reported + retained_unreported, 0),
            0
        );
        // Genuine overhead beyond both is still attributed.
        assert_eq!(
            untracked_observed_bytes(1_360 * MIB, reported + retained_unreported, 0),
            360 * MIB
        );
    }

    #[test]
    fn automatic_safe_budget_clamps_to_cap_and_live_free_memory() {
        const GIB: usize = 1024 * 1024 * 1024;
        let (budget, reserve) = auto_safe_budget_from_inputs(24 * GIB, Some(16 * GIB), 12 * GIB);
        assert_eq!(reserve, 16 * GIB / 10);
        assert_eq!(budget, 12 * GIB - reserve);

        let (budget, reserve) = auto_safe_budget_from_inputs(4 * GIB, None, 256 * 1024 * 1024);
        assert_eq!(reserve, 512 * 1024 * 1024);
        assert_eq!(budget, 0);
    }

    #[test]
    fn load_sampling_does_not_double_charge_runtime_allocations() {
        // The physical sample includes backend weights, a runtime-owned shared
        // KV pool provisioned during load, and a small unreported overhead.
        assert_eq!(untracked_observed_bytes(10_400, 1_650, 8_250), 500);
        assert_eq!(untracked_observed_bytes(10_400, 1_650, 0), 8_750);

        // Conservative accounting saturates instead of underflowing when the
        // reported and separately-authorized rows cover the full sample.
        assert_eq!(untracked_observed_bytes(100, 80, 30), 0);
    }

    #[test]
    fn pool_owner_metric_labels_are_stable_and_include_model_identity() {
        assert_eq!(
            pool_owner_metric_label(PoolOwner::onnx(
                11,
                2,
                PoolAllocationClass::TransientWorkspace
            )),
            "onnx:11:2:transient-workspace"
        );
        assert_eq!(
            pool_owner_metric_label(PoolOwner::gguf(42, 3, PoolAllocationClass::KvCache)),
            "gguf:42:3:kv-cache"
        );
        assert_eq!(
            pool_owner_metric_label(PoolOwner::unattributed(
                PoolBackend::Native,
                PoolAllocationClass::ExternallyOwned
            )),
            "native:unattributed:externally-owned"
        );
    }

    #[test]
    fn arena_region_preserves_mixed_and_unattributed_logical_owners() {
        let owners = [
            PoolOwner::onnx(1, 2, PoolAllocationClass::TransientWorkspace),
            PoolOwner::gguf(3, 4, PoolAllocationClass::KvCache),
            PoolOwner::unattributed(PoolBackend::Native, PoolAllocationClass::BlockTable),
        ];
        let usage = arena_region_usage(kapsl_hal::gpu_arena::GpuDevicePoolSnapshot {
            capacity_bytes: 4096,
            allocated_bytes: 768,
            live_allocation_count: 3,
            free_bytes: 3328,
            free_range_count: 2,
            largest_free_range_bytes: 2048,
            fragmentation_ratio: 1.0 - 2048.0 / 3328.0,
            owners: owners
                .into_iter()
                .map(|owner| kapsl_hal::gpu_arena::PoolOwnerSnapshot {
                    owner,
                    usage_bytes: 256,
                    guaranteed_bytes: 0,
                    max_bytes: 4096,
                    admitted: true,
                    allocatable_bytes: 2048,
                })
                .collect(),
        });
        assert_eq!(usage.committed_bytes, 4096);
        assert_eq!(usage.logical_allocated_bytes, Some(768));
        assert_eq!(usage.reusable_bytes, Some(3328));
        assert_eq!(usage.largest_free_range_bytes, Some(2048));
        assert_eq!(usage.virtual_reserved_bytes, 0);
        assert_eq!(usage.owners[0].owner, Some(MemoryOwner::new(1, 2)));
        assert_eq!(usage.owners[0].backend, "onnx");
        assert_eq!(usage.owners[1].owner, Some(MemoryOwner::new(3, 4)));
        assert_eq!(usage.owners[1].class, MemoryAllocationClass::KvCache);
        assert_eq!(usage.owners[2].owner, None);
        assert_eq!(usage.owners[2].backend, "native");
        assert_eq!(usage.owners[2].class, MemoryAllocationClass::BlockTable);
    }

    #[test]
    fn pool_snapshot_maps_every_live_and_owner_metric() {
        let metrics = pool_snapshot_metrics(kapsl_hal::gpu_arena::GpuDevicePoolSnapshot {
            capacity_bytes: 1_000,
            allocated_bytes: 400,
            live_allocation_count: 3,
            free_bytes: 600,
            free_range_count: 2,
            largest_free_range_bytes: 500,
            fragmentation_ratio: 1.0 / 6.0,
            owners: vec![kapsl_hal::gpu_arena::PoolOwnerSnapshot {
                owner: PoolOwner::gguf(9, 4, PoolAllocationClass::KvCache),
                usage_bytes: 400,
                guaranteed_bytes: 300,
                max_bytes: 800,
                admitted: true,
                allocatable_bytes: 400,
            }],
        });

        assert_eq!(metrics.allocated_bytes, 400);
        assert_eq!(metrics.live_allocations, 3);
        assert_eq!(metrics.free_bytes, 600);
        assert_eq!(metrics.free_ranges, 2);
        assert_eq!(metrics.largest_free_range_bytes, 500);
        assert_eq!(metrics.fragmentation_ratio, 1.0 / 6.0);
        assert_eq!(metrics.owners.len(), 1);
        assert_eq!(metrics.owners[0].owner, "gguf:9:4:kv-cache");
        assert_eq!(metrics.owners[0].usage_bytes, 400);
        assert_eq!(metrics.owners[0].guaranteed_bytes, 300);
        assert_eq!(metrics.owners[0].max_bytes, 800);
        assert!(metrics.owners[0].admitted);
        assert_eq!(metrics.owners[0].allocatable_bytes, 400);
    }

    #[test]
    fn a_pool_refusal_names_the_need_the_pool_and_the_ledger() {
        // The check-i numbers: a 600 MB ONNX model at 4 sessions against a
        // 256 MiB pool on a budget cut to 1463812096 bytes.
        let message = PoolRefusal {
            capacity_bytes: 268_435_456,
            free_bytes: 268_435_456,
            budget_bytes: Some(1_463_812_096),
            available_bytes: Some(155_189_248),
        }
        .refuse(0, 2_400_000_000, "the pool has admitted workloads");
        // The harness-parsed text comes first and is unchanged.
        assert!(
            message.starts_with(&pool_floor_refusal(
                0,
                268_435_456,
                2_400_000_000,
                "the pool has admitted workloads"
            )),
            "{message}"
        );
        for part in [
            "268435456 of 268435456 bytes free",
            "plans 2400000000 pooled bytes",
            "budget is 1463812096 bytes with 155189248 bytes available",
        ] {
            assert!(message.contains(part), "message lacks `{part}`: {message}");
        }
        // Without a ledger snapshot the ledger clause is left out.
        let no_ledger = PoolRefusal {
            capacity_bytes: 2,
            free_bytes: 0,
            budget_bytes: None,
            available_bytes: None,
        }
        .refuse(1, 1, "the pool still has live allocations");
        assert!(!no_ledger.contains("ledger"), "{no_ledger}");
    }

    #[test]
    fn the_pool_floor_refusal_text_is_the_one_the_harness_parses() {
        // GPU run 4 and run 5 logged exactly this text for YOLOX under a tight budget.
        assert_eq!(
            pool_floor_refusal(0, 268_435_456, 1_088_552_216, "the pool has admitted workloads"),
            "automatic CUDA pool on device 0 is 268435456 bytes but the dynamic load requires at least 1088552216 bytes; \
             the pool has admitted workloads and cannot be rematerialized"
        );
        assert_eq!(
            pool_floor_refusal(1, 1, 2, "the pool still has live allocations"),
            "automatic CUDA pool on device 1 is 1 bytes but the dynamic load requires at least 2 bytes; \
             the pool still has live allocations and cannot be rematerialized"
        );
    }
}
