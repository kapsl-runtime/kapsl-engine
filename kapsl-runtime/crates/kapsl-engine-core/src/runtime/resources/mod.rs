//! Process-scoped resource ownership and resource-pressure monitoring.

use crate::runtime::kv::{KvCoordinator, KvCoordinatorInner};
#[cfg(feature = "gpu-device-pool")]
use crate::runtime::memory::{DeviceMemoryBootstrapPlan, DevicePoolError};
use crate::runtime::memory::{ElasticKvPools, MemoryAuthority, MemoryOwner, PriorityArbiter};
use crate::runtime::model::{BackendPacks, ResolvedServingBackend};
use kapsl_hal::device::DeviceInfo;
use kapsl_pack_manifest::ExecutionMode;
use kapsl_scheduler::CpuPool;
use parking_lot::RwLock;
use std::sync::atomic::AtomicU8;
use std::sync::Arc;

mod cpu_threads;
mod cuda_versions;
mod gpu_sampler;
mod managed_servers;
mod monitor;
mod pack_hosts;

pub(crate) use cpu_threads::*;
pub use cuda_versions::*;
pub use gpu_sampler::*;
pub use managed_servers::*;
pub use monitor::*;
pub use pack_hosts::*;

/// Shared pressure snapshot consumed by ingress and resource policy.
pub struct ResourcePressure {
    state: Arc<AtomicU8>,
    config: Arc<RuntimePressureConfig>,
}

impl ResourcePressure {
    fn from_env() -> Arc<Self> {
        Self::new(
            Arc::new(AtomicU8::new(RuntimePressureState::Normal as u8)),
            Arc::new(RuntimePressureConfig::from_env()),
        )
    }

    pub fn new(state: Arc<AtomicU8>, config: Arc<RuntimePressureConfig>) -> Arc<Self> {
        Arc::new(Self { state, config })
    }

    pub fn state(&self) -> Arc<AtomicU8> {
        self.state.clone()
    }

    pub(crate) fn config(&self) -> Arc<RuntimePressureConfig> {
        self.config.clone()
    }
}

/// Coordinating facade for runtime-owned resources.
///
/// Logical KV allocation and pressure monitoring remain independent policy
/// components. All physical/accounting memory domains live below one
/// `MemoryAuthority` owned here.
pub struct RuntimeResources {
    kv: KvCoordinator,
    memory: Arc<MemoryAuthority>,
    priority: Arc<PriorityArbiter>,
    pressure: Arc<ResourcePressure>,
    /// Managed server deployments in the order they were installed, at most
    /// one per backend.
    managed_servers: RwLock<Vec<Arc<dyn ManagedDeployment>>>,
    /// The hosts of backend packs in the order they were installed, at most
    /// one per execution mode.
    pack_hosts: RwLock<Vec<Arc<dyn PackHost>>>,
    /// KV pools of in-process backends that map GPU memory on demand.
    elastic_kv: Arc<ElasticKvPools>,
    /// Runs `force_cpu` requests for every replica, so their combined CPU
    /// work is bounded by one thread count instead of one pool per replica.
    cpu_pool: CpuPool,
    /// Threads for the models that execute on the CPU, fixed on first use.
    cpu_threads: std::sync::OnceLock<CpuThreadBudget>,
    /// The host of signed backend packs, given by the process entry point.
    backend_packs: Arc<dyn BackendPacks>,
}

/// Sized by Rayon's default: the logical CPU count, or `RAYON_NUM_THREADS`.
fn shared_cpu_pool() -> Result<CpuPool, String> {
    CpuPool::new(0).map_err(|error| format!("failed to create CPU thread pool: {error}"))
}

impl RuntimeResources {
    #[cfg_attr(feature = "gpu-device-pool", allow(dead_code))]
    pub fn new(
        device_info: &DeviceInfo,
        backend_packs: Arc<dyn BackendPacks>,
    ) -> Result<Arc<Self>, String> {
        #[cfg(feature = "gpu-device-pool")]
        {
            Self::new_with_device_memory_plan(
                device_info,
                &DeviceMemoryBootstrapPlan::default(),
                backend_packs,
            )
        }
        #[cfg(not(feature = "gpu-device-pool"))]
        {
            let memory = MemoryAuthority::new(device_info)?;
            Ok(Arc::new(Self {
                kv: KvCoordinatorInner::new(memory.clone()),
                elastic_kv: Arc::new(ElasticKvPools::new(memory.clone())),
                memory,
                priority: PriorityArbiter::new(),
                pressure: ResourcePressure::from_env(),
                managed_servers: RwLock::new(Vec::new()),
                pack_hosts: RwLock::new(Vec::new()),
                cpu_pool: shared_cpu_pool()?,
                cpu_threads: std::sync::OnceLock::new(),
                backend_packs,
            }))
        }
    }

    #[cfg(feature = "gpu-device-pool")]
    pub fn new_with_device_memory_plan(
        device_info: &DeviceInfo,
        bootstrap: &DeviceMemoryBootstrapPlan,
        backend_packs: Arc<dyn BackendPacks>,
    ) -> Result<Arc<Self>, String> {
        let memory = MemoryAuthority::new_with_cuda_plan(device_info, bootstrap)?;
        // Placement of unpinned models reads the room left under the ledger.
        let room_source = memory.clone();
        crate::runtime::config::install_device_room(move |device_id| {
            let domain = crate::runtime::memory::MemoryDomain::Cuda { device_id };
            room_source.snapshot().domain(&domain).map_or(0, |row| {
                room_source.grantable_bytes(&domain, row.available_bytes)
            })
        });
        Ok(Arc::new(Self {
            kv: KvCoordinatorInner::new(memory.clone()),
            elastic_kv: Arc::new(ElasticKvPools::new(memory.clone())),
            memory,
            priority: PriorityArbiter::new(),
            pressure: ResourcePressure::from_env(),
            managed_servers: RwLock::new(Vec::new()),
            pack_hosts: RwLock::new(Vec::new()),
            cpu_pool: shared_cpu_pool()?,
            cpu_threads: std::sync::OnceLock::new(),
            backend_packs,
        }))
    }

    pub(crate) fn kv(&self) -> &KvCoordinator {
        &self.kv
    }

    pub(crate) fn backend_packs(&self) -> &dyn BackendPacks {
        self.backend_packs.as_ref()
    }

    pub fn pressure(&self) -> &Arc<ResourcePressure> {
        &self.pressure
    }

    pub fn memory(&self) -> &Arc<MemoryAuthority> {
        &self.memory
    }

    pub(crate) fn priority(&self) -> &Arc<PriorityArbiter> {
        &self.priority
    }

    /// The elastic KV pools of in-process backends.
    pub fn elastic_kv(&self) -> &Arc<ElasticKvPools> {
        &self.elastic_kv
    }

    pub(crate) fn cpu_pool(&self) -> &CpuPool {
        &self.cpu_pool
    }

    /// Fix the CPU thread budget for the CPU replicas that load at startup.
    /// `exports_share` says whether startup publishes the per-replica share
    /// to llama.cpp through the environment. The first call decides; a later
    /// one returns the same budget.
    pub fn plan_cpu_threads(
        &self,
        startup_cpu_replicas: usize,
        exports_share: bool,
    ) -> CpuThreadBudget {
        *self.cpu_threads.get_or_init(|| {
            CpuThreadBudget::new(
                CpuThreadSettings::from_env(),
                startup_cpu_replicas,
                exports_share,
            )
        })
    }

    /// The CPU thread budget. Where startup planned none (an isolated worker,
    /// a test) it is the budget of a single CPU replica, with llama.cpp's
    /// thread count as the environment of the process gives it.
    pub(crate) fn cpu_threads(&self) -> CpuThreadBudget {
        self.plan_cpu_threads(1, false)
    }

    pub fn install_managed_server(
        &self,
        deployment: Arc<dyn ManagedDeployment>,
    ) -> Result<(), String> {
        let mut current = self.managed_servers.write();
        if current
            .iter()
            .any(|installed| installed.backend() == deployment.backend())
        {
            return Err(format!(
                "managed {} deployment is already configured",
                deployment.name()
            ));
        }
        current.push(deployment);
        Ok(())
    }

    pub(crate) fn managed_server(
        &self,
        backend: ResolvedServingBackend,
    ) -> Option<Arc<dyn ManagedDeployment>> {
        self.managed_servers
            .read()
            .iter()
            .find(|deployment| deployment.backend() == backend)
            .cloned()
    }

    /// Every installed deployment, in installation order.
    pub fn managed_servers(&self) -> Vec<Arc<dyn ManagedDeployment>> {
        self.managed_servers.read().clone()
    }

    /// Install the host of one execution mode's packs.
    ///
    /// Install hosts before the KV control plane and the reclaim task start:
    /// they hand the coordinator and the growth-demand channel to the hosts
    /// that are installed then.
    pub fn install_pack_host(&self, host: Arc<dyn PackHost>) -> Result<(), String> {
        let mode = host.execution_mode();
        let mut current = self.pack_hosts.write();
        if current
            .iter()
            .any(|installed| installed.execution_mode() == mode)
        {
            return Err(format!(
                "a host of {} backend packs is already installed",
                mode.as_str()
            ));
        }
        current.push(host);
        Ok(())
    }

    /// The host that runs packs of `mode`, if the process installed one.
    pub fn pack_host(&self, mode: ExecutionMode) -> Option<Arc<dyn PackHost>> {
        self.pack_hosts
            .read()
            .iter()
            .find(|host| host.execution_mode() == mode)
            .cloned()
    }

    /// Every installed pack host, in installation order.
    pub fn pack_hosts(&self) -> Vec<Arc<dyn PackHost>> {
        self.pack_hosts.read().clone()
    }

    /// The ledger owner each out-of-process replica's KV pool is charged to,
    /// as `(model ID, replica ID, owner)`, across every managed deployment
    /// and pack host.
    pub(crate) fn external_kv_owners(&self) -> Vec<(u32, u32, MemoryOwner)> {
        let mut owners = Vec::new();
        for deployment in self.managed_servers() {
            owners.extend(deployment.external_kv_owners());
        }
        for host in self.pack_hosts() {
            owners.extend(host.external_kv_owners());
        }
        owners
    }

    #[cfg(feature = "gpu-device-pool")]
    pub fn device_pool(
        &self,
        device_id: usize,
    ) -> Option<Arc<kapsl_hal::gpu_arena::GpuDevicePool>> {
        self.memory.cuda_pool(device_id)
    }

    #[cfg(feature = "gpu-device-pool")]
    pub(crate) fn ensure_device_pools(
        &self,
        bootstrap: &DeviceMemoryBootstrapPlan,
    ) -> Result<(), DevicePoolError> {
        self.memory.ensure_cuda_pools(bootstrap)
    }

    #[cfg(feature = "gpu-device-pool")]
    pub fn attach_device_memory_metrics(&self, metrics: kapsl_monitor::metrics::KapslMetrics) {
        self.memory.attach_cuda_metrics(metrics);
    }

    pub fn refresh_device_pool_metrics(&self) {
        self.memory.refresh_cuda_pool_metrics();
    }

    pub fn refresh_managed_vllm_metrics(&self) {
        for deployment in self.managed_servers() {
            deployment.refresh_kv_gauges();
        }
        for host in self.pack_hosts() {
            host.refresh_kv_gauges();
        }
    }
}
