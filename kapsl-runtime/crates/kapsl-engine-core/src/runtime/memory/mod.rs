//! Backend-neutral memory admission and lifetime ownership.
//!
//! A [`MemoryPlan`] describes memory before a backend allocates it. The
//! [`MemoryAuthority`] routes each claim to the manager for its domain, and a
//! committed [`MemoryLease`] retains those reservations until the owning
//! model/replica is unloaded. Provider domains are accounting adapters: they
//! participate in ownership and lifetime now, without pretending that the
//! runtime physically allocates their memory.
//!
//! Each CUDA device's `gpu_pool::GpuDevicePool` owns HAL arena, IPC and VMM
//! regions. Local allocation leases reuse admitted arena capacity;
//! `gpu_shared_pool` adapts isolated exported leases to the external KV protocol.
//! Authority grants cover physical backing until fenced retirement succeeds.
//! `elastic_kv` is the block pool an in-process backend's KV grows and
//! shrinks in, on its own VMM region. `elastic_memory` is the lease for what
//! a backend in its own process takes and gives back while its model serves.

mod accounting;
mod authority;
#[cfg(feature = "gpu-device-pool")]
mod device;
#[cfg(any(feature = "gpu-device-pool", test))]
mod device_budget;
mod device_limits;
mod domain;
mod elastic_kv;
mod elastic_memory;
mod error;
#[cfg(feature = "gpu-device-pool")]
pub mod gpu_pool;
mod gpu_region_metrics;
mod gpu_regions;
#[cfg(all(feature = "gpu-device-pool", any(target_os = "linux", all(test, unix))))]
mod gpu_shared_pool;
pub(crate) mod host;
mod kv_serving;
mod lease;
mod plan;
mod priority;
mod provider;
mod reclaim;
mod runtime_overhead;
mod snapshot;

pub(crate) use accounting::*;
pub use authority::*;
#[cfg(feature = "gpu-device-pool")]
pub use device::*;
pub use device_limits::*;
pub use domain::*;
pub(crate) use elastic_kv::ElasticRoom;
#[cfg(any(test, feature = "test-util"))]
pub use elastic_kv::ElasticTestBacking;
pub use elastic_kv::{
    ElasticAllocation, ElasticKvBeforeRelease, ElasticKvGeometry, ElasticKvPolicy, ElasticKvPool,
    ElasticKvPools, ElasticKvRequest, ElasticReplicaMemory, ElasticReplicaRequest,
    DEFAULT_ELASTIC_KV_SHRINK_IDLE,
};
pub use elastic_memory::ElasticMemoryLease;
pub use error::*;
pub(crate) use gpu_region_metrics::GpuRegionMetrics;
pub(crate) use gpu_regions::GpuRegionSnapshot;
#[cfg(all(feature = "gpu-device-pool", any(target_os = "linux", all(test, unix))))]
pub(crate) use gpu_shared_pool::GpuSharedPoolProvisioner;
pub use kv_serving::*;
pub use lease::*;
pub use plan::*;
pub(crate) use priority::*;
// Nothing in `provider` is used outside the memory modules.
use provider::*;
pub use reclaim::*;
pub use snapshot::*;

#[cfg(test)]
mod tests;
