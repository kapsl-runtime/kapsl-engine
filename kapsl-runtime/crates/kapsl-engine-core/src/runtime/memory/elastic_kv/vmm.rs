//! CUDA backing of an elastic KV pool: one HAL virtual-memory region of the
//! device pool, used from this process only.

use super::{ElasticGrowError, ElasticKvBacking};
use crate::runtime::memory::gpu_pool::{
    ExportCapacity, GpuDevicePool, GpuRegionLease, GpuRegionRequest,
};
use crate::runtime::memory::gpu_regions::GpuRegionIsolation;
use crate::runtime::memory::MemoryOwner;
use cudarc::driver::{result, sys, CudaStream};
use kapsl_hal::gpu_region::GpuRegionError;
use kapsl_hal::gpu_vmm_region::GpuVmmRegion;
use std::sync::Arc;

pub(super) struct VmmBacking {
    region: GpuRegionLease,
    device: Arc<CudaStream>,
}

impl VmmBacking {
    /// Mapped sizes on this device are multiples of this.
    pub(super) fn granularity(pool: &Arc<GpuDevicePool>) -> Result<usize, String> {
        GpuVmmRegion::allocation_granularity(pool.device()).map_err(|error| error.to_string())
    }

    /// Reserve `virtual_bytes` of address space. Nothing is mapped yet.
    pub(super) fn reserve(
        pool: &Arc<GpuDevicePool>,
        owner: MemoryOwner,
        pool_id: &str,
        virtual_bytes: usize,
    ) -> Result<Self, String> {
        // The region is dedicated to this pool, which is what participant
        // isolation records; nothing of it leaves the process.
        let region = pool.acquire_region(GpuRegionRequest::Exported {
            isolation: GpuRegionIsolation::Participant {
                owner,
                participant_id: pool_id.to_string(),
                binding_id: "elastic-kv".to_string(),
                generation: 1,
            },
            capacity: ExportCapacity::Elastic {
                maximum_bytes: virtual_bytes,
            },
        })?;
        Ok(Self {
            region,
            device: Arc::clone(pool.device()),
        })
    }

    fn vmm(&self) -> Result<&GpuVmmRegion, String> {
        self.region.vmm()
    }
}

/// Map and clear one unit of memory on the device of `pool`, the way an
/// elastic pool does, and give it back. An error says why the device cannot
/// hold such pools: its driver or platform lacks CUDA virtual memory, or
/// does not let this process use it.
pub(super) fn try_device(pool: &Arc<GpuDevicePool>) -> Result<(), String> {
    let bytes = VmmBacking::granularity(pool)?;
    // No model has this owner, and the region is gone when this returns.
    let owner = MemoryOwner::new(u32::MAX, 0);
    let backing = VmmBacking::reserve(pool, owner, "elastic-kv:trial", bytes)?;
    let mapped = backing
        .grow_to(bytes)
        .map_err(|error| error.message)
        .and_then(|()| backing.zero(&[(0, bytes)]));
    // SAFETY: nothing but this function knows the region.
    let released = unsafe { backing.release() };
    mapped.and(released)
}

impl ElasticKvBacking for VmmBacking {
    fn base_address(&self) -> Result<usize, String> {
        self.vmm()?
            .base_ptr()
            .map(|pointer| pointer as usize)
            .map_err(|error| error.to_string())
    }

    fn grow_to(&self, target_bytes: usize) -> Result<(), ElasticGrowError> {
        let vmm = self.vmm().map_err(|message| ElasticGrowError {
            message,
            backing_retained: false,
        })?;
        vmm.grow_to(target_bytes)
            .map(|_| ())
            .map_err(|error| ElasticGrowError {
                // A failed rollback leaves handles the region still owns.
                backing_retained: matches!(error, GpuRegionError::Rollback { .. }),
                message: error.to_string(),
            })
    }

    fn zero(&self, ranges: &[(usize, usize)]) -> Result<(), String> {
        let base = self.base_address()? as sys::CUdeviceptr;
        self.device
            .context()
            .bind_to_thread()
            .map_err(|error| format!("bind CUDA device to clear KV blocks: {error}"))?;
        for (offset, bytes) in ranges {
            // SAFETY: the pool passes ranges inside its mapped segments, and
            // the blocks in them are not handed out until this returns.
            unsafe {
                result::memset_d8_async(
                    base + *offset as sys::CUdeviceptr,
                    0,
                    *bytes,
                    self.device.cu_stream(),
                )
            }
            .map_err(|error| format!("clear KV blocks: {error}"))?;
        }
        self.device
            .synchronize()
            .map_err(|error| format!("wait for cleared KV blocks: {error}"))
    }

    unsafe fn release_tail(&self, target_bytes: usize) -> Result<(), String> {
        // SAFETY: the caller's contract; the region synchronizes the device
        // context before it unmaps.
        unsafe { self.vmm()?.release_tail_after_fence(target_bytes) }
            .map_err(|error| error.to_string())
    }

    unsafe fn release(&self) -> Result<(), String> {
        // SAFETY: the caller's contract. No descriptor of this region was
        // ever exported.
        unsafe { self.region.release_export_after_fence() }
    }
}
