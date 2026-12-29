//! The lease for memory a loaded model takes and gives back while it serves.
//!
//! A backend with elastic memory loads each such allocation at its smallest
//! size, and the model's own lease pays for that. What the allocation holds
//! above it is charged here, by two rules:
//!
//! - the bytes are reserved before the backend is allowed to take them, so a
//!   device without room refuses the growth and the backend never holds
//!   memory that nobody admitted;
//! - the bytes count as free again only after the backend has answered that
//!   it released them, or after its process is proven gone.
//!
//! The lease knows nothing about the backend. The backend's host decides
//! when to grow and shrink, and keeps these bytes out of the reports the
//! model's own lease is reconciled with, so that they are charged once.

use crate::runtime::memory::{
    MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryDomain, MemoryLease, MemoryOwner,
    MemoryPlan,
};
use kapsl_engine_api::MemoryAllocation;
use std::sync::Arc;

/// What one elastic allocation of a model replica holds above its smallest
/// size. Dropping the lease frees all of it.
pub struct ElasticMemoryLease {
    lease: MemoryLease,
    /// The allocation's row, without bytes.
    row: MemoryClaim,
    bytes: usize,
}

impl ElasticMemoryLease {
    /// An empty lease for the backend's allocation `allocation_id` of
    /// `owner` in `domain`. `class` is the class of that allocation in the
    /// backend's memory reports.
    pub fn new(
        authority: &Arc<MemoryAuthority>,
        owner: MemoryOwner,
        domain: MemoryDomain,
        class: MemoryAllocationClass,
        allocation_id: impl Into<String>,
    ) -> Self {
        let lease = MemoryLease::new(Arc::clone(authority), Vec::new());
        if class == MemoryAllocationClass::TransientWorkspace {
            lease.mark_working_memory();
        }
        Self {
            lease,
            row: MemoryClaim::external(domain, owner, class, allocation_id, 0),
            bytes: 0,
        }
    }

    /// An empty lease for `allocation`, a row of the memory plan of
    /// `owner`'s backend. The row's own bytes are the model's lease's to
    /// pay; what the allocation holds above them is charged here.
    pub fn for_allocation(
        authority: &Arc<MemoryAuthority>,
        owner: MemoryOwner,
        allocation: &MemoryAllocation,
    ) -> Self {
        Self::new(
            authority,
            owner,
            MemoryDomain::from_backend(&allocation.domain),
            MemoryAllocationClass::from_backend(allocation.class),
            allocation.allocation_id.clone(),
        )
    }

    pub fn owner(&self) -> MemoryOwner {
        self.row.owner
    }

    pub fn domain(&self) -> &MemoryDomain {
        &self.row.domain
    }

    /// Bytes reserved here: what the allocation may hold above its smallest
    /// size.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    fn plan(&self, bytes: usize) -> MemoryPlan {
        let mut claim = self.row.clone();
        claim.bytes = bytes;
        let mut plan = MemoryPlan::new();
        plan.push(claim);
        plan
    }

    /// Reserve `bytes` more. The backend may be told to grow only after this
    /// succeeded. When the domain has no room, nothing is reserved and the
    /// error says what was missing.
    pub fn reserve(&mut self, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let total = self
            .bytes
            .checked_add(bytes)
            .ok_or_else(|| format!("elastic memory of {} overflows", self.row.owner))?;
        self.lease.grow(&self.plan(bytes))?;
        self.bytes = total;
        Ok(())
    }

    /// The backend answered that it holds the allocation at the size reserved
    /// for it: the bytes are in use from now on, not only set aside.
    pub fn confirm(&mut self) {
        self.lease.commit_capacity();
    }

    /// Count `bytes` as free again. Call it only for memory the backend no
    /// longer holds: it answered a shrink, it refused a growth and stayed
    /// where it was, or its process is gone.
    pub fn release(&mut self, bytes: usize) -> Result<(), String> {
        if bytes > self.bytes {
            return Err(format!(
                "elastic memory of {} holds {} bytes and cannot release {bytes}",
                self.row.owner, self.bytes
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        self.lease.shrink_after_backend_release(&self.plan(bytes))?;
        self.bytes -= bytes;
        Ok(())
    }
}
