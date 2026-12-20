//! Why an admission or a device-pool operation was refused.

use crate::runtime::memory::{add_domain_bytes, MemoryDomain, MemoryOwner, MemoryPlan};
use std::fmt;
use std::sync::OnceLock;

/// A loaded model that holds memory where a refused load is short.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryHolder {
    pub model_id: u32,
    pub priority_weight: u32,
    /// A request runs or waits on it.
    pub busy: bool,
    pub domain: MemoryDomain,
    pub bytes: usize,
}

impl fmt::Display for MemoryHolder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        const GIB: f64 = (1u64 << 30) as f64;
        write!(
            formatter,
            "model {}, weight {}, {}, holds {:.1} GiB on {}",
            self.model_id,
            self.priority_weight,
            if self.busy { "busy" } else { "idle" },
            self.bytes as f64 / GIB,
            self.domain,
        )
    }
}

/// Typed boundary for a model load rejected by `MemoryAuthority`.
///
/// Lifecycle policy may downcast this error, release memory through the
/// reclaim planner, and retry. Backend/model failures remain ordinary errors
/// and can never trigger an unrelated unload.
#[derive(Debug)]
pub struct MemoryAdmissionFailure {
    owner: MemoryOwner,
    priority_weight: u32,
    /// Bytes the rejected plan asked for, summed per domain, so clients can
    /// explain a denial ("needs X, Y free") without parsing `message`.
    requested: Vec<(MemoryDomain, usize)>,
    message: String,
    /// False when no amount of reclaiming lower-priority models can make the
    /// request fit (it exceeds the whole domain budget), so the arbiter must
    /// not evict anything for it.
    reclaimable: bool,
    /// The models that held the memory, set once reclaim has found that it
    /// cannot make room for this load.
    holders: OnceLock<Vec<MemoryHolder>>,
}

impl MemoryAdmissionFailure {
    pub(crate) fn new(
        owner: MemoryOwner,
        priority_weight: u32,
        plan: &MemoryPlan,
        message: impl Into<String>,
    ) -> Self {
        let mut domains = plan
            .claims()
            .iter()
            .filter(|claim| claim.bytes > 0)
            .map(|claim| claim.domain.clone())
            .collect::<Vec<_>>();
        domains.sort_by_key(ToString::to_string);
        domains.dedup();
        let requested = domains
            .iter()
            .map(|domain| {
                let bytes = plan
                    .claims()
                    .iter()
                    .filter(|claim| &claim.domain == domain)
                    .fold(0usize, |total, claim| total.saturating_add(claim.bytes));
                (domain.clone(), bytes)
            })
            .collect();
        Self {
            owner,
            priority_weight: priority_weight.max(1),
            requested,
            message: message.into(),
            reclaimable: true,
            holders: OnceLock::new(),
        }
    }

    /// Record who holds the memory this load is short of. Reclaim calls it
    /// when nothing it may take makes room, so the refusal can say what is
    /// in the way.
    pub(crate) fn note_holders(&self, holders: Vec<MemoryHolder>) {
        let _ = self.holders.set(holders);
    }

    /// The models that held the memory this load was short of, when reclaim
    /// could not make room for it. Empty for every other denial.
    pub fn holders(&self) -> &[MemoryHolder] {
        self.holders.get().map(Vec::as_slice).unwrap_or_default()
    }

    /// Count `bytes` with what the plan asked for: memory the load needs
    /// beyond its plan, such as the KV pool its backend asks the engine for
    /// while it loads.
    pub(crate) fn needing(mut self, bytes: &[(MemoryDomain, usize)]) -> Self {
        for (domain, bytes) in bytes {
            add_domain_bytes(&mut self.requested, domain, *bytes);
        }
        self
    }

    /// A denial that eviction cannot fix; see [`Self::is_reclaimable`].
    pub(crate) fn unreclaimable(mut self) -> Self {
        self.reclaimable = false;
        self
    }

    pub(crate) fn is_reclaimable(&self) -> bool {
        self.reclaimable
    }

    pub fn requested_bytes(&self) -> &[(MemoryDomain, usize)] {
        &self.requested
    }

    pub(crate) fn owner(&self) -> MemoryOwner {
        self.owner
    }

    pub(crate) fn priority_weight(&self) -> u32 {
        self.priority_weight
    }
}

impl fmt::Display for MemoryAdmissionFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "memory admission failed for {} (priority weight {}): {}",
            self.owner, self.priority_weight, self.message
        )?;
        for (index, holder) in self.holders().iter().enumerate() {
            formatter.write_str(if index == 0 {
                "; the memory is held by: "
            } else {
                "; "
            })?;
            write!(formatter, "{holder}")?;
        }
        Ok(())
    }
}

impl std::error::Error for MemoryAdmissionFailure {}

/// Why a model load could not get the CUDA device pool it needs.
///
/// `CapacityRefused` means the device's memory is held by something else
/// (another process, or other models' weights): automatic sizing found no safe
/// capacity, an idle pool could not grow, or the backing allocation failed. A
/// retry may succeed later. `Internal` is every other failure (a missing
/// device authority, a retired-arena conflict) and is not worth retrying.
#[derive(Debug)]
pub enum DevicePoolError {
    CapacityRefused(String),
    Internal(String),
}

impl DevicePoolError {
    #[cfg(any(feature = "gpu-device-pool", test, feature = "test-util"))]
    pub fn capacity_refused(message: impl Into<String>) -> Self {
        Self::CapacityRefused(message.into())
    }

    pub(crate) fn is_capacity_refusal(&self) -> bool {
        matches!(self, Self::CapacityRefused(_))
    }
}

impl From<String> for DevicePoolError {
    fn from(message: String) -> Self {
        Self::Internal(message)
    }
}

impl From<&str> for DevicePoolError {
    fn from(message: &str) -> Self {
        Self::Internal(message.to_string())
    }
}

impl From<DevicePoolError> for String {
    fn from(error: DevicePoolError) -> Self {
        error.to_string()
    }
}

impl std::fmt::Display for DevicePoolError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CapacityRefused(message) | Self::Internal(message) => {
                formatter.write_str(message)
            }
        }
    }
}

impl std::error::Error for DevicePoolError {}

/// A backend's own load failure with one cause: the memory of its device was
/// in use at that moment, for example by a training job on the same GPU.
///
/// A backend wraps such an error in this type before the error becomes the
/// source of its load error. The lifecycle finds the marker in the source
/// chain and can answer "retry later" without knowing the backend or reading
/// its message. The marker adds nothing to the text of the chain: it displays
/// as the error it wraps and reports that error's source as its own.
#[derive(Debug)]
pub struct DeviceMemoryUnavailable(Box<dyn std::error::Error + Send + Sync>);

impl DeviceMemoryUnavailable {
    pub fn new(error: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> Self {
        Self(error.into())
    }

    /// Whether `error`, or any error in its source chain, carries the marker.
    pub fn is_in_chain(error: &(dyn std::error::Error + 'static)) -> bool {
        std::iter::successors(Some(error), |error| error.source()).any(|error| error.is::<Self>())
    }
}

impl fmt::Display for DeviceMemoryUnavailable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for DeviceMemoryUnavailable {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.source()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::memory::{MemoryAllocationClass, MemoryClaim};

    #[test]
    fn a_denial_counts_what_the_load_needs_beyond_its_plan() {
        let cuda = MemoryDomain::Cuda { device_id: 0 };
        let owner = MemoryOwner::new(2, 0);
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::runtime(
            cuda.clone(),
            owner,
            MemoryAllocationClass::PersistentWeights,
            3_000,
        ));
        // The KV pool the backend asked the engine for while it loaded.
        let refused_kv = [(cuda.clone(), 2_000), (MemoryDomain::Host, 50)];

        let failure = MemoryAdmissionFailure::new(owner, 1, &plan, "no KV memory");
        assert_eq!(failure.requested_bytes(), [(cuda.clone(), 3_000)]);
        let failure = failure.needing(&refused_kv);
        assert_eq!(
            failure.requested_bytes(),
            [(cuda, 5_000), (MemoryDomain::Host, 50)]
        );
        assert!(failure.is_reclaimable());
    }
}
