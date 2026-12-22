//! Weighted arbitration for memory pressure and admission.

use crate::runtime::memory::MemoryOwner;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use tokio::sync::Mutex as AsyncMutex;

#[derive(Debug, Clone)]
struct PriorityRegistrationRecord {
    owner: MemoryOwner,
    weight: u32,
    /// True from the registration until the model it belongs to is installed
    /// (see [`PriorityArbiter::finish_loading_of`]).
    loading: bool,
}

/// Backend-neutral priority policy built over the authority snapshot.
///
/// Every loaded runtime engine registers its model/replica and target domains,
/// regardless of backend. Candidate ranking therefore applies the same model
/// weight semantics to ONNX host/CUDA, GGUF/native, and provider adapters.
pub(crate) struct PriorityArbiter {
    registrations: Mutex<HashMap<u64, PriorityRegistrationRecord>>,
    next_registration_id: AtomicU64,
    reclamation: AsyncMutex<()>,
    /// Admission also counts the pressure high watermark: set with
    /// `--reclaim-on-pressure`, which is what releases memory above it.
    pressure_admission: AtomicBool,
}

impl PriorityArbiter {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            registrations: Mutex::new(HashMap::new()),
            next_registration_id: AtomicU64::new(1),
            reclamation: AsyncMutex::new(()),
            pressure_admission: AtomicBool::new(false),
        })
    }

    pub(crate) fn set_pressure_admission(&self, on: bool) {
        self.pressure_admission.store(on, Ordering::Relaxed);
    }

    /// Whether a load is refused that would take a device above the
    /// pressure high watermark.
    pub(crate) fn pressure_admission(&self) -> bool {
        self.pressure_admission.load(Ordering::Relaxed)
    }

    pub(crate) fn register(
        self: &Arc<Self>,
        owner: MemoryOwner,
        weight: u32,
    ) -> ModelPriorityLease {
        let registration_id = self.next_registration_id.fetch_add(1, Ordering::Relaxed);
        self.registrations.lock().insert(
            registration_id,
            PriorityRegistrationRecord {
                owner,
                weight: weight.max(1),
                loading: true,
            },
        );
        ModelPriorityLease {
            arbiter: Arc::downgrade(self),
            registration_id,
        }
    }

    pub(crate) async fn lock_reclamation(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.reclamation.lock().await
    }

    /// Priority weight of every model with a loaded engine. A model with
    /// several registrations (replicas, a hot-swap owner) takes the highest.
    pub(crate) fn model_weights(&self) -> HashMap<u32, u32> {
        let mut weights = HashMap::<u32, u32>::new();
        for registration in self.registrations.lock().values() {
            weights
                .entry(registration.owner.model_id)
                .and_modify(|weight| *weight = (*weight).max(registration.weight))
                .or_insert(registration.weight);
        }
        weights
    }

    /// The load of `model_id` is over: it is installed, or its replica is.
    /// Called by the model manager when it installs what a load built. Until
    /// then every registration of the model counts as a load, whatever its
    /// engine has finished.
    pub(crate) fn finish_loading_of(&self, model_id: u32) {
        for registration in self.registrations.lock().values_mut() {
            if registration.owner.model_id == model_id {
                registration.loading = false;
            }
        }
    }

    /// Priority weight of every model whose load is in progress: registered,
    /// and not yet installed. A load that failed has dropped its
    /// registration, and a stopped model was installed long before it
    /// stopped.
    pub(crate) fn loading_weights(&self) -> HashMap<u32, u32> {
        let mut weights = HashMap::<u32, u32>::new();
        for registration in self.registrations.lock().values() {
            if !registration.loading {
                continue;
            }
            weights
                .entry(registration.owner.model_id)
                .and_modify(|weight| *weight = (*weight).max(registration.weight))
                .or_insert(registration.weight);
        }
        weights
    }

    #[cfg(test)]
    fn registration_count(&self) -> usize {
        self.registrations.lock().len()
    }
}

/// RAII membership in the priority registry. Dropping a failed load, unloaded
/// engine, removed replica, or hot-swap owner immediately removes its claim on
/// priority arbitration.
pub(crate) struct ModelPriorityLease {
    arbiter: Weak<PriorityArbiter>,
    registration_id: u64,
}

impl Drop for ModelPriorityLease {
    fn drop(&mut self) {
        if let Some(arbiter) = self.arbiter.upgrade() {
            arbiter.registrations.lock().remove(&self.registration_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_takes_the_highest_weight_of_its_registrations() {
        let arbiter = PriorityArbiter::new();
        let _primary = arbiter.register(MemoryOwner::new(1, 0), 2);
        let _replica = arbiter.register(MemoryOwner::new(1, 1), 5);
        let _other = arbiter.register(MemoryOwner::new(2, 0), 0);
        assert_eq!(arbiter.model_weights(), HashMap::from([(1, 5), (2, 1)]));
    }

    #[test]
    fn registration_lifetime_is_raii() {
        let arbiter = PriorityArbiter::new();
        let lease = arbiter.register(MemoryOwner::new(1, 0), 1);
        assert_eq!(arbiter.registration_count(), 1);
        drop(lease);
        assert_eq!(arbiter.registration_count(), 0);
    }
}
