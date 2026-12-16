//! The port between the model lifecycle and the host of signed backend packs.
//!
//! A backend pack is a signed, separately installed backend build, chosen
//! for each load by [`PackRouting`](super::PackRouting). The pack host
//! implements [`BackendPacks`]; the process entry point hands the
//! implementation to [`RuntimeResources`](crate::runtime::resources::RuntimeResources).

/// What the model lifecycle needs from the host of signed backend packs.
pub trait BackendPacks: Send + Sync {
    /// Whether packs may only come from what is already installed. An isolated
    /// worker inherits the answer from the process that starts it.
    fn offline(&self) -> bool;
}

/// A process without signed backend packs, for tests.
#[cfg(any(test, feature = "test-util"))]
pub struct NoBackendPacks;

#[cfg(any(test, feature = "test-util"))]
impl NoBackendPacks {
    pub fn shared() -> std::sync::Arc<dyn BackendPacks> {
        std::sync::Arc::new(Self)
    }
}

#[cfg(any(test, feature = "test-util"))]
impl BackendPacks for NoBackendPacks {
    fn offline(&self) -> bool {
        false
    }
}
