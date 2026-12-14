//! The model lifecycle's port to signed backend packs, implemented by this
//! host.

use crate::backend_packs_are_offline;
use kapsl_engine_core::runtime::model::BackendPacks;
use std::sync::Arc;

/// The signed backend packs of this process.
///
/// Pack state is process-wide (the offline switch, the activated packs), so
/// every value of this type is the same host.
pub struct SignedBackendPacks;

impl SignedBackendPacks {
    pub fn shared() -> Arc<dyn BackendPacks> {
        Arc::new(Self)
    }
}

impl BackendPacks for SignedBackendPacks {
    fn offline(&self) -> bool {
        backend_packs_are_offline()
    }
}
