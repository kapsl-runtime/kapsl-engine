//! The backend pack the signed index chooses for a model, for
//! `kapsl backend-plan`, `kapsl backend ensure` and offline bundles.

use crate::manager::{BackendManager, BackendPackManifest, BackendTarget, SignedPackCatalog};
use kapsl_core::loader::Manifest;
use kapsl_engine_core::runtime::model::{BackendRequest, BackendSelector, PackRoute, PackRouting};
use std::sync::Arc;

/// The backend pack chosen for one model from the pack manifests.
pub(crate) struct RoutedPack {
    pub(crate) route: PackRoute,
    /// The pack's entry in the signed index: where its archive is, and what
    /// the archive must hash to.
    pub(crate) entry: BackendPackManifest,
}

impl RoutedPack {
    /// `(backend, profile)`, as bundles and reports identify a pack.
    pub(crate) fn identity(&self) -> (String, String) {
        (self.entry.backend.clone(), self.entry.profile.clone())
    }
}

/// Choose the backend pack of `manifest` on `target` from the signed index of
/// `manager`.
///
/// `requested` is the backend a load request names. The package's placement
/// counts, as for a load that asks for none. Nothing is installed, and the
/// settings of a load play no part in the choice.
pub(crate) fn routed_pack(
    manager: &BackendManager,
    target: &BackendTarget,
    manifest: &Manifest,
    requested: Option<&BackendRequest>,
) -> Result<RoutedPack, String> {
    let catalog = Arc::new(SignedPackCatalog::new(manager.clone()));
    let selector = BackendSelector::new(target.clone(), manager.runtime_version())?;
    let routing = PackRouting::new(catalog.clone(), selector);
    let route = routing
        .route_load(manifest, requested, None, &[])
        .map_err(|refusal| refusal.to_string())?;
    let (_, entry) = catalog.signed_entry(&route.decision.selected)?;
    Ok(RoutedPack { route, entry })
}

#[cfg(test)]
mod tests;
