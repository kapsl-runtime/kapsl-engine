//! The backend pack of a model that no route of the serving policy keeps.
//!
//! `kapsl backend-plan`, `kapsl backend ensure` and offline bundles ask here
//! first. A model the serving policy keeps has no pack here, and they go on
//! with the backend-specific routes.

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
/// `manager`. `None` when a route of the serving policy keeps the load.
///
/// `requested` is the backend a load request names. Nothing is installed, and
/// the settings of a load play no part in the choice.
pub(crate) fn routed_pack(
    manager: &BackendManager,
    target: &BackendTarget,
    manifest: &Manifest,
    requested: Option<&BackendRequest>,
) -> Result<Option<RoutedPack>, String> {
    let catalog = Arc::new(SignedPackCatalog::new(manager.clone()));
    let selector = BackendSelector::new(target.clone(), manager.runtime_version())?;
    let routing = PackRouting::new(catalog.clone(), selector);
    let Some(routed) = routing.route_load(manifest, None, requested, &[]) else {
        return Ok(None);
    };
    let route = routed.map_err(|refusal| refusal.to_string())?;
    let (_, entry) = catalog.signed_entry(&route.decision.selected)?;
    Ok(Some(RoutedPack { route, entry }))
}

#[cfg(test)]
mod tests;
