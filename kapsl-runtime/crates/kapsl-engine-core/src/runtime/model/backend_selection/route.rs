//! Routing one load to the backend pack that serves it.

use super::kv::kv_serving_for;
use super::{
    backend_request_for, package_placement, AcceleratorPreference, BackendDecision, BackendRequest,
    BackendSelector, InstalledPack, PackCatalog, PackSettings, SettingOverride,
};
use crate::runtime::memory::KvServing;
use crate::runtime::model::package_manifest::validate_model_contract;
use crate::runtime::resources::Placement;
use kapsl_core::loader::Manifest;
use kapsl_core::ModelContract;
use kapsl_pack_manifest::PackManifest;
use std::fmt;
use std::sync::Arc;

/// Why a load got no backend pack.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PackRouteRefusal {
    /// The package is not a model the engine serves at all: the load names
    /// no backend, no pack is made for the model, and the model contract
    /// refuses it (a PyTorch weight file, a model file without an
    /// extension). The text is the contract's.
    Contract(String),
    /// No pack could be chosen for the model. The text is the selector's.
    Selection(String),
}

impl fmt::Display for PackRouteRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract(reason) | Self::Selection(reason) => formatter.write_str(reason),
        }
    }
}

impl std::error::Error for PackRouteRefusal {}

/// The backend packs a load planner may route loads to, and how it chooses
/// among them.
#[derive(Clone)]
pub struct PackRouting {
    catalog: Arc<dyn PackCatalog>,
    selector: BackendSelector,
}

impl PackRouting {
    pub fn new(catalog: Arc<dyn PackCatalog>, selector: BackendSelector) -> Self {
        Self { catalog, selector }
    }

    /// Whether some pack of the catalog is made for the model of `manifest`,
    /// on this host or another. `false` when the catalog cannot be read.
    pub(in crate::runtime::model) fn serves(&self, manifest: &Manifest) -> bool {
        let contract = ModelContract::from_manifest(manifest);
        self.catalog
            .candidates()
            .is_ok_and(|candidates| self.selector.any_pack_serves(&candidates, &contract))
    }

    /// Route the load of `manifest` to a backend pack.
    ///
    /// `requested` is the backend the load request names: `auto`, or a
    /// backend by pack id or alias. `placement` is where the load request
    /// asks the backend to run. `overrides` are the operator's pack
    /// settings for this load.
    pub fn route_load(
        &self,
        manifest: &Manifest,
        requested: Option<&BackendRequest>,
        placement: Option<Placement>,
        overrides: &[SettingOverride],
    ) -> Result<PackRoute, PackRouteRefusal> {
        self.route(manifest, requested, placement, overrides)
            .map_err(|error| {
                // A load that names no backend, for a model no pack is made
                // for, may be for a file the model contract refuses with a
                // better explanation.
                let names_a_backend = backend_request_for(manifest, requested)
                    .is_ok_and(|(request, _)| request.pack_id().is_some());
                if !names_a_backend && !self.serves(manifest) {
                    if let Err(contract) = validate_model_contract(manifest) {
                        return PackRouteRefusal::Contract(contract);
                    }
                }
                PackRouteRefusal::Selection(error)
            })
    }

    /// Choose the pack that serves the model of `manifest`, and read the
    /// settings the package holds for it.
    ///
    /// `load_request` is the backend the load request names. Without one the
    /// package decides, and a package that names none leaves the choice to
    /// the engine. `placement` is the one the load request asks for, else
    /// the package's (`metadata.serving.placement`). `overrides` go on top of
    /// the settings the package holds.
    pub(in crate::runtime::model) fn route(
        &self,
        manifest: &Manifest,
        load_request: Option<&BackendRequest>,
        placement: Option<Placement>,
        overrides: &[SettingOverride],
    ) -> Result<PackRoute, String> {
        let contract = ModelContract::from_manifest(manifest);
        contract
            .validate()
            .map_err(|error| format!("model `{}`: {error}", manifest.project_name))?;
        let (request, source) = backend_request_for(manifest, load_request)?;
        let placement = match placement {
            Some(asked) => Some(asked),
            None => package_placement(manifest)?,
        };
        let candidates = self
            .catalog
            .candidates()
            .map_err(|error| format!("the backend packs of this engine cannot be read: {error}"))?;
        let decision = self
            .selector
            .preferring(AcceleratorPreference::of(manifest))
            .placing(placement)
            .select(&candidates, &contract, &request, source)?;
        let settings = PackSettings::for_pack(manifest, &decision.selected.manifest, overrides)?;
        let kv = kv_serving_for(manifest, &decision.selected.manifest, &settings)?;
        Ok(PackRoute {
            decision,
            settings,
            kv,
            catalog: Arc::clone(&self.catalog),
        })
    }
}

/// The backend pack one load runs on: which pack, why, and with which
/// settings.
#[derive(Clone)]
pub struct PackRoute {
    pub decision: BackendDecision,
    pub settings: PackSettings,
    /// What the engine does with its KV memory for the model. These are
    /// the engine's settings, not the pack's.
    pub kv: KvServing,
    /// The catalog the pack was chosen from. It makes the pack ready when
    /// the model loads.
    catalog: Arc<dyn PackCatalog>,
}

impl PackRoute {
    /// The signed manifest of the pack.
    pub fn pack(&self) -> &PackManifest {
        &self.decision.selected.manifest
    }

    /// `<backend>/<profile>`, as messages name the pack.
    pub fn pack_name(&self) -> String {
        format!("{}/{}", self.pack().backend, self.pack().profile)
    }

    /// Make the pack ready for its host: verify it when it is installed and
    /// install it when the catalog may.
    pub(in crate::runtime::model) fn install(&self) -> Result<InstalledPack, String> {
        self.catalog.ensure(&self.decision.selected)
    }

    /// Whether `other` is the same pack with the same settings.
    pub(in crate::runtime::model) fn same_pack_and_settings(&self, other: &Self) -> bool {
        self.decision.selected == other.decision.selected
            && self.settings == other.settings
            && self.kv == other.kv
    }
}

impl std::fmt::Debug for PackRoute {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PackRoute")
            .field("decision", &self.decision)
            .field("settings", &self.settings)
            .field("kv", &self.kv)
            .finish_non_exhaustive()
    }
}
