//! Routing one load to the backend pack that serves it.

use super::kv::kv_serving_for;
use super::{
    backend_request_for, AcceleratorPreference, BackendDecision, BackendRequest, BackendSelector,
    InstalledPack, PackCatalog, PackSettingDefaults, PackSettings, SettingOverride,
};
use crate::runtime::memory::KvServing;
use crate::runtime::model::serving_policy::{serving_policy_keeps, validate_model_contract};
use kapsl_core::loader::Manifest;
use kapsl_core::ModelContract;
use kapsl_pack_manifest::PackManifest;
use std::fmt;
use std::sync::Arc;

/// Why a load that no route of the serving policy keeps got no backend pack.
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
    /// Settings the host adds to every load's pack settings.
    defaults: Option<Arc<dyn PackSettingDefaults>>,
}

impl PackRouting {
    pub fn new(catalog: Arc<dyn PackCatalog>, selector: BackendSelector) -> Self {
        Self {
            catalog,
            selector,
            defaults: None,
        }
    }

    /// Add the settings of `defaults` to the settings of every load, under
    /// the load's own overrides.
    pub fn with_setting_defaults(mut self, defaults: Arc<dyn PackSettingDefaults>) -> Self {
        self.defaults = Some(defaults);
        self
    }

    /// Whether some pack of the catalog is made for the model of `manifest`,
    /// on this host or another. `false` when the catalog cannot be read.
    pub(in crate::runtime::model) fn serves(&self, manifest: &Manifest) -> bool {
        let contract = ModelContract::from_manifest(manifest);
        self.catalog
            .candidates()
            .is_ok_and(|candidates| self.selector.any_pack_serves(&candidates, &contract))
    }

    /// Route the load of `manifest` to a backend pack, when no route of the
    /// serving policy keeps it. `None` for a load the policy keeps: it is
    /// planned and loaded there.
    ///
    /// `model_id` is the model the load is for, when it is one model's.
    /// `requested` is the backend the load request names: `auto`, or a
    /// backend by pack id or alias. `overrides` are the operator's pack
    /// settings for this load.
    pub fn route_load(
        &self,
        manifest: &Manifest,
        model_id: Option<u32>,
        requested: Option<&BackendRequest>,
        overrides: &[SettingOverride],
    ) -> Option<Result<PackRoute, PackRouteRefusal>> {
        if serving_policy_keeps(manifest, requested) {
            return None;
        }
        Some(
            self.route(manifest, model_id, requested, overrides)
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
                }),
        )
    }

    /// Choose the pack that serves the model of `manifest`, and read the
    /// settings the package holds for it.
    ///
    /// `load_request` is the backend the load request names. Without one the
    /// package decides, and a package that names none leaves the choice to
    /// the engine. The host's settings for model `model_id` go on top of
    /// the settings the package holds, and `overrides` on top of both.
    pub(in crate::runtime::model) fn route(
        &self,
        manifest: &Manifest,
        model_id: Option<u32>,
        load_request: Option<&BackendRequest>,
        overrides: &[SettingOverride],
    ) -> Result<PackRoute, String> {
        let contract = ModelContract::from_manifest(manifest);
        contract
            .validate()
            .map_err(|error| format!("model `{}`: {error}", manifest.project_name))?;
        let (request, source) = backend_request_for(manifest, load_request)?;
        let candidates = self
            .catalog
            .candidates()
            .map_err(|error| format!("the backend packs of this engine cannot be read: {error}"))?;
        let decision = self
            .selector
            .preferring(AcceleratorPreference::of(manifest))
            .select(&candidates, &contract, &request, source)?;
        let host = self
            .defaults
            .as_deref()
            .map(|defaults| (defaults, model_id));
        let settings =
            PackSettings::for_load(manifest, &decision.selected.manifest, host, overrides)?;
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
