//! The signed index as the pack catalog of the model lifecycle.

use crate::manager::{BackendManager, BackendManagerError, BackendPackManifest, ManagerResult};
use kapsl_engine_core::runtime::model::{
    normalize_architecture, BackendSelector, InstalledPack, PackCatalog, PackRouting, PackSelection,
};
use kapsl_engine_core::runtime::release::runtime_release_version;
use kapsl_hal::device::DeviceInfo;
use kapsl_pack_manifest::{IndexEntry, PackManifest};
use serde_json::Value;
use std::sync::Arc;

/// The packs of this release's signed index that follow backend contract v1.
///
/// An index entry from before the contract is not a candidate: the engine's
/// backend-specific paths still serve it.
pub struct SignedPackCatalog {
    manager: BackendManager,
}

impl SignedPackCatalog {
    pub fn new(manager: BackendManager) -> Self {
        Self { manager }
    }

    /// The pack routing of an engine process on this host: the signed index
    /// of this release as the catalog, and a selector for the release and
    /// the target a load on this host uses (`host_install_target`).
    ///
    /// An `offline` process uses only the packs that are installed. So does
    /// one whose `KAPSL_LAZY_BACKENDS` turns installs at load time off.
    /// Nothing is read or fetched here: the index is read when a load needs
    /// a pack.
    pub fn routing(device_info: &DeviceInfo, offline: bool) -> Result<PackRouting, String> {
        let manager = BackendManager::from_env(crate::installed_packs_only(offline))
            .map_err(|error| error.to_string())?;
        let (target, _) = crate::manager::host_install_target(device_info);
        let selector = BackendSelector::new(target, &runtime_release_version())?;
        Ok(PackRouting::new(Arc::new(Self::new(manager)), selector))
    }

    /// The entry of the signed index that `selection` names: its signed
    /// manifest, and the entry as the manager installs it. A selection that
    /// differs from its entry is refused.
    pub(crate) fn signed_entry(
        &self,
        selection: &PackSelection,
    ) -> Result<(PackManifest, BackendPackManifest), String> {
        let selected = &selection.manifest;
        let (index, bytes, _) = self
            .manager
            .verified_index_material()
            .map_err(|error| error.to_string())?;
        let (contract, _) = contract_entries(&bytes).map_err(|error| error.to_string())?;
        let not_signed = || {
            format!(
                "backend pack {}/{} version {} is not in the signed index of this Kapsl release",
                selected.backend, selected.profile, selected.pack_version
            )
        };
        let signed = contract
            .into_iter()
            .map(|entry| entry.manifest)
            .find(|manifest| identity(manifest) == identity(selected))
            .ok_or_else(not_signed)?;
        if signed != *selected {
            return Err(format!(
                "backend pack {}/{} version {} does not match its entry in the signed index",
                selected.backend, selected.profile, selected.pack_version
            ));
        }
        let entry = index
            .packs
            .into_iter()
            .find(|pack| signed_identity(pack) == identity(&signed))
            .ok_or_else(not_signed)?;
        Ok((signed, entry))
    }
}

impl PackCatalog for SignedPackCatalog {
    fn candidates(&self) -> Result<Vec<PackManifest>, String> {
        let (_, index, _) = self
            .manager
            .verified_index_material()
            .map_err(|error| error.to_string())?;
        let (contract, other) = contract_entries(&index).map_err(|error| error.to_string())?;
        for entry in &other {
            log::debug!(
                "backend index entry {} is not a backend contract v1 pack: {}",
                entry.identity,
                entry.reason
            );
        }
        Ok(contract.into_iter().map(|entry| entry.manifest).collect())
    }

    /// The selection only names the pack. What is installed and returned is
    /// the signed index entry, and a selection that differs from it is
    /// refused.
    fn ensure(&self, selection: &PackSelection) -> Result<InstalledPack, String> {
        let (signed, entry) = self.signed_entry(selection)?;
        let root = self
            .manager
            .ensure_pack(&entry)
            .map_err(|error| error.to_string())?;
        Ok(InstalledPack {
            manifest: signed,
            root,
        })
    }
}

/// What makes a pack one entry of the index.
type PackIdentity<'a> = (&'a str, &'a str, &'a str, &'a str, &'a str, &'a str);

fn identity(pack: &PackManifest) -> PackIdentity<'_> {
    (
        &pack.backend,
        &pack.profile,
        &pack.pack_version,
        &pack.platform,
        normalize_architecture(&pack.architecture),
        pack.accelerator_profile.as_str(),
    )
}

fn signed_identity(pack: &BackendPackManifest) -> PackIdentity<'_> {
    (
        &pack.backend,
        &pack.profile,
        &pack.pack_version,
        &pack.platform,
        normalize_architecture(&pack.architecture),
        &pack.accelerator_profile,
    )
}

/// An index entry that is not a backend contract v1 pack, and why.
#[derive(Debug)]
pub(crate) struct OtherEntry {
    /// `<backend>/<profile>`.
    pub(crate) identity: String,
    pub(crate) reason: String,
}

/// Split the entries of a verified index into backend contract v1 packs and
/// the rest.
///
/// The entries are read from the index bytes, not from the manager's own
/// types, which keep only the fields the manager uses.
pub(crate) fn contract_entries(index: &[u8]) -> ManagerResult<(Vec<IndexEntry>, Vec<OtherEntry>)> {
    let document: Value = serde_json::from_slice(index).map_err(|error| {
        BackendManagerError::new(format!("invalid backend-index.json: {error}"))
    })?;
    let packs = document
        .get("packs")
        .and_then(Value::as_array)
        .ok_or_else(|| BackendManagerError::new("backend index has no list of packs"))?;
    let mut contract = Vec::new();
    let mut other = Vec::new();
    for pack in packs {
        let name = |field: &str| pack.get(field).and_then(Value::as_str).unwrap_or("?");
        let identity = format!("{}/{}", name("backend"), name("profile"));
        match contract_entry(pack.clone()) {
            Ok(entry) => contract.push(entry),
            Err(reason) => other.push(OtherEntry { identity, reason }),
        }
    }
    Ok((contract, other))
}

fn contract_entry(pack: Value) -> Result<IndexEntry, String> {
    let entry: IndexEntry = serde_json::from_value(pack).map_err(|error| error.to_string())?;
    entry.manifest.validate().map_err(|errors| {
        errors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ")
    })?;
    Ok(entry)
}

#[cfg(test)]
pub(crate) mod tests;
