//! The port between the model lifecycle and the backend packs it may use.

use super::PackSelection;
use kapsl_pack_manifest::PackManifest;
use std::path::PathBuf;

/// A pack that is installed and verified, ready for its host.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstalledPack {
    pub manifest: PackManifest,
    /// The directory the pack is installed in. The manifest's `entrypoint`
    /// is relative to it.
    pub root: PathBuf,
}

/// The backend packs this engine may serve models from.
///
/// The model lifecycle chooses among [`Self::candidates`] with a
/// [`BackendSelector`](super::BackendSelector) and has the chosen pack made
/// ready with [`Self::ensure`]. The catalog decides where packs come from
/// and what makes one trusted.
pub trait PackCatalog: Send + Sync {
    /// The manifest of every pack this engine may use, installed or not.
    fn candidates(&self) -> Result<Vec<PackManifest>, String>;

    /// Make the selected pack ready: verify it when it is installed, install
    /// it when the catalog may, and refuse it otherwise.
    fn ensure(&self, selection: &PackSelection) -> Result<InstalledPack, String>;
}
