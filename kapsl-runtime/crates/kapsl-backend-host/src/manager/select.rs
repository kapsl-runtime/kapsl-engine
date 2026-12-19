//! Checking a pack of the signed index against the target it would run on.

use crate::manager::{BackendManager, BackendPackManifest, BackendTarget, ManagerResult};

impl BackendManager {
    pub(crate) fn validate_pack_for_target(
        &self,
        pack: &BackendPackManifest,
        target: &BackendTarget,
    ) -> ManagerResult<()> {
        self.validate_pack_manifest(pack, Some(target))
    }
}
