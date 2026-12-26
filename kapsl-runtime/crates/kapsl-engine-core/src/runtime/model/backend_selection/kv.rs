//! The settings of the engine's KV memory for one load on a backend pack.

use super::PackSettings;
use crate::runtime::memory::KvServing;
use crate::runtime::model::elastic_device_memory;
use kapsl_core::loader::Manifest;
use kapsl_pack_manifest::PackManifest;

/// What the engine does with its KV memory for the model of `manifest` when
/// `pack` serves it. `metadata.serving.kv` decides.
///
/// A pack that does not take its KV memory from the engine has no pool to
/// resize: the switch is ignored for it, with a warning, so that one package
/// loads on every host. The exception is a pack whose device memory can be
/// elastic as a whole ([`elastic_device_memory`]). The switch turns that on.
///
/// Kapsl 0.3.2 read the switch from the backend's own settings too, as
/// `live_resize` or `kv_cache.live_resize`. 0.3.3 still did, with a warning;
/// from 0.3.4 those are the pack's settings like any other, and its schema
/// decides about them.
pub(super) fn kv_serving_for(
    manifest: &Manifest,
    pack: &PackManifest,
    settings: &PackSettings,
) -> Result<KvServing, String> {
    let declared = KvServing::declared(manifest)?;
    if elastic_device_memory(pack, manifest, settings, declared.live_resize).is_some() {
        return Ok(declared);
    }
    if !pack.capabilities.kv_participation {
        if declared.live_resize.on().is_some() {
            log::warn!(
                "metadata.serving.kv.live_resize is set for model `{}`, but backend pack `{}/{}` \
                 takes no memory for it from the engine that can be resized; ignored",
                manifest.project_name,
                pack.backend,
                pack.profile
            );
        }
        return Ok(KvServing::default());
    }
    Ok(declared)
}
