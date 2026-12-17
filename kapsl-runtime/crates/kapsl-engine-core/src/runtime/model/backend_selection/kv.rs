//! The settings of the engine's KV memory for one load on a backend pack.

use super::settings::PackSettings;
use crate::runtime::memory::{KvServing, LiveResize};
use kapsl_core::loader::Manifest;
use kapsl_pack_manifest::PackManifest;
use serde_json::{Map, Value};

/// Where a package written for 0.3.2 sets elastic KV: in the settings of
/// its backend, as `live_resize` or as `kv_cache.live_resize`.
const SETTINGS_OF_0_3_2: [&[&str]; 2] = [&["live_resize"], &["kv_cache", "live_resize"]];

/// What the engine does with its KV memory for the model of `manifest` when
/// `pack` serves it with `settings`.
///
/// `metadata.serving.kv` decides. A package written for 0.3.2 sets elastic
/// KV in its backend's settings instead. That is still read, with a warning,
/// and a package that also turns it on there is refused. A value there that
/// is not a 0.3.2 switch is the pack's own business.
///
/// A pack that does not take its KV memory from the engine has no pool to
/// resize: the switch is ignored for it, with a warning, so that one package
/// loads on every host.
pub(super) fn kv_serving_for(
    manifest: &Manifest,
    pack: &PackManifest,
    settings: &PackSettings,
) -> Result<KvServing, String> {
    let declared = KvServing::declared(manifest)?;
    if !pack.capabilities.kv_participation {
        if declared.live_resize.on().is_some() {
            log::warn!(
                "metadata.serving.kv.live_resize is set for model `{}`, but backend pack `{}/{}` \
                 does not take its KV memory from the engine; ignored",
                manifest.project_name,
                pack.backend,
                pack.profile
            );
        }
        return Ok(KvServing::default());
    }
    match (declared.live_resize, setting_of_0_3_2(settings)) {
        (_, None) => Ok(declared),
        (LiveResize::Unset, Some((setting, live_resize))) => {
            log::warn!(
                "model `{}` sets elastic KV with the `{setting}` setting of backend `{}`, as 0.3.2 \
                 packages do; a later release stops reading it, use \
                 metadata.serving.kv.live_resize",
                manifest.project_name,
                pack.backend
            );
            Ok(KvServing { live_resize })
        }
        (_, Some((setting, LiveResize::On(_)))) => Err(format!(
            "metadata.serving.kv.live_resize and the `{setting}` setting of backend `{}` are both \
             set; keep metadata.serving.kv.live_resize",
            pack.backend
        )),
        (_, Some(_)) => Ok(declared),
    }
}

/// `settings` without a 0.3.2 switch, on or off. The switch is the
/// engine's: [`kv_serving_for`] reads it, and no pack is given it or checks
/// it against its schema. A value there that is not a switch stays.
pub(super) fn without_switch_of_0_3_2(settings: &Map<String, Value>) -> Map<String, Value> {
    let mut settings = settings.clone();
    for path in SETTINGS_OF_0_3_2 {
        remove_switch(&mut settings, path);
    }
    settings
}

/// Remove the switch at `path` in `settings`, and an object it leaves empty.
fn remove_switch(settings: &mut Map<String, Value>, path: &[&str]) {
    match path {
        [] => {}
        [key] => {
            if settings
                .get(*key)
                .is_some_and(|value| LiveResize::parse(value, key).is_ok())
            {
                settings.remove(*key);
            }
        }
        [key, rest @ ..] => {
            if let Some(Value::Object(inner)) = settings.get_mut(*key) {
                remove_switch(inner, rest);
                if inner.is_empty() {
                    settings.remove(*key);
                }
            }
        }
    }
}

/// The 0.3.2 switch in `settings`, on or off, with the name of the setting
/// that holds it. Where both places hold one, the one that is on counts.
fn setting_of_0_3_2(settings: &PackSettings) -> Option<(String, LiveResize)> {
    let mut switches = SETTINGS_OF_0_3_2
        .iter()
        .filter_map(|path| {
            let (first, rest) = path.split_first()?;
            let mut value = settings.get(first)?;
            for key in rest {
                value = value.get(key)?;
            }
            let setting = path.join(".");
            let live_resize = LiveResize::parse(value, &setting).ok()?;
            Some((setting, live_resize))
        })
        .collect::<Vec<_>>();
    switches.sort_by_key(|(_, live_resize)| live_resize.on().is_none());
    switches.into_iter().next()
}
