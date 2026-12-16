//! The settings one load hands to its backend pack.

use super::request::{serving_metadata, BACKEND_METADATA_KEY, BACKEND_PACK_METADATA_KEY};
use kapsl_core::loader::Manifest;
use kapsl_pack_manifest::PackManifest;
use serde_json::{Map, Value};
use std::str::FromStr;

/// One operator override of a pack setting, written `<key>=<value>`.
///
/// A value that is JSON keeps its type (`8`, `true`, `[1, 2]`); anything
/// else is a string. `null` removes the setting.
#[derive(Clone, Debug, PartialEq)]
pub struct SettingOverride {
    pub key: String,
    pub value: Value,
}

impl FromStr for SettingOverride {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (key, value) = text
            .split_once('=')
            .ok_or_else(|| format!("pack setting `{text}` must be written <key>=<value>"))?;
        let key = key.trim();
        if key.is_empty() {
            return Err(format!("pack setting `{text}` has no key"));
        }
        let value =
            serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_string()));
        Ok(Self {
            key: key.to_string(),
            value,
        })
    }
}

/// The settings of one load for its backend pack: the object a package
/// declares under `metadata.serving.<backend id>`, with the operator's
/// overrides on top.
///
/// The engine does not interpret them. The pack checks them against its
/// `settings_schema` when it loads the model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PackSettings(Map<String, Value>);

impl PackSettings {
    /// The settings of `manifest` for `pack`, with `overrides` applied in
    /// order.
    ///
    /// The package's section is named by the pack's backend id or by one of
    /// its aliases. Sections under two names of the same backend are
    /// refused.
    pub fn for_pack(
        manifest: &Manifest,
        pack: &PackManifest,
        overrides: &[SettingOverride],
    ) -> Result<Self, String> {
        let mut settings = declared(manifest, pack)?;
        for SettingOverride { key, value } in overrides {
            if value.is_null() {
                settings.remove(key);
            } else {
                settings.insert(key.clone(), value.clone());
            }
        }
        Ok(Self(settings))
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn as_object(&self) -> &Map<String, Value> {
        &self.0
    }

    pub fn into_object(self) -> Map<String, Value> {
        self.0
    }
}

/// The settings object the package declares for `pack`. Empty when it
/// declares none.
fn declared(manifest: &Manifest, pack: &PackManifest) -> Result<Map<String, Value>, String> {
    let Some(serving) = serving_metadata(manifest)? else {
        return Ok(Map::new());
    };
    let mut found: Option<(&str, &serde_yaml::Value)> = None;
    for name in pack.names() {
        // These two keys of `metadata.serving` name the backend. They are
        // never a pack's section, whatever a pack is called.
        if name == BACKEND_METADATA_KEY || name == BACKEND_PACK_METADATA_KEY {
            continue;
        }
        let Some(section) = serving.get(name) else {
            continue;
        };
        if let Some((other, _)) = found {
            return Err(format!(
                "metadata.serving.{other} and metadata.serving.{name} both hold settings for \
                 backend `{}`; keep one of them",
                pack.backend
            ));
        }
        found = Some((name, section));
    }
    let Some((name, section)) = found else {
        return Ok(Map::new());
    };
    match serde_json::to_value(section) {
        Ok(Value::Object(settings)) => Ok(settings),
        Ok(_) => Err(format!(
            "metadata.serving.{name} must be an object of settings for backend `{}`",
            pack.backend
        )),
        Err(error) => Err(format!(
            "metadata.serving.{name} cannot be read as settings: {error}"
        )),
    }
}
