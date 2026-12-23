//! The settings one load hands to its backend pack.

use super::request::{
    serving_metadata, BACKEND_METADATA_KEY, BACKEND_PACK_METADATA_KEY, PLACEMENT_METADATA_KEY,
};
use crate::runtime::memory::KV_SERVING_KEY;
use jsonschema::paths::{Location, LocationSegment};
use kapsl_core::loader::Manifest;
use kapsl_pack_manifest::PackManifest;
use serde_json::{Map, Value};
use std::fmt;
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

impl fmt::Display for SettingOverride {
    /// `<key>=<value>` with the value as JSON: what [`FromStr`] reads back.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}={}", self.key, self.value)
    }
}

/// Settings the host adds to the settings of one load, between the ones the
/// package declares and the load's own overrides.
///
/// The process entry point implements it for operator settings that reach a
/// pack some other way than as pack settings: flags and environment
/// variables an earlier release read itself. The engine applies what it
/// returns and does not interpret it; the pack's `settings_schema` checks
/// the result as it checks any other setting.
pub trait PackSettingDefaults: Send + Sync {
    /// The overrides for a load on `pack`, given the settings the package
    /// `declared` for it. `model_id` is the model the load is for, when it is
    /// one model's.
    fn for_pack(
        &self,
        model_id: Option<u32>,
        pack: &PackManifest,
        declared: &Map<String, Value>,
    ) -> Vec<SettingOverride>;
}

/// The settings of one load for its backend pack: the object a package
/// declares under `metadata.serving.<backend id>`, with the operator's
/// overrides on top.
///
/// The engine does not interpret them. It refuses the ones the pack's
/// `settings_schema` does not accept before a backend is started, and the
/// pack checks them again when it loads the model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PackSettings(Map<String, Value>);

impl PackSettings {
    /// The settings of `manifest` for `pack`, with `overrides` applied in
    /// order.
    ///
    /// The package's section is named by the pack's backend id or by one of
    /// its aliases. Sections under two names of the same backend are
    /// refused, and so are settings the pack's `settings_schema` does not
    /// accept.
    pub fn for_pack(
        manifest: &Manifest,
        pack: &PackManifest,
        overrides: &[SettingOverride],
    ) -> Result<Self, String> {
        Self::for_load(manifest, pack, None, overrides)
    }

    /// The settings of `manifest` for `pack`, as [`Self::for_pack`] reads
    /// them, with the settings `host` adds for model `model_id` between the
    /// package's and `overrides`.
    pub(super) fn for_load(
        manifest: &Manifest,
        pack: &PackManifest,
        host: Option<(&dyn PackSettingDefaults, Option<u32>)>,
        overrides: &[SettingOverride],
    ) -> Result<Self, String> {
        let mut settings = declared(manifest, pack)?;
        if let Some((defaults, model_id)) = host {
            let added = defaults.for_pack(model_id, pack, &settings);
            apply(&mut settings, &added);
        }
        apply(&mut settings, overrides);
        check(pack, &settings)?;
        Ok(Self(settings))
    }

    /// The overrides that give another process planning the same load of
    /// `manifest` on `pack` these settings: every setting, and `null` for
    /// each other key the package declares or the pack's schema names, which
    /// takes away what that process would add for itself. An isolated
    /// worker gets them on its command line. A key with `=` in it cannot be
    /// written there and is left out: the worker reads it from the package.
    pub(in crate::runtime::model) fn worker_overrides(
        &self,
        manifest: &Manifest,
        pack: &PackManifest,
    ) -> Vec<SettingOverride> {
        let mut overrides: Vec<SettingOverride> = self
            .0
            .iter()
            .map(|(key, value)| SettingOverride {
                key: key.clone(),
                value: value.clone(),
            })
            .collect();
        let declared = declared(manifest, pack).unwrap_or_default();
        let named = pack
            .settings_schema
            .as_ref()
            .and_then(|schema| schema.get("properties"))
            .and_then(Value::as_object);
        let others = declared
            .keys()
            .chain(named.into_iter().flat_map(|properties| properties.keys()));
        for key in others {
            if !overrides.iter().any(|existing| existing.key == *key) {
                overrides.push(SettingOverride {
                    key: key.clone(),
                    value: Value::Null,
                });
            }
        }
        overrides.retain(|setting| !setting.key.contains('='));
        overrides
    }

    /// Settings another process of this engine resolved for `pack` and
    /// handed over whole: the engine that started this one as the pack's
    /// runner. They are held against the pack's `settings_schema` again.
    pub fn resolved(pack: &PackManifest, settings: Map<String, Value>) -> Result<Self, String> {
        check(pack, &settings)?;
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

/// Apply `overrides` to `settings` in order. A `null` value removes the
/// setting.
fn apply(settings: &mut Map<String, Value>, overrides: &[SettingOverride]) {
    for SettingOverride { key, value } in overrides {
        if value.is_null() {
            settings.remove(key);
        } else {
            settings.insert(key.clone(), value.clone());
        }
    }
}

/// The keys of `metadata.serving` that are the engine's own: two name the
/// backend, one says where it runs, one holds the settings of the engine's
/// KV memory. They are never a pack's section, whatever a pack is called.
const ENGINE_KEYS: [&str; 4] = [
    BACKEND_METADATA_KEY,
    BACKEND_PACK_METADATA_KEY,
    PLACEMENT_METADATA_KEY,
    KV_SERVING_KEY,
];

/// How many of a schema's complaints one refusal names.
const NAMED_PROBLEMS: usize = 4;

/// Refuse `settings` that the `settings_schema` of `pack` does not accept.
///
/// The schema is read as JSON Schema draft 2020-12, as the backend contract
/// says. It may point only inside itself: a reference to a URL or to a file
/// is not followed, and such a schema is refused. A pack without a schema
/// is not checked here.
fn check(pack: &PackManifest, settings: &Map<String, Value>) -> Result<(), String> {
    let Some(schema) = &pack.settings_schema else {
        return Ok(());
    };
    let pack_name = format!("{}/{}", pack.backend, pack.profile);
    let validator = jsonschema::options()
        .with_draft(jsonschema::Draft::Draft202012)
        .build(&Value::Object(schema.clone()))
        .map_err(|error| {
            format!("the settings schema of backend pack `{pack_name}` cannot be used: {error}")
        })?;
    let settings = Value::Object(settings.clone());
    let mut problems = validator.iter_errors(&settings).map(|error| {
        let setting = setting_name(error.instance_path());
        if setting.is_empty() {
            error.to_string()
        } else {
            format!("`{setting}`: {error}")
        }
    });
    let named: Vec<String> = problems.by_ref().take(NAMED_PROBLEMS).collect();
    if named.is_empty() {
        return Ok(());
    }
    let more = match problems.count() {
        0 => String::new(),
        more => format!(" (and {more} more)"),
    };
    Err(format!(
        "the settings for backend `{}` are not valid for pack `{pack_name}`: {}{more}",
        pack.backend,
        named.join("; ")
    ))
}

/// The setting at `path`, as a package or an operator writes it: `a.b[0]`.
/// Empty for the settings as a whole.
fn setting_name(path: &Location) -> String {
    let mut name = String::new();
    for segment in path.segments() {
        match segment {
            LocationSegment::Property(key) => {
                if !name.is_empty() {
                    name.push('.');
                }
                name.push_str(&key);
            }
            LocationSegment::Index(index) => name.push_str(&format!("[{index}]")),
        }
    }
    name
}

/// The settings object the package declares for `pack`. Empty when it
/// declares none.
fn declared(manifest: &Manifest, pack: &PackManifest) -> Result<Map<String, Value>, String> {
    let Some(serving) = serving_metadata(manifest)? else {
        return Ok(Map::new());
    };
    let mut found: Option<(&str, &serde_yaml::Value)> = None;
    for name in pack.names() {
        if ENGINE_KEYS.contains(&name) {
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
