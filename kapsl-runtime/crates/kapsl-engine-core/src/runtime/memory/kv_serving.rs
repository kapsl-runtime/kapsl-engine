//! What a package asks of the engine's KV memory, for any backend.
//!
//! `metadata.serving.kv` holds the settings the engine itself acts on. It is
//! not the section of a backend: no backend's settings are read from it.

use kapsl_core::loader::Manifest;
use serde_json::Value;
use std::time::Duration;

/// The key of `metadata.serving` that holds these settings.
pub const KV_SERVING_KEY: &str = "kv";
const LIVE_RESIZE_KEY: &str = "live_resize";

/// A pool grows once this share of it is in use.
pub const DEFAULT_KV_GROW_UTILIZATION_PERCENT: u64 = 80;
/// A pool shrinks once no more than this share of it was in use for
/// [`DEFAULT_KV_SHRINK_IDLE`].
pub const DEFAULT_KV_SHRINK_UTILIZATION_PERCENT: u64 = 25;
pub const DEFAULT_KV_SHRINK_IDLE: Duration = Duration::from_secs(60);
const MAX_SHRINK_IDLE_SECONDS: u64 = 3600;

/// What a package says about elastic KV: whether the KV pool of its backend
/// holds what its sequences use, and grows and shrinks while the model runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LiveResize {
    /// Nothing. Memory the engine keeps itself is elastic where the device
    /// can hold elastic pools (`MemoryAuthority::engine_kv_resize`). A backend
    /// that registers its own pool chooses, and the engine resizes one that
    /// can be resized.
    #[default]
    Unset,
    /// The pool keeps its size.
    Off,
    /// The pool is resized, in this way.
    On(KvLiveResize),
}

impl LiveResize {
    /// Read a `live_resize` value written at `path`: `true`, `false`, or an
    /// object with `enabled`, `maximum_concurrency`,
    /// `grow_utilization_percent`, `shrink_utilization_percent` and
    /// `shrink_idle_seconds`.
    pub fn parse(raw: &Value, path: &str) -> Result<Self, String> {
        Ok(KvLiveResize::parse(raw, path)?.map_or(Self::Off, Self::On))
    }

    /// How the pool is resized, when the package turns elastic KV on.
    pub fn on(&self) -> Option<&KvLiveResize> {
        match self {
            Self::On(live_resize) => Some(live_resize),
            Self::Unset | Self::Off => None,
        }
    }
}

/// How an elastic KV pool is resized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvLiveResize {
    /// The most requests at once the pool may grow to hold. `None` leaves
    /// the size of the pool's range to the backend.
    pub maximum_concurrency: Option<usize>,
    /// The pool grows once this share of it is in use.
    pub grow_utilization_percent: u64,
    /// The pool shrinks once no more than this share of it was in use for
    /// `shrink_idle`.
    pub shrink_utilization_percent: u64,
    /// How long memory stays unused before the pool gives it back.
    pub shrink_idle: Duration,
}

impl Default for KvLiveResize {
    fn default() -> Self {
        Self {
            maximum_concurrency: None,
            grow_utilization_percent: DEFAULT_KV_GROW_UTILIZATION_PERCENT,
            shrink_utilization_percent: DEFAULT_KV_SHRINK_UTILIZATION_PERCENT,
            shrink_idle: DEFAULT_KV_SHRINK_IDLE,
        }
    }
}

impl KvLiveResize {
    /// [`LiveResize::parse`], with `None` for off.
    fn parse(raw: &Value, path: &str) -> Result<Option<Self>, String> {
        let mut resize = Self::default();
        if let Some(enabled) = raw.as_bool() {
            return Ok(enabled.then_some(resize));
        }
        let object = raw
            .as_object()
            .ok_or_else(|| format!("{path} must be a boolean or an object"))?;
        let mut enabled = true;
        for (key, value) in object {
            let field = format!("{path}.{key}");
            let positive = || {
                value
                    .as_u64()
                    .filter(|number| *number > 0)
                    .ok_or_else(|| format!("{field} must be a positive integer"))
            };
            match key.as_str() {
                "enabled" => {
                    enabled = value
                        .as_bool()
                        .ok_or_else(|| format!("{field} must be a boolean"))?;
                }
                "maximum_concurrency" => {
                    let maximum = usize::try_from(positive()?)
                        .map_err(|_| format!("{field} is too large"))?;
                    resize.maximum_concurrency = Some(maximum);
                }
                "grow_utilization_percent" => resize.grow_utilization_percent = positive()?,
                "shrink_utilization_percent" => {
                    resize.shrink_utilization_percent = value
                        .as_u64()
                        .ok_or_else(|| format!("{field} must be a non-negative integer"))?;
                }
                "shrink_idle_seconds" => {
                    let seconds = positive()?;
                    if seconds > MAX_SHRINK_IDLE_SECONDS {
                        return Err(format!("{field} must not exceed {MAX_SHRINK_IDLE_SECONDS}"));
                    }
                    resize.shrink_idle = Duration::from_secs(seconds);
                }
                _ => {
                    return Err(format!(
                        "{field} is not supported; expected enabled, maximum_concurrency, \
                         grow_utilization_percent, shrink_utilization_percent or \
                         shrink_idle_seconds"
                    ));
                }
            }
        }
        if !enabled {
            if object.len() != 1 {
                return Err(format!(
                    "{path} cannot configure a resize when enabled is false"
                ));
            }
            return Ok(None);
        }
        if resize.grow_utilization_percent > 100
            || resize.shrink_utilization_percent >= resize.grow_utilization_percent
        {
            return Err(format!(
                "{path} requires 0 <= shrink_utilization_percent < grow_utilization_percent <= 100"
            ));
        }
        Ok(Some(resize))
    }
}

/// `metadata.serving.kv` of one package.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvServing {
    pub live_resize: LiveResize,
}

impl KvServing {
    /// What `manifest` sets under `metadata.serving.kv`.
    pub fn declared(manifest: &Manifest) -> Result<Self, String> {
        let Some(section) = manifest
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.get("serving"))
            .and_then(|serving| serving.get(KV_SERVING_KEY))
        else {
            return Ok(Self::default());
        };
        let path = format!("metadata.serving.{KV_SERVING_KEY}");
        let section = match serde_json::to_value(section) {
            Ok(Value::Object(section)) => section,
            Ok(_) => return Err(format!("{path} must be an object")),
            Err(error) => return Err(format!("{path} cannot be read: {error}")),
        };
        if let Some(key) = section.keys().find(|key| *key != LIVE_RESIZE_KEY) {
            return Err(format!(
                "{path}.{key} is not supported; expected {LIVE_RESIZE_KEY}"
            ));
        }
        let Some(raw) = section.get(LIVE_RESIZE_KEY) else {
            return Ok(Self::default());
        };
        let live_resize = LiveResize::parse(raw, &format!("{path}.{LIVE_RESIZE_KEY}"))?;
        Ok(Self { live_resize })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn package(metadata: &str) -> Manifest {
        Manifest {
            project_name: "test-model".to_string(),
            framework: "gguf".to_string(),
            version: "1.0.0".to_string(),
            created_at: String::new(),
            model_file: "model.gguf".to_string(),
            format: None,
            model_type: None,
            task: None,
            metadata: (!metadata.is_empty())
                .then(|| yaml_serde::from_str(metadata).expect("metadata YAML")),
            hardware_requirements: kapsl_core::HardwareRequirements::default(),
            cron_jobs: Vec::new(),
        }
    }

    fn declared(kv: &str) -> Result<LiveResize, String> {
        KvServing::declared(&package(&format!("serving:\n  kv:\n{kv}"))).map(|kv| kv.live_resize)
    }

    #[test]
    fn the_switch_is_a_boolean_or_an_object_of_thresholds() {
        let on = |live_resize: KvLiveResize| Ok(LiveResize::On(live_resize));
        assert_eq!(
            declared("    live_resize: true\n"),
            on(KvLiveResize::default())
        );
        assert_eq!(declared("    live_resize: false\n"), Ok(LiveResize::Off));
        assert_eq!(
            declared("    live_resize:\n      enabled: false\n"),
            Ok(LiveResize::Off)
        );
        assert_eq!(
            declared(
                "    live_resize:\n      maximum_concurrency: 16\n      \
                 grow_utilization_percent: 70\n      shrink_utilization_percent: 10\n      \
                 shrink_idle_seconds: 15\n"
            ),
            on(KvLiveResize {
                maximum_concurrency: Some(16),
                grow_utilization_percent: 70,
                shrink_utilization_percent: 10,
                shrink_idle: Duration::from_secs(15),
            })
        );
        // An object turns the switch on, and what it leaves out is the
        // default.
        assert_eq!(
            declared("    live_resize:\n      shrink_idle_seconds: 5\n"),
            on(KvLiveResize {
                shrink_idle: Duration::from_secs(5),
                ..KvLiveResize::default()
            })
        );
    }

    #[test]
    fn a_package_that_does_not_set_the_switch_declares_nothing() {
        for metadata in [
            "",
            "author: someone\n",
            "serving:\n  backend: auto\n",
            "serving:\n  kv: {}\n",
        ] {
            assert_eq!(
                KvServing::declared(&package(metadata)),
                Ok(KvServing::default()),
                "{metadata:?}"
            );
        }
    }

    #[test]
    fn a_switch_that_cannot_be_read_is_refused() {
        for (kv, expected) in [
            (
                "    live_resize: 5\n",
                "metadata.serving.kv.live_resize must be a boolean or an object",
            ),
            (
                "    live_resizes: true\n",
                "metadata.serving.kv.live_resizes is not supported; expected live_resize",
            ),
            (
                "    live_resize:\n      enabled: yes please\n",
                "metadata.serving.kv.live_resize.enabled must be a boolean",
            ),
            (
                "    live_resize:\n      maximum_concurrency: 0\n",
                "metadata.serving.kv.live_resize.maximum_concurrency must be a positive integer",
            ),
            (
                "    live_resize:\n      shrink_idle_seconds: 3601\n",
                "metadata.serving.kv.live_resize.shrink_idle_seconds must not exceed 3600",
            ),
            (
                "    live_resize:\n      enabled: false\n      shrink_idle_seconds: 5\n",
                "metadata.serving.kv.live_resize cannot configure a resize when enabled is false",
            ),
            (
                "    live_resize:\n      grow_utilization_percent: 101\n",
                "metadata.serving.kv.live_resize requires 0 <= shrink_utilization_percent < \
                 grow_utilization_percent <= 100",
            ),
            (
                "    live_resize:\n      shrink_utilization_percent: 80\n",
                "metadata.serving.kv.live_resize requires 0 <= shrink_utilization_percent < \
                 grow_utilization_percent <= 100",
            ),
            (
                "    live_resize:\n      window: 3\n",
                "metadata.serving.kv.live_resize.window is not supported; expected enabled, \
                 maximum_concurrency, grow_utilization_percent, shrink_utilization_percent or \
                 shrink_idle_seconds",
            ),
        ] {
            assert_eq!(declared(kv), Err(expected.to_string()), "{kv:?}");
        }
        assert_eq!(
            KvServing::declared(&package("serving:\n  kv: on\n")),
            Err("metadata.serving.kv must be an object".to_string())
        );
    }
}
