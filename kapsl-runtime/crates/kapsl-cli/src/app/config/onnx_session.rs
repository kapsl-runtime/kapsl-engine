//! ONNX Runtime settings given the way earlier releases read them: the
//! `--onnx-*` flags, `--onnx-model-tuning` and the `KAPSL_ORT_*` variables.
//!
//! The engine no longer runs ONNX Runtime itself. A backend pack does, and
//! takes these settings as its `onnx_tuning` pack setting. This module turns
//! the old flags and variables into that setting, on top of what the package
//! declares and under the load's own `--pack-setting` overrides. Settings
//! come from five layers, each overriding the previous: auto-derived
//! defaults, the package's `onnx_tuning`, environment variables,
//! command-line flags, and `--onnx-model-tuning` specs (`*` before a model's
//! own). The flags and variables are deprecated and go in the release after
//! 0.3.3.

use crate::app::cli::Args;
use crate::app::config::constants::{
    MODEL_PEAK_CONCURRENCY_ENV, ORT_BUCKET_DIM_GRANULARITY_ENV, ORT_BUCKET_MAX_DIMS_ENV,
    ORT_DISABLE_CPU_MEM_ARENA_ENV, ORT_INTRA_OP_THREADS_ENV, ORT_MEMORY_PATTERN_ENV,
    ORT_SESSION_BUCKETS_ENV,
};
use kapsl_engine_core::runtime::config::{logical_cpu_cores, optional_env_var};
use kapsl_engine_core::runtime::model::{PackManifest, PackSettingDefaults, SettingOverride};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// The pack setting the old flags and variables become.
const ONNX_TUNING_SETTING: &str = "onnx_tuning";

/// ONNX Runtime session settings for one model. `None` leaves a setting to
/// the layer below, and to the pack when no layer sets it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct OnnxRuntimeTuning {
    pub(crate) memory_pattern: Option<bool>,
    pub(crate) disable_cpu_mem_arena: Option<bool>,
    pub(crate) session_buckets: Option<usize>,
    pub(crate) bucket_dim_granularity: Option<usize>,
    pub(crate) bucket_max_dims: Option<usize>,
    pub(crate) peak_concurrency_hint: Option<u32>,
    /// Intra-op threads of each ONNX Runtime session. A pack opens up to
    /// `peak_concurrency_hint` sessions, each with a thread pool of its own.
    pub(crate) intra_op_threads: Option<usize>,
}

impl OnnxRuntimeTuning {
    fn is_empty(&self) -> bool {
        self == &Self::default()
    }

    /// The settings this layer sets, as the pack's `onnx_tuning` names them.
    fn settings(&self) -> Map<String, Value> {
        let mut settings = Map::new();
        let mut set = |key: &str, value: Option<Value>| {
            if let Some(value) = value {
                settings.insert(key.to_string(), value);
            }
        };
        set("memory_pattern", self.memory_pattern.map(Value::from));
        set(
            "disable_cpu_mem_arena",
            self.disable_cpu_mem_arena.map(Value::from),
        );
        set("session_buckets", self.session_buckets.map(Value::from));
        set(
            "bucket_dim_granularity",
            self.bucket_dim_granularity.map(Value::from),
        );
        set("bucket_max_dims", self.bucket_max_dims.map(Value::from));
        set(
            "peak_concurrency_hint",
            self.peak_concurrency_hint.map(Value::from),
        );
        set("intra_op_threads", self.intra_op_threads.map(Value::from));
        settings
    }
}

pub(crate) fn merge_onnx_runtime_tuning(
    base: &OnnxRuntimeTuning,
    overrides: &OnnxRuntimeTuning,
) -> OnnxRuntimeTuning {
    OnnxRuntimeTuning {
        memory_pattern: overrides.memory_pattern.or(base.memory_pattern),
        disable_cpu_mem_arena: overrides
            .disable_cpu_mem_arena
            .or(base.disable_cpu_mem_arena),
        session_buckets: overrides.session_buckets.or(base.session_buckets),
        bucket_dim_granularity: overrides
            .bucket_dim_granularity
            .or(base.bucket_dim_granularity),
        bucket_max_dims: overrides.bucket_max_dims.or(base.bucket_max_dims),
        peak_concurrency_hint: overrides
            .peak_concurrency_hint
            .or(base.peak_concurrency_hint),
        intra_op_threads: overrides.intra_op_threads.or(base.intra_op_threads),
    }
}

/// The `onnx_tuning` setting this process adds to every load on a pack that
/// takes one.
#[derive(Debug, Clone, Default)]
pub(crate) struct OnnxSessionConfigProfile {
    /// What the engine derives from `--batch-size` and the host. It sits
    /// under the package's own settings.
    pub(crate) auto: OnnxRuntimeTuning,
    /// What the operator set for every model: variables, flags and `*`
    /// specs.
    pub(crate) global: OnnxRuntimeTuning,
    /// What the operator set for one model.
    pub(crate) per_model: HashMap<u32, OnnxRuntimeTuning>,
    /// The deprecated flags and variables the operator gave, for the
    /// warning.
    pub(crate) deprecated: Vec<String>,
}

impl OnnxSessionConfigProfile {
    /// The `onnx_tuning` of model `model_id`: the automatic settings, then
    /// `declared`, the package's, then the operator's. Unset (`null`)
    /// entries are left out.
    pub(crate) fn onnx_tuning(
        &self,
        model_id: Option<u32>,
        declared: Option<&Map<String, Value>>,
    ) -> Map<String, Value> {
        let mut tuning = self.auto.settings();
        if let Some(declared) = declared {
            tuning.extend(declared.clone());
        }
        tuning.extend(self.global.settings());
        if let Some(model) = model_id.and_then(|id| self.per_model.get(&id)) {
            tuning.extend(model.settings());
        }
        tuning.retain(|_, value| !value.is_null());
        tuning
    }

    /// Say once which deprecated flags and variables were given, and what
    /// replaces them.
    pub(crate) fn warn_deprecated(&self) {
        if self.deprecated.is_empty() {
            return;
        }
        log::warn!(
            "{} {} deprecated and will be removed in the release after 0.3.3. ONNX models run \
             on the `onnx` backend pack, which takes these settings as its `onnx_tuning` \
             setting: `--pack-setting 'onnx_tuning={{\"session_buckets\":8}}'` for a load, or \
             `metadata.serving.onnx.onnx_tuning` in the package.",
            self.deprecated.join(", "),
            if self.deprecated.len() == 1 {
                "is"
            } else {
                "are"
            }
        );
    }
}

/// Whether `pack` takes an `onnx_tuning` setting: its settings schema names
/// one.
fn takes_onnx_tuning(pack: &PackManifest) -> bool {
    pack.settings_schema
        .as_ref()
        .and_then(|schema| schema.get("properties"))
        .and_then(Value::as_object)
        .is_some_and(|properties| properties.contains_key(ONNX_TUNING_SETTING))
}

impl PackSettingDefaults for OnnxSessionConfigProfile {
    fn for_pack(
        &self,
        model_id: Option<u32>,
        pack: &PackManifest,
        declared: &Map<String, Value>,
    ) -> Vec<SettingOverride> {
        if !takes_onnx_tuning(pack) {
            return Vec::new();
        }
        let declared = match declared.get(ONNX_TUNING_SETTING) {
            None | Some(Value::Null) => None,
            Some(Value::Object(tuning)) => Some(tuning),
            // Not an object: the pack's schema refuses the package's own
            // value, so leave it as it is.
            Some(_) => return Vec::new(),
        };
        vec![SettingOverride {
            key: ONNX_TUNING_SETTING.to_string(),
            value: Value::Object(self.onnx_tuning(model_id, declared)),
        }]
    }
}

/// Parse a positive integer tuning value, clamping to at least 1.
///
/// `label` names the setting in the error message -- the canonical key for a
/// `--onnx-model-tuning` pair, or the variable name for an env override.
fn parse_positive_setting<T>(label: &str, value: &str) -> Result<T, String>
where
    T: std::str::FromStr + Ord + From<u8>,
    <T as std::str::FromStr>::Err: std::fmt::Display,
{
    value
        .trim()
        .parse::<T>()
        .map(|parsed| parsed.max(T::from(1u8)))
        .map_err(|e| format!("invalid {} '{}': {}", label, value, e))
}

pub(crate) fn parse_bool_literal(value: &str) -> Result<bool, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("invalid boolean '{}'", value)),
    }
}

pub(crate) fn apply_onnx_tuning_pair(
    target: &mut OnnxRuntimeTuning,
    key: &str,
    value: &str,
) -> Result<(), String> {
    let normalized = key.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "memory_pattern" | "mem_pattern" => {
            target.memory_pattern = Some(parse_bool_literal(value)?);
        }
        "disable_cpu_mem_arena" | "cpu_mem_arena_disabled" => {
            target.disable_cpu_mem_arena = Some(parse_bool_literal(value)?);
        }
        "session_buckets" => {
            target.session_buckets = Some(parse_positive_setting("session_buckets", value)?);
        }
        "bucket_dim_granularity" => {
            target.bucket_dim_granularity =
                Some(parse_positive_setting("bucket_dim_granularity", value)?);
        }
        "bucket_max_dims" => {
            target.bucket_max_dims = Some(parse_positive_setting("bucket_max_dims", value)?);
        }
        "peak_concurrency" | "peak_concurrency_hint" => {
            target.peak_concurrency_hint = Some(parse_positive_setting("peak_concurrency", value)?);
        }
        "intra_op_threads" | "intra_threads" => {
            target.intra_op_threads = Some(parse_positive_setting("intra_op_threads", value)?);
        }
        other => {
            return Err(format!(
                "unknown ONNX tuning key '{}'; expected one of memory_pattern, disable_cpu_mem_arena, session_buckets, bucket_dim_granularity, bucket_max_dims, peak_concurrency, intra_op_threads",
                other
            ));
        }
    }
    Ok(())
}

pub(crate) fn parse_env_bool_override(name: &str) -> Result<Option<bool>, String> {
    optional_env_var(name)
        .map(|value| parse_bool_literal(&value))
        .transpose()
}

fn parse_env_positive_override<T>(name: &str) -> Result<Option<T>, String>
where
    T: std::str::FromStr + Ord + From<u8>,
    <T as std::str::FromStr>::Err: std::fmt::Display,
{
    optional_env_var(name)
        .map(|value| parse_positive_setting(name, &value))
        .transpose()
}

pub(crate) fn auto_onnx_runtime_tuning(args: &Args) -> OnnxRuntimeTuning {
    let batch_size = args.batch_size.max(1);
    let session_pool = batch_size.min(logical_cpu_cores().max(1)).clamp(1, 4);
    let session_buckets = batch_size.clamp(4, 8);
    OnnxRuntimeTuning {
        memory_pattern: Some(true),
        disable_cpu_mem_arena: Some(false),
        session_buckets: Some(session_buckets),
        bucket_dim_granularity: Some(64),
        bucket_max_dims: Some(4),
        peak_concurrency_hint: Some(session_pool as u32),
        // ONNX Runtime's own default (one thread per physical core) unless
        // the operator sets a count: a lower one never measured faster.
        intra_op_threads: None,
    }
}

/// The ONNX settings of the environment, and the variables that set them.
pub(crate) fn env_onnx_runtime_tuning() -> Result<(OnnxRuntimeTuning, Vec<String>), String> {
    let tuning = OnnxRuntimeTuning {
        memory_pattern: parse_env_bool_override(ORT_MEMORY_PATTERN_ENV)?,
        disable_cpu_mem_arena: parse_env_bool_override(ORT_DISABLE_CPU_MEM_ARENA_ENV)?,
        session_buckets: parse_env_positive_override(ORT_SESSION_BUCKETS_ENV)?,
        bucket_dim_granularity: parse_env_positive_override(ORT_BUCKET_DIM_GRANULARITY_ENV)?,
        bucket_max_dims: parse_env_positive_override(ORT_BUCKET_MAX_DIMS_ENV)?,
        peak_concurrency_hint: parse_env_positive_override(MODEL_PEAK_CONCURRENCY_ENV)?,
        intra_op_threads: parse_env_positive_override(ORT_INTRA_OP_THREADS_ENV)?,
    };
    let given = [
        ORT_MEMORY_PATTERN_ENV,
        ORT_DISABLE_CPU_MEM_ARENA_ENV,
        ORT_SESSION_BUCKETS_ENV,
        ORT_BUCKET_DIM_GRANULARITY_ENV,
        ORT_BUCKET_MAX_DIMS_ENV,
        MODEL_PEAK_CONCURRENCY_ENV,
        ORT_INTRA_OP_THREADS_ENV,
    ]
    .into_iter()
    .filter(|name| optional_env_var(name).is_some())
    .map(str::to_string)
    .collect();
    Ok((tuning, given))
}

pub(crate) fn parse_onnx_model_tuning_spec(
    spec: &str,
) -> Result<(Option<u32>, OnnxRuntimeTuning), String> {
    let (selector_raw, config_raw) = spec.split_once(':').ok_or_else(|| {
        format!(
            "invalid --onnx-model-tuning '{}': expected '<model_id|*>:k=v[,k=v...]'",
            spec
        )
    })?;
    let selector = selector_raw.trim();
    let model_id = if selector == "*" {
        None
    } else {
        Some(
            selector
                .parse::<u32>()
                .map_err(|e| format!("invalid model selector '{}': {}", selector, e))?,
        )
    };

    let mut tuning = OnnxRuntimeTuning::default();
    for pair in config_raw.split(',') {
        let trimmed = pair.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (key, value) = trimmed
            .split_once('=')
            .ok_or_else(|| format!("invalid tuning pair '{}': expected k=v", trimmed))?;
        apply_onnx_tuning_pair(&mut tuning, key, value)?;
    }

    Ok((model_id, tuning))
}

pub(crate) fn build_onnx_session_config_profile(
    args: &Args,
) -> Result<OnnxSessionConfigProfile, String> {
    let (env_tuning, mut deprecated) = env_onnx_runtime_tuning()?;
    let cli_tuning = OnnxRuntimeTuning {
        memory_pattern: args.onnx_memory_pattern,
        disable_cpu_mem_arena: args.onnx_disable_cpu_mem_arena,
        session_buckets: args.onnx_session_buckets,
        bucket_dim_granularity: args.onnx_bucket_dim_granularity,
        bucket_max_dims: args.onnx_bucket_max_dims,
        peak_concurrency_hint: args.onnx_peak_concurrency_hint,
        intra_op_threads: args.onnx_intra_op_threads,
    };
    if !cli_tuning.is_empty() {
        deprecated.push("the --onnx-* flags".to_string());
    }
    if !args.onnx_model_tuning.is_empty() {
        deprecated.push("--onnx-model-tuning".to_string());
    }
    let mut profile = OnnxSessionConfigProfile {
        auto: auto_onnx_runtime_tuning(args),
        global: merge_onnx_runtime_tuning(&env_tuning, &cli_tuning),
        per_model: HashMap::new(),
        deprecated,
    };

    for spec in &args.onnx_model_tuning {
        let (model_id, tuning) = parse_onnx_model_tuning_spec(spec)?;
        if let Some(model_id) = model_id {
            let merged = profile
                .per_model
                .get(&model_id)
                .map(|existing| merge_onnx_runtime_tuning(existing, &tuning))
                .unwrap_or(tuning);
            profile.per_model.insert(model_id, merged);
        } else {
            profile.global = merge_onnx_runtime_tuning(&profile.global, &tuning);
        }
    }

    Ok(profile)
}

#[cfg(test)]
mod dependency_injection_tests {
    use super::*;
    use serde_json::json;

    /// A pack whose settings schema has the given properties.
    fn pack_taking(properties: Value) -> PackManifest {
        PackManifest::from_value(json!({
            "schema_version": 1,
            "backend": "onnx",
            "profile": "cpu",
            "pack_version": "1.0.0",
            "runtime_abi": 1,
            "adapter_abi": "kapsl-managed-v1",
            "compatible_kapsl": "=0.3.3",
            "platform": "linux-x86_64",
            "architecture": "x86_64",
            "accelerator_profile": "cpu",
            "accelerator_requirements": { "kind": "cpu" },
            "execution_mode": "managed",
            "formats": ["onnx"],
            "tasks": ["embed"],
            "capabilities": {
                "batching": true,
                "streaming": false,
                "cancellation": true,
                "memory_reporting": true,
                "governed_device_allocator": false,
                "scoped_device_allocator": false,
                "kv_participation": false,
                "concurrent_inference": true
            },
            "memory_behavior": {
                "planned_reporting": true,
                "live_reporting": true,
                "request_reporting": true,
                "synchronize_before_free": false
            },
            "settings_schema": { "type": "object", "properties": properties },
            "entrypoint": "bin/adapter",
            "installed_bytes": 1024,
            "files": {
                "bin/adapter": "1".repeat(64),
                "LICENSE": "2".repeat(64)
            },
            "licenses": [{ "name": "Apache-2.0", "path": "LICENSE" }]
        }))
        .expect("a valid pack manifest")
    }

    fn profile() -> OnnxSessionConfigProfile {
        OnnxSessionConfigProfile {
            auto: OnnxRuntimeTuning {
                session_buckets: Some(4),
                peak_concurrency_hint: Some(2),
                ..OnnxRuntimeTuning::default()
            },
            global: OnnxRuntimeTuning {
                memory_pattern: Some(false),
                ..OnnxRuntimeTuning::default()
            },
            per_model: HashMap::from([(
                7,
                OnnxRuntimeTuning {
                    session_buckets: Some(8),
                    ..OnnxRuntimeTuning::default()
                },
            )]),
            deprecated: Vec::new(),
        }
    }

    #[test]
    fn only_a_pack_that_takes_onnx_tuning_gets_it() {
        let profile = profile();
        let declared = Map::new();
        let onnx = pack_taking(json!({ "onnx_tuning": { "type": "object" } }));
        let [setting] = profile
            .for_pack(Some(7), &onnx, &declared)
            .try_into()
            .unwrap();
        assert_eq!(setting.key, "onnx_tuning");
        assert_eq!(
            setting.value,
            json!({ "session_buckets": 8, "peak_concurrency_hint": 2, "memory_pattern": false })
        );
        // Another model gets the settings for every model.
        let [other] = profile
            .for_pack(Some(8), &onnx, &declared)
            .try_into()
            .unwrap();
        assert_eq!(other.value["session_buckets"], 4);

        let other_pack = pack_taking(json!({ "threads": { "type": "integer" } }));
        assert!(profile.for_pack(Some(7), &other_pack, &declared).is_empty());
    }

    #[test]
    fn the_package_sits_between_the_automatic_settings_and_the_operators() {
        let profile = profile();
        let onnx = pack_taking(json!({ "onnx_tuning": { "type": "object" } }));
        let declared = json!({
            "onnx_tuning": { "peak_concurrency_hint": 6, "memory_pattern": true, "intra_op_threads": null }
        });
        let [setting] = profile
            .for_pack(None, &onnx, declared.as_object().unwrap())
            .try_into()
            .unwrap();
        // The package beats the automatic hint, the operator beats the
        // package, and an unset value is left out.
        assert_eq!(
            setting.value,
            json!({ "session_buckets": 4, "peak_concurrency_hint": 6, "memory_pattern": false })
        );
        // A value that is not an object is left for the schema to refuse.
        let declared = json!({ "onnx_tuning": 3 });
        assert!(profile
            .for_pack(None, &onnx, declared.as_object().unwrap())
            .is_empty());
    }

    #[test]
    fn intra_op_threads_follow_the_tuning_precedence() {
        let (model_id, per_model) =
            parse_onnx_model_tuning_spec("7:intra_op_threads=2,peak_concurrency=1").unwrap();
        assert_eq!(model_id, Some(7));
        assert_eq!(per_model.intra_op_threads, Some(2));
        assert!(parse_onnx_model_tuning_spec("7:intra_op_threads=many").is_err());

        let global = OnnxRuntimeTuning {
            intra_op_threads: Some(8),
            ..OnnxRuntimeTuning::default()
        };
        let profile = OnnxSessionConfigProfile {
            global: global.clone(),
            per_model: HashMap::from([(7, per_model)]),
            ..OnnxSessionConfigProfile::default()
        };
        assert_eq!(profile.onnx_tuning(Some(7), None)["intra_op_threads"], 2);
        assert_eq!(profile.onnx_tuning(Some(8), None)["intra_op_threads"], 8);
        // A layer without a thread count keeps the one below it.
        assert_eq!(
            merge_onnx_runtime_tuning(&global, &OnnxRuntimeTuning::default()).intra_op_threads,
            Some(8)
        );
    }
}
