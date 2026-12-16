//! The signed backend index and the pack manifests in it, as they are
//! written on disk.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BackendExecutionMode {
    /// A library loaded into the engine process.
    Native,
    /// A server launched by backend-specific engine code: packs from before
    /// backend contract v1, which this engine no longer runs. Still read, so
    /// an index that lists one can be parsed and the pack refused by name.
    External,
    /// An executable that speaks `kapsl-managed-v1`, started by the engine.
    Managed,
}

impl BackendExecutionMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::External => "external",
            Self::Managed => "managed",
        }
    }

    /// Whether the pack's entrypoint is a program the engine starts.
    // Only the check of the executable bit asks, and Windows has none.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(crate) fn starts_a_process(self) -> bool {
        self != Self::Native
    }
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum BackendInstaller {
    /// The archive payload is already the installed pack.
    #[default]
    Extract,
    /// Run a trusted pack-local bootstrap with PAYLOAD_ROOT and INSTALL_ROOT.
    Bootstrap { path: String },
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct BackendMemoryManifest {
    /// Fixed host bytes needed before model-specific allocations.
    #[serde(default)]
    pub(crate) host_bytes: u64,
    /// Fixed accelerator bytes needed before model-specific allocations.
    #[serde(default)]
    pub(crate) accelerator_bytes: u64,
    /// Workspace bytes added per byte of model weights, in millionths.
    #[serde(default)]
    pub(crate) workspace_weight_ppm: u64,
    /// Minimum workspace even for small models.
    #[serde(default)]
    pub(crate) minimum_workspace_bytes: u64,
}

/// Capabilities covered by the signed pack index.
///
/// The adapter's runtime function table must make the same claims before the
/// host will initialize it. Keeping these values in the signed index lets the
/// resolver reject an incompatible multi-gigabyte pack before downloading it.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct BackendPackCapabilities {
    #[serde(default)]
    pub(crate) batching: bool,
    #[serde(default)]
    pub(crate) streaming: bool,
    #[serde(default)]
    pub(crate) cancellation: bool,
    #[serde(default)]
    pub(crate) memory_reporting: bool,
    #[serde(default)]
    pub(crate) governed_device_allocator: bool,
    #[serde(default)]
    pub(crate) scoped_device_allocator: bool,
    #[serde(default)]
    pub(crate) kv_participation: bool,
    #[serde(default)]
    pub(crate) concurrent_inference: bool,
}

impl BackendPackCapabilities {
    pub(super) fn missing_required(&self, required: &Self) -> Vec<&'static str> {
        [
            (required.batching, self.batching, "batching"),
            (required.streaming, self.streaming, "streaming"),
            (required.cancellation, self.cancellation, "cancellation"),
            (
                required.memory_reporting,
                self.memory_reporting,
                "memory_reporting",
            ),
            (
                required.governed_device_allocator,
                self.governed_device_allocator,
                "governed_device_allocator",
            ),
            (
                required.scoped_device_allocator,
                self.scoped_device_allocator,
                "scoped_device_allocator",
            ),
            (
                required.kv_participation,
                self.kv_participation,
                "kv_participation",
            ),
            (
                required.concurrent_inference,
                self.concurrent_inference,
                "concurrent_inference",
            ),
        ]
        .into_iter()
        .filter_map(|(needed, available, label)| (needed && !available).then_some(label))
        .collect()
    }
}

/// Accelerator policy asserted by the pack producer.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct BackendAcceleratorRequirements {
    #[serde(default)]
    pub(crate) kind: Option<String>,
    #[serde(default)]
    pub(crate) execution_providers: Vec<String>,
    /// `None` means an older pack made no signed claim and is therefore not
    /// eligible for the standard native adapter route.
    #[serde(default)]
    pub(crate) implicit_cpu_fallback: Option<bool>,
}

/// Memory semantics covered by the signed pack index.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct BackendMemoryBehavior {
    #[serde(default)]
    pub(crate) allocation_scope: Option<String>,
    #[serde(default)]
    pub(crate) device_allocation: Option<String>,
    #[serde(default)]
    pub(crate) planned_reporting: bool,
    #[serde(default)]
    pub(crate) live_reporting: bool,
    #[serde(default)]
    pub(crate) request_reporting: bool,
    #[serde(default)]
    pub(crate) synchronize_before_free: bool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct BackendLicenseNotice {
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) path: Option<String>,
    #[serde(default)]
    pub(crate) url: Option<String>,
}

/// One signed entry in `backend-index.json`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct BackendPackManifest {
    pub(crate) schema_version: u32,
    pub(crate) backend: String,
    pub(crate) profile: String,
    pub(crate) pack_version: String,
    pub(crate) runtime_abi: u32,
    /// Standard in-process adapter contract. Legacy provider-only packs omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) adapter_abi: Option<String>,
    /// A semver requirement evaluated against the Kapsl runtime version.
    pub(crate) compatible_kapsl: String,
    /// Canonical OS/architecture pair, for example `linux-x86_64`.
    pub(crate) platform: String,
    pub(crate) architecture: String,
    /// `cpu`, `cuda`, or `tensorrt`.
    pub(crate) accelerator_profile: String,
    #[serde(default)]
    pub(crate) accelerator_requirements: BackendAcceleratorRequirements,
    #[serde(default)]
    pub(crate) minimum_cuda: Option<String>,
    #[serde(default)]
    pub(crate) minimum_driver: Option<String>,
    pub(crate) execution_mode: BackendExecutionMode,
    /// KV allocation authority for llama.cpp packs. Omitted by non-llama
    /// backends and legacy native-KV records.
    #[serde(default)]
    pub(crate) kv_mode: Option<String>,
    /// Model contracts this signed pack can execute. Empty lists are accepted
    /// only for legacy packs that do not use the standard native adapter ABI.
    #[serde(default)]
    pub(crate) formats: Vec<String>,
    #[serde(default)]
    pub(crate) model_types: Vec<String>,
    #[serde(default)]
    pub(crate) tasks: Vec<String>,
    #[serde(default)]
    pub(crate) capabilities: BackendPackCapabilities,
    #[serde(default)]
    pub(crate) memory_behavior: BackendMemoryBehavior,
    /// Pack-local native library or external executable.
    pub(crate) entrypoint: String,
    pub(crate) artifact: String,
    pub(crate) download_bytes: u64,
    pub(crate) installed_bytes: u64,
    pub(crate) sha256: String,
    /// Ed25519 signature over the domain-separated artifact digest.
    pub(crate) signature: String,
    #[serde(default)]
    pub(crate) memory: BackendMemoryManifest,
    #[serde(default)]
    pub(crate) installer: BackendInstaller,
    /// Optional hashes for security-sensitive installed files.
    #[serde(default)]
    pub(crate) files: BTreeMap<String, String>,
    /// Optional complete BLAKE3 digests authenticated by the signed index.
    /// SHA-256 remains required for installation and older engine versions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) files_blake3: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub(crate) licenses: Vec<BackendLicenseNotice>,
    #[serde(default)]
    pub(crate) priority: i32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct BackendIndex {
    pub(crate) schema_version: u32,
    pub(crate) runtime_version: String,
    pub(crate) generated_at: String,
    pub(crate) packs: Vec<BackendPackManifest>,
}

/// Model and runtime requirements used to query a signed backend index.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct BackendPackRequirements {
    pub(crate) backend_pin: Option<String>,
    pub(crate) preferred_profile: Option<String>,
    pub(crate) format: Option<String>,
    pub(crate) model_type: Option<String>,
    pub(crate) task: Option<String>,
    pub(crate) execution_provider: Option<String>,
    pub(crate) execution_mode: Option<BackendExecutionMode>,
    pub(crate) adapter_abi: Option<String>,
    pub(crate) capabilities: BackendPackCapabilities,
    pub(crate) allocation_scope: Option<String>,
    pub(crate) synchronize_before_free: bool,
}

impl BackendPackRequirements {
    pub(crate) fn for_model(manifest: &kapsl_core::Manifest) -> Self {
        Self {
            format: Some(kapsl_core::engine_kind::effective_format(manifest)),
            model_type: Some(kapsl_core::engine_kind::effective_model_type(manifest)),
            task: Some(kapsl_core::engine_kind::effective_task(manifest)),
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct BackendPackSelection {
    pub(crate) manifest: BackendPackManifest,
    pub(crate) reason: String,
}

/// Small manifest physically carried by a pack. Artifact hashes/signatures are
/// deliberately absent because embedding an archive's own digest is circular.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(super) struct BackendPayloadManifest {
    pub(super) schema_version: u32,
    pub(super) backend: String,
    pub(super) profile: String,
    pub(super) pack_version: String,
    pub(super) runtime_abi: u32,
    #[serde(default)]
    pub(super) adapter_abi: Option<String>,
    pub(super) platform: String,
    pub(super) execution_mode: BackendExecutionMode,
    #[serde(default)]
    pub(super) kv_mode: Option<String>,
    pub(super) entrypoint: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct InstalledPackRecord {
    pub(super) manifest: BackendPackManifest,
    pub(super) installed_at_unix_seconds: u64,
}
