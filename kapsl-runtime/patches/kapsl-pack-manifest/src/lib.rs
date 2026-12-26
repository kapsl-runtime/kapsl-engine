//! The Kapsl backend pack manifest and the signed backend index, contract v1.
//!
//! A pack manifest says what one backend pack is: its identity, where it runs,
//! the transport it speaks, what it serves and how it uses memory. The signed
//! index a Kapsl release publishes lists one entry per pack: the manifest plus
//! where the archive is downloaded from, its size, digest and signature.
//!
//! These types follow the JSON Schemas in kapsl-integrations
//! (`contract/schema/backend-pack.v1.json` and `backend-index.v1.json`):
//! unknown fields are refused, and [`PackManifest::validate`] and
//! [`BackendIndex::validate`] check every rule the types cannot express,
//! including the cross-field rules of `contract/schema/README.md`.
//!
//! ```
//! # let bytes = include_bytes!("../tests/fixtures/native-pack.json");
//! let manifest = kapsl_pack_manifest::PackManifest::from_json(bytes)?;
//! assert_eq!(manifest.execution_mode, kapsl_pack_manifest::ExecutionMode::Native);
//! # Ok::<(), kapsl_pack_manifest::ManifestError>(())
//! ```

use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU32;

use serde::de::{DeserializeOwned, Error as _};
use serde::ser::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

mod validation;

pub use validation::ValidationError;

/// The only `schema_version` contract v1 defines.
pub const SCHEMA_VERSION: u32 = 1;
/// The only `runtime_abi` contract v1 defines.
pub const RUNTIME_ABI: u32 = 1;
/// `memory_behavior.device_allocation` of a pack that allocates its device
/// memory itself and reports it, instead of taking it from the host's
/// governed device allocator.
pub const BACKEND_DEVICE_ALLOCATION: &str = "backend";

/// The transport a pack speaks.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
pub enum AdapterAbi {
    /// A library exporting `kapsl_backend_v1`, loaded into the engine.
    #[serde(rename = "kapsl-backend-v1")]
    KapslBackendV1,
    /// An executable speaking `kapsl-managed-v1`, started by the engine.
    #[serde(rename = "kapsl-managed-v1")]
    KapslManagedV1,
}

impl AdapterAbi {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::KapslBackendV1 => "kapsl-backend-v1",
            Self::KapslManagedV1 => "kapsl-managed-v1",
        }
    }
}

/// Where a pack runs.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// A library loaded into the engine process.
    Native,
    /// An executable the engine starts as a child process, or inside a
    /// container when the manifest has [`PackManifest::container`].
    Managed,
}

impl ExecutionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Managed => "managed",
        }
    }

    /// The transport a pack with this execution mode must speak.
    pub fn adapter_abi(self) -> AdapterAbi {
        match self {
            Self::Native => AdapterAbi::KapslBackendV1,
            Self::Managed => AdapterAbi::KapslManagedV1,
        }
    }
}

/// The accelerator a pack is built for.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceleratorProfile {
    Cpu,
    Cuda,
    Tensorrt,
}

impl AcceleratorProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Tensorrt => "tensorrt",
        }
    }
}

/// How the backend's KV memory is provided.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KvMode {
    /// The backend allocates its own KV memory.
    Native,
    /// KV memory comes from a pool the engine owns.
    SharedPool,
}

/// How an archive becomes an installed pack.
// `Extract {}` is a struct variant so that serde refuses unknown fields next
// to `"kind": "extract"`; a unit variant of a tagged enum ignores them.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Installer {
    /// The archive payload is already the installed pack.
    Extract {},
    /// Run a pack-local bootstrap with `PAYLOAD_ROOT` and `INSTALL_ROOT`.
    Bootstrap { path: String },
}

impl Default for Installer {
    fn default() -> Self {
        Self::Extract {}
    }
}

/// What a pack can do. The adapter's describe answer must make the same
/// claims, so an incompatible pack is refused before it is downloaded.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Capabilities {
    pub batching: bool,
    pub streaming: bool,
    pub cancellation: bool,
    /// Must be true: every backend reports its memory.
    pub memory_reporting: bool,
    pub governed_device_allocator: bool,
    pub scoped_device_allocator: bool,
    pub kv_participation: bool,
    pub concurrent_inference: bool,
    /// Managed packs only: the adapter accepts OpenAI API requests unchanged.
    #[serde(default, skip_serializing_if = "is_false")]
    pub openai_wire: bool,
    /// Managed packs only: a loaded model can give memory back, and take it
    /// again, while it serves.
    #[serde(default, skip_serializing_if = "is_false")]
    pub elastic_memory: bool,
}

/// The accelerator policy the pack producer asserts.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AcceleratorRequirements {
    /// Must equal the manifest's `accelerator_profile`.
    pub kind: AcceleratorProfile,
    /// Required, and not empty, for native packs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_providers: Option<Vec<String>>,
    /// Required, and false, for native packs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub implicit_cpu_fallback: Option<bool>,
}

/// How the pack uses and reports memory.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryBehavior {
    /// Required when the pack uses a scoped device allocator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocation_scope: Option<String>,
    /// Required for native packs. A native accelerator pack without the
    /// governed device allocator declares [`BACKEND_DEVICE_ALLOCATION`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_allocation: Option<String>,
    /// Must be true.
    pub planned_reporting: bool,
    /// Must be true.
    pub live_reporting: bool,
    /// Must be true.
    pub request_reporting: bool,
    /// Requires the governed device allocator.
    pub synchronize_before_free: bool,
}

/// Memory the engine can estimate before downloading the pack. A missing
/// value counts as zero.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryEstimate {
    /// Fixed host bytes needed before model-specific allocations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_bytes: Option<u64>,
    /// Fixed accelerator bytes needed before model-specific allocations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accelerator_bytes: Option<u64>,
    /// Workspace bytes added per byte of model weights, in millionths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_weight_ppm: Option<u64>,
    /// Minimum workspace even for small models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_workspace_bytes: Option<u64>,
    /// Whether every concurrent run has its own copy of the weights and its
    /// own workspace. Needs [`PackManifest::concurrent_runs`].
    #[serde(default, skip_serializing_if = "is_false")]
    pub per_run: bool,
}

impl MemoryEstimate {
    fn is_unset(&self) -> bool {
        *self == Self::default()
    }
}

/// The most runs a loaded model of the pack has at once. The engine reads it
/// before the model loads, to plan memory for the runs.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ConcurrentRuns {
    /// The pack setting that sets the number, as the keys that lead to it
    /// joined by dots: `tuning.sessions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setting: Option<String>,
    /// Without that setting a model has one run for each logical core of the
    /// machine, but no more than this.
    pub default_maximum: NonZeroU32,
}

/// The largest topology the pack supports. A missing value means no limit.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_parallel: Option<NonZeroU32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replicas: Option<NonZeroU32>,
}

/// The image a managed pack's entrypoint runs in (Linux only). The engine
/// starts and stops the container itself; the entrypoint stays a signed file
/// of the pack, run inside the image with the installed pack mounted at its
/// host path.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Container {
    /// An OCI image pinned by digest:
    /// `[registry[:port]/]repository@sha256:<64 lower-case hex digits>`. A
    /// tag is refused, alone or next to the digest: the engine never runs an
    /// image by tag.
    pub image: String,
    /// The image's unpacked size. Installing the pack needs this much free
    /// space next to `installed_bytes`.
    pub image_bytes: u64,
    /// Size of the container's `/dev/shm`; missing means the container
    /// runtime's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shm_bytes: Option<u64>,
}

/// A license notice. One with a `path` is packaged and checksummed.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct License {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

/// One pack's manifest, as the pack producer writes it.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PackManifest {
    /// Always [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// An opaque backend id. The engine compares it only with ids that users
    /// and model packages name.
    pub backend: String,
    /// Other ids that name this backend.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// Which build of the backend this pack is, for example `cpu` or `cuda12`.
    pub profile: String,
    pub pack_version: String,
    /// Always [`RUNTIME_ABI`].
    pub runtime_abi: u32,
    pub adapter_abi: AdapterAbi,
    /// A semver requirement on the Kapsl engine version.
    pub compatible_kapsl: String,
    /// Operating system and architecture, for example `linux-x86_64`.
    pub platform: String,
    pub architecture: String,
    pub accelerator_profile: AcceleratorProfile,
    pub accelerator_requirements: AcceleratorRequirements,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_cuda: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_driver: Option<String>,
    pub execution_mode: ExecutionMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_mode: Option<KvMode>,
    /// Model formats served, in lower case. At least one.
    pub formats: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_types: Vec<String>,
    /// Tasks served, in lower case. At least one.
    pub tasks: Vec<String>,
    pub capabilities: Capabilities,
    pub memory_behavior: MemoryBehavior,
    #[serde(default, skip_serializing_if = "MemoryEstimate::is_unset")]
    pub memory: MemoryEstimate,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<Limits>,
    /// A missing value means the pack does not say how many runs it has at
    /// once: every request it is given may be one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrent_runs: Option<ConcurrentRuns>,
    /// A JSON Schema (draft 2020-12) for the pack's settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings_schema: Option<Map<String, Value>>,
    /// Rank for automatic selection: the highest compatible pack wins.
    #[serde(default)]
    pub priority: i64,
    /// The native library or the managed executable, relative to the pack.
    pub entrypoint: String,
    /// Managed packs on Linux only: run the entrypoint inside this image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<Container>,
    pub installed_bytes: u64,
    /// How the archive is installed; missing means [`Installer::Extract`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installer: Option<Installer>,
    /// SHA-256 of installed files, keyed by relative path.
    pub files: BTreeMap<String, String>,
    /// BLAKE3 of the same files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files_blake3: Option<BTreeMap<String, String>>,
    pub licenses: Vec<License>,
}

impl PackManifest {
    /// Parse and validate one manifest.
    pub fn from_json(bytes: &[u8]) -> Result<Self, ManifestError> {
        let manifest: Self = parse_slice(bytes)?;
        manifest.validate().map_err(ManifestError::Invalid)?;
        Ok(manifest)
    }

    /// Parse and validate one manifest from a JSON value.
    pub fn from_value(value: Value) -> Result<Self, ManifestError> {
        let manifest: Self = parse_value(value)?;
        manifest.validate().map_err(ManifestError::Invalid)?;
        Ok(manifest)
    }

    /// Check the rules the types do not express. Returns every broken rule.
    pub fn validate(&self) -> Result<(), Vec<ValidationError>> {
        let mut errors = Vec::new();
        validation::pack(self, "", &mut errors);
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// The backend id followed by its aliases.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.backend.as_str()).chain(self.aliases.iter().map(String::as_str))
    }

    /// The installer, with a missing one read as [`Installer::Extract`].
    pub fn installer(&self) -> Installer {
        self.installer.clone().unwrap_or_default()
    }
}

/// One entry of the signed index: a pack manifest plus its artifact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IndexEntry {
    pub manifest: PackManifest,
    /// Where the pack archive is downloaded from.
    pub artifact: String,
    pub download_bytes: u64,
    /// SHA-256 of the archive, in hex.
    pub sha256: String,
    /// Ed25519 signature over the domain-separated artifact digest.
    pub signature: String,
}

const ARTIFACT_FIELDS: [&str; 4] = ["artifact", "download_bytes", "sha256", "signature"];

impl Serialize for IndexEntry {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Value::Object(mut fields) =
            serde_json::to_value(&self.manifest).map_err(S::Error::custom)?
        else {
            return Err(S::Error::custom("a pack manifest serializes to an object"));
        };
        fields.insert("artifact".into(), self.artifact.clone().into());
        fields.insert("download_bytes".into(), self.download_bytes.into());
        fields.insert("sha256".into(), self.sha256.clone().into());
        fields.insert("signature".into(), self.signature.clone().into());
        fields.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for IndexEntry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut fields = Map::<String, Value>::deserialize(deserializer)?;
        let mut take = |name: &'static str| {
            fields
                .remove(name)
                .ok_or_else(|| D::Error::missing_field(name))
        };
        let [artifact, download_bytes, sha256, signature] = ARTIFACT_FIELDS.map(&mut take);
        let artifact: String = from_field("artifact", artifact?)?;
        let download_bytes: u64 = from_field("download_bytes", download_bytes?)?;
        let sha256: String = from_field("sha256", sha256?)?;
        let signature: String = from_field("signature", signature?)?;
        let manifest: PackManifest = serde_path_to_error::deserialize(Value::Object(fields))
            .map_err(|error| D::Error::custom(located(error.path(), error.inner())))?;
        Ok(Self {
            manifest,
            artifact,
            download_bytes,
            sha256,
            signature,
        })
    }
}

fn from_field<T: DeserializeOwned, E: serde::de::Error>(name: &str, value: Value) -> Result<T, E> {
    serde_json::from_value(value).map_err(|error| E::custom(format!("{name}: {error}")))
}

/// The signed index a Kapsl release publishes.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BackendIndex {
    /// Always [`SCHEMA_VERSION`].
    pub schema_version: u32,
    pub runtime_version: String,
    /// UTC, `YYYY-MM-DDTHH:MM:SSZ`.
    pub generated_at: String,
    pub packs: Vec<IndexEntry>,
}

impl BackendIndex {
    /// Parse and validate an index. Verify its signature before calling this.
    pub fn from_json(bytes: &[u8]) -> Result<Self, ManifestError> {
        let index: Self = parse_slice(bytes)?;
        index.validate().map_err(ManifestError::Invalid)?;
        Ok(index)
    }

    /// Parse and validate an index from a JSON value.
    pub fn from_value(value: Value) -> Result<Self, ManifestError> {
        let index: Self = parse_value(value)?;
        index.validate().map_err(ManifestError::Invalid)?;
        Ok(index)
    }

    /// Check every entry and the rules across entries. Returns every broken
    /// rule.
    pub fn validate(&self) -> Result<(), Vec<ValidationError>> {
        let mut errors = Vec::new();
        validation::index(self, &mut errors);
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

/// Why a manifest or index was refused.
#[derive(Debug)]
pub enum ManifestError {
    /// Not valid JSON, or not the shape of contract v1: a missing or unknown
    /// field, or a value of the wrong type. `path` locates it (`.` for the
    /// document).
    Parse { path: String, message: String },
    /// Parsed, but broke one or more rules.
    Invalid(Vec<ValidationError>),
}

impl ManifestError {
    /// One message per problem, each starting with its location.
    pub fn messages(&self) -> Vec<String> {
        match self {
            Self::Parse { path, message } => vec![located(path, message)],
            Self::Invalid(errors) => errors.iter().map(ToString::to_string).collect(),
        }
    }
}

impl fmt::Display for ManifestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.messages().join("; "))
    }
}

impl std::error::Error for ManifestError {}

fn located(path: impl fmt::Display, message: impl fmt::Display) -> String {
    let path = path.to_string();
    if path.is_empty() || path == "." {
        message.to_string()
    } else {
        format!("{path}: {message}")
    }
}

fn parse_slice<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, ManifestError> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let value = serde_path_to_error::deserialize(&mut deserializer).map_err(parse_error)?;
    deserializer.end().map_err(|error| ManifestError::Parse {
        path: ".".into(),
        message: error.to_string(),
    })?;
    Ok(value)
}

fn parse_value<T: DeserializeOwned>(value: Value) -> Result<T, ManifestError> {
    serde_path_to_error::deserialize(value).map_err(parse_error)
}

fn parse_error<E: fmt::Display>(error: serde_path_to_error::Error<E>) -> ManifestError {
    ManifestError::Parse {
        path: error.path().to_string(),
        message: error.inner().to_string(),
    }
}

fn is_false(value: &bool) -> bool {
    !*value
}
