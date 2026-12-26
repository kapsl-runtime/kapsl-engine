//! Rules of contract v1 that the types do not express: value patterns,
//! uniqueness, the per-transport rules, and the cross-field rules listed in
//! kapsl-integrations `contract/schema/README.md`.
//!
//! One gap against the Python checker: `settings_schema` is checked to be a
//! JSON object, not checked against the JSON Schema meta-schema.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::{AcceleratorProfile, BackendIndex, ExecutionMode, Installer, KvMode, PackManifest};
use crate::{BACKEND_DEVICE_ALLOCATION, RUNTIME_ABI, SCHEMA_VERSION};

/// One broken rule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidationError {
    /// Where, for example `capabilities.cancellation` or
    /// `packs[0].licenses[1].path`. Empty for the document as a whole.
    pub path: String,
    pub message: String,
}

impl fmt::Display for ValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.path.is_empty() {
            formatter.write_str(&self.message)
        } else {
            write!(formatter, "{}: {}", self.path, self.message)
        }
    }
}

struct Errors<'a> {
    prefix: &'a str,
    list: &'a mut Vec<ValidationError>,
}

impl Errors<'_> {
    fn add(&mut self, field: impl fmt::Display, message: impl Into<String>) {
        let field = field.to_string();
        let path = match (self.prefix.is_empty(), field.is_empty()) {
            (true, _) => field,
            (false, true) => self.prefix.to_string(),
            (false, false) => format!("{}.{field}", self.prefix),
        };
        self.list.push(ValidationError {
            path,
            message: message.into(),
        });
    }

    fn check(&mut self, ok: bool, field: impl fmt::Display, message: impl Into<String>) {
        if !ok {
            self.add(field, message);
        }
    }
}

pub(crate) fn pack(pack: &PackManifest, prefix: &str, list: &mut Vec<ValidationError>) {
    let errors = &mut Errors { prefix, list };
    let capabilities = &pack.capabilities;
    let behavior = &pack.memory_behavior;
    let requirements = &pack.accelerator_requirements;
    let governed = capabilities.governed_device_allocator;

    errors.check(
        pack.schema_version == SCHEMA_VERSION,
        "schema_version",
        "must be 1",
    );
    errors.check(pack.runtime_abi == RUNTIME_ABI, "runtime_abi", "must be 1");

    // Identity.
    errors.check(is_backend_id(&pack.backend), "backend", BACKEND_ID_RULE);
    for (position, alias) in pack.aliases.iter().enumerate() {
        errors.check(
            is_backend_id(alias),
            format!("aliases[{position}]"),
            BACKEND_ID_RULE,
        );
    }
    unique(errors, "aliases", &pack.aliases);
    errors.check(
        !pack.aliases.contains(&pack.backend),
        "aliases",
        "aliases must not repeat the backend id",
    );
    errors.check(
        is_profile(&pack.profile),
        "profile",
        "must be 1 to 128 characters: a letter or digit, then letters, digits, '.', '_', '/', '+' or '-'",
    );
    errors.check(
        (1..=128).contains(&pack.pack_version.chars().count()),
        "pack_version",
        "must be 1 to 128 characters",
    );
    for (field, value) in [
        ("compatible_kapsl", &pack.compatible_kapsl),
        ("platform", &pack.platform),
        ("architecture", &pack.architecture),
    ] {
        errors.check(!value.is_empty(), field, "must not be empty");
    }

    // Accelerator.
    errors.check(
        requirements.kind == pack.accelerator_profile,
        "accelerator_requirements.kind",
        "accelerator_requirements.kind must equal accelerator_profile",
    );
    if let Some(providers) = &requirements.execution_providers {
        for (position, provider) in providers.iter().enumerate() {
            errors.check(
                is_trimmed_line(provider),
                format!("accelerator_requirements.execution_providers[{position}]"),
                "must be one line with no leading or trailing whitespace",
            );
        }
        unique(
            errors,
            "accelerator_requirements.execution_providers",
            providers,
        );
    }
    for (field, value) in [
        ("minimum_cuda", &pack.minimum_cuda),
        ("minimum_driver", &pack.minimum_driver),
    ] {
        if let Some(value) = value {
            errors.check(
                value.chars().any(|c| c.is_ascii_digit()),
                field,
                "must contain a version number",
            );
        }
    }

    // What the pack serves.
    contract_values(errors, "formats", &pack.formats, true);
    contract_values(errors, "model_types", &pack.model_types, false);
    contract_values(errors, "tasks", &pack.tasks, true);

    // Capabilities and memory.
    errors.check(
        capabilities.memory_reporting,
        "capabilities.memory_reporting",
        "must be true: every backend reports its memory",
    );
    errors.check(
        !capabilities.streaming || capabilities.cancellation,
        "capabilities.cancellation",
        "a streaming pack must support cancellation",
    );
    errors.check(
        !capabilities.scoped_device_allocator || governed,
        "capabilities.governed_device_allocator",
        "a scoped device allocator requires the governed device allocator",
    );
    for (field, value) in [
        ("planned_reporting", behavior.planned_reporting),
        ("live_reporting", behavior.live_reporting),
        ("request_reporting", behavior.request_reporting),
    ] {
        errors.check(value, format!("memory_behavior.{field}"), "must be true");
    }
    for (field, value) in [
        ("allocation_scope", &behavior.allocation_scope),
        ("device_allocation", &behavior.device_allocation),
    ] {
        if let Some(value) = value {
            errors.check(
                !value.is_empty(),
                format!("memory_behavior.{field}"),
                "must not be empty",
            );
        }
    }
    errors.check(
        !behavior.synchronize_before_free || governed,
        "memory_behavior.synchronize_before_free",
        "memory_behavior.synchronize_before_free requires the governed device allocator",
    );
    errors.check(
        !capabilities.scoped_device_allocator || behavior.allocation_scope.is_some(),
        "memory_behavior.allocation_scope",
        "a scoped device allocator requires memory_behavior.allocation_scope",
    );
    if let Some(runs) = &pack.concurrent_runs {
        errors.check(
            capabilities.concurrent_inference,
            "concurrent_runs",
            "only a pack with concurrent_inference has concurrent runs",
        );
        if let Some(setting) = &runs.setting {
            errors.check(
                is_setting_path(setting),
                "concurrent_runs.setting",
                "must be setting names joined by dots",
            );
        }
    }
    errors.check(
        !pack.memory.per_run || pack.concurrent_runs.is_some(),
        "memory.per_run",
        "memory for each run requires concurrent_runs",
    );

    // Transport.
    errors.check(
        pack.adapter_abi == pack.execution_mode.adapter_abi(),
        "adapter_abi",
        format!(
            "a {} pack speaks {}",
            pack.execution_mode.as_str(),
            pack.execution_mode.adapter_abi().as_str()
        ),
    );
    match pack.execution_mode {
        ExecutionMode::Native => {
            errors.check(
                requirements
                    .execution_providers
                    .as_ref()
                    .is_some_and(|providers| !providers.is_empty()),
                "accelerator_requirements.execution_providers",
                "a native pack names at least one execution provider",
            );
            errors.check(
                requirements.implicit_cpu_fallback == Some(false),
                "accelerator_requirements.implicit_cpu_fallback",
                "a native pack must declare implicit_cpu_fallback false",
            );
            errors.check(
                behavior.device_allocation.is_some(),
                "memory_behavior.device_allocation",
                "a native pack must declare memory_behavior.device_allocation",
            );
            errors.check(
                !capabilities.openai_wire,
                "capabilities.openai_wire",
                "only a managed pack may accept OpenAI API requests unchanged",
            );
            errors.check(
                !capabilities.elastic_memory,
                "capabilities.elastic_memory",
                "only a managed pack may have elastic memory",
            );
            // A native accelerator pack's device memory comes from the
            // host's governed allocator, or the pack allocates it itself
            // and says so. Either way it reports every allocation.
            let owns_device_memory =
                behavior.device_allocation.as_deref() == Some(BACKEND_DEVICE_ALLOCATION);
            errors.check(
                pack.accelerator_profile == AcceleratorProfile::Cpu
                    || governed
                    || owns_device_memory,
                "capabilities.governed_device_allocator",
                "a native accelerator pack must use the governed device allocator, or \
                 declare memory_behavior.device_allocation \"backend\"",
            );
            errors.check(
                !(governed && owns_device_memory),
                "memory_behavior.device_allocation",
                "a pack that uses the governed device allocator does not allocate its \
                 device memory itself",
            );
        }
        ExecutionMode::Managed => {
            errors.check(
                !governed,
                "capabilities.governed_device_allocator",
                "a managed pack cannot use the governed device allocator",
            );
            errors.check(
                !capabilities.scoped_device_allocator,
                "capabilities.scoped_device_allocator",
                "a managed pack cannot use a scoped device allocator",
            );
        }
    }

    // Container.
    if let Some(container) = &pack.container {
        errors.check(
            is_pinned_image(&container.image),
            "container.image",
            PINNED_IMAGE_RULE,
        );
        errors.check(
            container.image_bytes >= 1,
            "container.image_bytes",
            "must be at least 1",
        );
        errors.check(
            container.shm_bytes != Some(0),
            "container.shm_bytes",
            "must be at least 1",
        );
        errors.check(
            pack.execution_mode == ExecutionMode::Managed,
            "container",
            "only a managed pack runs in a container",
        );
        errors.check(
            pack.platform.starts_with("linux-"),
            "platform",
            "a container pack runs on Linux only",
        );
        // The image brings the backend's userland; nothing runs on the host
        // first.
        errors.check(
            !matches!(pack.installer, Some(Installer::Bootstrap { .. })),
            "installer",
            "a container pack installs by extracting; it has no bootstrap installer",
        );
        // Whether the KV pool's memory handles reach a process in a
        // container is not verified yet, so a container pack does not take
        // part.
        errors.check(
            !capabilities.kv_participation && pack.kv_mode != Some(KvMode::SharedPool),
            "capabilities.kv_participation",
            "a container pack cannot take part in the engine's KV memory yet \
             (kv_participation, kv_mode \"shared_pool\")",
        );
    }

    // Installed files.
    errors.check(
        pack.installed_bytes >= 1,
        "installed_bytes",
        "must be at least 1",
    );
    relative_path(errors, "entrypoint", &pack.entrypoint);
    errors.check(
        pack.files.contains_key(&pack.entrypoint),
        "files",
        format!("entrypoint {} needs a checksum in files", pack.entrypoint),
    );
    if let Some(Installer::Bootstrap { path }) = &pack.installer {
        relative_path(errors, "installer.path", path);
        errors.check(
            pack.files.contains_key(path),
            "files",
            format!("installer.path {path} needs a checksum in files"),
        );
    }
    errors.check(
        !pack.files.is_empty(),
        "files",
        "must list at least one file",
    );
    digests(errors, "files", &pack.files);
    if let Some(blake3) = &pack.files_blake3 {
        digests(errors, "files_blake3", blake3);
        errors.check(
            blake3.keys().eq(pack.files.keys()),
            "files_blake3",
            "files_blake3 must list exactly the files in files",
        );
    }

    // Licenses.
    errors.check(
        !pack.licenses.is_empty(),
        "licenses",
        "must list at least one license",
    );
    let mut packaged = false;
    for (position, license) in pack.licenses.iter().enumerate() {
        errors.check(
            license.name.chars().any(|c| !c.is_whitespace()),
            format!("licenses[{position}].name"),
            "must not be blank",
        );
        if let Some(url) = &license.url {
            errors.check(
                !url.is_empty(),
                format!("licenses[{position}].url"),
                "must not be empty",
            );
        }
        if let Some(path) = &license.path {
            packaged = true;
            relative_path(errors, format!("licenses[{position}].path"), path);
            errors.check(
                pack.files.contains_key(path),
                format!("licenses[{position}].path"),
                format!("license {path} needs a checksum in files"),
            );
        }
    }
    errors.check(
        packaged,
        "licenses",
        "at least one license must be packaged (have a path)",
    );
}

pub(crate) fn index(index: &BackendIndex, list: &mut Vec<ValidationError>) {
    {
        let errors = &mut Errors {
            prefix: "",
            list: &mut *list,
        };
        errors.check(
            index.schema_version == SCHEMA_VERSION,
            "schema_version",
            "must be 1",
        );
        errors.check(
            !index.runtime_version.is_empty(),
            "runtime_version",
            "must not be empty",
        );
        errors.check(
            is_utc_timestamp(&index.generated_at),
            "generated_at",
            "must be a UTC time like 2026-12-10T00:00:00Z",
        );
    }
    let mut identities = HashSet::new();
    let mut owners: HashMap<&str, &str> = HashMap::new();
    for (position, entry) in index.packs.iter().enumerate() {
        let prefix = format!("packs[{position}]");
        pack(&entry.manifest, &prefix, &mut *list);
        let errors = &mut Errors {
            prefix: &prefix,
            list: &mut *list,
        };
        let manifest = &entry.manifest;
        errors.check(!entry.artifact.is_empty(), "artifact", "must not be empty");
        errors.check(
            entry.download_bytes >= 1,
            "download_bytes",
            "must be at least 1",
        );
        errors.check(
            is_hex_digest(&entry.sha256),
            "sha256",
            "must be 64 hex digits",
        );
        errors.check(
            !entry.signature.is_empty(),
            "signature",
            "must not be empty",
        );
        let identity = (
            manifest.backend.as_str(),
            manifest.profile.as_str(),
            manifest.platform.as_str(),
            manifest.pack_version.as_str(),
        );
        errors.check(
            identities.insert(identity),
            "",
            "the same backend, profile, platform and version appear twice",
        );
        for name in manifest.names() {
            let owner = *owners.entry(name).or_insert(manifest.backend.as_str());
            errors.check(
                owner == manifest.backend,
                "",
                format!("id {name} already names backend {owner}"),
            );
        }
    }
}

const BACKEND_ID_RULE: &str =
    "must be 1 to 128 characters: a lower-case letter or digit, then lower-case letters, digits, '.', '_' or '-'";

fn is_backend_id(value: &str) -> bool {
    value.len() <= 128 && is_contract_value(value)
}

/// `^[a-z0-9][a-z0-9._-]*$`
fn is_contract_value(value: &str) -> bool {
    let mut chars = value.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && chars
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
}

/// `^[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*$`
fn is_setting_path(value: &str) -> bool {
    value.split('.').all(|name| {
        !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    })
}

/// `^[A-Za-z0-9][A-Za-z0-9._/+-]*$`, 1 to 128 characters.
fn is_profile(value: &str) -> bool {
    let mut chars = value.chars();
    value.len() <= 128
        && chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '/' | '+' | '-'))
}

/// `^\S(.*\S)?$`: not empty, no line break, no surrounding whitespace.
fn is_trimmed_line(value: &str) -> bool {
    !value.is_empty()
        && value.trim() == value
        && !value.contains(['\n', '\r', '\u{2028}', '\u{2029}'])
}

const PINNED_IMAGE_RULE: &str = "must be an image pinned by digest, \
     [registry[:port]/]repository@sha256:<64 lower-case hex digits>, with no tag";

/// `^([A-Za-z0-9][A-Za-z0-9.-]*(:[0-9]+)?/)?<component>(/<component>)*@sha256:[0-9a-f]{64}$`,
/// at most 512 characters, where a component is
/// `[a-z0-9]+((\.|_|__|-+)[a-z0-9]+)*`.
fn is_pinned_image(value: &str) -> bool {
    let Some((name, digest)) = value.split_once('@') else {
        return false;
    };
    let digest_ok = digest.strip_prefix("sha256:").is_some_and(|hex| {
        hex.len() == 64
            && hex
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    });
    let components: Vec<&str> = name.split('/').collect();
    let Some((first, rest)) = components.split_first() else {
        return false;
    };
    let first_ok = is_image_component(first) || (!rest.is_empty() && is_registry(first));
    value.len() <= 512 && digest_ok && first_ok && rest.iter().all(|c| is_image_component(c))
}

/// `[a-z0-9]+((\.|_|__|-+)[a-z0-9]+)*`
fn is_image_component(value: &str) -> bool {
    let alnum = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    let bytes = value.as_bytes();
    if !bytes.first().is_some_and(|&b| alnum(b)) || !bytes.last().is_some_and(|&b| alnum(b)) {
        return false;
    }
    // Every run between two alphanumeric runs is a separator.
    value
        .split(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
        .filter(|separator| !separator.is_empty())
        .all(|separator| {
            matches!(separator, "." | "_" | "__") || separator.bytes().all(|b| b == b'-')
        })
}

/// `[A-Za-z0-9][A-Za-z0-9.-]*(:[0-9]+)?`
fn is_registry(value: &str) -> bool {
    let (host, port) = match value.split_once(':') {
        Some((host, port)) => (host, Some(port)),
        None => (value, None),
    };
    let mut chars = host.chars();
    let host_ok = chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-'));
    let port_ok = match port {
        Some(port) => !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()),
        None => true,
    };
    host_ok && port_ok
}

fn is_hex_digest(value: &str) -> bool {
    value.len() == 64 && value.chars().all(|c| c.is_ascii_hexdigit())
}

/// `^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$`
fn is_utc_timestamp(value: &str) -> bool {
    const SHAPE: &[u8] = b"dddd-dd-ddTdd:dd:ddZ";
    value.len() == SHAPE.len()
        && value.bytes().zip(SHAPE).all(|(byte, &shape)| match shape {
            b'd' => byte.is_ascii_digit(),
            other => byte == other,
        })
}

/// A path inside the installed pack: forward slashes, not absolute, no `..`.
fn relative_path(errors: &mut Errors<'_>, field: impl fmt::Display, path: &str) {
    let inside = !path.is_empty()
        && !path.starts_with('/')
        && !path.contains('\\')
        && !path.split('/').any(|segment| segment == "..")
        && !has_drive_letter(path);
    errors.check(
        inside,
        field,
        format!(
            "{path:?} must be a relative path inside the pack, with forward slashes and no '..'"
        ),
    );
}

fn has_drive_letter(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn digests(errors: &mut Errors<'_>, field: &str, files: &BTreeMap<String, String>) {
    for (path, digest) in files {
        relative_path(errors, format!("{field}[{path:?}]"), path);
        errors.check(
            is_hex_digest(digest),
            format!("{field}[{path:?}]"),
            "must be 64 hex digits",
        );
    }
}

fn contract_values(errors: &mut Errors<'_>, field: &str, values: &[String], required: bool) {
    errors.check(
        !required || !values.is_empty(),
        field,
        "must list at least one value",
    );
    for (position, value) in values.iter().enumerate() {
        errors.check(
            is_contract_value(value),
            format!("{field}[{position}]"),
            "must be lower case: a letter or digit, then letters, digits, '.', '_' or '-'",
        );
    }
    unique(errors, field, values);
}

fn unique(errors: &mut Errors<'_>, field: &str, values: &[String]) {
    let mut seen = BTreeSet::new();
    for value in values {
        if !seen.insert(value) {
            errors.add(field, format!("lists {value} twice"));
        }
    }
}
