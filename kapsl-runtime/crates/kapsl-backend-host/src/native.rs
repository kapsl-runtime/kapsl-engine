//! Backend-neutral native-pack loading and engine bridging.
//!
//! The signed pack manager remains the trust and installation boundary. This
//! module owns one versioned loader for every in-process adapter and exposes the
//! runtime-owned device allocator through `KapslBackendHostV1`. ORT is the
//! first consumer, but no ORT-specific type crosses this boundary.

use super::{BackendExecutionMode, BackendPackManifest};
use kapsl_backend_abi::*;
use kapsl_core::Manifest;
use kapsl_engine_api::Engine;
use kapsl_engine_core::runtime::model::NativeBackendPackIdentity;
use kapsl_engine_core::runtime::resources::RuntimeResources;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

mod allocator;
mod bridge;
mod calls;
mod cancel;
mod engine;
mod ffi;
mod instance;
mod stream;

// Only `ffi` holds an item used outside this module. The other re-exports
// let the files of this directory reach each other's items.
use bridge::*;
use cancel::*;
use engine::*;
pub use ffi::*;
use instance::*;
use stream::*;

pub(crate) const GENERIC_NATIVE_PACKS_ENV: &str = "KAPSL_GENERIC_NATIVE_PACKS";
const MAX_JSON_BUFFER_BYTES: usize = 8 * 1024 * 1024;
const MAX_RESULT_TENSORS: usize = 1024;
const MAX_TENSOR_RANK: usize = 32;
const NATIVE_STREAM_BUFFER_CHUNKS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy)]
struct KapslBackendApiPrefixV1 {
    magic: u32,
    abi_version: u32,
    struct_size: u32,
    wire_format: u32,
}

struct ActiveNativePack {
    manifest: BackendPackManifest,
    api: KapslBackendApiV1,
    descriptor: serde_json::Value,
    root: PathBuf,
    entrypoint: PathBuf,
    #[allow(dead_code)]
    library: libloading::Library,
}

/// The identity the signed index gives the pack of `manifest`.
pub(crate) fn native_pack_identity(manifest: &BackendPackManifest) -> NativeBackendPackIdentity {
    NativeBackendPackIdentity {
        backend: manifest.backend.clone(),
        profile: manifest.profile.clone(),
        pack_version: manifest.pack_version.clone(),
    }
}

fn active_native_packs() -> &'static Mutex<Vec<Arc<ActiveNativePack>>> {
    static ACTIVE: OnceLock<Mutex<Vec<Arc<ActiveNativePack>>>> = OnceLock::new();
    ACTIVE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Whether ONNX models on this host take the signed native pack route.
///
/// Signed ONNX packs are published only for some platforms (see
/// `onnx_lazy_packs_supported_for_platform`). Where they exist they are the
/// default; elsewhere the default is the embedded ONNX Runtime, because a
/// signed route that can never install a pack would refuse every ONNX model.
/// An explicit `KAPSL_GENERIC_NATIVE_PACKS` value always wins: `0` is the
/// rollback to embedded ORT, `1` insists on signed packs.
pub(crate) fn generic_native_backend_packs_enabled() -> Result<bool, String> {
    generic_native_backend_packs_enabled_for(&crate::current_platform())
}

/// The same decision for packs that will be installed on `platform`, which is
/// not the current host when preparing packs or bundles for another target.
pub(crate) fn generic_native_backend_packs_enabled_for(platform: &str) -> Result<bool, String> {
    let value = generic_native_packs_switch_value()?;
    resolve_generic_native_packs_switch(value.as_deref(), platform)
}

/// Whether `KAPSL_GENERIC_NATIVE_PACKS` is set at all, so messages can tell an
/// explicit rollback from the platform default.
pub(crate) fn generic_native_packs_switch_is_set() -> Result<bool, String> {
    Ok(generic_native_packs_switch_value()?.is_some())
}

fn generic_native_packs_switch_value() -> Result<Option<String>, String> {
    match std::env::var(GENERIC_NATIVE_PACKS_ENV) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(format!(
            "{GENERIC_NATIVE_PACKS_ENV} must be valid UTF-8 and set to 0 or 1"
        )),
    }
}

fn resolve_generic_native_packs_switch(
    value: Option<&str>,
    platform: &str,
) -> Result<bool, String> {
    match value {
        Some(value) => parse_generic_native_packs_switch(value),
        None => Ok(crate::onnx_lazy_packs_supported_for_platform(platform)),
    }
}

fn parse_generic_native_packs_switch(value: &str) -> Result<bool, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!(
            "{GENERIC_NATIVE_PACKS_ENV} must be a boolean (0/1, false/true, no/yes, or off/on)"
        )),
    }
}

/// Load the entry library of an installed pack.
///
/// A pack ships the libraries its entrypoint links to beside it. Linux and
/// macOS packs find them through their own `$ORIGIN` and `@loader_path` search
/// paths. Windows looks in the application directory and `PATH` instead, so
/// the pack's own directory is added to the search for this load: a DLL the
/// entrypoint imports is taken from the pack before the system directories,
/// and never from `PATH` or the current directory.
///
/// # Safety
///
/// Loading runs the library's initialisers; `path` must be a verified pack.
pub(crate) unsafe fn open_pack_library(
    path: &Path,
) -> Result<libloading::Library, libloading::Error> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{
            Library, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
        };
        let path = without_verbatim_prefix(path);
        // SAFETY: the caller's contract.
        unsafe {
            Library::load_with_flags(
                &path,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        }
        .map(Into::into)
    }
    #[cfg(not(windows))]
    {
        // SAFETY: the caller's contract.
        unsafe { libloading::Library::new(path) }
    }
}

/// `path` without the `\\?\` prefix `canonicalize` gives on Windows. The DLL
/// search of `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` takes its directory from the
/// plain form of the path.
#[cfg_attr(not(windows), allow(dead_code))]
fn without_verbatim_prefix(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    match text.strip_prefix(r"\\?\") {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => PathBuf::from(rest),
        _ => path.to_path_buf(),
    }
}

unsafe fn copy_native_backend_api(
    pointer: *const KapslBackendApiV1,
) -> Result<KapslBackendApiV1, String> {
    if pointer.is_null() {
        return Err("native backend ABI v1 entrypoint returned null".to_string());
    }
    // SAFETY: only the fixed prefix is read until the adapter proves that its
    // table is large enough for every v1 field this host will access.
    let header = unsafe { pointer.cast::<KapslBackendApiPrefixV1>().read() };
    if header.magic != KAPSL_BACKEND_ENTRYPOINT_MAGIC
        || header.abi_version != KAPSL_BACKEND_ABI_VERSION
        || header.wire_format != KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1
        || header.struct_size < std::mem::size_of::<KapslBackendApiV1>() as u32
    {
        return Err("native pack exposes an incompatible backend ABI v1 table".to_string());
    }
    // SAFETY: the adapter-declared struct size covers the complete v1 table.
    Ok(unsafe { pointer.read() })
}

pub(crate) fn activate_native_backend_pack(
    manifest: &BackendPackManifest,
    root: &Path,
) -> Result<(), String> {
    if manifest.execution_mode != BackendExecutionMode::Native {
        return Err(format!(
            "backend pack {}/{} is {}, not an in-process native pack",
            manifest.backend,
            manifest.profile,
            manifest.execution_mode.as_str()
        ));
    }
    let identity = (
        manifest.backend.as_str(),
        manifest.profile.as_str(),
        manifest.pack_version.as_str(),
    );
    let mut active = active_native_packs()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if active.iter().any(|pack| {
        (
            pack.manifest.backend.as_str(),
            pack.manifest.profile.as_str(),
            pack.manifest.pack_version.as_str(),
        ) == identity
    }) {
        return Ok(());
    }

    active.push(load_native_backend_pack(manifest, root)?);
    Ok(())
}

fn load_native_backend_pack(
    manifest: &BackendPackManifest,
    root: &Path,
) -> Result<Arc<ActiveNativePack>, String> {
    let root = root
        .canonicalize()
        .map_err(|error| format!("resolve native pack {}: {error}", root.display()))?;
    let entrypoint = root
        .join(&manifest.entrypoint)
        .canonicalize()
        .map_err(|error| {
            format!(
                "resolve native pack entrypoint {}: {error}",
                root.join(&manifest.entrypoint).display()
            )
        })?;
    if !entrypoint.starts_with(&root) {
        return Err("native pack entrypoint escapes its installation root".to_string());
    }

    // SAFETY: the pack manager verified the signed archive and confined the
    // canonical path to its atomic installation root.
    let library = unsafe { open_pack_library(&entrypoint) }.map_err(|error| {
        format!(
            "load native backend entrypoint {}: {error}",
            entrypoint.display()
        )
    })?;
    // SAFETY: symbol name and return type are fixed by kapsl-backend-abi v1.
    let api = unsafe {
        let entrypoint: libloading::Symbol<'_, KapslBackendEntrypointV1> = library
            .get(KAPSL_BACKEND_ENTRYPOINT_SYMBOL)
            .map_err(|error| format!("resolve native backend ABI v1 entrypoint: {error}"))?;
        let pointer = entrypoint();
        copy_native_backend_api(pointer)?
    };
    validate_native_backend_api(manifest, &api)?;
    let descriptor = describe_backend(&api)?;
    validate_native_backend_descriptor(manifest, &api, &descriptor)?;
    log::info!(
        "Activated signed native backend pack {}/{} version {} from {}",
        manifest.backend,
        manifest.profile,
        manifest.pack_version,
        root.display()
    );
    Ok(Arc::new(ActiveNativePack {
        manifest: manifest.clone(),
        api,
        descriptor,
        root,
        entrypoint,
        library,
    }))
}

fn validate_native_backend_api(
    manifest: &BackendPackManifest,
    api: &KapslBackendApiV1,
) -> Result<(), String> {
    if !api.is_compatible() {
        return Err("native pack exposes an incompatible backend ABI v1 table".to_string());
    }
    if !api.has_required_functions() {
        return Err("native pack ABI v1 function table is incomplete".to_string());
    }
    if !api.capabilities_are_consistent() {
        return Err("native pack ABI v1 capability table is contradictory".to_string());
    }
    let callable_capabilities = pack_capabilities_from_abi(api.capabilities);
    if manifest.capabilities != callable_capabilities {
        return Err(format!(
            "native {}/{} ABI capabilities do not match its signed pack capabilities",
            manifest.backend, manifest.profile
        ));
    }

    let execution = api.capabilities & KAPSL_BACKEND_CAP_EXECUTION_MASK;
    let expected = match manifest.accelerator_profile.as_str() {
        "cpu" => KAPSL_BACKEND_CAP_CPU,
        "cuda" => KAPSL_BACKEND_CAP_CUDA,
        "tensorrt" => KAPSL_BACKEND_CAP_CUDA | KAPSL_BACKEND_CAP_TENSORRT,
        profile => {
            return Err(format!(
                "native pack declares unsupported accelerator profile `{profile}`"
            ))
        }
    };
    if execution != expected {
        return Err(format!(
            "signed native pack profile `{}` requires execution capabilities 0x{expected:x}, but its ABI table declares 0x{execution:x}",
            manifest.accelerator_profile
        ));
    }
    if manifest.accelerator_profile != "cpu"
        && api.capabilities & KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR == 0
    {
        return Err(format!(
            "native {}/{} pack does not require the governed device allocator",
            manifest.backend, manifest.profile
        ));
    }
    Ok(())
}

fn pack_capabilities_from_abi(capabilities: u64) -> super::BackendPackCapabilities {
    super::BackendPackCapabilities {
        batching: capabilities & KAPSL_BACKEND_CAP_BATCHING != 0,
        streaming: capabilities & KAPSL_BACKEND_CAP_STREAMING != 0,
        cancellation: capabilities & KAPSL_BACKEND_CAP_CANCELLATION != 0,
        memory_reporting: capabilities & KAPSL_BACKEND_CAP_MEMORY_REPORTING != 0,
        governed_device_allocator: capabilities & KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR != 0,
        scoped_device_allocator: capabilities & KAPSL_BACKEND_CAP_SCOPED_DEVICE_ALLOCATOR != 0,
        kv_participation: capabilities & KAPSL_BACKEND_CAP_KV_PARTICIPANT != 0,
        concurrent_inference: capabilities & KAPSL_BACKEND_CAP_CONCURRENT_INFERENCE != 0,
    }
}

fn validate_native_backend_descriptor(
    manifest: &BackendPackManifest,
    api: &KapslBackendApiV1,
    descriptor: &serde_json::Value,
) -> Result<(), String> {
    let expected_profiles = serde_json::json!([manifest.profile]);
    let checks = [
        (
            descriptor.get("schema_version")
                == Some(&serde_json::json!(KAPSL_BACKEND_DESCRIPTOR_SCHEMA_V1)),
            "schema version",
        ),
        (
            descriptor.get("backend") == Some(&serde_json::json!(manifest.backend)),
            "backend identity",
        ),
        (
            descriptor.get("profiles") == Some(&expected_profiles),
            "compiled profile",
        ),
        (
            descriptor.get("backend_abi") == Some(&serde_json::json!(KAPSL_BACKEND_ABI_VERSION)),
            "backend ABI",
        ),
        (
            descriptor.get("wire_format")
                == Some(&serde_json::json!(KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1)),
            "wire format",
        ),
        (
            descriptor.get("execution_mode") == Some(&serde_json::json!("native")),
            "execution mode",
        ),
    ];
    if let Some((_, label)) = checks.into_iter().find(|(matches, _)| !matches) {
        return Err(format!(
            "native descriptor {label} does not match signed {}/{} pack and ABI table",
            manifest.backend, manifest.profile
        ));
    }
    if let Some(governed) = descriptor.get("governed_device_memory") {
        let expected = api.capabilities & KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR != 0;
        if governed != &serde_json::json!(expected) {
            return Err(format!(
                "native descriptor governed-device-memory declaration does not match signed {}/{} pack and ABI table",
                manifest.backend, manifest.profile
            ));
        }
    }
    for (field, signed) in [("formats", &manifest.formats), ("tasks", &manifest.tasks)] {
        let described = descriptor_contract_values(descriptor, field)?;
        let mut signed = signed
            .iter()
            .map(|value| value.trim().to_ascii_lowercase())
            .collect::<Vec<_>>();
        signed.sort();
        if described != signed {
            return Err(format!(
                "native descriptor {field} does not match signed {}/{} pack",
                manifest.backend, manifest.profile
            ));
        }
    }
    Ok(())
}

fn descriptor_contract_values(
    descriptor: &serde_json::Value,
    field: &str,
) -> Result<Vec<String>, String> {
    let values = descriptor
        .get(field)
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("native backend descriptor `{field}` must be an array"))?;
    let mut result = values
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(|value| value.trim().to_ascii_lowercase())
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    format!("native backend descriptor `{field}` contains a non-string value")
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    result.sort();
    result.dedup();
    if result.len() != values.len() {
        return Err(format!(
            "native backend descriptor `{field}` contains duplicate values"
        ));
    }
    Ok(result)
}

fn describe_backend(api: &KapslBackendApiV1) -> Result<serde_json::Value, String> {
    let mut output = KapslOwnedBuffer::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: function presence and table compatibility were validated above.
    let status =
        unsafe { api.describe.expect("validated describe function")(&mut output, &mut error) };
    if status != KAPSL_STATUS_OK {
        if !output.ptr.is_null() {
            let _ = take_owned_buffer(api, output, "discarded descriptor");
        }
        return Err(read_ffi_error(api, status, error));
    }
    if !error.ptr.is_null() {
        let _ = take_owned_buffer(api, error, "unexpected describe error");
    }
    let bytes = take_owned_buffer(api, output, "backend descriptor")?;
    let descriptor: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("decode native backend descriptor JSON: {error}"))?;
    if !descriptor.is_object() {
        return Err("native backend descriptor must be a JSON object".to_string());
    }
    Ok(descriptor)
}

fn active_native_pack(identity: &NativeBackendPackIdentity) -> Option<Arc<ActiveNativePack>> {
    active_native_packs()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .iter()
        .rev()
        .find(|pack| {
            pack.manifest.backend == identity.backend
                && pack.manifest.profile == identity.profile
                && pack.manifest.pack_version == identity.pack_version
        })
        .cloned()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_native_backend_pack_engine(
    identity: &NativeBackendPackIdentity,
    manifest: &Manifest,
    resources: &RuntimeResources,
    device_id: usize,
    model_id: u32,
    replica_id: u32,
    adapter_options: &serde_json::Map<String, serde_json::Value>,
) -> Result<Box<dyn Engine>, String> {
    let pack = active_native_pack(identity).ok_or_else(|| {
        format!(
            "selected signed native backend pack {}/{} version {} is not active",
            identity.backend, identity.profile, identity.pack_version
        )
    })?;
    // Pass the signed canonical accelerator name into the adapter. Provider
    // aliases are accepted only at the engine policy boundary and cannot
    // weaken the pack's exact initialization contract.
    let canonical_provider = pack.manifest.accelerator_profile.clone();
    let instance = NativePackInstance::initialize(
        pack,
        manifest,
        &canonical_provider,
        resources,
        device_id,
        model_id,
        replica_id,
        adapter_options,
    )?;
    Ok(Box::new(NativePackedEngine { instance }))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod boundary_tests;
