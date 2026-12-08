//! Activating a bundle on the offline host: extraction into the bundle
//! cache, validation of what was extracted, and installing its packs
//! through `BackendManager`.

use crate::bundle::{
    bundle_cache_root, inspect_bundle_manifest, read_bounded, read_bundle_manifest_file,
    target_for_accelerator_profile, target_for_bundle_host, target_for_onnx_profile,
    validate_bundle_manifest_shape, validate_bundle_relative_path, verify_bundle_tree,
    verify_checksum_inventory, verify_digest, BUNDLE_CHECKSUMS_PATH,
    BUNDLE_EXTRACTION_OVERHEAD_BYTES, BUNDLE_INDEX_PATH, BUNDLE_INDEX_SIGNATURE_PATH,
    BUNDLE_MANIFEST_NAME, MAX_BUNDLE_MANIFEST_BYTES,
};
use crate::{
    embedded_onnx_rollback_reason, generic_native_backend_packs_enabled,
    llama_cpp_lazy_packs_supported_for_platform, llama_cpp_pack_profile_for_target,
    onnx_backend_pack_requirements, onnx_lazy_packs_supported_for_platform,
    onnx_pack_profile_for_target, process_path_lock, safe_extract_tar_gz, sha256_file,
    unique_nonce, BackendAccelerator, BackendIndex, BackendManager, GENERIC_NATIVE_PACKS_ENV,
};
use fs2::FileExt;
use kapsl_engine_core::runtime::model::{
    inspect_serving_manifest, resolve_serving_backend, validate_model_contract,
    validate_serving_backend_declaration, ResolvedServingBackend,
};
use kapsl_engine_core::runtime::release::{
    runtime_release_version, MANAGED_SGLANG_PACK_PROFILE, MANAGED_VLLM_PACK_PROFILE,
};
use kapsl_engine_core::DynError;
use kapsl_hal::device::DeviceInfo;
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};

/// Resolve any bundle arguments to persistent embedded `.aimod` paths. Bundle
/// caches remain valid for the lifetime of the server and across later runs.
pub fn expand_run_bundles(
    inputs: &[PathBuf],
    device_info: &DeviceInfo,
) -> Result<Vec<PathBuf>, DynError> {
    let mut resolved = Vec::new();
    for input in inputs {
        if input
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|value| value.eq_ignore_ascii_case("kapsl-bundle"))
        {
            resolved.extend(activate_bundle(input, device_info)?);
        } else {
            resolved.push(input.clone());
        }
    }
    Ok(resolved)
}

fn activate_bundle(bundle: &Path, device_info: &DeviceInfo) -> Result<Vec<PathBuf>, DynError> {
    let cache_root = bundle_cache_root()?;
    let manager = BackendManager::from_env(true)?;
    activate_bundle_with_manager(bundle, device_info, &cache_root, &manager)
}

pub(super) fn activate_bundle_with_manager(
    bundle: &Path,
    device_info: &DeviceInfo,
    cache_root: &Path,
    manager: &BackendManager,
) -> Result<Vec<PathBuf>, DynError> {
    let absolute = bundle
        .canonicalize()
        .map_err(|error| format!("Invalid offline bundle path {}: {error}", bundle.display()))?;
    let bundle_digest = sha256_file(&absolute)?;
    fs::create_dir_all(cache_root)?;
    let locks = cache_root.join(".locks");
    fs::create_dir_all(&locks)?;
    let lock_path = locks.join(format!("{bundle_digest}.lock"));
    let process_lock = process_path_lock(&lock_path);
    let _process_guard = process_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)?;
    lock.lock_exclusive()?;

    let final_root = cache_root.join(&bundle_digest);
    if final_root.is_dir() {
        match validate_extracted_bundle(&final_root, device_info, manager) {
            Ok(models) => {
                let _ = FileExt::unlock(&lock);
                return Ok(models);
            }
            Err(error) => {
                let quarantine =
                    cache_root.join(format!(".invalid-{}-{}", bundle_digest, unique_nonce()));
                fs::rename(&final_root, quarantine).map_err(|rename_error| {
                    format!(
                        "Cached bundle {} is invalid ({error}) and could not be quarantined: {rename_error}",
                        final_root.display()
                    )
                })?;
            }
        }
    }

    let manifest = inspect_bundle_manifest(&absolute)?;
    validate_bundle_manifest_shape(&manifest)?;
    let required_space = manifest
        .total_payload_bytes
        .saturating_add(BUNDLE_EXTRACTION_OVERHEAD_BYTES);
    let available = fs2::available_space(cache_root)?;
    if required_space > available {
        return Err(format!(
            "Insufficient disk space for offline bundle: required {required_space} bytes, available {available} at {}",
            cache_root.display()
        )
        .into());
    }
    let stage = tempfile::Builder::new()
        .prefix(&format!(".bundle-{bundle_digest}-"))
        .tempdir_in(cache_root)?;
    safe_extract_tar_gz(
        &absolute,
        stage.path(),
        required_space.saturating_add(MAX_BUNDLE_MANIFEST_BYTES),
    )?;
    let stage_root = stage.path().to_path_buf();
    let staged_models = validate_extracted_bundle(&stage_root, device_info, manager)?;
    let model_paths = staged_models
        .iter()
        .map(|path| {
            path.strip_prefix(&stage_root)
                .map(Path::to_path_buf)
                .map_err(|error| format!("Resolve staged bundle model path: {error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    fs::rename(stage.keep(), &final_root)?;
    let _ = FileExt::unlock(&lock);
    Ok(model_paths
        .into_iter()
        .map(|relative| final_root.join(relative))
        .collect())
}

fn validate_extracted_bundle(
    root: &Path,
    device_info: &DeviceInfo,
    manager: &BackendManager,
) -> Result<Vec<PathBuf>, DynError> {
    let signed_onnx_route = generic_native_backend_packs_enabled()?;
    let manifest = read_bundle_manifest_file(&root.join(BUNDLE_MANIFEST_NAME))?;
    validate_bundle_manifest_shape(&manifest)?;
    if manifest.runtime_version != runtime_release_version() {
        return Err(format!(
            "Offline bundle targets Kapsl {}, but this runtime is {}",
            manifest.runtime_version,
            runtime_release_version()
        )
        .into());
    }
    let target = target_for_bundle_host(&manifest.target, device_info)?;

    let index_path = root.join(BUNDLE_INDEX_PATH);
    let signature_path = root.join(BUNDLE_INDEX_SIGNATURE_PATH);
    verify_digest(
        &root.join(BUNDLE_CHECKSUMS_PATH),
        &manifest.checksums_sha256,
        "checksum inventory",
    )?;
    verify_checksum_inventory(root, &manifest)?;
    verify_bundle_tree(root, &manifest)?;
    let index_bytes = read_bounded(&index_path, 8 * 1024 * 1024)?;
    let signature = String::from_utf8(read_bounded(&signature_path, 64 * 1024)?)?;
    let index: BackendIndex = manager.cache_verified_index_bytes(&index_bytes, signature.trim())?;

    let mut backend_ids = HashSet::new();
    let mut selected_packs = Vec::with_capacity(manifest.backends.len());
    for bundled in &manifest.backends {
        validate_bundle_relative_path(&bundled.path)?;
        if !backend_ids.insert((bundled.backend.clone(), bundled.profile.clone())) {
            return Err(format!(
                "Offline bundle repeats backend {}/{}",
                bundled.backend, bundled.profile
            )
            .into());
        }
        let matching = index
            .packs
            .iter()
            .filter(|pack| {
                pack.backend == bundled.backend
                    && pack.profile == bundled.profile
                    && pack.sha256.eq_ignore_ascii_case(&bundled.sha256)
                    && pack.download_bytes == bundled.bytes
            })
            .collect::<Vec<_>>();
        let [pack] = matching.as_slice() else {
            return Err(format!(
                "Bundled backend {}/{} does not identify exactly one entry in its signed index",
                bundled.backend, bundled.profile
            )
            .into());
        };
        let pack_target = target_for_accelerator_profile(&target, &pack.accelerator_profile)?;
        manager.validate_pack_for_target(pack, &pack_target)?;
        let pack = (*pack).clone();
        let archive_path = root.join(&bundled.path);
        selected_packs.push((pack, archive_path));
    }

    let mut models = Vec::with_capacity(manifest.models.len());
    let mut model_paths = HashSet::new();
    let mut required_backend_ids = HashSet::new();
    for model in &manifest.models {
        validate_bundle_relative_path(&model.path)?;
        if !model_paths.insert(model.path.clone()) {
            return Err(format!("Offline bundle repeats model path {}", model.path).into());
        }
        let path = root.join(&model.path);
        if fs::metadata(&path)?.len() != model.bytes {
            return Err(format!("Bundled model {} has the wrong size", model.name).into());
        }
        // Validate the embedded model contract before exposing its path to the
        // ordinary startup planner.
        let embedded_manifest = inspect_serving_manifest(&path)?;
        validate_model_contract(&embedded_manifest)?;
        validate_serving_backend_declaration(&embedded_manifest)?;
        // A bundle records the package's own decision: no load request here.
        let decision = resolve_serving_backend(
            &embedded_manifest,
            None,
            target.accelerator != BackendAccelerator::Cpu,
        )?;
        if decision.selected == ResolvedServingBackend::Vllm {
            required_backend_ids
                .insert(("vllm".to_string(), MANAGED_VLLM_PACK_PROFILE.to_string()));
        }
        if decision.selected == ResolvedServingBackend::Sglang {
            required_backend_ids.insert((
                "sglang".to_string(),
                MANAGED_SGLANG_PACK_PROFILE.to_string(),
            ));
        }
        if kapsl_core::EngineKind::resolve(&embedded_manifest).uses_onnx_session() {
            if signed_onnx_route {
                if !onnx_lazy_packs_supported_for_platform(&target.platform) {
                    return Err(format!(
                        "model `{}` requires a signed native backend pack, but target {} does not support packaged ONNX adapters; set {}=0 only for an explicit embedded ORT rollback",
                        embedded_manifest.project_name, target.platform, GENERIC_NATIVE_PACKS_ENV
                    )
                    .into());
                }
                if let Some(profile) =
                    onnx_pack_profile_for_target(&embedded_manifest, target.accelerator)?
                {
                    let pack_target = target_for_onnx_profile(&target, profile);
                    let requirements = onnx_backend_pack_requirements(&embedded_manifest, profile)?;
                    let selection =
                        manager.select_compatible_pack(&index, &requirements, &pack_target)?;
                    required_backend_ids
                        .insert((selection.manifest.backend, selection.manifest.profile));
                }
            } else {
                embedded_onnx_rollback_reason(&embedded_manifest)?;
            }
        }
        if llama_cpp_lazy_packs_supported_for_platform(&target.platform) {
            if let Some(profile) =
                llama_cpp_pack_profile_for_target(&embedded_manifest, target.accelerator)
            {
                required_backend_ids
                    .insert(("llama-cpp".to_string(), profile.profile().to_string()));
            }
        }
        models.push(path);
    }
    if backend_ids != required_backend_ids {
        let missing = required_backend_ids
            .difference(&backend_ids)
            .cloned()
            .collect::<Vec<_>>();
        let unexpected = backend_ids
            .difference(&required_backend_ids)
            .cloned()
            .collect::<Vec<_>>();
        return Err(format!(
            "Offline bundle backend closure does not match its models (missing: {missing:?}, unexpected: {unexpected:?})"
        )
        .into());
    }
    // No pack is installed until every model contract and the exact backend
    // closure have passed verification.
    for (pack, archive_path) in selected_packs {
        manager.install_pack_from_archive(&pack, &archive_path)?;
    }
    Ok(models)
}
