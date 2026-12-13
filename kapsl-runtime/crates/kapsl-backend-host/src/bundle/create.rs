//! Creating a bundle: the models, the signed backend index and every
//! pack the target host needs, written as one archive.

use crate::bundle::{
    append_bytes, append_file, resolve_bundle_target, sanitize_bundle_name, sha256_bytes,
    target_for_llama_profile, target_for_onnx_profile, BundleManifest, BundleRequest,
    BundleSummary, BundledBackend, BundledModel, PreparedPack, BUNDLE_CHECKSUMS_PATH,
    BUNDLE_INDEX_PATH, BUNDLE_INDEX_SIGNATURE_PATH, BUNDLE_LICENSES_PATH, BUNDLE_MANIFEST_NAME,
    BUNDLE_SCHEMA_VERSION,
};
use crate::pack_route::routed_pack;
use crate::{
    llama_cpp_pack_profile_for_target, onnx_backend_pack_requirements,
    onnx_pack_profile_for_target, packs_published_for, packs_unpublished, sha256_file,
    BackendAccelerator, BackendIndex, BackendManager, BackendPackManifest, BackendTarget,
};
use flate2::write::GzEncoder;
use flate2::Compression;
use kapsl_core::loader::Manifest;
use kapsl_engine_core::runtime::model::{
    inspect_serving_manifest, resolve_serving_backend, validate_model_contract,
    validate_serving_backend_declaration, ResolvedServingBackend,
};
use kapsl_engine_core::runtime::release::{MANAGED_SGLANG_PACK_PROFILE, MANAGED_VLLM_PACK_PROFILE};
use kapsl_engine_core::runtime::resources::probe_devices;
use kapsl_engine_core::DynError;
use kapsl_hal::device::DeviceInfo;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tar::Builder;

/// Writes a self-contained `.kapsl-bundle`: the models plus every backend
/// pack they need on the target host, each pack stored once.
pub fn write_bundle(args: BundleRequest) -> Result<BundleSummary, DynError> {
    let detected = probe_devices();
    let manager = BackendManager::from_env(false)?;
    create_bundle(&args, &detected, &manager)
}

/// Add the packs that the routes of the serving policy need for the model of
/// `manifest` on `target`.
fn policy_packs(
    manager: &BackendManager,
    index: &BackendIndex,
    target: &BackendTarget,
    packs_published: bool,
    manifest: &Manifest,
    required_packs: &mut BTreeMap<(String, String), BackendPackManifest>,
) -> Result<(), DynError> {
    validate_model_contract(manifest)?;
    validate_serving_backend_declaration(manifest)?;
    let decision = resolve_serving_backend(
        manifest,
        None,
        target.accelerator != BackendAccelerator::Cpu,
    )?;
    if decision.selected == ResolvedServingBackend::Vllm {
        let pack = manager.select_pack(index, "vllm", Some(MANAGED_VLLM_PACK_PROFILE), target)?;
        required_packs.insert((pack.backend.clone(), pack.profile.clone()), pack);
    }
    if decision.selected == ResolvedServingBackend::Sglang {
        let pack =
            manager.select_pack(index, "sglang", Some(MANAGED_SGLANG_PACK_PROFILE), target)?;
        required_packs.insert((pack.backend.clone(), pack.profile.clone()), pack);
    }
    let kind = kapsl_core::EngineKind::resolve(manifest);
    if (kind.uses_onnx_session() || kind.is_gguf()) && !packs_published {
        return Err(packs_unpublished(manifest, &target.platform).into());
    }
    if kind.uses_onnx_session() {
        if let Some(profile) = onnx_pack_profile_for_target(manifest, target.accelerator)? {
            let pack_target = target_for_onnx_profile(target, profile);
            let requirements = onnx_backend_pack_requirements(manifest, profile)?;
            let selection = manager.select_compatible_pack(index, &requirements, &pack_target)?;
            let pack = selection.manifest;
            required_packs.insert((pack.backend.clone(), pack.profile.clone()), pack);
        }
    }
    if packs_published {
        if let Some(profile) = llama_cpp_pack_profile_for_target(manifest, target.accelerator) {
            let pack_target = target_for_llama_profile(target, profile);
            let pack =
                manager.select_pack(index, "llama-cpp", Some(profile.profile()), &pack_target)?;
            required_packs.insert((pack.backend.clone(), pack.profile.clone()), pack);
        }
    }
    Ok(())
}

pub(super) fn create_bundle(
    args: &BundleRequest,
    detected: &DeviceInfo,
    manager: &BackendManager,
) -> Result<BundleSummary, DynError> {
    if args.output.exists() {
        return Err(format!(
            "Refusing to overwrite existing bundle {}; choose a new --output path",
            args.output.display()
        )
        .into());
    }
    let output_parent = args.output.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(output_parent)?;

    let local_artifacts_root = args
        .backend_artifacts_dir
        .as_deref()
        .map(canonical_local_artifacts_root)
        .transpose()?;

    let (target, target_manifest) = resolve_bundle_target(args.target.as_deref(), detected)?;
    let (index, index_bytes, index_signature) = manager.verified_index_material()?;
    let packs_published = packs_published_for(&target.platform);

    let scratch = tempfile::tempdir_in(output_parent)?;
    let mut models = Vec::with_capacity(args.model.len());
    let mut model_sources = Vec::with_capacity(args.model.len());
    let mut required_packs = BTreeMap::<(String, String), BackendPackManifest>::new();
    let mut used_paths = HashSet::new();

    for (position, model_path) in args.model.iter().enumerate() {
        let absolute = model_path
            .canonicalize()
            .map_err(|error| format!("Invalid model path {}: {error}", model_path.display()))?;
        if !absolute.is_file()
            || absolute
                .extension()
                .and_then(|value| value.to_str())
                .is_none_or(|value| !value.eq_ignore_ascii_case("aimod"))
        {
            return Err(format!(
                "Offline bundles currently accept .aimod package files; got {}",
                absolute.display()
            )
            .into());
        }
        let manifest = inspect_serving_manifest(&absolute)?;
        // A bundle records the package's own decision: no load request here.
        // A model that no route of the serving policy keeps takes the backend
        // pack the pack manifests choose for it on the target.
        if let Some(routed) = routed_pack(manager, &target, &manifest, None)? {
            required_packs.insert(routed.identity(), routed.entry);
        } else {
            policy_packs(
                manager,
                &index,
                &target,
                packs_published,
                &manifest,
                &mut required_packs,
            )?;
        }

        let file_name = absolute
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("model.aimod");
        let safe_name = sanitize_bundle_name(file_name);
        let mut bundle_path = format!("models/{position:03}-{safe_name}");
        while !used_paths.insert(bundle_path.clone()) {
            bundle_path = format!("models/{position:03}-{}-{safe_name}", used_paths.len());
        }
        let bytes = fs::metadata(&absolute)?.len();
        models.push(BundledModel {
            name: manifest.project_name,
            path: bundle_path,
            sha256: sha256_file(&absolute)?.to_ascii_lowercase(),
            bytes,
        });
        model_sources.push(absolute);
    }

    let mut prepared_packs = Vec::with_capacity(required_packs.len());
    for (position, (_, pack)) in required_packs.into_iter().enumerate() {
        let archive = if let Some(root) = local_artifacts_root.as_deref() {
            local_backend_artifact(manager, &pack, root)?
        } else {
            // Use a path owned by the surrounding TempDir rather than keeping
            // an open NamedTempFile handle. Windows otherwise rejects the
            // manager's create/truncate call during cross-platform preparation.
            let archive = scratch.path().join(format!("backend-{position}.tar.gz"));
            manager.fetch_pack_archive(&pack, &archive)?;
            archive
        };
        let bundle_path = format!(
            "backends/{}/{}.tar.gz",
            sanitize_bundle_name(&pack.backend),
            sanitize_bundle_name(&pack.profile)
        );
        prepared_packs.push(PreparedPack {
            manifest: pack,
            archive,
            bundle_path,
        });
    }

    let bundled_backends = prepared_packs
        .iter()
        .map(|prepared| BundledBackend {
            backend: prepared.manifest.backend.clone(),
            profile: prepared.manifest.profile.clone(),
            path: prepared.bundle_path.clone(),
            sha256: prepared.manifest.sha256.to_ascii_lowercase(),
            bytes: prepared.manifest.download_bytes,
        })
        .collect::<Vec<_>>();
    let license_bytes = serde_json::to_vec_pretty(
        &prepared_packs
            .iter()
            .map(|prepared| {
                serde_json::json!({
                    "backend": prepared.manifest.backend,
                    "profile": prepared.manifest.profile,
                    "notices": prepared.manifest.licenses,
                })
            })
            .collect::<Vec<_>>(),
    )?;
    let index_signature_bytes = index_signature.as_bytes();

    let mut checksum_rows = Vec::new();
    checksum_rows.push((sha256_bytes(&index_bytes), BUNDLE_INDEX_PATH.to_string()));
    checksum_rows.push((
        sha256_bytes(index_signature_bytes),
        BUNDLE_INDEX_SIGNATURE_PATH.to_string(),
    ));
    checksum_rows.push((
        sha256_bytes(&license_bytes),
        BUNDLE_LICENSES_PATH.to_string(),
    ));
    checksum_rows.extend(
        models
            .iter()
            .map(|model| (model.sha256.clone(), model.path.clone())),
    );
    checksum_rows.extend(
        bundled_backends
            .iter()
            .map(|backend| (backend.sha256.clone(), backend.path.clone())),
    );
    checksum_rows.sort_by(|left, right| left.1.cmp(&right.1));
    let checksum_bytes = checksum_rows
        .iter()
        .map(|(digest, path)| format!("{digest}  {path}\n"))
        .collect::<String>()
        .into_bytes();

    let total_payload_bytes = models
        .iter()
        .map(|model| model.bytes)
        .chain(bundled_backends.iter().map(|backend| backend.bytes))
        .chain([
            index_bytes.len() as u64,
            index_signature_bytes.len() as u64,
            license_bytes.len() as u64,
            checksum_bytes.len() as u64,
        ])
        .fold(0_u64, u64::saturating_add);
    let bundle_manifest = BundleManifest {
        schema_version: BUNDLE_SCHEMA_VERSION,
        runtime_version: manager.runtime_version().to_string(),
        created_at_unix_seconds: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        target: target_manifest,
        total_payload_bytes,
        backend_index_sha256: sha256_bytes(&index_bytes),
        backend_index_signature_sha256: sha256_bytes(index_signature_bytes),
        checksums_sha256: sha256_bytes(&checksum_bytes),
        licenses_sha256: sha256_bytes(&license_bytes),
        models,
        backends: bundled_backends,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&bundle_manifest)?;

    let temporary = tempfile::NamedTempFile::new_in(output_parent)?;
    let output_file = temporary.reopen()?;
    let encoder = GzEncoder::new(output_file, Compression::fast());
    let mut archive = Builder::new(encoder);
    append_bytes(&mut archive, BUNDLE_MANIFEST_NAME, &manifest_bytes, 0o644)?;
    append_bytes(&mut archive, BUNDLE_INDEX_PATH, &index_bytes, 0o644)?;
    append_bytes(
        &mut archive,
        BUNDLE_INDEX_SIGNATURE_PATH,
        index_signature_bytes,
        0o644,
    )?;
    append_bytes(&mut archive, BUNDLE_CHECKSUMS_PATH, &checksum_bytes, 0o644)?;
    append_bytes(&mut archive, BUNDLE_LICENSES_PATH, &license_bytes, 0o644)?;
    for (model, source) in bundle_manifest.models.iter().zip(model_sources.iter()) {
        append_file(&mut archive, &model.path, source, 0o644)?;
    }
    for prepared in &prepared_packs {
        append_file(
            &mut archive,
            &prepared.bundle_path,
            &prepared.archive,
            0o644,
        )?;
    }
    archive.finish()?;
    let encoder = archive.into_inner()?;
    let output_file = encoder.finish()?;
    output_file.sync_all()?;
    drop(output_file);
    temporary
        .persist_noclobber(&args.output)
        .map_err(|error| error.error)?;

    Ok(BundleSummary {
        output: args.output.clone(),
        models: bundle_manifest.models.len(),
        backend_packs: bundle_manifest.backends.len(),
        target: format!(
            "{}-{}",
            bundle_manifest.target.platform, bundle_manifest.target.accelerator
        ),
    })
}

fn canonical_local_artifacts_root(path: &Path) -> Result<PathBuf, DynError> {
    let root = path.canonicalize().map_err(|error| {
        format!(
            "Invalid local backend artifacts directory {}: {error}",
            path.display()
        )
    })?;
    if !root.is_dir() {
        return Err(format!(
            "Local backend artifacts path is not a directory: {}",
            root.display()
        )
        .into());
    }
    Ok(root)
}

pub(super) fn local_backend_artifact(
    manager: &BackendManager,
    pack: &BackendPackManifest,
    root: &Path,
) -> Result<PathBuf, DynError> {
    let file_name = pack
        .artifact
        .rsplit('/')
        .next()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            format!(
                "Signed backend artifact URL has no filename for {}/{}: {}",
                pack.backend, pack.profile, pack.artifact
            )
        })?;
    let relative = Path::new(file_name);
    if relative.components().count() != 1
        || !matches!(relative.components().next(), Some(Component::Normal(_)))
    {
        return Err(format!(
            "Signed backend artifact URL has an unsafe filename for {}/{}: {}",
            pack.backend, pack.profile, pack.artifact
        )
        .into());
    }
    let candidate = root.join(relative).canonicalize().map_err(|error| {
        format!(
            "Local backend artifact {} for {}/{} is unavailable: {error}",
            root.join(relative).display(),
            pack.backend,
            pack.profile
        )
    })?;
    if !candidate.starts_with(root) || !candidate.is_file() {
        return Err(format!(
            "Local backend artifact escapes its configured directory or is not a file: {}",
            candidate.display()
        )
        .into());
    }
    manager.verify_pack_archive(pack, &candidate)?;
    Ok(candidate)
}
