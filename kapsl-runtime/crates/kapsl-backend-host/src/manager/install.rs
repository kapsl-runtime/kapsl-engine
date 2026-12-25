//! Installing a pack: download, verify, extract into a staging
//! directory and move it into the cache.

use crate::manager::{
    atomic_write, checksums, directory_size, ensure_available_space, entrypoint_is_usable,
    find_payload_root, lock_file, process_path_lock, read_dirs, read_json_bounded,
    safe_extract_tar_gz, sha256_file, sync_parent, sync_tree_security, unique_nonce,
    validate_cache_component, validate_payload_manifest, validate_tree_symlinks, BackendInstaller,
    BackendManager, BackendManagerError, BackendPackManifest, BackendPayloadManifest,
    InstalledPackRecord, ManagerResult, INSTALLED_SIZE_TOLERANCE_BYTES, INSTALL_RECORD_NAME,
    INSTALL_SPACE_OVERHEAD_BYTES, MAX_MANIFEST_BYTES, PAYLOAD_MANIFEST_NAME,
};
use fs2::FileExt;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// A pack checksum check that takes longer than this is logged at info: it
/// is part of the time a load takes (issue #573).
const SLOW_CHECKSUM_CHECK: Duration = Duration::from_secs(1);

impl BackendManager {
    pub(crate) fn ensure_pack(&self, pack: &BackendPackManifest) -> ManagerResult<PathBuf> {
        let _maintenance = self.acquire_maintenance_read()?;
        self.validate_pack_manifest(pack, None)?;
        let final_path = self.installed_path(pack)?;
        let lock_path = self.install_lock_path(pack)?;
        let process_lock = process_path_lock(&lock_path);
        let _process_guard = process_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let lock = lock_file(&lock_path)?;
        lock.lock_exclusive().map_err(|error| {
            BackendManagerError::new(format!(
                "lock backend installation {}: {error}",
                lock_path.display()
            ))
        })?;

        self.cleanup_stale_install_stages(pack)?;
        // Before the pack's files, so that a host without the image's Docker
        // fails before the download. Also for an installed pack: Docker may
        // have removed the image since.
        self.ensure_container_image(pack)?;
        if self.installed_pack_is_valid(pack)? {
            let _ = fs2::FileExt::unlock(&lock);
            return Ok(final_path);
        }
        if self.config.offline {
            let _ = fs2::FileExt::unlock(&lock);
            return Err(BackendManagerError::new(format!(
                "backend `{}/{}` is not installed and Kapsl is offline; prepare a .kapsl-bundle on a connected machine or run `kapsl backend ensure MODEL` while online",
                pack.backend, pack.profile
            )));
        }

        let staging_parent = self.pack_staging_root(pack)?;
        fs::create_dir_all(&staging_parent)?;
        ensure_available_space(
            &staging_parent,
            pack.download_bytes
                .saturating_mul(2)
                .saturating_add(pack.installed_bytes)
                .saturating_add(INSTALL_SPACE_OVERHEAD_BYTES),
            "download and install backend pack",
        )?;
        let stage = tempfile::Builder::new()
            .prefix("install-")
            .tempdir_in(&staging_parent)
            .map_err(|error| {
                BackendManagerError::new(format!(
                    "create backend staging directory under {}: {error}",
                    staging_parent.display()
                ))
            })?;
        let archive_path = stage.path().join("backend-pack.tar.gz");
        eprintln!(
            "Downloading Kapsl backend {}/{} ({} bytes)...",
            pack.backend, pack.profile, pack.download_bytes
        );
        self.download_artifact(pack, &archive_path)?;
        self.install_verified_archive_locked(pack, &archive_path, &final_path, stage.path())?;
        let _ = fs2::FileExt::unlock(&lock);
        Ok(final_path)
    }

    /// Install an archive that was carried by a verified offline bundle. The
    /// caller supplies the signed index entry; this method re-verifies the
    /// artifact before it can enter the shared cache.
    pub(crate) fn install_pack_from_archive(
        &self,
        pack: &BackendPackManifest,
        archive_path: &Path,
    ) -> ManagerResult<PathBuf> {
        let _maintenance = self.acquire_maintenance_read()?;
        self.validate_pack_manifest(pack, None)?;
        self.verify_artifact_file(pack, archive_path)?;
        let final_path = self.installed_path(pack)?;
        let lock_path = self.install_lock_path(pack)?;
        let process_lock = process_path_lock(&lock_path);
        let _process_guard = process_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let lock = lock_file(&lock_path)?;
        lock.lock_exclusive().map_err(|error| {
            BackendManagerError::new(format!(
                "lock backend installation {}: {error}",
                lock_path.display()
            ))
        })?;
        self.cleanup_stale_install_stages(pack)?;
        if !self.installed_pack_is_valid(pack)? {
            let staging_parent = self.pack_staging_root(pack)?;
            fs::create_dir_all(&staging_parent)?;
            let stage = tempfile::Builder::new()
                .prefix("install-")
                .tempdir_in(&staging_parent)
                .map_err(|error| BackendManagerError::new(error.to_string()))?;
            self.install_verified_archive_locked(pack, archive_path, &final_path, stage.path())?;
        }
        let _ = fs2::FileExt::unlock(&lock);
        Ok(final_path)
    }

    pub(crate) fn fetch_pack_archive(
        &self,
        pack: &BackendPackManifest,
        destination: &Path,
    ) -> ManagerResult<()> {
        if self.config.offline {
            return Err(BackendManagerError::new(format!(
                "cannot download backend `{}/{}` while offline",
                pack.backend, pack.profile
            )));
        }
        self.download_artifact(pack, destination)
    }

    /// Verify a caller-supplied archive against its signed index entry without
    /// installing it. Offline bundle creation uses this for release artifacts
    /// already present on the preparation host.
    pub(crate) fn verify_pack_archive(
        &self,
        pack: &BackendPackManifest,
        archive_path: &Path,
    ) -> ManagerResult<()> {
        self.validate_pack_manifest(pack, None)?;
        self.verify_artifact_file(pack, archive_path)
    }

    fn install_lock_path(&self, pack: &BackendPackManifest) -> ManagerResult<PathBuf> {
        validate_cache_component("backend", &pack.backend)?;
        validate_cache_component("profile", &pack.profile)?;
        Ok(self
            .runtime_cache_root()
            .join(".locks")
            .join(&pack.backend)
            .join(format!("{}.lock", pack.profile)))
    }

    pub(super) fn pack_staging_root(&self, pack: &BackendPackManifest) -> ManagerResult<PathBuf> {
        validate_cache_component("backend", &pack.backend)?;
        validate_cache_component("profile", &pack.profile)?;
        Ok(self
            .runtime_cache_root()
            .join(".staging")
            .join(&pack.backend)
            .join(&pack.profile))
    }

    pub(crate) fn installed_pack_is_valid(
        &self,
        expected: &BackendPackManifest,
    ) -> ManagerResult<bool> {
        let root = self.installed_path(expected)?;
        if !root.is_dir() {
            return Ok(false);
        }
        let record_path = root.join(INSTALL_RECORD_NAME);
        let record =
            match read_json_bounded::<InstalledPackRecord>(&record_path, MAX_MANIFEST_BYTES) {
                Ok(record) => record,
                Err(_) => return Ok(false),
            };
        if record.manifest != *expected {
            return Ok(false);
        }
        if validate_tree_symlinks(&root, &root).is_err() {
            return Ok(false);
        }
        if !entrypoint_is_usable(&root, expected)? {
            return Ok(false);
        }
        let started = Instant::now();
        let (files, algorithm) = match &expected.files_blake3 {
            Some(files) => (files, checksums::Algorithm::Blake3),
            None => (&expected.files, checksums::Algorithm::Sha256),
        };
        let valid = checksums::verify_installed_files(&root, files, algorithm)?;
        // A check that takes long is part of a load's time, so it is shown.
        let level = if started.elapsed() > SLOW_CHECKSUM_CHECK {
            log::Level::Info
        } else {
            log::Level::Debug
        };
        log::log!(
            level,
            "Installed backend pack checksums {}/{} files={} valid={} elapsed_ms={:.3} algorithm={:?}",
            expected.backend,
            expected.profile,
            files.len(),
            valid,
            started.elapsed().as_secs_f64() * 1000.0,
            algorithm
        );
        if !valid {
            return Ok(false);
        }
        for notice in &expected.licenses {
            if notice
                .path
                .as_deref()
                .is_some_and(|relative| !root.join(relative).is_file())
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn download_artifact(
        &self,
        pack: &BackendPackManifest,
        destination: &Path,
    ) -> ManagerResult<()> {
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Some(path) = pack.artifact.strip_prefix("file://") {
            if !self.config.allow_file_artifacts {
                return Err(BackendManagerError::new(
                    "file:// backend artifacts are disabled",
                ));
            }
            fs::copy(Path::new(path), destination).map_err(|error| {
                BackendManagerError::new(format!("copy backend artifact: {error}"))
            })?;
        } else {
            if !pack.artifact.starts_with("https://") {
                return Err(BackendManagerError::new(format!(
                    "backend artifact URL must use HTTPS: {}",
                    pack.artifact
                )));
            }
            let agent = kapsl_engine_core::http_client::http_agent_for_transfer();
            let mut response = agent.get(&pack.artifact).call().map_err(|error| {
                BackendManagerError::new(format!(
                    "download backend artifact {}: {}",
                    pack.artifact,
                    kapsl_engine_core::http_client::format_remote_http_error(error)
                ))
            })?;
            let file = File::create(destination)?;
            let mut writer = BufWriter::new(file);
            let mut reader = response
                .body_mut()
                .as_reader()
                .take(pack.download_bytes + 1);
            let copied = std::io::copy(&mut reader, &mut writer)?;
            writer.flush()?;
            if copied != pack.download_bytes {
                return Err(BackendManagerError::new(format!(
                    "backend artifact size mismatch: expected {} bytes, received {}",
                    pack.download_bytes, copied
                )));
            }
        }
        self.verify_artifact_file(pack, destination)
    }

    fn verify_artifact_file(
        &self,
        pack: &BackendPackManifest,
        archive_path: &Path,
    ) -> ManagerResult<()> {
        let size = fs::metadata(archive_path)?.len();
        if size != pack.download_bytes {
            return Err(BackendManagerError::new(format!(
                "backend artifact size mismatch: expected {} bytes, got {}",
                pack.download_bytes, size
            )));
        }
        let actual = sha256_file(archive_path)?;
        if actual != pack.sha256.to_ascii_lowercase() {
            return Err(BackendManagerError::new(format!(
                "backend artifact checksum mismatch: expected {}, got {}",
                pack.sha256, actual
            )));
        }
        self.verify_artifact_signature(&actual, &pack.signature)
    }

    fn install_verified_archive_locked(
        &self,
        pack: &BackendPackManifest,
        archive_path: &Path,
        final_path: &Path,
        stage_root: &Path,
    ) -> ManagerResult<()> {
        // Always re-check at the installation boundary. Bundle extraction or a
        // local filesystem race cannot turn prior verification into trust.
        self.verify_artifact_file(pack, archive_path)?;
        ensure_available_space(
            stage_root,
            pack.download_bytes
                .saturating_add(pack.installed_bytes)
                .saturating_add(INSTALL_SPACE_OVERHEAD_BYTES),
            "extract and install backend pack",
        )?;
        let extract_root = stage_root.join("extracted");
        fs::create_dir_all(&extract_root)?;
        safe_extract_tar_gz(
            archive_path,
            &extract_root,
            pack.installed_bytes.saturating_add(pack.download_bytes),
        )?;
        let payload_root = find_payload_root(&extract_root)?;
        let payload: BackendPayloadManifest = read_json_bounded(
            &payload_root.join(PAYLOAD_MANIFEST_NAME),
            MAX_MANIFEST_BYTES,
        )?;
        validate_payload_manifest(pack, &payload)?;

        let install_root = stage_root.join("installed");
        match &pack.installer {
            BackendInstaller::Extract => {
                fs::rename(&payload_root, &install_root).map_err(|error| {
                    BackendManagerError::new(format!(
                        "stage extracted backend payload {}: {error}",
                        payload_root.display()
                    ))
                })?;
            }
            BackendInstaller::Bootstrap { path } => {
                let script = payload_root.join(path);
                if !script.is_file() {
                    return Err(BackendManagerError::new(format!(
                        "backend bootstrap is missing: {}",
                        script.display()
                    )));
                }
                let status = Command::new("bash")
                    .arg(&script)
                    .arg(&payload_root)
                    .arg(&install_root)
                    .stdin(Stdio::null())
                    .status()
                    .map_err(|error| {
                        BackendManagerError::new(format!(
                            "start trusted backend bootstrap {}: {error}",
                            script.display()
                        ))
                    })?;
                if !status.success() {
                    return Err(BackendManagerError::new(format!(
                        "trusted backend bootstrap failed with {}",
                        status
                    )));
                }
                fs::copy(
                    payload_root.join(PAYLOAD_MANIFEST_NAME),
                    install_root.join(PAYLOAD_MANIFEST_NAME),
                )?;
            }
        }

        validate_tree_symlinks(&install_root, &install_root)?;
        let installed_size = directory_size(&install_root)?;
        let installed_size_limit = pack
            .installed_bytes
            .saturating_add((pack.installed_bytes / 20).max(INSTALLED_SIZE_TOLERANCE_BYTES));
        if installed_size > installed_size_limit {
            return Err(BackendManagerError::new(format!(
                "installed backend expanded to {installed_size} bytes, beyond its signed {installed_size_limit} byte allowance"
            )));
        }

        if !entrypoint_is_usable(&install_root, pack)? {
            return Err(BackendManagerError::new(format!(
                "installed backend entrypoint is missing or unusable: {}",
                install_root.join(&pack.entrypoint).display()
            )));
        }
        for (relative, expected) in &pack.files {
            let path = install_root.join(relative);
            if !path.is_file() {
                return Err(BackendManagerError::new(format!(
                    "installed backend is missing checksummed file {}",
                    relative
                )));
            }
            let actual = sha256_file(&path)?;
            if actual != expected.to_ascii_lowercase() {
                return Err(BackendManagerError::new(format!(
                    "installed backend file {} failed checksum verification",
                    relative
                )));
            }
        }
        // Check both signed digest maps before publishing an installation.
        // A malformed extension must fail here, not only on the next load.
        if let Some(files) = &pack.files_blake3 {
            if !checksums::verify_installed_files(
                &install_root,
                files,
                checksums::Algorithm::Blake3,
            )? {
                return Err(BackendManagerError::new(
                    "installed backend failed BLAKE3 verification",
                ));
            }
        }
        for notice in &pack.licenses {
            if let Some(relative) = notice.path.as_deref() {
                let path = install_root.join(relative);
                if !path.is_file() {
                    return Err(BackendManagerError::new(format!(
                        "installed backend is missing license notice {}",
                        relative
                    )));
                }
            }
        }
        let record = InstalledPackRecord {
            manifest: pack.clone(),
            installed_at_unix_seconds: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        };
        let record_bytes = serde_json::to_vec_pretty(&record).map_err(|error| {
            BackendManagerError::new(format!("encode installed backend record: {error}"))
        })?;
        atomic_write(&install_root.join(INSTALL_RECORD_NAME), &record_bytes)?;
        sync_tree_security(&install_root)?;

        if let Some(parent) = final_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let quarantine = if final_path.exists() {
            let quarantine_root = self
                .runtime_cache_root()
                .join(".quarantine")
                .join(&pack.backend);
            fs::create_dir_all(&quarantine_root)?;
            let path = quarantine_root.join(format!("{}-{}", pack.profile, unique_nonce()));
            fs::rename(final_path, &path).map_err(|error| {
                BackendManagerError::new(format!(
                    "quarantine incomplete backend {}: {error}",
                    final_path.display()
                ))
            })?;
            Some(path)
        } else {
            None
        };
        if let Err(error) = fs::rename(&install_root, final_path) {
            if let Some(previous) = quarantine.as_ref() {
                let _ = fs::rename(previous, final_path);
            }
            return Err(BackendManagerError::new(format!(
                "atomically activate backend {}: {error}",
                final_path.display()
            )));
        }
        sync_parent(final_path)?;
        if let Some(previous) = quarantine {
            fs::remove_dir_all(previous)?;
        }
        eprintln!(
            "Installed Kapsl backend {}/{} at {}",
            pack.backend,
            pack.profile,
            final_path.display()
        );
        Ok(())
    }

    fn cleanup_stale_install_stages(&self, pack: &BackendPackManifest) -> ManagerResult<()> {
        let root = self.pack_staging_root(pack)?;
        if !root.is_dir() {
            return Ok(());
        }
        for entry in read_dirs(&root)? {
            let path = entry.path();
            if path.is_dir() {
                fs::remove_dir_all(path)?;
            } else {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    }
}
