//! The installed-pack cache: listing, pruning and the maintenance lock
//! that keeps them apart from installs.

use crate::manager::{
    directory_size, is_internal_name, lock_file, read_dirs, read_json_bounded, BackendManager,
    BackendManagerError, InstalledPackRecord, ManagerResult, INSTALL_RECORD_NAME,
    MAX_MANIFEST_BYTES,
};
use fs2::FileExt;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// One installed backend pack, as `kapsl backend list` shows it. Serialized
/// as is for `kapsl backend list --json`.
#[derive(Clone, Debug, Serialize)]
pub struct BackendCacheEntry {
    pub runtime_version: String,
    pub backend: String,
    pub profile: String,
    pub pack_version: String,
    pub execution_mode: String,
    pub installed_bytes: u64,
    pub path: PathBuf,
    /// The pack's install record and files check out.
    pub valid: bool,
}

pub(super) struct MaintenanceReadGuard {
    _process: RwLockReadGuard<'static, ()>,
    _file: File,
}

struct MaintenanceWriteGuard {
    _process: RwLockWriteGuard<'static, ()>,
    _file: File,
}

pub(crate) fn process_path_lock(path: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<BTreeMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let locks = LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut locks = locks
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    locks
        .entry(path.to_path_buf())
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

fn backend_maintenance_lock() -> &'static RwLock<()> {
    static LOCK: OnceLock<RwLock<()>> = OnceLock::new();
    LOCK.get_or_init(|| RwLock::new(()))
}

impl BackendManager {
    pub(crate) fn list(&self) -> ManagerResult<Vec<BackendCacheEntry>> {
        let mut result = Vec::new();
        if !self.config.cache_root.is_dir() {
            return Ok(result);
        }
        // A local install record is not a trust root. Only label a current
        // entry valid when it exactly matches a pack from the cached,
        // signature-verified runtime index.
        let signed_current_packs = self
            .load_index()
            .map(|index| index.packs)
            .unwrap_or_default();
        for runtime_entry in read_dirs(&self.config.cache_root)? {
            let runtime_path = runtime_entry.path();
            if !runtime_path.is_dir() || is_internal_name(&runtime_entry.file_name()) {
                continue;
            }
            let runtime_version = runtime_entry.file_name().to_string_lossy().into_owned();
            for backend_entry in read_dirs(&runtime_path)? {
                let backend_path = backend_entry.path();
                if !backend_path.is_dir() || is_internal_name(&backend_entry.file_name()) {
                    continue;
                }
                for profile_entry in read_dirs(&backend_path)? {
                    let profile_path = profile_entry.path();
                    if !profile_path.is_dir() || is_internal_name(&profile_entry.file_name()) {
                        continue;
                    }
                    let record = read_json_bounded::<InstalledPackRecord>(
                        &profile_path.join(INSTALL_RECORD_NAME),
                        MAX_MANIFEST_BYTES,
                    );
                    let (backend, profile, pack_version, execution_mode, valid) = match record {
                        Ok(record) => {
                            let valid = runtime_version == self.config.runtime_version
                                && signed_current_packs
                                    .iter()
                                    .any(|pack| pack == &record.manifest)
                                && self
                                    .installed_pack_is_valid(&record.manifest)
                                    .unwrap_or(false);
                            (
                                record.manifest.backend,
                                record.manifest.profile,
                                record.manifest.pack_version,
                                record.manifest.execution_mode.as_str().to_string(),
                                valid,
                            )
                        }
                        Err(_) => (
                            backend_entry.file_name().to_string_lossy().into_owned(),
                            profile_entry.file_name().to_string_lossy().into_owned(),
                            "unknown".to_string(),
                            "unknown".to_string(),
                            false,
                        ),
                    };
                    result.push(BackendCacheEntry {
                        runtime_version: runtime_version.clone(),
                        backend,
                        profile,
                        pack_version,
                        execution_mode,
                        installed_bytes: directory_size(&profile_path)?,
                        path: profile_path,
                        valid,
                    });
                }
            }
        }
        result.sort_by(|left, right| {
            left.runtime_version
                .cmp(&right.runtime_version)
                .then_with(|| left.backend.cmp(&right.backend))
                .then_with(|| left.profile.cmp(&right.profile))
        });
        Ok(result)
    }

    /// Remove abandoned staging/quarantine data. With `old_versions`, also
    /// remove cache trees belonging to other runtime versions.
    pub(crate) fn prune(&self, old_versions: bool) -> ManagerResult<(u64, usize)> {
        let _maintenance = self.acquire_maintenance_write()?;
        let mut bytes = 0_u64;
        let mut entries = 0_usize;
        if !self.config.cache_root.is_dir() {
            return Ok((0, 0));
        }
        for runtime_entry in read_dirs(&self.config.cache_root)? {
            let runtime_path = runtime_entry.path();
            if !runtime_path.is_dir() {
                continue;
            }
            let runtime_name = runtime_entry.file_name().to_string_lossy().into_owned();
            if old_versions
                && !is_internal_name(&runtime_entry.file_name())
                && runtime_name != self.config.runtime_version
            {
                bytes = bytes.saturating_add(directory_size(&runtime_path)?);
                fs::remove_dir_all(&runtime_path).map_err(|error| {
                    BackendManagerError::new(format!(
                        "remove old backend cache {}: {error}",
                        runtime_path.display()
                    ))
                })?;
                entries += 1;
                continue;
            }
            for name in [".staging", ".quarantine"] {
                let path = runtime_path.join(name);
                if path.is_dir() {
                    bytes = bytes.saturating_add(directory_size(&path)?);
                    fs::remove_dir_all(&path).map_err(|error| {
                        BackendManagerError::new(format!(
                            "remove stale backend data {}: {error}",
                            path.display()
                        ))
                    })?;
                    entries += 1;
                }
            }
        }
        Ok((bytes, entries))
    }

    pub(super) fn runtime_cache_root(&self) -> PathBuf {
        self.config.cache_root.join(&self.config.runtime_version)
    }

    pub(super) fn acquire_maintenance_read(&self) -> ManagerResult<MaintenanceReadGuard> {
        fs::create_dir_all(&self.config.cache_root)?;
        let process = backend_maintenance_lock()
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let file = lock_file(&self.config.cache_root.join(".maintenance.lock"))?;
        fs2::FileExt::lock_shared(&file).map_err(|error| {
            BackendManagerError::new(format!("lock backend cache for installation: {error}"))
        })?;
        Ok(MaintenanceReadGuard {
            _process: process,
            _file: file,
        })
    }

    fn acquire_maintenance_write(&self) -> ManagerResult<MaintenanceWriteGuard> {
        fs::create_dir_all(&self.config.cache_root)?;
        let process = backend_maintenance_lock()
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let file = lock_file(&self.config.cache_root.join(".maintenance.lock"))?;
        file.lock_exclusive().map_err(|error| {
            BackendManagerError::new(format!("lock backend cache for pruning: {error}"))
        })?;
        Ok(MaintenanceWriteGuard {
            _process: process,
            _file: file,
        })
    }
}
