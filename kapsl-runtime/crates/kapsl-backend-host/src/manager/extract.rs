//! Unpacking a pack archive safely and checking the extracted tree.

use crate::manager::{
    BackendManagerError, BackendPackManifest, BackendPayloadManifest, ManagerResult,
    MAX_ARCHIVE_ENTRIES, PAYLOAD_MANIFEST_NAME,
};
use flate2::read::GzDecoder;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};
use tar::Archive;

pub(crate) fn safe_extract_tar_gz(
    archive: &Path,
    destination: &Path,
    max_bytes: u64,
) -> ManagerResult<()> {
    let file = File::open(archive)?;
    let decoder = GzDecoder::new(file);
    let mut archive = Archive::new(decoder);
    let mut total = 0_u64;
    for (position, entry) in archive
        .entries()
        .map_err(|error| BackendManagerError::new(format!("read backend archive: {error}")))?
        .enumerate()
    {
        if position >= MAX_ARCHIVE_ENTRIES {
            return Err(BackendManagerError::new(format!(
                "backend archive contains more than {MAX_ARCHIVE_ENTRIES} entries"
            )));
        }
        let mut entry = entry.map_err(|error| {
            BackendManagerError::new(format!("read backend archive entry: {error}"))
        })?;
        let relative = entry
            .path()
            .map_err(|error| BackendManagerError::new(error.to_string()))?
            .into_owned();
        if relative.is_absolute()
            || relative.components().any(|component| {
                matches!(
                    component,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return Err(BackendManagerError::new(format!(
                "backend archive contains unsafe path {}",
                relative.display()
            )));
        }
        let entry_type = entry.header().entry_type();
        if !(entry_type.is_file() || entry_type.is_dir() || entry_type.is_symlink()) {
            return Err(BackendManagerError::new(format!(
                "backend archive contains unsupported entry type for {}",
                relative.display()
            )));
        }
        total = total.saturating_add(entry.size());
        if total > max_bytes {
            return Err(BackendManagerError::new(format!(
                "backend archive expands beyond its signed {} byte limit",
                max_bytes
            )));
        }
        ensure_no_symlink_ancestor(destination, &relative)?;
        if !entry.unpack_in(destination).map_err(|error| {
            BackendManagerError::new(format!(
                "extract backend archive entry {}: {error}",
                relative.display()
            ))
        })? {
            return Err(BackendManagerError::new(format!(
                "backend archive entry escaped the staging directory: {}",
                relative.display()
            )));
        }
    }
    validate_tree_symlinks(destination, destination)?;
    Ok(())
}

fn ensure_no_symlink_ancestor(root: &Path, relative: &Path) -> ManagerResult<()> {
    let mut current = root.to_path_buf();
    let mut components = relative.components().peekable();
    while let Some(component) = components.next() {
        let Component::Normal(component) = component else {
            continue;
        };
        if components.peek().is_none() {
            break;
        }
        current.push(component);
        if fs::symlink_metadata(&current)
            .map(|metadata| metadata.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err(BackendManagerError::new(format!(
                "backend archive writes through symlink {}",
                current.display()
            )));
        }
    }
    Ok(())
}

pub(super) fn validate_tree_symlinks(root: &Path, directory: &Path) -> ManagerResult<()> {
    for entry in read_dirs(directory)? {
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path)?;
        if metadata.file_type().is_symlink() {
            let target = fs::read_link(&path)?;
            if target.is_absolute() || !lexical_target_stays_inside(root, &path, &target) {
                return Err(BackendManagerError::new(format!(
                    "backend archive contains escaping symlink {} -> {}",
                    path.display(),
                    target.display()
                )));
            }
        } else if metadata.is_dir() {
            validate_tree_symlinks(root, &path)?;
        }
    }
    Ok(())
}

pub(super) fn lexical_target_stays_inside(root: &Path, link: &Path, target: &Path) -> bool {
    let Ok(relative_parent) = link.parent().unwrap_or(root).strip_prefix(root) else {
        return false;
    };
    let mut depth = 0_i64;
    for component in relative_parent.components().chain(target.components()) {
        match component {
            Component::CurDir => {}
            Component::Normal(_) => depth += 1,
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    true
}

pub(super) fn find_payload_root(root: &Path) -> ManagerResult<PathBuf> {
    fn visit(root: &Path, depth: usize, found: &mut Vec<PathBuf>) -> ManagerResult<()> {
        if depth > 4 {
            return Ok(());
        }
        if root.join(PAYLOAD_MANIFEST_NAME).is_file() {
            found.push(root.to_path_buf());
            return Ok(());
        }
        for entry in read_dirs(root)? {
            let path = entry.path();
            if path.is_dir() && !fs::symlink_metadata(&path)?.file_type().is_symlink() {
                visit(&path, depth + 1, found)?;
            }
        }
        Ok(())
    }

    let mut found = Vec::new();
    visit(root, 0, &mut found)?;
    match found.as_slice() {
        [path] => Ok(path.clone()),
        [] => Err(BackendManagerError::new(format!(
            "backend archive does not contain {PAYLOAD_MANIFEST_NAME}"
        ))),
        _ => Err(BackendManagerError::new(format!(
            "backend archive contains multiple {PAYLOAD_MANIFEST_NAME} files"
        ))),
    }
}

/// The manifest a pack carries has to agree with its signed index entry.
///
/// `kv_mode` is the one field a pack may leave out: the signed entry says how
/// the pack's KV memory is provided, and a pack that repeats it must repeat
/// the same value.
pub(super) fn validate_payload_manifest(
    signed: &BackendPackManifest,
    payload: &BackendPayloadManifest,
) -> ManagerResult<()> {
    let matches = payload.schema_version == signed.schema_version
        && payload.backend == signed.backend
        && payload.profile == signed.profile
        && payload.pack_version == signed.pack_version
        && payload.runtime_abi == signed.runtime_abi
        && payload.adapter_abi == signed.adapter_abi
        && payload.platform == signed.platform
        && payload.execution_mode == signed.execution_mode
        && (payload.kv_mode.is_none() || payload.kv_mode == signed.kv_mode)
        && payload.entrypoint == signed.entrypoint;
    if matches {
        Ok(())
    } else {
        Err(BackendManagerError::new(format!(
            "backend payload manifest does not match the signed index entry: payload={payload:?}"
        )))
    }
}

pub(super) fn entrypoint_is_usable(root: &Path, pack: &BackendPackManifest) -> ManagerResult<bool> {
    let path = root.join(&pack.entrypoint);
    if !path.is_file() {
        return Ok(false);
    }
    #[cfg(unix)]
    if pack.execution_mode.starts_a_process() {
        use std::os::unix::fs::PermissionsExt;
        if fs::metadata(path)?.permissions().mode() & 0o111 == 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn sync_tree_security(root: &Path) -> ManagerResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fn visit(path: &Path) -> std::io::Result<()> {
            let metadata = fs::symlink_metadata(path)?;
            if metadata.file_type().is_symlink() {
                return Ok(());
            }
            let mut permissions = metadata.permissions();
            // Installed code is user-owned: strip setuid/setgid and prevent a
            // group or another local account from rewriting a verified pack.
            let mode = permissions.mode() & !0o6022;
            permissions.set_mode(mode);
            fs::set_permissions(path, permissions)?;
            if !metadata.is_dir() {
                return Ok(());
            }
            for entry in fs::read_dir(path)? {
                let entry = entry?;
                let child = entry.path();
                visit(&child)?;
            }
            Ok(())
        }
        visit(root)?;
    }
    Ok(())
}

pub(super) fn sync_parent(path: &Path) -> ManagerResult<()> {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        File::open(parent)?.sync_all()?;
    }
    Ok(())
}

pub(super) fn read_dirs(path: &Path) -> ManagerResult<Vec<fs::DirEntry>> {
    let mut entries = fs::read_dir(path)
        .map_err(|error| {
            BackendManagerError::new(format!("read directory {}: {error}", path.display()))
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| BackendManagerError::new(error.to_string()))?;
    entries.sort_by_key(|entry| entry.file_name());
    Ok(entries)
}

pub(super) fn directory_size(path: &Path) -> ManagerResult<u64> {
    let mut total = 0_u64;
    for entry in read_dirs(path)? {
        let metadata = fs::symlink_metadata(entry.path())?;
        if metadata.is_dir() && !metadata.file_type().is_symlink() {
            total = total.saturating_add(directory_size(&entry.path())?);
        } else {
            total = total.saturating_add(metadata.len());
        }
    }
    Ok(total)
}

pub(super) fn is_internal_name(name: &OsStr) -> bool {
    name.to_string_lossy().starts_with('.')
}
