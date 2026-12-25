//! How a model path is read: one model file, a directory of shards, or an
//! `.aimod` package.
//!
//! An `.aimod` archive is unpacked whole on its first load, and kapsl-core's
//! model cache keeps every file of it after the load (issue #573: a wake of
//! a 15 GB package spent about a minute unpacking it again, with nothing in
//! the log). A later load of the same model reads the cached files instead,
//! as long as the archive is unchanged and the files are still there.

use kapsl_core::PackageLoader;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{Instant, SystemTime};

pub fn looks_like_model_file_path(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "onnx" | "gguf" | "safetensors" | "pt" | "pth" | "pb"
    )
}

/// How a load got its model files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PackageRead {
    /// A model file or a directory, read where it is.
    InPlace,
    /// An `.aimod` archive, unpacked by this load.
    Unpacked,
    /// An `.aimod` archive an earlier load of the model unpacked.
    Reused,
}

impl PackageRead {
    /// How the load's log line names it.
    pub(crate) fn describe(self) -> &'static str {
        match self {
            Self::InPlace => "read in place",
            Self::Unpacked => "unpacked",
            Self::Reused => "reused from an earlier load",
        }
    }
}

/// What an archive was when it was unpacked. A different size or
/// modification time is a different package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArchiveStamp {
    bytes: u64,
    modified: Option<SystemTime>,
}

impl ArchiveStamp {
    fn of(archive: &Path) -> std::io::Result<Self> {
        let metadata = fs::metadata(archive)?;
        Ok(Self {
            bytes: metadata.len(),
            modified: metadata.modified().ok(),
        })
    }
}

/// Where the files of a model's `.aimod` archive are after a load unpacked
/// it: the model cache's copy of the package tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct UnpackedPackage {
    archive: PathBuf,
    stamp: ArchiveStamp,
    /// The package's root in the model cache.
    root: PathBuf,
    /// The model file under `root`, as the first load named it.
    model_file: PathBuf,
    /// Every file of the package, relative to `root`, with its size.
    files: Vec<(PathBuf, u64)>,
}

impl UnpackedPackage {
    /// The package a load of `archive` has just unpacked into `loader`.
    /// `None` when its files are not where a later load could find them.
    fn after_unpack(archive: &Path, stamp: ArchiveStamp, loader: &PackageLoader) -> Option<Self> {
        let model_file = loader.get_model_path();
        let relative = package_relative_path(&loader.manifest.model_file)?;
        let root = model_file
            .ancestors()
            .nth(relative.components().count())?
            .to_path_buf();
        // The unpacked copy goes away with the loader; only the cached one
        // outlives the load.
        if root.join(&relative) != model_file || root.starts_with(&loader.extracted_path) {
            return None;
        }
        let files = package_files(&loader.extracted_path).ok()?;
        Some(Self {
            archive: archive.to_path_buf(),
            stamp,
            root,
            model_file,
            files,
        })
    }

    /// The package's root in the model cache.
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// Whether a load of `archive` can read this package's files: the
    /// archive is the same file, unchanged, and every file of it is still in
    /// the cache with its size.
    pub(crate) fn still_serves(&self, archive: &Path) -> bool {
        self.archive == archive
            && ArchiveStamp::of(archive).is_ok_and(|stamp| stamp == self.stamp)
            && self.files.iter().all(|(relative, bytes)| {
                fs::metadata(self.root.join(relative))
                    .is_ok_and(|metadata| metadata.is_file() && metadata.len() == *bytes)
            })
    }
}

#[cfg(test)]
impl UnpackedPackage {
    /// A package unpacked at `root`, for tests that only keep one.
    pub(crate) fn at(root: &Path) -> Self {
        Self {
            archive: root.join("model.aimod"),
            stamp: ArchiveStamp {
                bytes: 0,
                modified: None,
            },
            root: root.to_path_buf(),
            model_file: root.join("model.gguf"),
            files: Vec::new(),
        }
    }
}

/// The model file's path inside its package, as kapsl-core resolves it.
fn package_relative_path(model_file: &str) -> Option<PathBuf> {
    let mut relative = PathBuf::new();
    for component in Path::new(model_file).components() {
        match component {
            Component::Normal(name) => relative.push(name),
            Component::CurDir => {}
            _ => return None,
        }
    }
    (!relative.as_os_str().is_empty()).then_some(relative)
}

/// Every regular file under `root`, relative to it, with its size.
fn package_files(root: &Path) -> std::io::Result<Vec<(PathBuf, u64)>> {
    let mut files = Vec::new();
    let mut directories = vec![root.to_path_buf()];
    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                directories.push(entry.path());
            } else if file_type.is_file() {
                let path = entry.path();
                let relative = path
                    .strip_prefix(root)
                    .map_err(std::io::Error::other)?
                    .to_path_buf();
                files.push((relative, entry.metadata()?.len()));
            }
        }
    }
    files.sort();
    Ok(files)
}

/// A model path read for a load.
pub(crate) struct ResolvedPackage {
    pub(crate) loader: PackageLoader,
    /// The model file the backend loads.
    pub(crate) model_file: PathBuf,
    pub(crate) read: PackageRead,
    /// For an `.aimod` archive: where its files are, for the next load.
    pub(crate) unpacked: Option<UnpackedPackage>,
}

/// Resolve a model path to a `PackageLoader`.
///
/// Priority:
/// 1. Known single-file extension (`.gguf`, `.onnx`, `.safetensors` …) →
///    `from_raw_file`
/// 2. Directory with safetensors shards → `from_directory`
/// 3. `.aimod` archive that `kept` unpacked and that is unchanged → its
///    files in the model cache
/// 4. `.aimod` archive → `PackageLoader::load`
pub(crate) fn resolve_package_loader(
    path: &Path,
    model_id: impl std::fmt::Display,
    kept: Option<&UnpackedPackage>,
) -> Result<ResolvedPackage, Box<dyn std::error::Error + Send + Sync>> {
    let in_place = |loader: PackageLoader| ResolvedPackage {
        model_file: loader.get_model_path(),
        loader,
        read: PackageRead::InPlace,
        unpacked: None,
    };
    if looks_like_model_file_path(path) {
        return PackageLoader::from_raw_file(path)
            .map(in_place)
            .map_err(|e| format!("Failed to load raw model {model_id}: {e}").into());
    }
    if path.is_dir() {
        return PackageLoader::from_directory(path)
            .map(in_place)
            .map_err(|e| format!("Failed to load model directory {model_id}: {e}").into());
    }
    if let Some(kept) = kept {
        if kept.still_serves(path) {
            match PackageLoader::from_directory(&kept.root) {
                Ok(loader) => {
                    log::info!(
                        "Model {model_id} reads its package from {}: an earlier load unpacked \
                         it and the archive is unchanged",
                        kept.root.display()
                    );
                    return Ok(ResolvedPackage {
                        loader,
                        model_file: kept.model_file.clone(),
                        read: PackageRead::Reused,
                        unpacked: Some(kept.clone()),
                    });
                }
                Err(error) => log::warn!(
                    "Model {model_id} cannot read its unpacked package in {}: {error}; \
                     unpacking the archive again",
                    kept.root.display()
                ),
            }
        } else {
            log::info!(
                "Model {model_id}'s package changed, or its unpacked files are gone; \
                 unpacking the archive again"
            );
        }
    }
    let stamp = ArchiveStamp::of(path)
        .map_err(|e| format!("Failed to load model {model_id}: {}: {e}", path.display()))?;
    log::info!(
        "Unpacking package {} ({:.2} GiB) for model {model_id}",
        path.display(),
        stamp.bytes as f64 / (1u64 << 30) as f64
    );
    let started = Instant::now();
    let loader =
        PackageLoader::load(path).map_err(|e| format!("Failed to load model {model_id}: {e}"))?;
    log::info!(
        "Unpacked package {} for model {model_id} in {:.1}s",
        path.display(),
        started.elapsed().as_secs_f64()
    );
    let unpacked = UnpackedPackage::after_unpack(path, stamp, &loader);
    if unpacked.is_none() {
        log::debug!(
            "Model {model_id}'s unpacked package is not kept in the model cache; \
             its next load unpacks the archive again"
        );
    }
    Ok(ResolvedPackage {
        model_file: loader.get_model_path(),
        loader,
        read: PackageRead::Unpacked,
        unpacked,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Write an `.aimod` with a manifest, a model file of `model` and a
    /// tokenizer beside it.
    fn write_package(path: &Path, model: &[u8]) {
        let manifest = serde_json::to_vec(&serde_json::json!({
            "project_name": "tiny",
            "framework": "gguf",
            "version": "1.0.0",
            "created_at": "2026-12-24",
            "model_file": "./weights/model.gguf",
        }))
        .unwrap();
        let encoder = flate2::write::GzEncoder::new(
            fs::File::create(path).unwrap(),
            flate2::Compression::fast(),
        );
        let mut builder = tar::Builder::new(encoder);
        for (name, bytes) in [
            ("metadata.json", manifest.as_slice()),
            ("weights/model.gguf", model),
            ("tokenizer.json", b"{}".as_slice()),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_path(name).unwrap();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append(&header, bytes).unwrap();
        }
        builder.into_inner().unwrap().finish().unwrap();
    }

    #[test]
    fn a_later_load_reads_the_unpacked_package_until_the_archive_changes() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("tiny.aimod");
        write_package(&archive, b"first weights");

        let first = resolve_package_loader(&archive, 7, None).unwrap();
        assert_eq!(first.read, PackageRead::Unpacked);
        let unpacked = first.unpacked.clone().expect("the package is kept");
        assert_eq!(unpacked.files.len(), 3);
        assert_eq!(fs::read(&first.model_file).unwrap(), b"first weights");
        let model_file = first.model_file.clone();
        // The load ends: its own unpacked copy goes, the cached one stays.
        drop(first);
        assert!(unpacked.still_serves(&archive));

        let again = resolve_package_loader(&archive, 7, Some(&unpacked)).unwrap();
        assert_eq!(again.read, PackageRead::Reused);
        assert_eq!(again.model_file, model_file);
        assert_eq!(again.loader.manifest.project_name, "tiny");
        assert_eq!(again.unpacked.as_ref(), Some(&unpacked));
        assert!(!unpacked.still_serves(&dir.path().join("other.aimod")));

        write_package(&archive, b"second, longer weights");
        assert!(!unpacked.still_serves(&archive));
        let changed = resolve_package_loader(&archive, 7, Some(&unpacked)).unwrap();
        assert_eq!(changed.read, PackageRead::Unpacked);
        assert_eq!(
            fs::read(&changed.model_file).unwrap(),
            b"second, longer weights"
        );
    }

    #[test]
    fn a_package_whose_cached_files_are_gone_is_unpacked_again() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("tiny.aimod");
        write_package(&archive, b"weights");
        let unpacked = resolve_package_loader(&archive, 7, None)
            .unwrap()
            .unpacked
            .expect("the package is kept");

        fs::remove_file(unpacked.root().join("tokenizer.json")).unwrap();
        assert!(!unpacked.still_serves(&archive));
        let again = resolve_package_loader(&archive, 7, Some(&unpacked)).unwrap();
        assert_eq!(again.read, PackageRead::Unpacked);
        assert!(again.unpacked.unwrap().still_serves(&archive));
    }

    #[test]
    fn a_model_file_is_read_in_place_and_not_kept() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.gguf");
        fs::write(&file, b"gguf").unwrap();
        let raw = resolve_package_loader(&file, 7, None).unwrap();
        assert_eq!(raw.read, PackageRead::InPlace);
        assert_eq!(raw.model_file, file);
        assert!(raw.unpacked.is_none());
    }
}
