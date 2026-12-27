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

/// What an archive was when it was unpacked. Any signal that differs makes
/// it a different package.
///
/// Size and modification time alone miss a rewrite that keeps both (a
/// restore tool that sets the mtime back, a same-length edit; issue #601).
/// The rest is cheap: the inode and change time come from the same `stat`,
/// and the gzip trailer (the CRC32 and length of the uncompressed stream,
/// 8 bytes) is one small read. Nothing reads the body of the archive.
///
/// The change time moves on `chmod`, `chown`, `touch`, a rename or a hard
/// link change as well as on a rewrite, so those cost one unneeded unpack.
/// That is accepted: the wrong answer is the stale one. Inode and change
/// time exist on unix only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArchiveStamp {
    bytes: u64,
    modified: Option<SystemTime>,
    inode: Option<u64>,
    ctime: Option<(i64, i64)>,
    /// The last 8 bytes of a gzip file. `None` for a file without the gzip
    /// magic, which kapsl-core cannot unpack and so reports on its own.
    gzip_trailer: Option<[u8; 8]>,
}

/// The shortest valid gzip file: a 10 byte header and an 8 byte trailer.
const MIN_GZIP_BYTES: u64 = 18;

#[cfg(test)]
thread_local! {
    /// How many stamps this thread has taken, for the once-per-wake test.
    static STAMPS_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl ArchiveStamp {
    /// One open, one `fstat`, a 2 byte read and, for gzip, an 8 byte read at
    /// the end. Fails closed: a gzip file too short to have a trailer, or a
    /// trailer that cannot be read, is an error, never a stamp without one.
    fn of(archive: &Path) -> std::io::Result<Self> {
        use std::io::{Read, Seek, SeekFrom};

        #[cfg(test)]
        STAMPS_TAKEN.with(|taken| taken.set(taken.get() + 1));
        let mut file = fs::File::open(archive)?;
        let metadata = file.metadata()?;
        let bytes = metadata.len();
        let mut magic = [0u8; 2];
        let gzip = bytes >= 2 && {
            file.read_exact(&mut magic)?;
            magic == [0x1f, 0x8b]
        };
        let gzip_trailer = if gzip {
            if bytes < MIN_GZIP_BYTES {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("gzip file of {bytes} bytes is too short to have a trailer"),
                ));
            }
            let mut trailer = [0u8; 8];
            file.seek(SeekFrom::End(-8))?;
            file.read_exact(&mut trailer)?;
            Some(trailer)
        } else {
            None
        };
        #[cfg(unix)]
        let (inode, ctime) = {
            use std::os::unix::fs::MetadataExt;
            (
                Some(metadata.ino()),
                Some((metadata.ctime(), metadata.ctime_nsec())),
            )
        };
        #[cfg(not(unix))]
        let (inode, ctime) = (None, None);
        Ok(Self {
            bytes,
            modified: metadata.modified().ok(),
            inode,
            ctime,
            gzip_trailer,
        })
    }

    /// The first signal that differs from `other`, named for the log.
    fn difference(&self, other: &Self) -> Option<&'static str> {
        if self.bytes != other.bytes {
            Some("size")
        } else if self.modified != other.modified {
            Some("modification time")
        } else if self.inode != other.inode {
            Some("inode")
        } else if self.ctime != other.ctime {
            Some("change time")
        } else if self.gzip_trailer != other.gzip_trailer {
            Some("gzip trailer")
        } else {
            None
        }
    }

    #[cfg(test)]
    fn from_parts(bytes: u64, gzip_trailer: Option<[u8; 8]>) -> Self {
        Self {
            bytes,
            modified: None,
            inode: Some(1),
            ctime: Some((1, 0)),
            gzip_trailer,
        }
    }
}

/// Whether a kept package serves a load, decided once per load.
pub(crate) enum KeptPackage<'a> {
    /// The model has no kept package.
    Absent,
    /// The archive is unchanged and every cached file is in place.
    Serves(&'a UnpackedPackage),
    /// The package cannot be reused; the reason is for the log.
    Stale(String),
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
    /// the cache with its size. Takes one stamp of the archive; a load calls
    /// this once and passes the answer on.
    pub(crate) fn check<'a>(kept: Option<&'a Self>, archive: &Path) -> KeptPackage<'a> {
        let Some(kept) = kept else {
            return KeptPackage::Absent;
        };
        match kept.reuse_refusal(archive) {
            None => KeptPackage::Serves(kept),
            Some(reason) => KeptPackage::Stale(reason),
        }
    }

    fn reuse_refusal(&self, archive: &Path) -> Option<String> {
        if self.archive != archive {
            return Some("it is a different archive".to_string());
        }
        match ArchiveStamp::of(archive) {
            Ok(stamp) => {
                if let Some(signal) = stamp.difference(&self.stamp) {
                    return Some(format!("its {signal} changed"));
                }
            }
            Err(error) => return Some(format!("the archive cannot be checked: {error}")),
        }
        let gone = self.files.iter().any(|(relative, bytes)| {
            !fs::metadata(self.root.join(relative))
                .is_ok_and(|metadata| metadata.is_file() && metadata.len() == *bytes)
        });
        gone.then(|| "its unpacked files are gone".to_string())
    }

    #[cfg(test)]
    fn still_serves(&self, archive: &Path) -> bool {
        self.reuse_refusal(archive).is_none()
    }
}

#[cfg(test)]
impl UnpackedPackage {
    /// A package unpacked at `root`, for tests that only keep one.
    pub(crate) fn at(root: &Path) -> Self {
        Self {
            archive: root.join("model.aimod"),
            stamp: ArchiveStamp::from_parts(0, None),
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
///    files in the model cache (`kept` is checked once, by the caller)
/// 4. `.aimod` archive → `PackageLoader::load`
pub(crate) fn resolve_package_loader(
    path: &Path,
    model_id: impl std::fmt::Display,
    kept: KeptPackage<'_>,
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
    match kept {
        KeptPackage::Serves(kept) => match PackageLoader::from_directory(&kept.root) {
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
        },
        KeptPackage::Stale(reason) => {
            log::info!("Model {model_id}'s package changed ({reason}); unpacking the archive again")
        }
        KeptPackage::Absent => {}
    }
    // A package whose stamp cannot be taken is still unpacked, so the loader
    // reports what is wrong with it, but it is not kept for reuse.
    let stamp = match ArchiveStamp::of(path) {
        Ok(stamp) => Some(stamp),
        Err(error) => {
            log::warn!(
                "Model {model_id}'s package {} cannot be stamped for reuse: {error}",
                path.display()
            );
            None
        }
    };
    log::info!(
        "Unpacking package {} ({:.2} GiB) for model {model_id}",
        path.display(),
        fs::metadata(path).map_or(0, |metadata| metadata.len()) as f64 / (1u64 << 30) as f64
    );
    let started = Instant::now();
    let loader =
        PackageLoader::load(path).map_err(|e| format!("Failed to load model {model_id}: {e}"))?;
    log::info!(
        "Unpacked package {} for model {model_id} in {:.1}s",
        path.display(),
        started.elapsed().as_secs_f64()
    );
    let unpacked = stamp.and_then(|stamp| UnpackedPackage::after_unpack(path, stamp, &loader));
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
        write_package_with(path, model, flate2::Compression::fast());
    }

    /// [`write_package`] with a compression level. `Compression::none()`
    /// makes the archive's size depend only on the sizes of its files, so two
    /// versions with different weights of one length are one size.
    fn write_package_with(path: &Path, model: &[u8], compression: flate2::Compression) {
        let manifest = serde_json::to_vec(&serde_json::json!({
            "project_name": "tiny",
            "framework": "gguf",
            "version": "1.0.0",
            "created_at": "2026-12-24",
            "model_file": "./weights/model.gguf",
        }))
        .unwrap();
        let encoder = flate2::write::GzEncoder::new(fs::File::create(path).unwrap(), compression);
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

        let first = resolve_package_loader(&archive, 7, KeptPackage::Absent).unwrap();
        assert_eq!(first.read, PackageRead::Unpacked);
        let unpacked = first.unpacked.clone().expect("the package is kept");
        assert_eq!(unpacked.files.len(), 3);
        assert_eq!(fs::read(&first.model_file).unwrap(), b"first weights");
        let model_file = first.model_file.clone();
        // The load ends: its own unpacked copy goes, the cached one stays.
        drop(first);
        assert!(unpacked.still_serves(&archive));

        let again = resolve_package_loader(
            &archive,
            7,
            UnpackedPackage::check(Some(&unpacked), &archive),
        )
        .unwrap();
        assert_eq!(again.read, PackageRead::Reused);
        assert_eq!(again.model_file, model_file);
        assert_eq!(again.loader.manifest.project_name, "tiny");
        assert_eq!(again.unpacked.as_ref(), Some(&unpacked));
        assert!(!unpacked.still_serves(&dir.path().join("other.aimod")));

        write_package(&archive, b"second, longer weights");
        assert!(!unpacked.still_serves(&archive));
        let changed = resolve_package_loader(
            &archive,
            7,
            UnpackedPackage::check(Some(&unpacked), &archive),
        )
        .unwrap();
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
        let unpacked = resolve_package_loader(&archive, 7, KeptPackage::Absent)
            .unwrap()
            .unpacked
            .expect("the package is kept");

        fs::remove_file(unpacked.root().join("tokenizer.json")).unwrap();
        assert!(!unpacked.still_serves(&archive));
        let again = resolve_package_loader(
            &archive,
            7,
            UnpackedPackage::check(Some(&unpacked), &archive),
        )
        .unwrap();
        assert_eq!(again.read, PackageRead::Unpacked);
        assert!(again.unpacked.unwrap().still_serves(&archive));
    }

    /// Version 1 of an archive with `first` weights, unpacked and kept, and
    /// its modification time. Version 2 is written by `rewrite_in_place`.
    fn kept_archive(dir: &Path) -> (PathBuf, UnpackedPackage, SystemTime) {
        let archive = dir.join("tiny.aimod");
        write_package_with(&archive, b"first weights", flate2::Compression::none());
        let first = resolve_package_loader(&archive, 7, KeptPackage::Absent).unwrap();
        let kept = first.unpacked.clone().expect("the package is kept");
        let modified = fs::metadata(&archive).unwrap().modified().unwrap();
        (archive, kept, modified)
    }

    /// Version 2 of the archive: other weights of the same length (the cache
    /// compares the model file's length, so it must be equal), written
    /// over the same file, with the modification time put back.
    fn rewrite_in_place(archive: &Path, modified: SystemTime) {
        let before = fs::metadata(archive).unwrap().len();
        write_package_with(archive, b"third weights", flate2::Compression::none());
        fs::OpenOptions::new()
            .write(true)
            .open(archive)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        let after = fs::metadata(archive).unwrap();
        assert_eq!(after.len(), before, "the two versions must be one size");
        assert_eq!(after.modified().unwrap(), modified);
    }

    fn refusal(kept: &UnpackedPackage, archive: &Path) -> String {
        match UnpackedPackage::check(Some(kept), archive) {
            KeptPackage::Stale(reason) => reason,
            KeptPackage::Serves(_) => panic!("the package is still served"),
            KeptPackage::Absent => unreachable!(),
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_rewrite_with_the_same_size_and_mtime_is_not_served_from_the_old_files() {
        let dir = tempfile::tempdir().unwrap();
        let (archive, kept, modified) = kept_archive(dir.path());
        assert!(kept.still_serves(&archive));
        rewrite_in_place(&archive, modified);

        assert!(!kept.still_serves(&archive));
        assert_eq!(refusal(&kept, &archive), "its change time changed");
        let again =
            resolve_package_loader(&archive, 7, UnpackedPackage::check(Some(&kept), &archive))
                .unwrap();
        assert_eq!(again.read, PackageRead::Unpacked);
    }

    /// The other half of #601: the unpack that follows reads the new
    /// weights only if kapsl-core's cache does not hand back the old file.
    /// kapsl-core 0.5.0 keys its entry on path, size and mtime, so this
    /// fails until the pin moves to a kapsl-core with kapsl-sdk #325.
    #[cfg(unix)]
    #[test]
    #[ignore = "needs kapsl-core with #325"]
    fn a_rewrite_with_the_same_size_and_mtime_unpacks_the_new_weights() {
        let dir = tempfile::tempdir().unwrap();
        let (archive, kept, modified) = kept_archive(dir.path());
        rewrite_in_place(&archive, modified);
        let again =
            resolve_package_loader(&archive, 7, UnpackedPackage::check(Some(&kept), &archive))
                .unwrap();
        assert_eq!(again.read, PackageRead::Unpacked);
        assert_eq!(fs::read(&again.model_file).unwrap(), b"third weights");
    }

    #[test]
    fn a_changed_gzip_trailer_alone_is_a_change() {
        let a = ArchiveStamp::from_parts(100, Some([1; 8]));
        assert_eq!(a.difference(&a), None);
        assert_eq!(
            a.difference(&ArchiveStamp::from_parts(100, Some([2; 8]))),
            Some("gzip trailer")
        );
        // A trailer that appeared or went away is a change as well.
        assert_eq!(
            a.difference(&ArchiveStamp::from_parts(100, None)),
            Some("gzip trailer")
        );
        assert_eq!(
            a.difference(&ArchiveStamp::from_parts(101, Some([1; 8]))),
            Some("size")
        );
    }

    #[test]
    fn two_archives_that_differ_only_in_their_bytes_have_different_trailers() {
        let dir = tempfile::tempdir().unwrap();
        let one = dir.path().join("one.aimod");
        let two = dir.path().join("two.aimod");
        write_package_with(&one, b"first weights", flate2::Compression::none());
        write_package_with(&two, b"third weights", flate2::Compression::none());
        let (one, two) = (
            ArchiveStamp::of(&one).unwrap(),
            ArchiveStamp::of(&two).unwrap(),
        );
        assert_eq!(one.bytes, two.bytes);
        assert_ne!(one.gzip_trailer, two.gzip_trailer);
        assert!(one.gzip_trailer.is_some());
    }

    #[cfg(unix)]
    #[test]
    fn an_archive_replaced_by_a_rename_is_a_change() {
        let dir = tempfile::tempdir().unwrap();
        let (archive, kept, modified) = kept_archive(dir.path());
        let replacement = dir.path().join("replacement.aimod");
        write_package_with(&replacement, b"third weights", flate2::Compression::none());
        fs::OpenOptions::new()
            .write(true)
            .open(&replacement)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        fs::rename(&replacement, &archive).unwrap();

        assert_eq!(refusal(&kept, &archive), "its inode changed");
    }

    #[cfg(unix)]
    #[test]
    fn a_chmod_costs_one_unpack_and_the_log_names_the_change_time() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let (archive, kept, _) = kept_archive(dir.path());
        fs::set_permissions(&archive, fs::Permissions::from_mode(0o600)).unwrap();

        assert_eq!(refusal(&kept, &archive), "its change time changed");
        let again =
            resolve_package_loader(&archive, 7, UnpackedPackage::check(Some(&kept), &archive))
                .unwrap();
        assert_eq!(again.read, PackageRead::Unpacked);
        // The unpack kept the package: the next wake is reused again.
        let kept = again.unpacked.clone().expect("the package is kept");
        drop(again);
        assert!(kept.still_serves(&archive));
    }

    #[test]
    fn an_unchanged_archive_is_stamped_once_per_wake_and_stays_reused() {
        let dir = tempfile::tempdir().unwrap();
        let (archive, kept, _) = kept_archive(dir.path());
        for _ in 0..2 {
            STAMPS_TAKEN.with(|taken| taken.set(0));
            let check = UnpackedPackage::check(Some(&kept), &archive);
            let wake = resolve_package_loader(&archive, 7, check).unwrap();
            assert_eq!(wake.read, PackageRead::Reused);
            assert_eq!(STAMPS_TAKEN.with(std::cell::Cell::get), 1);
        }
    }

    #[test]
    fn a_gzip_file_too_short_for_a_trailer_is_never_reused() {
        let dir = tempfile::tempdir().unwrap();
        let (archive, kept, _) = kept_archive(dir.path());
        fs::write(&archive, [0x1f, 0x8b, 8, 0, 0]).unwrap();

        assert!(ArchiveStamp::of(&archive).is_err());
        assert!(!kept.still_serves(&archive));
        assert!(refusal(&kept, &archive).starts_with("the archive cannot be checked"));
        // The load goes on to kapsl-core, which reports the bad archive.
        let error =
            resolve_package_loader(&archive, 7, UnpackedPackage::check(Some(&kept), &archive))
                .err()
                .expect("kapsl-core refuses the archive");
        assert!(error.to_string().starts_with("Failed to load model 7"));
    }

    #[test]
    fn a_file_without_the_gzip_magic_has_no_trailer_and_is_left_to_the_loader() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("plain.aimod");
        fs::write(&archive, b"not a gzip file at all, but long enough").unwrap();
        assert_eq!(ArchiveStamp::of(&archive).unwrap().gzip_trailer, None);
        let error = resolve_package_loader(&archive, 7, KeptPackage::Absent)
            .err()
            .expect("kapsl-core refuses the archive");
        assert!(error.to_string().starts_with("Failed to load model 7"));
    }

    /// The cost of one stamp, for the PR: `KAPSL_STAMP_BENCH_FILE` names a
    /// large file that starts with the gzip magic. Prints the first stamp
    /// (cold when the file is not in the page cache) and the mean of 100.
    #[test]
    #[ignore = "a benchmark: set KAPSL_STAMP_BENCH_FILE"]
    fn stamp_cost_on_a_large_file() {
        let path = std::env::var_os("KAPSL_STAMP_BENCH_FILE").expect("KAPSL_STAMP_BENCH_FILE");
        let path = Path::new(&path);
        let started = Instant::now();
        let stamp = ArchiveStamp::of(path).unwrap();
        let first = started.elapsed();
        let started = Instant::now();
        for _ in 0..100 {
            ArchiveStamp::of(path).unwrap();
        }
        let mean = started.elapsed() / 100;
        println!(
            "stamp of {} bytes: first {:?}, mean of 100 {:?}",
            stamp.bytes, first, mean
        );
    }

    #[test]
    fn a_model_file_is_read_in_place_and_not_kept() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.gguf");
        fs::write(&file, b"gguf").unwrap();
        let raw = resolve_package_loader(&file, 7, KeptPackage::Absent).unwrap();
        assert_eq!(raw.read, PackageRead::InPlace);
        assert_eq!(raw.model_file, file);
        assert!(raw.unpacked.is_none());
    }
}
