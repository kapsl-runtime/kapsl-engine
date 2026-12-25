//! What a container sees of the host: files at the paths they have there, so
//! every path the engine sends stays valid.

use std::path::{Component, Path, PathBuf};

/// A file or directory of the host in the container.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Mount {
    source: PathBuf,
    target: PathBuf,
}

impl Mount {
    pub(super) fn same_path(path: &Path) -> Self {
        Self {
            source: path.to_path_buf(),
            target: path.to_path_buf(),
        }
    }

    /// The value of `--mount`.
    pub(super) fn argument(&self, read_only: bool) -> Result<String, String> {
        let field = |key: &str, path: &Path| {
            if !path.is_absolute() {
                return Err(format!("{} is not an absolute path", path.display()));
            }
            path.to_str()
                .map(|path| csv_field(format!("{key}={path}")))
                .ok_or_else(|| format!("the path {} is not UTF-8", path.display()))
        };
        Ok(format!(
            "type=bind,{},{}{}",
            field("source", &self.source)?,
            field("target", &self.target)?,
            if read_only { ",readonly" } else { "" }
        ))
    }
}

/// One field of a value that Docker reads as CSV.
pub(super) fn csv_field(field: String) -> String {
    if field.contains([',', '"', '\n']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field
    }
}

/// The model package of `model_path`, whose manifest names `model_file`.
///
/// That is the directory the package was unpacked to or the model was found
/// in. A model in a download cache is often a directory of links to files
/// elsewhere, so what those links lead to is there as well.
pub(crate) fn model_mounts(model_path: &Path, model_file: &str) -> Vec<Mount> {
    let root = package_root(model_path, model_file);
    let mut mounts = vec![Mount::same_path(&root)];
    let Ok(real_root) = root.canonicalize() else {
        return mounts;
    };
    for link in model_links(model_path) {
        let (Ok(source), Ok(leads_to)) = (link.canonicalize(), link.read_link()) else {
            continue;
        };
        if !source.starts_with(&real_root) {
            let target = resolved(link.parent().unwrap_or(&root), &leads_to);
            let mount = Mount { source, target };
            if !mounts.contains(&mount) {
                mounts.push(mount);
            }
        }
    }
    mounts
}

/// `model_path` without the part that `model_file` names inside its package.
fn package_root(model_path: &Path, model_file: &str) -> PathBuf {
    let inside: PathBuf = Path::new(model_file)
        .components()
        .filter(|part| matches!(part, Component::Normal(_)))
        .collect();
    model_path
        .ends_with(&inside)
        .then(|| model_path.ancestors().nth(inside.components().count()))
        .flatten()
        // The container has a root directory of its own.
        .filter(|root| root.parent().is_some())
        .unwrap_or(model_path)
        .to_path_buf()
}

/// The links among the files of a model: in its directory, or next to its
/// file when they are of the same kind, such as the other parts of a split
/// model.
fn model_links(model_path: &Path) -> Vec<PathBuf> {
    let directory = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent().unwrap_or(model_path)
    };
    let mut links: Vec<PathBuf> = std::fs::read_dir(directory)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_symlink()))
        .map(|entry| entry.path())
        .filter(|path| directory == model_path || path.extension() == model_path.extension())
        .collect();
    links.sort();
    links
}

/// Where a link in `directory` points to, in a container in which every
/// directory on the way is a real one.
fn resolved(directory: &Path, leads_to: &Path) -> PathBuf {
    let mut path = PathBuf::new();
    for part in directory.join(leads_to).components() {
        match part {
            Component::ParentDir => {
                path.pop();
            }
            Component::CurDir => {}
            part => path.push(part),
        }
    }
    path
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn same(path: impl AsRef<Path>) -> Mount {
        Mount::same_path(path.as_ref())
    }

    #[test]
    fn a_mount_is_one_csv_row() {
        assert_eq!(
            same("/models/a").argument(true).unwrap(),
            "type=bind,source=/models/a,target=/models/a,readonly"
        );
        assert_eq!(
            same("/models/a, \"b\"").argument(false).unwrap(),
            "type=bind,\"source=/models/a, \"\"b\"\"\",\"target=/models/a, \"\"b\"\"\""
        );
        let error = same("models/a").argument(true).unwrap_err();
        assert_eq!(error, "models/a is not an absolute path");
    }

    #[test]
    fn the_package_is_the_directory_its_model_file_is_relative_to() {
        for (model_path, model_file, root) in [
            ("/cache/ab12/model.onnx", "model.onnx", "/cache/ab12"),
            (
                "/cache/ab12/weights/m.gguf",
                "weights/m.gguf",
                "/cache/ab12",
            ),
            (
                "/cache/ab12/weights/m.gguf",
                "./weights/m.gguf",
                "/cache/ab12",
            ),
            // A directory of safetensors is the package itself.
            ("/models/qwen", "model.safetensors", "/models/qwen"),
            ("/model.gguf", "model.gguf", "/model.gguf"),
        ] {
            assert_eq!(
                package_root(Path::new(model_path), model_file),
                Path::new(root),
                "{model_path}"
            );
        }
    }

    #[test]
    fn links_of_a_download_cache_lead_to_their_files() {
        let cache = tempfile::tempdir().unwrap();
        let cache = cache.path().canonicalize().unwrap();
        let (blobs, snapshot) = (cache.join("blobs"), cache.join("snapshots/1"));
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        for (blob, name) in [("aa", "config.json"), ("bb", "model.safetensors")] {
            std::fs::write(blobs.join(blob), name).unwrap();
            symlink(Path::new("../../blobs").join(blob), snapshot.join(name)).unwrap();
        }
        std::fs::write(snapshot.join("own.txt"), "own").unwrap();
        symlink("own.txt", snapshot.join("inside.txt")).unwrap();

        assert_eq!(
            model_mounts(&snapshot, "model.safetensors"),
            [
                same(&snapshot),
                same(blobs.join("aa")),
                same(blobs.join("bb"))
            ]
        );
        // Next to a model file, only files of its kind belong to it.
        assert_eq!(
            model_mounts(&snapshot.join("model.safetensors"), "model.safetensors"),
            [same(&snapshot), same(blobs.join("bb"))]
        );
    }
}
