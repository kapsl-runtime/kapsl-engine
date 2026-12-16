//! How a canonical path is written for people and for APIs that want the plain
//! form. `canonicalize` answers with a verbatim path on Windows
//! (`\\?\C:\models`), which is right for opening files and wrong to show.

use std::path::{Path, PathBuf};

/// The longest path Windows takes in its plain form (`MAX_PATH` less the NUL).
const MAX_PLAIN_PATH: usize = 259;

/// `path` without the `\\?\` prefix `canonicalize` gives on Windows. A path
/// that is only valid with the prefix keeps it.
pub fn without_verbatim_prefix(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    let plain = if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else {
        match text.strip_prefix(r"\\?\") {
            Some(rest) if rest.as_bytes().get(1) == Some(&b':') => rest.to_string(),
            _ => return path.to_path_buf(),
        }
    };
    if plain.encode_utf16().count() > MAX_PLAIN_PATH {
        return path.to_path_buf();
    }
    PathBuf::from(plain)
}

/// `path` as it is shown to a person or returned by the HTTP API.
pub fn display_path(path: &Path) -> String {
    without_verbatim_prefix(path).to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::display_path;
    use std::path::Path;

    fn shown(path: &str) -> String {
        display_path(Path::new(path))
    }

    #[test]
    fn a_canonical_windows_path_is_shown_in_its_plain_form() {
        assert_eq!(
            shown(r"\\?\C:\Users\kapsl\backends\onnx\cpu\kapsl_ort.dll"),
            r"C:\Users\kapsl\backends\onnx\cpu\kapsl_ort.dll"
        );
        assert_eq!(
            shown(r"\\?\UNC\server\share\onnx\kapsl_ort.dll"),
            r"\\server\share\onnx\kapsl_ort.dll"
        );
    }

    #[test]
    fn other_paths_are_left_as_they_are() {
        for path in [
            r"\\?\Volume{1234}\pack.dll",
            r"C:\models\model.gguf",
            "/opt/kapsl/onnx/libkapsl_ort.so",
        ] {
            assert_eq!(shown(path), path);
        }
    }

    #[test]
    fn a_path_too_long_for_the_plain_form_keeps_the_prefix() {
        let longest = format!(r"C:\{}", "a".repeat(256));
        assert_eq!(shown(&format!(r"\\?\{longest}")), longest);
        let too_long = format!(r"\\?\{longest}a");
        assert_eq!(shown(&too_long), too_long);
    }
}
