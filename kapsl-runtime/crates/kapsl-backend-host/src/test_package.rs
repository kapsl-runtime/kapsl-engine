//! Test fixture: writes a minimal `.aimod` package the way `kapsl build` lays
//! it out (a gzip-compressed tar with `metadata.json` first, then the files),
//! so that the tests of this layer need no packaging code from the layers
//! above it.
use flate2::write::GzEncoder;
use flate2::Compression;
use kapsl_core::Manifest;
use kapsl_engine_core::runtime::model::{
    validate_model_contract, validate_serving_backend_declaration,
};
use std::fs::File;
use std::path::{Path, PathBuf};
use tar::{Builder, Header};

/// Writes a package at `output` that holds `manifest` and, for each entry, the
/// file at the first path under the second path. The manifest has to pass the
/// two checks `kapsl build` makes before it writes a package.
pub(crate) fn write_test_package(output: &Path, manifest: &Manifest, entries: &[(PathBuf, &str)]) {
    validate_model_contract(manifest).unwrap();
    validate_serving_backend_declaration(manifest).unwrap();
    let manifest_bytes = serde_json::to_vec_pretty(manifest).unwrap();
    let mut archive = Builder::new(GzEncoder::new(
        File::create(output).unwrap(),
        Compression::fast(),
    ));
    let mut header = Header::new_gnu();
    header.set_path("metadata.json").unwrap();
    header.set_size(manifest_bytes.len() as u64);
    header.set_mode(0o644);
    header.set_cksum();
    archive.append(&header, manifest_bytes.as_slice()).unwrap();
    for (source, archive_path) in entries {
        archive.append_path_with_name(source, archive_path).unwrap();
    }
    archive.into_inner().unwrap().finish().unwrap();
}
