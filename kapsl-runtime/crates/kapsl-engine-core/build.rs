use std::path::Path;

fn main() {
    println!("cargo:rerun-if-env-changed=KAPSL_VERSION");

    // The engine's version is the version of the `kapsl` package, the line the
    // release workflows read from its manifest. `runtime_release_version`
    // falls back to it when a build sets no KAPSL_VERSION, so this crate must
    // not answer with its own package version.
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    let cli_manifest = Path::new(&manifest_dir).join("../kapsl-cli/Cargo.toml");
    println!("cargo:rerun-if-changed={}", cli_manifest.display());
    let manifest = std::fs::read_to_string(&cli_manifest)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", cli_manifest.display()));
    let version = manifest
        .lines()
        .find_map(|line| line.strip_prefix("version = "))
        .map(|value| value.trim().trim_matches('"'))
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| panic!("no `version = ` line in {}", cli_manifest.display()));
    println!("cargo:rustc-env=KAPSL_ENGINE_PACKAGE_VERSION={version}");
}
