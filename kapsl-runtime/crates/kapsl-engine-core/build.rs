use std::path::Path;

fn main() {
    println!("cargo:rerun-if-env-changed=KAPSL_VERSION");
    println!("cargo:rerun-if-changed=native/linux/glibc_compat.c");
    println!("cargo:rerun-if-changed=native/windows/posix_memalign_compat.c");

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

    // On Linux, provide glibc 2.38+ compat symbols so ort-sys prebuilts link
    // on older cluster glibc (< 2.38 lacks __isoc23_strtoll et al.). Every
    // binary that links this crate needs them: the executable, its tests and
    // this crate's own tests.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        cc::Build::new()
            .file("native/linux/glibc_compat.c")
            .compile("compat_glibc");
    }

    // On Windows, provide a posix_memalign shim for llama-cpp-sys-2
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        cc::Build::new()
            .file("native/windows/posix_memalign_compat.c")
            .compile("posix_memalign_compat");
    }
}
