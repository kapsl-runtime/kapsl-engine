use kapsl_engine_core::runtime::release::runtime_release_version;

/// The core takes the engine's version from this package's manifest when it
/// is built. Backend cache namespaces and signed indexes rely on the two
/// being the same.
#[test]
fn test_core_release_version_is_this_package_version() {
    let expected = option_env!("KAPSL_VERSION").unwrap_or(env!("CARGO_PKG_VERSION"));
    assert_eq!(runtime_release_version(), expected);
}
