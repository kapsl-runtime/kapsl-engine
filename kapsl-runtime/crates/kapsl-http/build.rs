fn main() {
    // rust-embed consumes files outside this crate directory. Register the
    // dashboard explicitly for ordinary incremental builds. Timestamp-
    // preserving deployment syncs should use scripts/build-with-embedded-ui.sh,
    // which invalidates the Rust embedding module before invoking Cargo.
    println!("cargo:rerun-if-changed=../../ui");
}
