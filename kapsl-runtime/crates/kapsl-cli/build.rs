fn main() {
    println!("cargo:rerun-if-env-changed=KAPSL_VERSION");
    // rust-embed consumes files outside this crate directory. Register the
    // dashboard explicitly for ordinary incremental builds. Timestamp-
    // preserving deployment syncs should use scripts/build-with-embedded-ui.sh,
    // which invalidates the Rust embedding module before invoking Cargo.
    println!("cargo:rerun-if-changed=../../ui");

    // The glibc and posix_memalign compatibility shims are built by
    // kapsl-engine-core, which links the libraries that need them.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        // ONNX Runtime loads its provider bridge with a bare-name dlopen(), so
        // the loader searches this binary's own DT_RUNPATH for it. ORT is
        // linked into this executable, which makes the executable the calling
        // object, and $ORIGIN then resolves to wherever the binary was
        // installed. Without it the sidecar libraries that ship beside the
        // binary are invisible unless the directory happens to be a system
        // library path, and every accelerator silently degrades to CPU.
        // Windows needs no equivalent: its search order already includes the
        // directory the executable was loaded from.
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
    }
}
