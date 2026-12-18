use super::*;

#[test]
fn numeric_versions_compare_without_lexical_errors() {
    assert!(version_at_least("13.0", "12.6"));
    assert!(version_at_least("580.10.2", "580.9"));
    assert!(!version_at_least("12.1", "12.10"));
}

#[test]
fn parses_explicit_target_triples() {
    let cuda = BackendTarget::from_triple("linux-x86_64-cuda").unwrap();
    assert_eq!(cuda.platform, "linux-x86_64");
    assert_eq!(cuda.architecture, "x86_64");
    assert_eq!(cuda.accelerator, BackendAccelerator::Cuda);
    // Synthetic targets satisfy any minimum; packs declare the real floor.
    assert_eq!(cuda.cuda_version.as_deref(), Some("999.0"));
    assert_eq!(cuda.driver_version.as_deref(), Some("9999.0"));

    let cpu = BackendTarget::from_triple("linux-aarch64-cpu").unwrap();
    assert_eq!(cpu.platform, "linux-aarch64");
    assert_eq!(cpu.accelerator, BackendAccelerator::Cpu);
    assert_eq!(cpu.cuda_version, None);
    assert_eq!(cpu.driver_version, None);

    let trt = BackendTarget::from_triple("linux-x86_64-tensorrt").unwrap();
    assert_eq!(trt.accelerator, BackendAccelerator::TensorRt);
}

#[test]
fn rejects_malformed_target_triples() {
    for bad in ["", "cuda", "-cuda", "linux-x86_64", "linux-x86_64-rocm"] {
        assert!(BackendTarget::from_triple(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn cpu_only_platforms_refuse_accelerator_targets() {
    for requested in [
        "macos-aarch64-cuda",
        "windows-x86_64-cuda",
        "windows-x86_64-tensorrt",
        "linux-aarch64-cuda",
    ] {
        let error = BackendTarget::from_triple(requested).unwrap_err();
        assert!(error.contains("runs on the CPU only"), "{error}");
    }
    for requested in [
        "macos-aarch64-cpu",
        "windows-x86_64-cpu",
        "linux-aarch64-cpu",
    ] {
        let target = BackendTarget::from_triple(requested).unwrap();
        assert_eq!(target.accelerator, BackendAccelerator::Cpu, "{requested}");
    }
}

#[test]
fn a_cuda_pack_also_serves_a_tensorrt_target() {
    use BackendAccelerator::{Cpu, Cuda, TensorRt};
    for (profile, target, matches) in [
        ("cpu", Cpu, true),
        ("cpu", Cuda, false),
        ("cuda", Cuda, true),
        ("cuda", TensorRt, true),
        ("cuda", Cpu, false),
        ("tensorrt", TensorRt, true),
        ("tensorrt", Cuda, false),
        (" CUDA ", Cuda, true),
        ("rocm", Cuda, false),
    ] {
        assert_eq!(
            accelerator_matches(profile, target),
            matches,
            "{profile:?} on {target:?}"
        );
    }
}

#[test]
fn pack_versions_order_by_semver_then_by_their_numbers() {
    use std::cmp::Ordering::{Equal, Greater, Less};
    assert_eq!(compare_pack_versions("0.10.0", "0.9.0"), Greater);
    assert_eq!(compare_pack_versions("1.0.0-beta.1", "1.0.0"), Less);
    assert_eq!(compare_pack_versions("1.2.3", "1.2.3"), Equal);
    // A semver version ranks above one that is not.
    assert_eq!(compare_pack_versions("0.1.0", "2024.10"), Greater);
    assert_eq!(compare_pack_versions("2024.10", "0.1.0"), Less);
    // Neither is semver: by their numeric parts.
    assert_eq!(compare_pack_versions("2024.10", "2024.9"), Greater);
}

fn linux_cuda_host() -> BackendTarget {
    BackendTarget {
        platform: "linux-x86_64".to_string(),
        architecture: "x86_64".to_string(),
        accelerator: BackendAccelerator::Cuda,
        cuda_version: Some("12.4".to_string()),
        driver_version: Some("550.54".to_string()),
    }
}

fn linux_cuda_pack() -> PackHostNeeds<'static> {
    PackHostNeeds {
        platform: "linux-x86_64",
        architecture: "x86_64",
        accelerator_profile: "cuda",
        minimum_cuda: Some("12.0"),
        minimum_driver: Some("525.60"),
    }
}

#[test]
fn a_pack_runs_on_a_host_that_meets_its_needs() {
    let host = linux_cuda_host();
    assert_eq!(host.check_pack(&linux_cuda_pack()), Ok(()));
    // Manifests may spell the architecture either way.
    let amd64 = PackHostNeeds {
        architecture: "amd64",
        ..linux_cuda_pack()
    };
    assert_eq!(host.check_pack(&amd64), Ok(()));
    let cpu_pack = PackHostNeeds {
        accelerator_profile: "cpu",
        minimum_cuda: None,
        minimum_driver: None,
        ..linux_cuda_pack()
    };
    let cpu_host = BackendTarget::from_triple("linux-x86_64-cpu").unwrap();
    assert_eq!(cpu_host.check_pack(&cpu_pack), Ok(()));
}

#[test]
fn a_pack_is_refused_with_the_need_the_host_misses() {
    let host = linux_cuda_host();
    let refused =
        |pack: PackHostNeeds<'_>, host: &BackendTarget| host.check_pack(&pack).unwrap_err();

    let other_platform = PackHostNeeds {
        platform: "linux-aarch64",
        ..linux_cuda_pack()
    };
    assert_eq!(
        refused(other_platform, &host),
        "platform linux-aarch64 does not match linux-x86_64"
    );
    let other_architecture = PackHostNeeds {
        architecture: "aarch64",
        ..linux_cuda_pack()
    };
    assert_eq!(
        refused(other_architecture, &host),
        "architecture aarch64 does not match x86_64"
    );
    let cpu_pack = PackHostNeeds {
        accelerator_profile: "cpu",
        ..linux_cuda_pack()
    };
    assert_eq!(
        refused(cpu_pack, &host),
        "accelerator profile cpu does not match cuda"
    );
    let newer_cuda = PackHostNeeds {
        minimum_cuda: Some("12.6"),
        ..linux_cuda_pack()
    };
    assert_eq!(
        refused(newer_cuda, &host),
        "CUDA 12.6 or newer is required; detected 12.4"
    );
    let newer_driver = PackHostNeeds {
        minimum_driver: Some("560.0"),
        ..linux_cuda_pack()
    };
    assert_eq!(
        refused(newer_driver, &host),
        "driver 560.0 or newer is required; detected 550.54"
    );

    // A host that reports no version cannot meet a minimum.
    let unversioned = BackendTarget {
        cuda_version: None,
        driver_version: None,
        ..linux_cuda_host()
    };
    assert_eq!(
        refused(linux_cuda_pack(), &unversioned),
        "CUDA 12.0 or newer is required"
    );
    let driver_only = PackHostNeeds {
        minimum_cuda: None,
        ..linux_cuda_pack()
    };
    assert_eq!(
        refused(driver_only, &unversioned),
        "driver 525.60 or newer is required"
    );
}

#[test]
fn an_explicit_target_meets_any_minimum_version() {
    let target = BackendTarget::from_triple("linux-x86_64-cuda").unwrap();
    let demanding = PackHostNeeds {
        minimum_cuda: Some("13.9"),
        minimum_driver: Some("999.1"),
        ..linux_cuda_pack()
    };
    assert_eq!(target.check_pack(&demanding), Ok(()));
}
