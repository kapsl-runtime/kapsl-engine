//! Placement over fake CUDA inventories where `CUDA_VISIBLE_DEVICES` hides a
//! device, or where the build cannot use CUDA at all. No GPU: the probe result
//! is a hand-written inventory, and the CUDA runtime's view is the
//! `ordinal_pci` list handed to `CudaOrdinalMap::build`, exactly what the
//! engine enumerates at startup.

use crate::backend::{
    onnx_pack_profile_for_manifest, BackendAccelerator, BackendTarget, OnnxBackendPackProfile,
};
use crate::runtime::config::{
    check_requested_device_usable, select_mesh_devices_with, without_cuda_when_none_usable,
    MeshDeviceSelection,
};
use crate::runtime::resources::{ignored_cuda_notice, no_cuda_reason, restrict_to_build};
use kapsl_backends::BackendFactory;
use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
use kapsl_llm::cuda_ordinal::{CudaOrdinalMap, EngineCudaDevice};

const PCI_0: &str = "00000000:02:00.0";
const PCI_1: &str = "00000000:03:00.0";

fn cuda(id: usize, pci: &str) -> Device {
    Device {
        id,
        name: format!("fake-cuda-{id}"),
        backend: DeviceBackend::Cuda,
        memory_mb: 24 * 1024,
        compute_units: 1,
        pci_bus_id: Some(pci.to_string()),
        partition_id: None,
        driver_version: None,
        cuda_version: Some("12.6".to_string()),
        compute_capability: Some("8.6".to_string()),
        utilization_gpu_pct: None,
        temperature_c: None,
        supports_fp16: true,
        supports_int8: true,
    }
}

fn host_with_two_gpus() -> DeviceInfo {
    DeviceInfo {
        cpu_cores: 8,
        total_memory: 64 * 1024 * 1024 * 1024,
        os_type: "linux".to_string(),
        os_release: "test".to_string(),
        has_cuda: true,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: vec![cuda(0, PCI_0), cuda(1, PCI_1)],
    }
}

/// The map the engine installs when the CUDA runtime enumerates `visible`
/// (the PCI ids `CUDA_VISIBLE_DEVICES` leaves, in ordinal order).
fn map_for(info: &DeviceInfo, visible: &[&str]) -> CudaOrdinalMap {
    let engine: Vec<_> = info
        .devices
        .iter()
        .map(|device| EngineCudaDevice {
            id: device.id,
            pci_bus_id: device.pci_bus_id.clone(),
        })
        .collect();
    // The CUDA runtime spells the domain with four digits.
    let ordinal_pci: Vec<_> = visible
        .iter()
        .map(|pci| Some(pci.replacen("00000000:", "0000:", 1)))
        .collect();
    CudaOrdinalMap::build(&engine, &ordinal_pci)
}

fn requirements(
    device_id: Option<i32>,
    strategy: Option<&str>,
) -> kapsl_core::HardwareRequirements {
    kapsl_core::HardwareRequirements {
        preferred_provider: Some("cuda".to_string()),
        device_id,
        strategy: strategy.map(str::to_string),
        ..kapsl_core::HardwareRequirements::default()
    }
}

fn selected_ids(selection: &MeshDeviceSelection) -> Vec<usize> {
    selection.devices.iter().map(|device| device.id).collect()
}

#[test]
fn cvd_0_denies_a_request_for_the_hidden_device_1_with_a_clear_error() {
    let info = host_with_two_gpus();
    let map = map_for(&info, &[PCI_0]);
    for strategy in [None, Some("pool"), Some("data-parallel")] {
        let error = select_mesh_devices_with(&requirements(Some(1), strategy), &info, Some(&map))
            .expect_err("device 1 is hidden");
        assert!(error.contains("CUDA device 1"), "{error}");
        assert!(error.contains("not visible to this process"), "{error}");
        assert!(error.contains("CUDA_VISIBLE_DEVICES"), "{error}");
        assert!(error.contains("[0]"), "names the usable devices: {error}");
    }
    let typed = check_requested_device_usable(&requirements(Some(1), None), &info, Some(&map))
        .expect_err("typed denial for admission");
    assert_eq!(typed.device_id, 1);
}

#[test]
fn cvd_0_request_for_device_0_loads_on_ordinal_0() {
    let info = host_with_two_gpus();
    let map = map_for(&info, &[PCI_0]);
    let selection = select_mesh_devices_with(&requirements(Some(0), None), &info, Some(&map))
        .expect("device 0 is visible");
    assert_eq!(selected_ids(&selection), vec![0]);
    assert_eq!(map.ordinal_or_error(0), Ok(0));
}

#[test]
fn cvd_0_with_no_requested_device_is_placed_on_visible_devices_only() {
    // The reported bug: with no device named, the mesh held both inventory
    // devices and the primary load created an engine on hidden device 1.
    let info = host_with_two_gpus();
    let map = map_for(&info, &[PCI_0]);
    for strategy in [None, Some("pool"), Some("data-parallel"), Some("auto")] {
        let selection = select_mesh_devices_with(&requirements(None, strategy), &info, Some(&map))
            .expect("a visible device exists");
        assert_eq!(selected_ids(&selection), vec![0], "strategy {strategy:?}");
        assert_eq!(selection.logical_provider, "cuda");
    }
    // Without any manifest preference (provider auto-selection) too.
    let selection = select_mesh_devices_with(
        &kapsl_core::HardwareRequirements::default(),
        &info,
        Some(&map),
    )
    .expect("auto selection");
    assert!(selection
        .devices
        .iter()
        .filter(|device| device.backend.to_string() == "cuda")
        .all(|device| device.id == 0));
    // Without a map nothing is filtered (library use, non-CUDA hosts).
    let all = select_mesh_devices_with(&requirements(None, None), &info, None).unwrap();
    assert_eq!(selected_ids(&all), vec![0, 1]);
}

#[test]
fn cvd_1_maps_engine_device_1_to_ordinal_0_and_denies_device_0() {
    let info = host_with_two_gpus();
    let map = map_for(&info, &[PCI_1]);
    assert_eq!(map.ordinal_or_error(1), Ok(0), "engine 1 is CUDA ordinal 0");

    let selection = select_mesh_devices_with(&requirements(Some(1), None), &info, Some(&map))
        .expect("device 1 is the visible one");
    assert_eq!(selected_ids(&selection), vec![1]);

    let error = select_mesh_devices_with(&requirements(Some(0), None), &info, Some(&map))
        .expect_err("device 0 is hidden");
    assert!(error.contains("CUDA device 0"), "{error}");
    assert!(error.contains("[1]"), "names the usable devices: {error}");
    assert!(
        map.ordinal_or_error(0).is_err(),
        "hidden device 0 never becomes ordinal 0"
    );
}

#[test]
fn cvd_1_with_no_requested_device_is_placed_on_engine_device_1_only() {
    let info = host_with_two_gpus();
    let map = map_for(&info, &[PCI_1]);
    for strategy in [None, Some("pool"), Some("data-parallel")] {
        let selection = select_mesh_devices_with(&requirements(None, strategy), &info, Some(&map))
            .expect("a visible device exists");
        assert_eq!(selected_ids(&selection), vec![1], "strategy {strategy:?}");
    }
}

#[test]
fn both_devices_visible_keep_both_in_the_mesh_and_honour_the_request() {
    let info = host_with_two_gpus();
    let map = map_for(&info, &[PCI_0, PCI_1]);
    let pool = select_mesh_devices_with(&requirements(None, Some("pool")), &info, Some(&map))
        .expect("pool");
    assert_eq!(selected_ids(&pool), vec![0, 1]);
    let one = select_mesh_devices_with(&requirements(Some(1), None), &info, Some(&map)).unwrap();
    assert_eq!(selected_ids(&one), vec![1]);
}

#[test]
fn a_process_that_sees_no_gpu_denies_every_cuda_request_and_falls_back_to_cpu_otherwise() {
    // CUDA_VISIBLE_DEVICES="": the runtime enumerates nothing.
    let mut info = host_with_two_gpus();
    let map = map_for(&info, &[]);
    assert!(select_mesh_devices_with(&requirements(Some(0), None), &info, Some(&map)).is_err());
    info.devices.push(Device {
        id: 0,
        name: "cpu".to_string(),
        backend: DeviceBackend::Cpu,
        ..cuda(0, PCI_0)
    });
    let selection = select_mesh_devices_with(
        &kapsl_core::HardwareRequirements {
            preferred_provider: Some("cpu".to_string()),
            ..kapsl_core::HardwareRequirements::default()
        },
        &info,
        Some(&map),
    )
    .expect("a CPU model does not need a CUDA device");
    assert!(selection
        .devices
        .iter()
        .all(|device| device.backend == DeviceBackend::Cpu));
}

#[test]
fn an_unmatched_device_is_never_a_placement_target() {
    // Two engine devices with one PCI id (for example MIG instances) cannot be
    // told apart, so neither is managed or selectable.
    let mut info = host_with_two_gpus();
    info.devices[1].pci_bus_id = Some(PCI_0.to_string());
    let map = map_for(&info, &[PCI_0]);
    let error = select_mesh_devices_with(&requirements(Some(1), None), &info, Some(&map))
        .expect_err("unmatched device 1");
    assert!(error.contains("could not be matched"), "{error}");
}

#[test]
fn min_cuda_version_is_compared_numerically_in_device_selection() {
    let mut info = host_with_two_gpus();
    info.devices[0].cuda_version = Some("13.0".to_string());
    info.devices[1].cuda_version = Some("12.6".to_string());
    let with_min = |min: &str| kapsl_core::HardwareRequirements {
        min_cuda_version: Some(min.to_string()),
        ..requirements(None, Some("pool"))
    };
    // "13.0" < "9.0" as strings; numerically 13.0 satisfies 9.0.
    let selection = select_mesh_devices_with(&with_min("9.0"), &info, None).expect("both fit");
    assert_eq!(selected_ids(&selection), vec![0, 1]);
    // Only the 13.0 device satisfies 13.0.
    let selection = select_mesh_devices_with(&with_min("13.0"), &info, None).expect("one fits");
    assert_eq!(selected_ids(&selection), vec![0]);
}

#[test]
fn requirements_validation_compares_min_cuda_version_numerically() {
    let mut info = host_with_two_gpus();
    info.devices[0].cuda_version = Some("13.0".to_string());
    info.devices[1].cuda_version = Some("12.6".to_string());
    let with_min = |min: &str, device_id: Option<i32>| kapsl_core::HardwareRequirements {
        min_cuda_version: Some(min.to_string()),
        ..requirements(device_id, None)
    };
    // "13.0" < "9.0" as strings; the SDK compares numerically.
    BackendFactory::validate_requirements(&with_min("9.0", Some(0)), &info).expect("13.0 >= 9.0");
    BackendFactory::validate_requirements(&with_min("12.10", Some(0)), &info)
        .expect("13.0 >= 12.10");
    // 12.6 does not satisfy 13.0, and the message keeps the readable versions.
    let error = BackendFactory::validate_requirements(&with_min("13.0", Some(1)), &info)
        .expect_err("12.6 < 13.0");
    assert!(error.contains("12.6 < required 13.0"), "{error}");
    // Unparseable on either side fails closed.
    assert!(BackendFactory::validate_requirements(&with_min("twelve", Some(0)), &info).is_err());
}

#[test]
fn the_device_unavailable_text_is_the_one_the_harness_parses() {
    let info = host_with_two_gpus();
    let map = map_for(&info, &[PCI_0]);
    let typed = check_requested_device_usable(&requirements(Some(1), None), &info, Some(&map))
        .expect_err("device 1 is hidden");
    let problem = map.ordinal_or_error(1).expect_err("hidden").to_string();
    assert_eq!(
        typed.to_string(),
        format!(
            "the model requests CUDA device 1, which this process cannot use: {problem}; \
             CUDA devices this process can use: [0] \
             (set CUDA_VISIBLE_DEVICES to include it, or request one of those devices)"
        )
    );
}

/// What the hardware probe reports on a workstation with one NVIDIA GPU,
/// whatever `CUDA_VISIBLE_DEVICES` says: the inventory comes from NVML or
/// `nvidia-smi`, which ignore it.
fn gpu_workstation() -> DeviceInfo {
    let mut info = host_with_two_gpus();
    info.devices.truncate(1);
    info.devices.push(Device {
        id: 0,
        name: "cpu".to_string(),
        backend: DeviceBackend::Cpu,
        pci_bus_id: None,
        cuda_version: None,
        compute_capability: None,
        ..cuda(0, PCI_0)
    });
    info
}

/// A package that names no execution provider, like the library's models.
fn onnx_manifest_without_a_provider() -> kapsl_core::Manifest {
    kapsl_core::Manifest {
        project_name: "all-minilm-l6-v2".to_string(),
        framework: "onnx".to_string(),
        version: "1.0.0".to_string(),
        created_at: "2026-12-06T00:00:00Z".to_string(),
        format: Some("onnx".to_string()),
        model_type: Some("embedding".to_string()),
        task: Some("embed".to_string()),
        model_file: "model.onnx".to_string(),
        metadata: None,
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    }
}

#[test]
fn a_build_without_cuda_plans_a_gpu_machine_as_a_cpu_only_host() {
    let manifest = onnx_manifest_without_a_provider();
    let requirements = &manifest.hardware_requirements;

    // The probe result as it is: every plan is for CUDA, which a build without
    // the CUDA memory authority then refuses at admission (issue #329).
    let probed = gpu_workstation();
    let selection = select_mesh_devices_with(requirements, &probed, None).unwrap();
    assert_eq!(selection.logical_provider, "cuda");
    assert_eq!(
        onnx_pack_profile_for_manifest(&manifest, &probed),
        Ok(Some(OnnxBackendPackProfile::Cuda12))
    );
    assert_eq!(
        BackendTarget::current(&probed).accelerator,
        BackendAccelerator::Cuda
    );

    let mut info = gpu_workstation();
    let ignored = restrict_to_build(&mut info, false);
    assert_eq!(
        ignored.iter().map(|device| device.id).collect::<Vec<_>>(),
        vec![0]
    );
    assert!(ignored
        .iter()
        .all(|device| device.backend == DeviceBackend::Cuda));
    assert!(!info.has_cuda);
    assert_eq!(info.devices.len(), 1);
    assert_eq!(info.devices[0].backend, DeviceBackend::Cpu);

    // Provider selection, the ONNX pack profile and the backend-pack target
    // now agree on the CPU.
    let selection = select_mesh_devices_with(requirements, &info, None).unwrap();
    assert_eq!(selection.logical_provider, "cpu");
    assert!(selection
        .devices
        .iter()
        .all(|device| device.backend == DeviceBackend::Cpu));
    assert_eq!(
        onnx_pack_profile_for_manifest(&manifest, &info),
        Ok(Some(OnnxBackendPackProfile::Cpu))
    );
    let target = BackendTarget::current(&info);
    assert_eq!(target.accelerator, BackendAccelerator::Cpu);
    assert_eq!(target.cuda_version, None);
    assert_eq!(target.driver_version, None);
    assert!(
        BackendFactory::validate_requirements(requirements, &info).is_ok(),
        "a package that names no provider loads on the CPU"
    );
}

#[test]
fn a_build_with_cuda_keeps_the_probed_inventory() {
    let mut info = gpu_workstation();
    assert!(restrict_to_build(&mut info, true).is_empty());
    assert!(info.has_cuda);
    assert_eq!(info.devices.len(), 2);
}

#[test]
fn a_build_without_cuda_says_which_gpus_it_leaves_unused() {
    let mut info = host_with_two_gpus();
    let ignored = restrict_to_build(&mut info, false);
    let notice = ignored_cuda_notice(&ignored);
    assert!(notice.contains("no CUDA support"), "{notice}");
    assert!(notice.contains("GPU 0 (fake-cuda-0)"), "{notice}");
    assert!(notice.contains("GPU 1 (fake-cuda-1)"), "{notice}");
    // `nvidia-smi` can report CUDA without a device row.
    assert!(ignored_cuda_notice(&[]).contains("the NVIDIA GPU on this machine"));

    assert_eq!(
        no_cuda_reason(false),
        "this build of Kapsl has no CUDA support"
    );
    assert_eq!(no_cuda_reason(true), "no CUDA device is available");
}

#[test]
fn a_cuda_build_that_sees_no_gpu_plans_as_a_cpu_only_host() {
    let manifest = onnx_manifest_without_a_provider();
    let info = gpu_workstation();

    // CUDA_VISIBLE_DEVICES="": the runtime enumerates nothing.
    let hidden = map_for(&info, &[]);
    let cpu_only =
        without_cuda_when_none_usable(&info, Some(&hidden)).expect("no CUDA device is usable");
    assert!(!cpu_only.has_cuda);
    assert_eq!(
        BackendTarget::current(&cpu_only).accelerator,
        BackendAccelerator::Cpu
    );
    let selection =
        select_mesh_devices_with(&manifest.hardware_requirements, &cpu_only, Some(&hidden))
            .unwrap();
    assert_eq!(selection.logical_provider, "cpu");
    // The device stays listed, so asking for it by name is still denied with
    // the reason instead of failing inside a backend.
    let denied =
        check_requested_device_usable(&requirements(Some(0), None), &cpu_only, Some(&hidden))
            .expect_err("device 0 is hidden");
    assert_eq!(denied.device_id, 0);
    assert!(denied.to_string().contains("not visible to this process"));

    // A visible device, or no mapping to judge by, leaves the inventory alone.
    let visible = map_for(&info, &[PCI_0]);
    assert!(without_cuda_when_none_usable(&info, Some(&visible)).is_none());
    assert!(without_cuda_when_none_usable(&info, None).is_none());
    // Nothing to clear on a host that never had CUDA.
    assert!(without_cuda_when_none_usable(&cpu_only, Some(&hidden)).is_none());
}
