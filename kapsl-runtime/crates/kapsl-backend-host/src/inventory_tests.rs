//! The pack host's reading of an inventory the runtime restricted: where
//! placement plans for the CPU, the ONNX pack profile and the backend-pack
//! target are the CPU ones too. No GPU: the inventories are hand-written.

use crate::{
    current_platform, onnx_pack_profile_for_manifest, published_pack_accelerators,
    BackendAccelerator, BackendTarget, OnnxBackendPackProfile,
};
use kapsl_engine_core::runtime::config::without_cuda_when_none_usable;
use kapsl_engine_core::runtime::resources::restrict_to_build;
use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
use kapsl_llm::cuda_ordinal::{CudaOrdinalMap, EngineCudaDevice};

/// What the hardware probe reports on a workstation with one NVIDIA GPU,
/// whatever `CUDA_VISIBLE_DEVICES` says.
fn gpu_workstation() -> DeviceInfo {
    let gpu = Device {
        id: 0,
        name: "fake-cuda-0".to_string(),
        backend: DeviceBackend::Cuda,
        memory_mb: 24 * 1024,
        compute_units: 1,
        pci_bus_id: Some("00000000:02:00.0".to_string()),
        partition_id: None,
        driver_version: None,
        cuda_version: Some("12.6".to_string()),
        compute_capability: Some("8.6".to_string()),
        utilization_gpu_pct: None,
        temperature_c: None,
        supports_fp16: true,
        supports_int8: true,
    };
    let cpu = Device {
        name: "cpu".to_string(),
        backend: DeviceBackend::Cpu,
        pci_bus_id: None,
        cuda_version: None,
        compute_capability: None,
        ..gpu.clone()
    };
    DeviceInfo {
        cpu_cores: 8,
        total_memory: 64 * 1024 * 1024 * 1024,
        os_type: "linux".to_string(),
        os_release: "test".to_string(),
        has_cuda: true,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: vec![gpu, cpu],
    }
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
fn a_build_without_cuda_resolves_the_cpu_packs_on_a_gpu_machine() {
    let manifest = onnx_manifest_without_a_provider();

    // The probe result as it is asks for the CUDA packs (issue #329), where
    // they are published.
    let probed = gpu_workstation();
    let (profile, accelerator) =
        if published_pack_accelerators(&current_platform()).contains(&BackendAccelerator::Cuda) {
            (OnnxBackendPackProfile::Cuda12, BackendAccelerator::Cuda)
        } else {
            (OnnxBackendPackProfile::Cpu, BackendAccelerator::Cpu)
        };
    assert_eq!(
        onnx_pack_profile_for_manifest(&manifest, &probed),
        Ok(Some(profile))
    );
    assert_eq!(BackendTarget::current(&probed).accelerator, accelerator);

    // Restricted to what the build can use, it asks for the CPU ones.
    let mut info = gpu_workstation();
    restrict_to_build(&mut info, false);
    assert_eq!(
        onnx_pack_profile_for_manifest(&manifest, &info),
        Ok(Some(OnnxBackendPackProfile::Cpu))
    );
    let target = BackendTarget::current(&info);
    assert_eq!(target.accelerator, BackendAccelerator::Cpu);
    assert_eq!(target.cuda_version, None);
    assert_eq!(target.driver_version, None);
}

#[test]
fn a_cuda_build_that_sees_no_gpu_targets_the_cpu_packs() {
    let info = gpu_workstation();
    let engine: Vec<_> = info
        .devices
        .iter()
        .map(|device| EngineCudaDevice {
            id: device.id,
            pci_bus_id: device.pci_bus_id.clone(),
        })
        .collect();
    // CUDA_VISIBLE_DEVICES="": the runtime enumerates nothing.
    let hidden = CudaOrdinalMap::build(&engine, &[]);
    let cpu_only =
        without_cuda_when_none_usable(&info, Some(&hidden)).expect("no CUDA device is usable");
    assert_eq!(
        BackendTarget::current(&cpu_only).accelerator,
        BackendAccelerator::Cpu
    );
}
