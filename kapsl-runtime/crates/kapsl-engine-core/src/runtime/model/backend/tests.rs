use kapsl_hal::device::DeviceInfo;

mod isolated_worker;
// The parent plans a GGUF without a pack on the built-in llama.cpp.
#[cfg(all(feature = "gpu-device-pool", feature = "embedded-backends"))]
mod real_gguf;
mod tracked;

const MIB: usize = 1024 * 1024;

fn device_info() -> DeviceInfo {
    DeviceInfo {
        cpu_cores: 1,
        total_memory: 10 * 1024 * 1024,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: Vec::new(),
    }
}

fn roomy_host_info() -> DeviceInfo {
    let mut info = device_info();
    // `total_memory` is in KiB: 64 GiB.
    info.total_memory = 64 * 1024 * 1024;
    info
}
