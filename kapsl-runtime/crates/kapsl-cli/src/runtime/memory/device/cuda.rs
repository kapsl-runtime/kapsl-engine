//! CUDA at startup: telling "no visible device" from a failure, and
//! mapping CUDA ordinals to PCI ids.

use kapsl_hal::device::DeviceInfo;

/// Whether a failed `cuInit` is the driver saying that this process sees no
/// device. With every GPU hidden (`CUDA_VISIBLE_DEVICES=""`, or a value that
/// matches nothing) `cuInit` does not succeed with a device count of zero: it
/// fails with `CUDA_ERROR_NO_DEVICE`. That is an answer to the question, not a
/// failure to ask it.
pub(super) fn init_error_means_no_visible_device(code: cudarc::driver::sys::CUresult) -> bool {
    code == cudarc::driver::sys::CUresult::CUDA_ERROR_NO_DEVICE
}

/// Read the PCI bus id the CUDA driver reports for each visible ordinal. Empty
/// when the driver reports that this process sees no device.
fn enumerate_cuda_pci_ids() -> Result<Vec<Option<String>>, String> {
    use cudarc::driver::{result, sys};
    if let Err(error) = result::init() {
        if init_error_means_no_visible_device(error.0) {
            return Ok(Vec::new());
        }
        return Err(format!("CUDA init failed: {error}"));
    }
    let count =
        result::device::get_count().map_err(|error| format!("CUDA device count: {error}"))?;
    (0..count)
        .map(|ordinal| {
            let handle = result::device::get(ordinal)
                .map_err(|error| format!("CUDA device {ordinal}: {error}"))?;
            let mut buffer = [0 as std::os::raw::c_char; 32];
            // SAFETY: the buffer outlives the call and its length is passed.
            let status = unsafe {
                sys::lib().cuDeviceGetPCIBusId(
                    buffer.as_mut_ptr(),
                    buffer.len() as std::os::raw::c_int,
                    handle,
                )
            };
            if status != sys::CUresult::CUDA_SUCCESS {
                return Ok(None);
            }
            // SAFETY: the driver NUL-terminates the id within the buffer.
            Ok(Some(
                unsafe { std::ffi::CStr::from_ptr(buffer.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
            ))
        })
        .collect()
}

/// Join the inventory's CUDA devices to the CUDA runtime's visible ordinals by
/// PCI bus id, install the result for every library call that converts between
/// the two, and log the full mapping. `None` when there are no CUDA devices or
/// the runtime cannot be enumerated (then the historical id == ordinal behavior
/// applies and a failure to open a device is reported as before).
pub(crate) fn install_cuda_ordinal_map(
    device_info: &DeviceInfo,
) -> Option<std::sync::Arc<kapsl_llm::cuda_ordinal::CudaOrdinalMap>> {
    let engine: Vec<_> = device_info
        .devices
        .iter()
        .filter(|device| device.backend.to_string().eq_ignore_ascii_case("cuda"))
        .map(|device| kapsl_llm::cuda_ordinal::EngineCudaDevice {
            id: device.id,
            pci_bus_id: device.pci_bus_id.clone(),
        })
        .collect();
    if engine.is_empty() {
        return None;
    }
    // This module only builds with `gpu-device-pool`, so the CUDA runtime is
    // always enumerable here. An empty enumeration is a real answer (for example
    // `CUDA_VISIBLE_DEVICES=""`, which the driver reports as a failed `cuInit`)
    // and marks every engine device hidden; any other failure installs no map
    // rather than a map that would hide every device.
    let ordinal_pci = match enumerate_cuda_pci_ids() {
        Ok(ids) => ids,
        Err(error) => {
            log::warn!("[device-memory] cannot enumerate CUDA devices ({error}); assuming inventory id == CUDA ordinal");
            return None;
        }
    };
    let map = kapsl_llm::cuda_ordinal::install(kapsl_llm::cuda_ordinal::CudaOrdinalMap::build(
        &engine,
        &ordinal_pci,
    ));
    log::info!(
        "[device-memory] CUDA_VISIBLE_DEVICES={:?} CUDA_DEVICE_ORDER={:?}",
        std::env::var("CUDA_VISIBLE_DEVICES").ok(),
        std::env::var("CUDA_DEVICE_ORDER").ok()
    );
    for line in map.describe() {
        log::info!("[device-memory] {line}");
    }
    Some(map)
}
