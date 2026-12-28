//! The GPUs of a replica, as its container gets and numbers them.

use kapsl_hal::cuda_ordinal::normalize_pci;
use kapsl_hal::device::{Device, DeviceBackend};

/// GPUs for a container, in the order the adapter numbers them from 0.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ContainerGpus {
    /// The engine's device ids.
    device_ids: Vec<usize>,
    uuids: Vec<String>,
    /// For each GPU its position in the order of the PCI bus.
    bus_positions: Vec<usize>,
}

impl ContainerGpus {
    /// The GPUs with the engine's `device_ids` among `machine`, the devices
    /// of the engine's inventory. The inventory has each GPU's UUID (its
    /// `partition_id`) and PCI bus id from the driver.
    pub(crate) fn find(device_ids: &[usize], machine: &[Device]) -> Result<Self, String> {
        let gpus = device_ids
            .iter()
            .map(|id| {
                machine
                    .iter()
                    .find(|device| device.backend == DeviceBackend::Cuda && device.id == *id)
                    .ok_or_else(|| format!("the engine lists no CUDA device {id}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let uuids = gpus
            .iter()
            .map(|gpu| {
                gpu.partition_id.clone().ok_or_else(|| {
                    format!(
                        "the driver did not report the UUID of CUDA device {}",
                        gpu.id
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bus_positions = if gpus.len() == 1 {
            vec![0]
        } else {
            // Normalized, so that the ids sort in bus order however the
            // driver spells them.
            let bus_ids = gpus
                .iter()
                .map(|gpu| {
                    gpu.pci_bus_id
                        .as_deref()
                        .and_then(normalize_pci)
                        .ok_or_else(|| {
                            format!(
                                "the driver did not report the PCI bus id of CUDA device {}",
                                gpu.id
                            )
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            bus_ids
                .iter()
                .map(|bus_id| bus_ids.iter().filter(|other| *other < bus_id).count())
                .collect()
        };
        Ok(Self {
            device_ids: device_ids.to_vec(),
            uuids,
            bus_positions,
        })
    }

    pub(super) fn device_ids(&self) -> &[usize] {
        &self.device_ids
    }

    /// The value of `--gpus`.
    pub(super) fn device_request(&self) -> String {
        super::model_files::csv_field(format!("device={}", self.uuids.join(",")))
    }

    /// Makes CUDA number the GPUs in the engine's order. `--gpus` only says
    /// which GPUs there are, and by default CUDA puts the fastest first.
    /// Numbers and not UUIDs, because some backends read the variable as
    /// numbers.
    pub(super) fn environment(&self) -> [(&'static str, String); 2] {
        let visible = self
            .bus_positions
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        [
            ("CUDA_DEVICE_ORDER", "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES", visible),
        ]
    }
}

/// CUDA device `id` on PCI bus `bus`, as the engine's inventory lists it.
#[cfg(test)]
pub(in super::super) fn cuda_device(id: usize, bus: &str) -> Device {
    Device {
        id,
        name: "test-gpu".to_string(),
        backend: DeviceBackend::Cuda,
        memory_mb: 0,
        compute_units: 0,
        // The driver's own spelling: upper case, as NVML and nvidia-smi
        // write it.
        pci_bus_id: Some(format!("00000000:{}:00.0", bus.to_uppercase())),
        partition_id: Some(format!("GPU-{id}")),
        driver_version: None,
        cuda_version: None,
        compute_capability: None,
        utilization_gpu_pct: None,
        temperature_c: None,
        supports_fp16: true,
        supports_int8: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine() -> Vec<Device> {
        [(0, "c1"), (1, "02"), (2, "41")]
            .map(|(id, bus)| cuda_device(id, bus))
            .to_vec()
    }

    #[test]
    fn one_gpu_is_number_zero() {
        let gpus = ContainerGpus::find(&[2], &machine()).unwrap();
        assert_eq!(gpus.device_request(), "device=GPU-2");
        assert_eq!(gpus.environment()[1], ("CUDA_VISIBLE_DEVICES", "0".into()));
        assert_eq!(gpus.device_ids(), [2]);
    }

    #[test]
    fn several_gpus_keep_the_engines_order_whatever_their_bus_order() {
        let gpus = ContainerGpus::find(&[0, 1, 2], &machine()).unwrap();
        // Docker reads the value as CSV, so a list has to be quoted.
        assert_eq!(gpus.device_request(), "\"device=GPU-0,GPU-1,GPU-2\"");
        assert_eq!(
            gpus.environment(),
            [
                ("CUDA_DEVICE_ORDER", "PCI_BUS_ID".into()),
                ("CUDA_VISIBLE_DEVICES", "2,0,1".into()),
            ]
        );
    }

    #[test]
    fn a_gpu_that_cannot_be_named_is_an_error() {
        let error = ContainerGpus::find(&[7], &machine()).unwrap_err();
        assert!(error.contains("CUDA device 7"), "{error}");

        let mut machine = machine();
        // A CPU with a GPU's id is not that GPU.
        machine.push(Device {
            backend: DeviceBackend::Cpu,
            ..cuda_device(7, "05")
        });
        let error = ContainerGpus::find(&[7], &machine).unwrap_err();
        assert!(error.contains("CUDA device 7"), "{error}");

        machine[2].partition_id = None;
        let error = ContainerGpus::find(&[2], &machine).unwrap_err();
        assert!(error.contains("UUID of CUDA device 2"), "{error}");

        machine[1].pci_bus_id = None;
        // One GPU needs no order.
        assert!(ContainerGpus::find(&[1], &machine).is_ok());
        let error = ContainerGpus::find(&[0, 1], &machine).unwrap_err();
        assert!(error.contains("PCI bus id of CUDA device 1"), "{error}");
    }
}
