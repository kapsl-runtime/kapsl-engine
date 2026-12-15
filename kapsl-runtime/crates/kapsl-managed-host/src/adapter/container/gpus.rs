//! The GPUs of a replica, as its container gets and numbers them.

use kapsl_engine_core::runtime::resources::GpuIdentity;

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
    /// The GPUs with the engine's `device_ids` among those of the machine.
    pub(crate) fn find(device_ids: &[usize], machine: &[GpuIdentity]) -> Result<Self, String> {
        let gpus = device_ids
            .iter()
            .map(|id| {
                machine.iter().find(|gpu| gpu.id == *id).ok_or_else(|| {
                    format!("nvidia-smi does not list CUDA device {id}, so it has no known UUID")
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bus_positions = if gpus.len() == 1 {
            vec![0]
        } else {
            let bus_ids = gpus
                .iter()
                .map(|gpu| {
                    gpu.pci_bus_id.as_deref().ok_or_else(|| {
                        format!(
                            "nvidia-smi does not name the PCI bus id of CUDA device {}",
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
            uuids: gpus.iter().map(|gpu| gpu.uuid.clone()).collect(),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn machine() -> Vec<GpuIdentity> {
        [(0, "c1"), (1, "02"), (2, "41")]
            .map(|(id, bus)| GpuIdentity {
                id,
                uuid: format!("GPU-{id}"),
                pci_bus_id: Some(format!("00000000:{bus}:00.0")),
            })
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
        machine[1].pci_bus_id = None;
        // One GPU needs no order.
        assert!(ContainerGpus::find(&[1], &machine).is_ok());
        let error = ContainerGpus::find(&[0, 1], &machine).unwrap_err();
        assert!(error.contains("PCI bus id of CUDA device 1"), "{error}");
    }
}
