//! How NVIDIA's driver names the GPUs of this machine.

use super::gpu_sampler::{nvidia_smi_timeout, run_command_with_timeout};
use std::time::Duration;

/// The names of one GPU.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuIdentity {
    /// The NVML index, which is the engine's device id.
    pub id: usize,
    pub uuid: String,
    /// The PCI bus id, spelled so that ids sort in bus order.
    pub pci_bus_id: Option<String>,
}

/// Every GPU the driver lists. Empty when it cannot be asked. Blocks for as
/// long as `nvidia-smi` runs.
pub fn gpu_identities() -> Vec<GpuIdentity> {
    query_gpu_identities(nvidia_smi_timeout())
}

pub(super) fn query_gpu_identities(smi_timeout: Duration) -> Vec<GpuIdentity> {
    run_command_with_timeout(
        "nvidia-smi",
        &[
            "--query-gpu=index,uuid,pci.bus_id",
            "--format=csv,noheader,nounits",
        ],
        smi_timeout,
    )
    .map(|stdout| parse_gpu_identities(&stdout))
    .unwrap_or_default()
}

fn parse_gpu_identities(stdout: &str) -> Vec<GpuIdentity> {
    stdout
        .lines()
        .filter_map(|line| {
            let mut fields = line.split(',').map(str::trim);
            let id = fields.next()?.parse().ok()?;
            let uuid = fields.next().filter(|uuid| !uuid.is_empty())?.to_string();
            let pci_bus_id = fields
                .next()
                .and_then(kapsl_hal::cuda_ordinal::normalize_pci);
            Some(GpuIdentity {
                id,
                uuid,
                pci_bus_id,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(id: usize, uuid: &str, pci_bus_id: Option<&str>) -> GpuIdentity {
        GpuIdentity {
            id,
            uuid: uuid.to_string(),
            pci_bus_id: pci_bus_id.map(str::to_string),
        }
    }

    #[test]
    fn reads_the_rows_of_nvidia_smi() {
        let csv = "0, GPU-aaa, 00000000:C1:00.0\n1, GPU-bbb, 00000000:02:00.0\n";
        assert_eq!(
            parse_gpu_identities(csv),
            [
                gpu(0, "GPU-aaa", Some("00000000:c1:00.0")),
                gpu(1, "GPU-bbb", Some("00000000:02:00.0")),
            ]
        );
    }

    #[test]
    fn keeps_a_gpu_whose_bus_id_is_not_known_and_skips_what_names_none() {
        let csv = "0, GPU-aaa, [N/A]\n1, GPU-bbb\nNo devices were found\n2, , 00000000:02:00.0\n";
        assert_eq!(
            parse_gpu_identities(csv),
            [gpu(0, "GPU-aaa", None), gpu(1, "GPU-bbb", None)]
        );
    }
}
