//! Device ids on the connection to an adapter that numbers its devices
//! differently than the engine.
//!
//! An adapter in a container sees only its replica's GPUs, numbered from 0.
//! The engine charges memory to its own device ids, so every id is converted
//! where a message enters or leaves the connection: the devices an adapter is
//! bound to, the memory it is granted (also by a resize), the memory it
//! reports and the elastic memory it asks for.

use kapsl_engine_api::{MemoryDomain, MemoryReport};
use kapsl_managed_abi::{Command, Response};

/// How an adapter numbers the CUDA devices of its replica.
#[derive(Clone, Debug, Default)]
pub(crate) enum DeviceNumbers {
    /// As the engine does.
    #[default]
    Engine,
    /// From 0, in the order of these engine ids.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    FromZero(Vec<usize>),
}

impl DeviceNumbers {
    /// Write the adapter's numbers into a command of the engine.
    pub(super) fn to_adapter(&self, command: &mut Command) -> Result<(), String> {
        let Self::FromZero(devices) = self else {
            return Ok(());
        };
        let number = |id: usize| {
            devices
                .iter()
                .position(|device| *device == id)
                .ok_or_else(|| format!("CUDA device {id} is not one of the adapter's devices"))
        };
        match command {
            Command::Initialize { config } => {
                for device in &mut config.devices {
                    if device.kind == CUDA {
                        device.device_id = u32::try_from(number(device.device_id as usize)?)
                            .map_err(|error| error.to_string())?;
                    }
                }
                Ok(())
            }
            Command::Load { admission, .. }
            | Command::Infer { admission, .. }
            | Command::InferBatch { admission, .. }
            | Command::InferStream { admission, .. }
            | Command::ResizeMemory { admission } => renumber(&mut admission.limits, number),
            _ => Ok(()),
        }
    }

    /// Write the engine's ids into an answer of the adapter.
    pub(super) fn to_engine(&self, response: &mut Response) -> Result<(), String> {
        let Self::FromZero(devices) = self else {
            return Ok(());
        };
        let number = |number: usize| {
            devices.get(number).copied().ok_or_else(|| {
                format!(
                    "the adapter reported memory on CUDA device {number}, and it has {}",
                    devices.len()
                )
            })
        };
        match response {
            Response::Memory { report } => renumber(report, number),
            Response::MemoryDemand { allocations } => allocations
                .iter_mut()
                .try_for_each(|allocation| renumber_domain(&mut allocation.domain, &number)),
            _ => Ok(()),
        }
    }
}

const CUDA: &str = "cuda";

/// Replace the id of every CUDA device the report names.
fn renumber(
    report: &mut MemoryReport,
    number: impl Fn(usize) -> Result<usize, String>,
) -> Result<(), String> {
    report
        .allocations
        .iter_mut()
        .try_for_each(|allocation| renumber_domain(&mut allocation.domain, &number))
}

/// Replace the id of the CUDA device a memory domain names, if it names one.
fn renumber_domain(
    domain: &mut MemoryDomain,
    number: &impl Fn(usize) -> Result<usize, String>,
) -> Result<(), String> {
    match domain {
        MemoryDomain::Cuda { device_id } => *device_id = number(*device_id)?,
        MemoryDomain::HostPinned {
            provider,
            device_id: Some(device_id),
        }
        | MemoryDomain::HostMapped {
            provider,
            device_id: Some(device_id),
        }
        | MemoryDomain::Provider {
            provider,
            device_id: Some(device_id),
        } if provider.eq_ignore_ascii_case(CUDA) => *device_id = number(*device_id)?,
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_engine_api::MemoryAllocationClass;
    use kapsl_managed_abi::{Admission, DeviceAssignment, ElasticAllocation, Initialize};

    fn pinned(provider: &str, device_id: usize) -> MemoryDomain {
        MemoryDomain::HostPinned {
            provider: provider.to_string(),
            device_id: Some(device_id),
        }
    }

    fn report(domains: &[MemoryDomain]) -> MemoryReport {
        let mut report = MemoryReport::default();
        for (index, domain) in domains.iter().enumerate() {
            report.allocations.extend(
                MemoryReport::single(
                    format!("allocation-{index}"),
                    domain.clone(),
                    MemoryAllocationClass::PersistentWeights,
                    1,
                )
                .allocations,
            );
        }
        report
    }

    fn load(domains: &[MemoryDomain]) -> Command {
        Command::Load {
            model_path: "/model".to_string(),
            admission: Admission {
                grant_id: "grant".to_string(),
                request_ids: Vec::new(),
                limits: report(domains),
            },
        }
    }

    fn limits(command: Command) -> MemoryReport {
        match command {
            Command::Load { admission, .. } => admission.limits,
            other => panic!("{other:?}"),
        }
    }

    const ENGINE: [MemoryDomain; 3] = [
        MemoryDomain::Cuda { device_id: 3 },
        MemoryDomain::Host,
        MemoryDomain::Cuda { device_id: 1 },
    ];
    const ADAPTER: [MemoryDomain; 3] = [
        MemoryDomain::Cuda { device_id: 0 },
        MemoryDomain::Host,
        MemoryDomain::Cuda { device_id: 1 },
    ];

    #[test]
    fn grants_and_reports_name_the_same_devices_on_both_sides() {
        let numbers = DeviceNumbers::FromZero(vec![3, 1]);

        let mut command = load(&ENGINE);
        numbers.to_adapter(&mut command).unwrap();
        assert_eq!(limits(command), report(&ADAPTER));

        let mut response = Response::Memory {
            report: report(&ADAPTER),
        };
        numbers.to_engine(&mut response).unwrap();
        assert!(
            matches!(response, Response::Memory { report: engine } if engine == report(&ENGINE))
        );
    }

    #[test]
    fn elastic_memory_names_the_same_devices_on_both_sides() {
        let numbers = DeviceNumbers::FromZero(vec![3, 1]);

        let mut command = Command::ResizeMemory {
            admission: Admission {
                grant_id: "grant".to_string(),
                request_ids: Vec::new(),
                limits: report(&ENGINE),
            },
        };
        numbers.to_adapter(&mut command).unwrap();
        assert!(matches!(
            command,
            Command::ResizeMemory { admission } if admission.limits == report(&ADAPTER)
        ));

        let demand = |domain: &MemoryDomain| ElasticAllocation {
            allocation_id: "batch".to_string(),
            domain: domain.clone(),
            steps: vec![1, 2],
            held: 1,
            required: 1,
            wanted: 2,
        };
        let mut response = Response::MemoryDemand {
            allocations: ADAPTER.iter().map(demand).collect(),
        };
        numbers.to_engine(&mut response).unwrap();
        let Response::MemoryDemand { allocations } = response else {
            panic!("the response changed its kind");
        };
        let domains: Vec<MemoryDomain> = allocations.into_iter().map(|row| row.domain).collect();
        assert_eq!(domains, ENGINE.to_vec());
    }

    #[test]
    fn the_adapter_is_bound_to_devices_numbered_from_zero() {
        let mut command = Command::Initialize {
            config: Initialize {
                backend: "fake".to_string(),
                profile: "cu130".to_string(),
                pack_version: "1.0.0".to_string(),
                devices: [3, 1]
                    .map(|device_id| DeviceAssignment {
                        kind: "cuda".to_string(),
                        device_id,
                    })
                    .to_vec(),
                manifest: serde_json::json!({}),
                options: Default::default(),
                kv_connection: None,
                elastic_memory: false,
            },
        };
        DeviceNumbers::FromZero(vec![3, 1])
            .to_adapter(&mut command)
            .unwrap();
        let Command::Initialize { config } = command else {
            panic!("the command changed its kind");
        };
        let ids: Vec<u32> = config
            .devices
            .iter()
            .map(|device| device.device_id)
            .collect();
        assert_eq!(ids, [0, 1]);
    }

    #[test]
    fn pinned_memory_of_a_gpu_follows_the_gpu_and_other_providers_stay() {
        let mut response = Response::Memory {
            report: report(&[pinned("CUDA", 0), pinned("rocm", 0)]),
        };
        DeviceNumbers::FromZero(vec![5])
            .to_engine(&mut response)
            .unwrap();
        assert!(matches!(
            response,
            Response::Memory { report: engine }
                if engine == report(&[pinned("CUDA", 5), pinned("rocm", 0)])
        ));
    }

    #[test]
    fn a_device_the_adapter_does_not_have_is_an_error() {
        let numbers = DeviceNumbers::FromZero(vec![3, 1]);
        let mut command = load(&[MemoryDomain::Cuda { device_id: 0 }]);
        assert_eq!(
            numbers.to_adapter(&mut command).unwrap_err(),
            "CUDA device 0 is not one of the adapter's devices"
        );
        let mut response = Response::Memory {
            report: report(&[MemoryDomain::Cuda { device_id: 2 }]),
        };
        assert_eq!(
            numbers.to_engine(&mut response).unwrap_err(),
            "the adapter reported memory on CUDA device 2, and it has 2"
        );
    }

    #[test]
    fn an_adapter_outside_a_container_keeps_the_engines_ids() {
        let mut command = load(&ENGINE);
        DeviceNumbers::Engine.to_adapter(&mut command).unwrap();
        assert_eq!(limits(command), report(&ENGINE));
        let mut response = Response::Memory {
            report: report(&ENGINE),
        };
        DeviceNumbers::Engine.to_engine(&mut response).unwrap();
        assert!(
            matches!(response, Response::Memory { report: engine } if engine == report(&ENGINE))
        );
    }
}
