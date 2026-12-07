//! Readiness and lease view of a shared-pool participant launched through the
//! managed server path.
//!
//! The runtime provisions the pool and the participant attaches to it. The
//! participant is usable only once its bindings are activated; before that it
//! has registered but serves nothing.

use crate::runtime::kv::control::{participant_matches_managed_base, ExternalKvCoordinator};

/// Registration, activation and live use of the one shared-pool participant
/// that a managed backend registered under its supervised base ID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ManagedSharedKvSnapshot {
    /// Changes whenever the participant registers again.
    pub(crate) participant_epoch: u64,
    /// Every binding is attached and activated.
    pub(crate) active: bool,
    /// Physically mapped bytes over every device. An elastic pool changes this
    /// when it resizes.
    pub(crate) mapped_bytes: u64,
    /// Bytes of mapped blocks that live leases hold.
    pub(crate) leased_bytes: u64,
    pub(crate) active_leases: u64,
}

impl ExternalKvCoordinator {
    /// Return the shared-pool participant derived from a supervised base ID.
    ///
    /// `None` is ordinary while the child starts. More than one live
    /// participant, or one that registered without a shared pool, fails
    /// closed: a backend launched against a runtime pool must not become
    /// routable on capacity the runtime never provisioned.
    pub(crate) fn managed_shared_kv_snapshot(
        &self,
        participant_base: &str,
    ) -> Result<Option<ManagedSharedKvSnapshot>, String> {
        let (pools, participant_epoch, active, active_leases) = {
            let state = self.state.lock();
            let mut matches = state.participants.iter().filter(|(participant_id, _)| {
                participant_matches_managed_base(participant_id, participant_base)
            });
            let Some((participant_id, participant)) = matches.next() else {
                return Ok(None);
            };
            if matches.next().is_some() {
                return Err(format!(
                    "multiple live KV participants match managed base '{participant_base}'"
                ));
            }
            let Some(pools) = participant.shared_pools.clone() else {
                return Err(format!(
                    "managed KV participant base '{participant_base}' registered without a shared pool where one was expected"
                ));
            };
            let active = participant
                .shared_activation
                .as_ref()
                .is_some_and(|activation| activation.active);
            let active_leases = state
                .leases
                .values()
                .filter(|lease| lease.participant_id == *participant_id)
                .count() as u64;
            (
                pools,
                participant.receipt.participant_epoch,
                active,
                active_leases,
            )
        };
        // Sampled after the participant lock is dropped, as the vLLM view is.
        let (mapped_bytes, leased_bytes) = pools.managed_device_snapshots(0, active).iter().fold(
            (0u64, 0u64),
            |(mapped, leased), device| {
                (
                    mapped.saturating_add(device.backing_bytes),
                    leased.saturating_add(device.logical_leased_bytes),
                )
            },
        );
        Ok(Some(ManagedSharedKvSnapshot {
            participant_epoch,
            active,
            mapped_bytes,
            leased_bytes,
            active_leases,
        }))
    }
}

#[cfg(test)]
mod tests {
    use crate::runtime::kv::control::ExternalKvCoordinator;
    use crate::runtime::memory::MemoryAuthority;
    use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
    use kapsl_kv_abi::{
        KvBackendCapabilities, KvCapacityGroup, KvCapacityModel, KvCoordinator as _,
        KvMemoryDomain, KvParticipantRegistration,
    };
    use std::sync::Arc;
    use std::time::Duration;

    fn coordinator() -> Arc<ExternalKvCoordinator> {
        let info = DeviceInfo {
            cpu_cores: 1,
            total_memory: 1024 * 1024,
            os_type: "test".to_string(),
            os_release: "test".to_string(),
            has_cuda: false,
            has_metal: false,
            has_rocm: false,
            has_directml: false,
            devices: vec![Device {
                id: 0,
                name: "test-cpu".to_string(),
                backend: DeviceBackend::Cpu,
                memory_mb: 0,
                compute_units: 1,
                pci_bus_id: None,
                partition_id: None,
                driver_version: None,
                cuda_version: None,
                compute_capability: None,
                utilization_gpu_pct: None,
                temperature_c: None,
                supports_fp16: false,
                supports_int8: true,
            }],
        };
        let memory = MemoryAuthority::new(&info).expect("test memory authority");
        ExternalKvCoordinator::new(memory, Duration::from_secs(30)).expect("coordinator")
    }

    fn opaque_registration(participant_id: &str) -> KvParticipantRegistration {
        KvParticipantRegistration {
            participant_id: participant_id.to_string(),
            backend: "sglang".to_string(),
            model_fingerprint: "sha256:test".to_string(),
            capabilities: KvBackendCapabilities::opaque_connected(),
            capacity_model: KvCapacityModel {
                groups: vec![KvCapacityGroup {
                    group_id: "sglang.kv.0".to_string(),
                    pool_id: "sglang.pool.0".to_string(),
                    allocation_granularity_tokens: 1,
                    bytes_per_allocation: 4096,
                    memory_domains: vec![KvMemoryDomain::Host],
                    max_allocations: Some(64),
                }],
            },
            adapter_profile: None,
            topology: None,
            provisioning_grant: None,
        }
    }

    #[test]
    fn snapshot_is_absent_until_a_participant_registers() {
        assert_eq!(
            coordinator()
                .managed_shared_kv_snapshot("kapsl-model-1-0")
                .unwrap(),
            None
        );
    }

    #[test]
    fn snapshot_refuses_a_participant_without_a_runtime_pool() {
        let coordinator = coordinator();
        coordinator
            .register(&opaque_registration("kapsl-model-1-0:scheduler"))
            .unwrap();
        let error = coordinator
            .managed_shared_kv_snapshot("kapsl-model-1-0")
            .unwrap_err();
        assert!(error.contains("without a shared pool"), "{error}");
    }
}
