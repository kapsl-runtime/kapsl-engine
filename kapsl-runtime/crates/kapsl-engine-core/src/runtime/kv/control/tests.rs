use crate::runtime::kv::control::{
    ExternalKvCoordinator, ProvisionalKvCandidate, ProvisionalKvGrantRequest,
    ProvisionedSharedPools, SharedPoolBacking, SharedPoolProvisioner,
};
use crate::runtime::memory::{MemoryAllocationClass, MemoryAuthority, MemoryLease, MemoryOwner};
use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
use kapsl_kv_abi::{
    KvAdapterProfile, KvAttachmentView, KvBackendCapabilities, KvCacheGeometry, KvCacheGroup,
    KvCachePolicy, KvCapacityGroup, KvCapacityModel, KvContractError, KvElasticPoolDescriptor,
    KvElementType, KvFeature, KvGroupReservation, KvLayerId, KvMemoryDomain,
    KvParticipantRegistration, KvPoolResizeOperation, KvProvisioningGrant, KvRegistrationReceipt,
    KvReserveRequest, KvResizeAckRequest, KvResizeActor, KvResizePollRequest, KvSequenceKey,
    KvShard, KvSharedPoolAllocationMode, KvSharedPoolAttachment, KvSharedPoolDescriptor,
    KvTensorLayout, KvTopology, KvTransport, KvVmmSegmentDescriptor, KAPSL_KV_ABI_VERSION,
};
use parking_lot::Mutex;
use std::collections::BTreeSet;
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

mod backing_failures;
#[cfg(unix)]
mod client;
mod draining_shrink;
mod lifecycle;
mod live_resize;
mod managed_participants;
#[cfg(unix)]
mod participant;
mod provisional_grants;
mod provisional_launcher;
mod provisioning;
mod shared_pool;
#[cfg(unix)]
mod unix_server;
mod unmet_demand;

#[derive(Default)]
struct TestSharedBacking {
    zeroed_blocks: AtomicU64,
}

impl SharedPoolBacking for TestSharedBacking {
    fn zero_blocks(
        &self,
        _binding: &KvSharedPoolDescriptor,
        block_indices: &[u64],
    ) -> Result<(), KvContractError> {
        self.zeroed_blocks
            .fetch_add(block_indices.len() as u64, Ordering::Relaxed);
        Ok(())
    }
}

#[derive(Default)]
struct TestElasticBacking {
    mapped_blocks: AtomicU64,
    released_to_blocks: AtomicU64,
    release_attempts: AtomicU64,
    fail_grow: AtomicBool,
    fail_release: AtomicBool,
    fail_tail_release: AtomicBool,
    segments: Mutex<Vec<KvVmmSegmentDescriptor>>,
}

impl SharedPoolBacking for TestElasticBacking {
    fn zero_blocks(
        &self,
        _binding: &KvSharedPoolDescriptor,
        _block_indices: &[u64],
    ) -> Result<(), KvContractError> {
        Ok(())
    }

    fn release_after_fence(&self) -> Result<(), KvContractError> {
        self.release_attempts.fetch_add(1, Ordering::AcqRel);
        if self.fail_release.load(Ordering::Acquire) {
            return Err(KvContractError::Internal {
                message: "injected backing release failure".to_string(),
            });
        }
        self.mapped_blocks.store(0, Ordering::Release);
        self.segments.lock().clear();
        Ok(())
    }

    fn grow_binding(
        &self,
        binding: &KvSharedPoolDescriptor,
        target_block_count: u64,
        resize_generation: u64,
    ) -> Result<Vec<KvVmmSegmentDescriptor>, KvContractError> {
        if self.fail_grow.load(Ordering::Acquire) {
            return Err(KvContractError::Internal {
                message: "injected backing growth failure".to_string(),
            });
        }
        let current = self.mapped_blocks.load(Ordering::Acquire);
        if target_block_count <= current {
            return Err(KvContractError::invalid_request(
                "test elastic backing cannot grow backwards",
            ));
        }
        let segment = KvVmmSegmentDescriptor {
            segment_id: format!("test-grow-{resize_generation}"),
            offset_bytes: current * binding.bytes_per_block,
            length_bytes: (target_block_count - current) * binding.bytes_per_block,
            handle_index: 0,
            stripe: 0,
        };
        self.segments.lock().push(segment.clone());
        self.mapped_blocks
            .store(target_block_count, Ordering::Release);
        Ok(vec![segment])
    }

    fn shrink_target_boundary(
        &self,
        binding: &KvSharedPoolDescriptor,
        requested_block_count: u64,
    ) -> Result<u64, KvContractError> {
        self.segments
            .lock()
            .iter()
            .map(|segment| segment.offset_bytes / binding.bytes_per_block)
            .filter(|boundary| *boundary <= requested_block_count)
            .max()
            .ok_or_else(|| KvContractError::Internal {
                message: "test elastic backing has no shrink boundary".to_string(),
            })
    }

    fn shrink_segments(
        &self,
        binding: &KvSharedPoolDescriptor,
        target_block_count: u64,
    ) -> Result<Vec<KvVmmSegmentDescriptor>, KvContractError> {
        let target_bytes = target_block_count * binding.bytes_per_block;
        let segments = self
            .segments
            .lock()
            .iter()
            .filter(|segment| segment.offset_bytes >= target_bytes)
            .cloned()
            .collect::<Vec<_>>();
        if segments.is_empty() {
            return Err(KvContractError::invalid_request(
                "test shrink is not on a physical segment boundary",
            ));
        }
        Ok(segments)
    }

    fn release_binding_tail(
        &self,
        binding: &KvSharedPoolDescriptor,
        target_block_count: u64,
    ) -> Result<(), KvContractError> {
        if self.fail_tail_release.load(Ordering::Acquire) {
            return Err(KvContractError::Internal {
                message: "injected backing tail-release failure".to_string(),
            });
        }
        let target_bytes = target_block_count * binding.bytes_per_block;
        self.segments
            .lock()
            .retain(|segment| segment.offset_bytes < target_bytes);
        self.mapped_blocks
            .store(target_block_count, Ordering::Release);
        self.released_to_blocks
            .store(target_block_count, Ordering::Release);
        Ok(())
    }

    #[cfg(unix)]
    fn export_vmm_segments(
        &self,
        segments: &[KvVmmSegmentDescriptor],
    ) -> Result<Vec<OwnedFd>, KvContractError> {
        segments
            .iter()
            .map(|_| {
                std::fs::File::open("/dev/null")
                    .map(OwnedFd::from)
                    .map_err(|error| KvContractError::Internal {
                        message: format!("open test VMM descriptor: {error}"),
                    })
            })
            .collect()
    }
}

struct TestElasticProvisioner {
    backing: Arc<TestElasticBacking>,
    initial_block_count: u64,
}

impl SharedPoolProvisioner for TestElasticProvisioner {
    fn provision(
        &self,
        registration: &KvParticipantRegistration,
        _owner: MemoryOwner,
        participant_epoch: u64,
        precharged: Option<MemoryLease>,
        minimum_block_count: Option<u64>,
        _stripe_count: Option<u32>,
    ) -> Result<ProvisionedSharedPools, KvContractError> {
        let group = registration
            .capacity_model
            .groups
            .first()
            .expect("test elastic registration group");
        let minimum = minimum_block_count.ok_or_else(|| {
            KvContractError::invalid_capabilities("test elastic minimum is missing")
        })?;
        let maximum = group.max_allocations.expect("test elastic block cap");
        if minimum > self.initial_block_count || self.initial_block_count > maximum {
            return Err(KvContractError::invalid_capabilities(
                "test elastic block capacities are unordered",
            ));
        }
        let stride = group.bytes_per_allocation;
        let mut segments = vec![KvVmmSegmentDescriptor {
            segment_id: "test-minimum".to_string(),
            offset_bytes: 0,
            length_bytes: minimum * stride,
            handle_index: 0,
            stripe: 0,
        }];
        if self.initial_block_count > minimum {
            segments.push(KvVmmSegmentDescriptor {
                segment_id: "test-initial-headroom".to_string(),
                offset_bytes: minimum * stride,
                length_bytes: (self.initial_block_count - minimum) * stride,
                handle_index: 1,
                stripe: 0,
            });
        }
        *self.backing.segments.lock() = segments.clone();
        self.backing
            .mapped_blocks
            .store(self.initial_block_count, Ordering::Release);
        Ok(ProvisionedSharedPools {
            descriptors: vec![KvSharedPoolDescriptor {
                binding_id: format!("test-vmm-{participant_epoch}"),
                capacity_pool_id: group.pool_id.clone(),
                generation: participant_epoch,
                group_ids: vec![group.group_id.clone()],
                memory_domain: group.memory_domains[0].clone(),
                block_count: maximum,
                bytes_per_block: stride,
                allocation_mode: KvSharedPoolAllocationMode::ParticipantManaged,
                transport: KvTransport::CudaVmm,
                descriptor: "scm_rights:test-vmm-v1".to_string(),
                elastic: Some(KvElasticPoolDescriptor {
                    minimum_block_count: minimum,
                    mapped_block_count: self.initial_block_count,
                    maximum_block_count: maximum,
                    allocation_granularity_bytes: stride * 2,
                    resize_alignment_blocks: 2,
                    stripe_count: None,
                    segments,
                }),
            }],
            backing: self.backing.clone(),
            memory_lease: precharged,
        })
    }
}

struct TestSharedProvisioner {
    backing: Arc<TestSharedBacking>,
}

impl SharedPoolProvisioner for TestSharedProvisioner {
    fn provision(
        &self,
        registration: &KvParticipantRegistration,
        _owner: MemoryOwner,
        participant_epoch: u64,
        precharged: Option<MemoryLease>,
        _minimum_block_count: Option<u64>,
        _stripe_count: Option<u32>,
    ) -> Result<ProvisionedSharedPools, KvContractError> {
        let group = registration
            .capacity_model
            .groups
            .first()
            .expect("test shared registration group");
        Ok(ProvisionedSharedPools {
            descriptors: vec![KvSharedPoolDescriptor {
                binding_id: format!("test-binding-{participant_epoch}"),
                capacity_pool_id: group.pool_id.clone(),
                generation: participant_epoch,
                group_ids: vec![group.group_id.clone()],
                memory_domain: group.memory_domains[0].clone(),
                block_count: group.max_allocations.expect("test block cap"),
                bytes_per_block: group.bytes_per_allocation,
                allocation_mode: if registration
                    .capabilities
                    .features
                    .contains(&kapsl_kv_abi::KvFeature::ParticipantBlockSelection)
                {
                    KvSharedPoolAllocationMode::ParticipantManaged
                } else {
                    KvSharedPoolAllocationMode::RuntimeLeased
                },
                transport: KvTransport::Custom {
                    name: "test_direct".to_string(),
                },
                descriptor: "test-shared-backing".to_string(),
                elastic: None,
            }],
            backing: self.backing.clone(),
            memory_lease: precharged,
        })
    }
}

/// Holds `provision` open until the test lets it finish, standing in for
/// a device that takes seconds to allocate and clear a pool.
struct GatedProvisioner {
    inner: TestSharedProvisioner,
    entered: Mutex<std::sync::mpsc::Sender<()>>,
    proceed: Mutex<std::sync::mpsc::Receiver<()>>,
    calls: std::sync::atomic::AtomicUsize,
    fail_next: AtomicBool,
}

impl SharedPoolProvisioner for GatedProvisioner {
    fn provision(
        &self,
        registration: &KvParticipantRegistration,
        owner: MemoryOwner,
        participant_epoch: u64,
        precharged: Option<MemoryLease>,
        minimum_block_count: Option<u64>,
        stripe_count: Option<u32>,
    ) -> Result<ProvisionedSharedPools, KvContractError> {
        self.calls.fetch_add(1, Ordering::AcqRel);
        self.entered
            .lock()
            .send(())
            .expect("test observes provisioning");
        self.proceed
            .lock()
            .recv()
            .expect("test releases provisioning");
        if self.fail_next.swap(false, Ordering::AcqRel) {
            return Err(KvContractError::Internal {
                message: "injected provisioning failure".to_string(),
            });
        }
        self.inner.provision(
            registration,
            owner,
            participant_epoch,
            precharged,
            minimum_block_count,
            stripe_count,
        )
    }
}

type GatedCoordinator = (
    Arc<ExternalKvCoordinator>,
    Arc<GatedProvisioner>,
    std::sync::mpsc::Receiver<()>,
    std::sync::mpsc::Sender<()>,
);

fn gated_coordinator() -> GatedCoordinator {
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (proceed_tx, proceed_rx) = std::sync::mpsc::channel();
    let provisioner = Arc::new(GatedProvisioner {
        inner: TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        },
        entered: Mutex::new(entered_tx),
        proceed: Mutex::new(proceed_rx),
        calls: std::sync::atomic::AtomicUsize::new(0),
        fail_next: AtomicBool::new(false),
    });
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(provisioner.clone()),
        allowed_test_profiles(),
    )
    .unwrap();
    (coordinator, provisioner, entered_rx, proceed_tx)
}

fn test_memory() -> Arc<MemoryAuthority> {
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
    MemoryAuthority::new(&info).expect("test memory authority")
}

fn registration() -> KvParticipantRegistration {
    KvParticipantRegistration {
        participant_id: "vllm:test:scheduler".to_string(),
        backend: "vllm".to_string(),
        model_fingerprint: "sha256:test".to_string(),
        capabilities: KvBackendCapabilities::opaque_connected(),
        capacity_model: KvCapacityModel {
            groups: vec![KvCapacityGroup {
                group_id: "vllm.group.0".to_string(),
                pool_id: "vllm.pool.0".to_string(),
                allocation_granularity_tokens: 16,
                bytes_per_allocation: 4096,
                memory_domains: vec![KvMemoryDomain::Host],
                max_allocations: Some(1024),
            }],
        },
        adapter_profile: None,
        topology: None,
        provisioning_grant: None,
    }
}

fn shared_registration() -> KvParticipantRegistration {
    let mut capabilities = KvBackendCapabilities::in_process_shared_pool();
    capabilities.transports.clear();
    capabilities.transports.insert(KvTransport::Custom {
        name: "test_direct".to_string(),
    });
    capabilities
        .features
        .insert(KvFeature::ExternalPoolAttachment);
    KvParticipantRegistration {
        participant_id: "vllm:test:scheduler".to_string(),
        backend: "vllm".to_string(),
        model_fingerprint: "sha256:test".to_string(),
        capabilities,
        capacity_model: KvCapacityModel {
            groups: vec![KvCapacityGroup {
                group_id: "vllm.group.0".to_string(),
                pool_id: "vllm.pool.0".to_string(),
                allocation_granularity_tokens: 16,
                bytes_per_allocation: 4096,
                memory_domains: vec![KvMemoryDomain::Host],
                max_allocations: Some(4),
            }],
        },
        adapter_profile: Some(KvAdapterProfile {
            adapter_id: "kapsl-test-adapter".to_string(),
            adapter_version: "1.0.0".to_string(),
            backend_version: "test-backend-1".to_string(),
            profile_id: "test-direct-v1".to_string(),
        }),
        topology: Some(KvTopology {
            abi_version: KAPSL_KV_ABI_VERSION,
            model_fingerprint: "sha256:test".to_string(),
            shard: KvShard::default(),
            cache_groups: vec![KvCacheGroup {
                group_id: "vllm.group.0".to_string(),
                layers: vec![KvLayerId::indexed(0)],
                geometry: KvCacheGeometry::PagedAttention {
                    block_size_tokens: 16,
                    kv_heads: 1,
                    key_head_dim: 128,
                    value_head_dim: 128,
                    element_type: KvElementType::F16,
                    layout: KvTensorLayout::BlockKvHeadTokenDim,
                },
                policy: KvCachePolicy::FullAttention,
            }],
        }),
        provisioning_grant: None,
    }
}

fn reservation(ttl_ms: Option<u64>) -> KvReserveRequest {
    KvReserveRequest {
        sequence: KvSequenceKey {
            request_id: "request-1".to_string(),
            sequence_id: "request-1".to_string(),
        },
        groups: vec![KvGroupReservation {
            group_id: "vllm.group.0".to_string(),
            token_capacity: 32,
            minimum_blocks: None,
        }],
        prefix: None,
        priority: 0,
        ttl_ms,
    }
}

fn shared_attachment(receipt: &KvRegistrationReceipt) -> KvSharedPoolAttachment {
    let binding = receipt.shared_pools.first().expect("test shared binding");
    KvSharedPoolAttachment {
        participant_epoch: receipt.participant_epoch,
        binding_id: binding.binding_id.clone(),
        shard: KvShard::default(),
        profile: KvAdapterProfile {
            adapter_id: "kapsl-test-adapter".to_string(),
            adapter_version: "1.0.0".to_string(),
            backend_version: "test-backend-1".to_string(),
            profile_id: "test-direct-v1".to_string(),
        },
        imported_bytes: binding.block_count * binding.bytes_per_block,
        mapped_bytes: binding
            .elastic
            .as_ref()
            .map(|elastic| elastic.mapped_block_count * binding.bytes_per_block),
        views: vec![KvAttachmentView {
            group_id: "vllm.group.0".to_string(),
            layer: KvLayerId::indexed(0),
            offset_bytes: 0,
            length_bytes: binding.block_count * binding.bytes_per_block,
            stripe: 0,
        }],
    }
}

fn allowed_test_profiles() -> BTreeSet<KvAdapterProfile> {
    BTreeSet::from([KvAdapterProfile {
        adapter_id: "kapsl-test-adapter".to_string(),
        adapter_version: "1.0.0".to_string(),
        backend_version: "test-backend-1".to_string(),
        profile_id: "test-direct-v1".to_string(),
    }])
}

fn provisional_request(candidates: Vec<ProvisionalKvCandidate>) -> ProvisionalKvGrantRequest {
    ProvisionalKvGrantRequest {
        participant_base: "vllm".to_string(),
        backend: "vllm".to_string(),
        model_fingerprint: "sha256:test".to_string(),
        geometry_digest: format!("sha256:{}", "ab".repeat(32)),
        adapter_profile: allowed_test_profiles()
            .into_iter()
            .next()
            .expect("test profile"),
        capacity_pool_id: "vllm.pool.0".to_string(),
        group_ids: BTreeSet::from(["vllm.group.0".to_string()]),
        memory_domains: BTreeSet::from([KvMemoryDomain::Host]),
        candidates,
        maximum_block_count: None,
        stripe_count: None,
        ttl: Duration::from_secs(30),
    }
}

fn registration_with_grant(proof: KvProvisioningGrant) -> KvParticipantRegistration {
    let mut registration = shared_registration();
    registration.participant_id = "vllm:engine-1".to_string();
    registration.provisioning_grant = Some(proof);
    registration
        .capabilities
        .features
        .insert(KvFeature::ProvisioningGrant);
    registration
}

fn elastic_registration_with_grant(proof: KvProvisioningGrant) -> KvParticipantRegistration {
    let mut registration = registration_with_grant(proof);
    registration.capabilities = KvBackendCapabilities::cuda_vmm_shared_pool();
    registration
        .capabilities
        .features
        .insert(KvFeature::ParticipantBlockSelection);
    registration
        .capabilities
        .features
        .insert(KvFeature::ProvisioningGrant);
    registration.capacity_model.groups[0].max_allocations = Some(8);
    registration
}

fn elastic_coordinator() -> (
    Arc<MemoryAuthority>,
    Arc<ExternalKvCoordinator>,
    Arc<TestElasticBacking>,
    KvParticipantRegistration,
    KvRegistrationReceipt,
) {
    use kapsl_kv_abi::KvCoordinator as _;

    let memory = test_memory();
    let backing = Arc::new(TestElasticBacking::default());
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        memory.clone(),
        Duration::from_secs(30),
        Some(Arc::new(TestElasticProvisioner {
            backing: backing.clone(),
            initial_block_count: 4,
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let mut request = provisional_request(vec![
        ProvisionalKvCandidate {
            block_count: 4,
            bytes_per_block: 4096,
            effective_target_concurrency: 2,
        },
        ProvisionalKvCandidate {
            block_count: 2,
            bytes_per_block: 4096,
            effective_target_concurrency: 1,
        },
    ]);
    request.maximum_block_count = Some(8);
    let grant = coordinator.reserve_provisional_kv_grant(&request).unwrap();
    let registration = elastic_registration_with_grant(grant.proof);
    let receipt = coordinator.register(&registration).unwrap();
    let attachment = shared_attachment(&receipt);
    coordinator
        .attach(&registration.participant_id, &attachment)
        .unwrap();
    coordinator
        .activate(&registration.participant_id, receipt.participant_epoch)
        .unwrap();
    (memory, coordinator, backing, registration, receipt)
}

fn resize_poll(
    receipt: &KvRegistrationReceipt,
    actor: KvResizeActor,
    applied_generation: u64,
) -> KvResizePollRequest {
    KvResizePollRequest {
        participant_epoch: receipt.participant_epoch,
        actor,
        applied_generation,
    }
}

fn resize_ack(operation: &KvPoolResizeOperation, actor: KvResizeActor) -> KvResizeAckRequest {
    KvResizeAckRequest {
        participant_epoch: operation.participant_epoch,
        actor,
        binding_id: operation.binding_id.clone(),
        resize_generation: operation.resize_generation,
        stage: operation.stage,
        applied_block_count: operation.target_block_count,
    }
}

fn kv_snapshot_bytes(memory: &MemoryAuthority) -> (usize, usize) {
    memory
        .snapshot()
        .rows
        .iter()
        .filter(|row| row.class == MemoryAllocationClass::KvCache)
        .fold((0, 0), |current, row| {
            (
                current.0 + row.reserved_bytes,
                current.1 + row.committed_bytes,
            )
        })
}

/// Reserve distinct sequences until the pool turns one away.
fn fill_until_exhausted(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
) -> (usize, KvReserveRequest) {
    use kapsl_kv_abi::KvCoordinator as _;

    for filled in 0..64 {
        let mut request = reservation(None);
        request.sequence.request_id = format!("request-{filled}");
        request.sequence.sequence_id = format!("request-{filled}");
        match coordinator.reserve(participant_id, &request) {
            Ok(_) => {}
            Err(KvContractError::CapacityExhausted { .. }) => return (filled, request),
            Err(error) => panic!("unexpected reservation error: {error}"),
        }
    }
    panic!("the pool never filled");
}

fn activate_shared(coordinator: &ExternalKvCoordinator, receipt: &KvRegistrationReceipt) {
    use kapsl_kv_abi::KvCoordinator as _;

    coordinator
        .attach("vllm:test:scheduler", &shared_attachment(receipt))
        .unwrap();
    coordinator
        .activate("vllm:test:scheduler", receipt.participant_epoch)
        .unwrap();
}
