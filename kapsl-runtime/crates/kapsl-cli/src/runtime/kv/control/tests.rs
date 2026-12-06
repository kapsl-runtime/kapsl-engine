#[cfg(unix)]
use crate::runtime::kv::control::KvControlServer;
use crate::runtime::kv::control::{
    densify_worker_resize_handle_indices, parse_shared_pool_profiles,
    validate_provisional_grant_request, ExternalKvCoordinator, ManagedVllmKvResizeSnapshot,
    PoolBlockUsage, ProvisionalKvCandidate, ProvisionalKvGrantRequest, ProvisionedSharedPools,
    SharedPoolBacking, SharedPoolProvisioner, SharedPoolSet, UNMET_KV_DEMAND_TTL,
};
use crate::runtime::managed::ManagedVllmKvReadinessFence;
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryAuthority, MemoryClaim, MemoryDomain, MemoryLease, MemoryOwner,
    MemoryPlan,
};
use kapsl_kv_abi::{
    KvAdapterProfile, KvBlockHandle, KvCommitRequest, KvContractError, KvFeature,
    KvParticipantRegistration, KvPoolResizeOperation, KvProvisioningGrant, KvRegistrationReceipt,
    KvReleaseCompletion, KvReserveRequest, KvSharedPoolAllocationMode, KvSharedPoolAttachment,
    KvSharedPoolDescriptor, KvSharedPoolDetachRequest, KvVmmSegmentDescriptor,
    KAPSL_KV_ABI_VERSION, KV_MAX_POOL_STRIPES,
};
#[cfg(unix)]
use kapsl_kv_abi::{KvControlRequestEnvelope, KvControlResponse, KvControlResponseEnvelope};
use parking_lot::Mutex;
use std::collections::BTreeSet;
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
use kapsl_kv_abi::{
    KvAttachmentView, KvBackendCapabilities, KvCacheGeometry, KvCacheGroup, KvCachePolicy,
    KvCapacityGroup, KvCapacityModel, KvControlRequest, KvElasticPoolDescriptor, KvElementType,
    KvGroupReservation, KvLayerId, KvMemoryDomain, KvPoolResizeStage, KvResizeAckRequest,
    KvResizeActor, KvResizePollRequest, KvSequenceKey, KvShard, KvTensorLayout, KvTopology,
    KvTransport,
};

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

#[test]
fn worker_resize_response_renumbers_rank_local_handles_densely() {
    let operation = |binding_id: &str, handle_index: u32| KvPoolResizeOperation {
        participant_epoch: 1,
        resize_generation: 2,
        binding_id: binding_id.to_string(),
        stage: KvPoolResizeStage::MapWorkers,
        from_block_count: 4,
        target_block_count: 8,
        bytes_per_block: 4096,
        allocation_granularity_bytes: 8192,
        stripe_count: None,
        segments: vec![KvVmmSegmentDescriptor {
            segment_id: format!("{binding_id}-grow"),
            offset_bytes: 4 * 4096,
            length_bytes: 4 * 4096,
            handle_index,
            stripe: 0,
        }],
    };
    let mut operations = vec![operation("rank-1", 7), operation("rank-3", 19)];

    densify_worker_resize_handle_indices(&mut operations).unwrap();

    assert_eq!(operations[0].segments[0].handle_index, 0);
    assert_eq!(operations[1].segments[0].handle_index, 1);
    operations
        .iter()
        .for_each(|operation| operation.validate().unwrap());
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

#[test]
fn provisional_grant_transfers_without_release_reacquire_or_double_charge() {
    use kapsl_kv_abi::KvCoordinator as _;

    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        memory.clone(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let grant = coordinator
        .reserve_provisional_kv_grant(&provisional_request(vec![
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
        ]))
        .unwrap();
    assert_eq!(grant.selected_candidate_index, 0);
    assert_eq!(grant.selected_candidate.block_count, 4);
    assert_eq!(coordinator.provisional_grant_count(), 1);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 0));

    let registration = registration_with_grant(grant.proof.clone());
    let receipt = coordinator.register(&registration).unwrap();
    assert_eq!(receipt.shared_pools[0].block_count, 4);
    assert_eq!(coordinator.provisional_grant_count(), 0);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));

    // Repeated scheduler/worker registration is idempotent and does not
    // consume or create another authority charge.
    assert_eq!(coordinator.register(&registration).unwrap(), receipt);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));

    let mut replay = registration;
    replay.participant_id = "vllm:engine-2".to_string();
    assert!(matches!(
        coordinator.register(&replay),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
}

#[test]
fn live_resize_orders_grow_and_shrink_and_releases_to_certified_minimum() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (memory, coordinator, backing, registration, receipt) = elastic_coordinator();
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
    let initial = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .expect("elastic snapshot");
    assert_eq!(initial.minimum_block_count, 2);
    assert_eq!(initial.current_block_count, 4);
    assert_eq!(initial.maximum_block_count, 8);
    #[cfg(unix)]
    {
        let handles = coordinator
            .response_vmm_handles(
                &KvControlRequest::Register {
                    registration: registration.clone(),
                },
                &KvControlResponse::Registered {
                    receipt: receipt.clone(),
                },
            )
            .unwrap();
        assert_eq!(handles.len(), 2);
    }

    let grow_generation = coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .unwrap();
    let worker = KvResizeActor::Worker {
        shard: KvShard::default(),
    };
    let worker_grow = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, worker, 0),
        )
        .unwrap();
    assert!(worker_grow.pending);
    assert_eq!(worker_grow.operations.len(), 1);
    let worker_grow = &worker_grow.operations[0];
    assert_eq!(worker_grow.stage, KvPoolResizeStage::MapWorkers);
    assert_eq!(worker_grow.target_block_count, 8);
    assert_eq!(worker_grow.resize_generation, grow_generation);
    #[cfg(unix)]
    {
        let handles = coordinator
            .response_vmm_handles(
                &KvControlRequest::ResizePoll {
                    participant_id: registration.participant_id.clone(),
                    request: resize_poll(&receipt, worker, 0),
                },
                &KvControlResponse::Resize {
                    pending: true,
                    operations: vec![worker_grow.clone()],
                },
            )
            .unwrap();
        assert_eq!(handles.len(), 1);
    }

    // Neither the wrong actor nor an inexact applied count may advance the
    // transaction after physical pages have been mapped.
    assert!(coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(worker_grow, KvResizeActor::Scheduler),
        )
        .is_err());
    let mut wrong_count = resize_ack(worker_grow, worker);
    wrong_count.applied_block_count -= 1;
    assert!(coordinator
        .ack_resize(&registration.participant_id, &wrong_count)
        .is_err());
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(worker_grow, worker),
        )
        .unwrap();

    let scheduler_grow = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, KvResizeActor::Scheduler, 0),
        )
        .unwrap();
    assert_eq!(scheduler_grow.operations.len(), 1);
    assert_eq!(
        scheduler_grow.operations[0].stage,
        KvPoolResizeStage::ActivateScheduler
    );
    assert!(scheduler_grow.operations[0].segments.is_empty());
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(&scheduler_grow.operations[0], KvResizeActor::Scheduler),
        )
        .unwrap();
    assert_eq!(kv_snapshot_bytes(&memory), (8 * 4096, 8 * 4096));
    assert_eq!(
        coordinator
            .managed_vllm_resize_snapshot("vllm")
            .unwrap()
            .unwrap()
            .current_block_count,
        8
    );

    // Six blocks is VMM-aligned but lies inside the single 4->8 growth
    // allocation. The coordinator resolves it to the preceding committed
    // boundary before asking the scheduler to retire blocks.
    let shrink_generation = coordinator
        .request_managed_vllm_resize("vllm", 6, false)
        .unwrap();
    let pending = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert_eq!(pending.pending_target_block_count, Some(4));
    let scheduler_shrink = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, KvResizeActor::Scheduler, grow_generation),
        )
        .unwrap();
    assert_eq!(scheduler_shrink.operations.len(), 1);
    assert_eq!(
        scheduler_shrink.operations[0].stage,
        KvPoolResizeStage::RetireScheduler
    );
    assert_eq!(scheduler_shrink.operations[0].target_block_count, 4);
    assert_eq!(
        scheduler_shrink.operations[0].resize_generation,
        shrink_generation
    );
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(&scheduler_shrink.operations[0], KvResizeActor::Scheduler),
        )
        .unwrap();
    let worker_shrink = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, worker, grow_generation),
        )
        .unwrap();
    assert_eq!(worker_shrink.operations.len(), 1);
    assert_eq!(
        worker_shrink.operations[0].stage,
        KvPoolResizeStage::UnmapWorkers
    );
    assert_eq!(
        worker_shrink.operations[0].segments[0].offset_bytes,
        4 * 4096
    );
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(&worker_shrink.operations[0], worker),
        )
        .unwrap();
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
    assert_eq!(backing.released_to_blocks.load(Ordering::Acquire), 4);

    let minimum_generation = coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .unwrap();
    let scheduler_minimum = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, KvResizeActor::Scheduler, shrink_generation),
        )
        .unwrap();
    assert_eq!(
        scheduler_minimum.operations[0].resize_generation,
        minimum_generation
    );
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(&scheduler_minimum.operations[0], KvResizeActor::Scheduler),
        )
        .unwrap();
    let worker_minimum = coordinator
        .poll_resize(
            &registration.participant_id,
            &resize_poll(&receipt, worker, shrink_generation),
        )
        .unwrap();
    coordinator
        .ack_resize(
            &registration.participant_id,
            &resize_ack(&worker_minimum.operations[0], worker),
        )
        .unwrap();

    let final_snapshot = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert_eq!(final_snapshot.current_block_count, 2);
    assert_eq!(final_snapshot.minimum_block_count, 2);
    assert_eq!(backing.released_to_blocks.load(Ordering::Acquire), 2);
    assert_eq!(kv_snapshot_bytes(&memory), (2 * 4096, 2 * 4096));
}

#[test]
fn live_resize_shrink_waits_for_a_moment_without_leases() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (_memory, coordinator, backing, registration, _receipt) = elastic_coordinator();
    let lease = coordinator
        .reserve(&registration.participant_id, &reservation(None))
        .unwrap();

    // vLLM chose the blocks for this sequence itself and may have taken
    // them from the tail, so the coordinator cannot retire it yet. The
    // refusal is an ordinary deferral: nothing is fenced or released.
    let error = coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .expect_err("a shrink under a running sequence must be deferred");
    assert!(error.contains("resize was not admitted"), "{error}");
    assert!(error.contains("1 active sequence lease"), "{error}");
    let deferred = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert_eq!(deferred.pending_generation, None);
    assert_eq!(deferred.failure, None);
    assert_eq!(deferred.current_block_count, 4);
    assert!(coordinator.managed_participant_is_active("vllm").unwrap());
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    assert_eq!(backing.released_to_blocks.load(Ordering::Acquire), 0);

    coordinator
        .release(&registration.participant_id, &lease.lease_id, None)
        .unwrap();
    coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .unwrap();
    let admitted = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert_eq!(admitted.pending_target_block_count, Some(2));
}

#[test]
fn live_resize_growth_is_admitted_while_sequences_run() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (_memory, coordinator, _backing, registration, _receipt) = elastic_coordinator();
    coordinator
        .reserve(&registration.participant_id, &reservation(None))
        .unwrap();

    // Growth only adds blocks behind the mapped tail.
    coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .unwrap();
}

const ELASTIC_POOL: &str = "vllm.pool.0";

/// Reserve a two-block sequence. A fresh four-block pool hands out its
/// lowest indices first, so the first sequence holds blocks 0 and 1 and
/// the second holds the tail, 2 and 3.
fn reserve_sequence(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
    name: &str,
) -> Result<String, KvContractError> {
    use kapsl_kv_abi::KvCoordinator as _;

    let mut request = reservation(None);
    request.sequence.request_id = name.to_string();
    request.sequence.sequence_id = name.to_string();
    coordinator
        .reserve(participant_id, &request)
        .map(|lease| lease.lease_id)
}

fn release_sequence(coordinator: &ExternalKvCoordinator, participant_id: &str, lease_id: &str) {
    use kapsl_kv_abi::KvCoordinator as _;

    coordinator.release(participant_id, lease_id, None).unwrap();
}

/// A four-block elastic pool whose tail, blocks 2 and 3, is held by a
/// running sequence while blocks 0 and 1 are free.
fn elastic_coordinator_with_busy_tail() -> (
    Arc<MemoryAuthority>,
    Arc<ExternalKvCoordinator>,
    Arc<TestElasticBacking>,
    KvParticipantRegistration,
    KvRegistrationReceipt,
    String,
) {
    let (memory, coordinator, backing, registration, receipt) = elastic_coordinator();
    let participant_id = registration.participant_id.as_str();
    let low = reserve_sequence(&coordinator, participant_id, "low").unwrap();
    let tail = reserve_sequence(&coordinator, participant_id, "tail").unwrap();
    release_sequence(&coordinator, participant_id, &low);
    (memory, coordinator, backing, registration, receipt, tail)
}

fn shared_pools_of(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
) -> Arc<SharedPoolSet> {
    coordinator
        .state
        .lock()
        .participants
        .get(participant_id)
        .and_then(|participant| participant.shared_pools.clone())
        .expect("elastic participant has shared pools")
}

fn usage(mapped: u64, active: u64, idle: u64, quarantined: u64) -> PoolBlockUsage {
    PoolBlockUsage {
        mapped_blocks: mapped,
        active_blocks: active,
        idle_blocks: idle,
        quarantined_blocks: quarantined,
    }
}

fn resize_snapshot(coordinator: &ExternalKvCoordinator) -> ManagedVllmKvResizeSnapshot {
    coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .expect("elastic snapshot")
}

fn expire_pending_resize(coordinator: &ExternalKvCoordinator, participant_id: &str) {
    coordinator
        .state
        .lock()
        .participants
        .get_mut(participant_id)
        .and_then(|participant| participant.resize.as_mut())
        .expect("pending resize")
        .deadline = Instant::now();
}

/// The pending retirement as the scheduler sees it.
fn poll_retirement(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
    receipt: &KvRegistrationReceipt,
) -> KvPoolResizeOperation {
    use kapsl_kv_abi::KvCoordinator as _;

    let poll = coordinator
        .poll_resize(
            participant_id,
            &resize_poll(receipt, KvResizeActor::Scheduler, 0),
        )
        .unwrap();
    assert_eq!(poll.operations.len(), 1);
    assert_eq!(poll.operations[0].stage, KvPoolResizeStage::RetireScheduler);
    poll.operations[0].clone()
}

/// Acknowledge the pending shrink as its scheduler, then as its worker.
fn finish_shrink(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
    receipt: &KvRegistrationReceipt,
) {
    use kapsl_kv_abi::KvCoordinator as _;

    let retirement = poll_retirement(coordinator, participant_id, receipt);
    coordinator
        .ack_resize(
            participant_id,
            &resize_ack(&retirement, KvResizeActor::Scheduler),
        )
        .unwrap();
    let worker = KvResizeActor::Worker {
        shard: KvShard::default(),
    };
    let unmap = coordinator
        .poll_resize(participant_id, &resize_poll(receipt, worker, 0))
        .unwrap();
    assert_eq!(unmap.operations[0].stage, KvPoolResizeStage::UnmapWorkers);
    coordinator
        .ack_resize(participant_id, &resize_ack(&unmap.operations[0], worker))
        .unwrap();
}

/// Acknowledge the pending growth as its worker, then as its scheduler.
fn finish_grow(
    coordinator: &ExternalKvCoordinator,
    participant_id: &str,
    receipt: &KvRegistrationReceipt,
) {
    use kapsl_kv_abi::KvCoordinator as _;

    let worker = KvResizeActor::Worker {
        shard: KvShard::default(),
    };
    let map = coordinator
        .poll_resize(participant_id, &resize_poll(receipt, worker, 0))
        .unwrap();
    assert_eq!(map.operations[0].stage, KvPoolResizeStage::MapWorkers);
    coordinator
        .ack_resize(participant_id, &resize_ack(&map.operations[0], worker))
        .unwrap();
    let activate = coordinator
        .poll_resize(
            participant_id,
            &resize_poll(receipt, KvResizeActor::Scheduler, 0),
        )
        .unwrap();
    assert_eq!(
        activate.operations[0].stage,
        KvPoolResizeStage::ActivateScheduler
    );
    coordinator
        .ack_resize(
            participant_id,
            &resize_ack(&activate.operations[0], KvResizeActor::Scheduler),
        )
        .unwrap();
}

#[test]
fn draining_shrink_is_admitted_while_its_leases_fit_the_target() {
    let (_memory, coordinator, backing, registration, receipt) = elastic_coordinator();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    let low = reserve_sequence(&coordinator, participant_id, "low").unwrap();
    let tail = reserve_sequence(&coordinator, participant_id, "tail").unwrap();
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 4, 0, 0));

    // Four leased blocks cannot fit in two. The refusal is a deferral:
    // nothing is withheld, fenced or released.
    let error = coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .expect_err("leases that do not fit the target must defer the shrink");
    assert!(error.contains("resize was not admitted"), "{error}");
    assert!(
        error.contains("leaves 0 free blocks for 2 leased"),
        "{error}"
    );
    assert_eq!(resize_snapshot(&coordinator).pending_generation, None);
    assert!(coordinator.managed_participant_is_active("vllm").unwrap());
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 4, 0, 0));

    release_sequence(&coordinator, participant_id, &low);
    // A connector that cannot drain its tail still waits for a moment
    // without leases.
    let error = coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .expect_err("a shrink that cannot drain must wait for the running sequence");
    assert!(error.contains("1 active sequence lease"), "{error}");

    // Two leased blocks fit, although they are the tail itself.
    let generation = coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();
    let pending = resize_snapshot(&coordinator);
    assert_eq!(pending.pending_generation, Some(generation));
    assert_eq!(pending.pending_target_block_count, Some(2));
    assert!(pending.pending_shrink_cancellable);
    // Blocks 0 and 1 stand in for the tail sequence's blocks, so nothing
    // is free: a new sequence must wait, and says how much it needs.
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 0);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 2, 2, 0));
    assert!(matches!(
        reserve_sequence(&coordinator, participant_id, "waiting"),
        Err(KvContractError::CapacityExhausted { .. })
    ));
    assert_eq!(resize_snapshot(&coordinator).unmet_demand_blocks, 2);

    // The shrink commits while the tail sequence still runs. Its blocks
    // count as active beyond the new boundary until it ends.
    finish_shrink(&coordinator, participant_id, &receipt);
    assert_eq!(backing.released_to_blocks.load(Ordering::Acquire), 2);
    assert_eq!(resize_snapshot(&coordinator).current_block_count, 2);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 2, 0, 0));
    release_sequence(&coordinator, participant_id, &tail);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 0, 2, 0));
    assert_eq!(fill_until_exhausted(&coordinator, participant_id).0, 1);
}

#[test]
fn the_resize_snapshot_says_how_long_ago_the_pool_grew() {
    let (_memory, coordinator, _backing, registration, receipt) = elastic_coordinator();
    let participant_id = registration.participant_id.as_str();
    assert_eq!(resize_snapshot(&coordinator).since_last_growth, None);

    // A shrink is not a growth.
    coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .unwrap();
    finish_shrink(&coordinator, participant_id, &receipt);
    assert_eq!(resize_snapshot(&coordinator).since_last_growth, None);

    coordinator
        .request_managed_vllm_resize("vllm", 4, false)
        .unwrap();
    let grown = resize_snapshot(&coordinator)
        .since_last_growth
        .expect("the growth was recorded");
    assert!(grown < Duration::from_secs(60), "{grown:?}");
}

#[test]
fn shrink_withholds_its_free_tail_from_new_sequences() {
    let (_memory, coordinator, _backing, registration, receipt) = elastic_coordinator();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .unwrap();
    assert!(!resize_snapshot(&coordinator).pending_shrink_cancellable);

    // A sequence that starts before the shrink commits gets blocks below
    // the boundary. Blocks 2 and 3 are free but retiring, and must not be
    // handed out: they would be leased beyond the boundary once the
    // shrink commits, and return to the pool as indices it no longer has.
    let low = reserve_sequence(&coordinator, participant_id, "low").unwrap();
    assert!(matches!(
        reserve_sequence(&coordinator, participant_id, "late"),
        Err(KvContractError::CapacityExhausted { .. })
    ));
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 2, 2, 0));

    finish_shrink(&coordinator, participant_id, &receipt);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 2, 0, 0));
    release_sequence(&coordinator, participant_id, &low);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 0, 2, 0));
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 2);
}

#[test]
fn draining_shrink_is_cancelled_at_its_deadline_instead_of_fencing() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (memory, coordinator, backing, registration, receipt, tail) =
        elastic_coordinator_with_busy_tail();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    let fence = Arc::new(ManagedVllmKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("vllm", Arc::downgrade(&fence))
        .unwrap();
    coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();
    let retirement = poll_retirement(&coordinator, participant_id, &receipt);

    // The tail sequence outlives the drain deadline. Nothing has been
    // unmapped, so the shrink is called off and the participant stays in
    // service.
    expire_pending_resize(&coordinator, participant_id);
    assert_eq!(coordinator.expire_stale(), 0);
    let cancelled = resize_snapshot(&coordinator);
    assert_eq!(cancelled.pending_generation, None);
    assert_eq!(cancelled.failure, None);
    assert_eq!(cancelled.current_block_count, 4);
    assert!(coordinator.managed_participant_is_active("vllm").unwrap());
    assert_eq!(fence.snapshot(), 0);
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));

    // A scheduler that finishes draining afterwards is refused, which
    // tells it to give the tail back.
    assert!(matches!(
        coordinator.ack_resize(
            participant_id,
            &resize_ack(&retirement, KvResizeActor::Scheduler),
        ),
        Err(KvContractError::InvalidRequest { .. })
    ));

    // Every block is usable again: the tail sequence keeps its own and
    // the two that stood in for them are free.
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 2, 2, 0));
    release_sequence(&coordinator, participant_id, &tail);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 0, 4, 0));
    assert_eq!(fill_until_exhausted(&coordinator, participant_id).0, 2);
}

#[test]
fn shrink_that_does_not_drain_is_still_fenced_at_its_deadline() {
    let (_memory, coordinator, backing, registration, _receipt) = elastic_coordinator();
    let participant_id = registration.participant_id.as_str();
    coordinator
        .request_managed_vllm_resize("vllm", 2, false)
        .unwrap();
    assert_eq!(
        coordinator
            .cancel_managed_vllm_shrink("vllm", "test")
            .unwrap(),
        None
    );

    // Such a scheduler retires its tail at once, so a missing
    // acknowledgement leaves its state unknown.
    expire_pending_resize(&coordinator, participant_id);
    assert_eq!(coordinator.expire_stale(), 1);
    assert!(resize_snapshot(&coordinator)
        .failure
        .is_some_and(|message| message.contains("deadline")));
    assert!(!coordinator.managed_participant_is_active("vllm").unwrap());
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
}

#[test]
fn draining_shrink_can_be_cancelled_until_its_scheduler_acknowledges() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (_memory, coordinator, _backing, registration, receipt, _tail) =
        elastic_coordinator_with_busy_tail();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    let generation = coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();
    assert!(matches!(
        reserve_sequence(&coordinator, participant_id, "waiting"),
        Err(KvContractError::CapacityExhausted { .. })
    ));
    assert_eq!(resize_snapshot(&coordinator).unmet_demand_blocks, 2);

    assert_eq!(
        coordinator
            .cancel_managed_vllm_shrink("vllm", "a reservation needs the capacity")
            .unwrap(),
        Some(generation)
    );
    let cancelled = resize_snapshot(&coordinator);
    assert_eq!(cancelled.pending_generation, None);
    assert!(!cancelled.pending_shrink_cancellable);
    // The tail coming back answers the demand: nothing asks for growth.
    assert_eq!(cancelled.unmet_demand_blocks, 0);
    assert_eq!(
        coordinator
            .cancel_managed_vllm_shrink("vllm", "again")
            .unwrap(),
        None
    );
    let waiting = reserve_sequence(&coordinator, participant_id, "waiting").unwrap();
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 4, 0, 0));

    // Once the scheduler has acknowledged, its tail is gone and workers
    // may be unmapping it: the shrink can no longer be called off.
    release_sequence(&coordinator, participant_id, &waiting);
    coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();
    let retirement = poll_retirement(&coordinator, participant_id, &receipt);
    coordinator
        .ack_resize(
            participant_id,
            &resize_ack(&retirement, KvResizeActor::Scheduler),
        )
        .unwrap();
    assert!(!resize_snapshot(&coordinator).pending_shrink_cancellable);
    assert_eq!(
        coordinator
            .cancel_managed_vllm_shrink("vllm", "too late")
            .unwrap(),
        None
    );
    assert_eq!(
        resize_snapshot(&coordinator).pending_target_block_count,
        Some(2)
    );
}

#[test]
fn tail_returned_while_draining_comes_back_if_the_shrink_is_cancelled() {
    let (_memory, coordinator, _backing, registration, _receipt, tail) =
        elastic_coordinator_with_busy_tail();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    let generation = coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();

    // The tail sequence ends while its blocks drain. They join the
    // retiring tail; the blocks that stood in for them are free again.
    release_sequence(&coordinator, participant_id, &tail);
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 2);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 0, 4, 0));

    assert_eq!(
        coordinator
            .cancel_managed_vllm_shrink("vllm", "test")
            .unwrap(),
        Some(generation)
    );
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 4);
    assert_eq!(fill_until_exhausted(&coordinator, participant_id).0, 2);
}

#[test]
fn tail_lease_that_expires_while_draining_quarantines_blocks_inside_the_target() {
    let (_memory, coordinator, _backing, registration, receipt, tail) =
        elastic_coordinator_with_busy_tail();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();

    coordinator
        .state
        .lock()
        .leases
        .get_mut(&tail)
        .expect("tail lease")
        .expires_at = Instant::now();
    assert_eq!(coordinator.expire_stale(), 1);
    // The quarantine keeps two blocks' worth of capacity, counted on the
    // stand-ins below the boundary; the tail itself is still retiring.
    assert_eq!(pools.quarantined_blocks(ELASTIC_POOL), 2);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 0, 2, 2));

    finish_shrink(&coordinator, participant_id, &receipt);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 0, 0, 2));
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 0);
}

#[test]
fn growth_brings_a_displaced_lease_back_inside_the_pool() {
    let (_memory, coordinator, _backing, registration, receipt, tail) =
        elastic_coordinator_with_busy_tail();
    let participant_id = registration.participant_id.as_str();
    let pools = shared_pools_of(&coordinator, participant_id);
    coordinator
        .request_managed_vllm_resize("vllm", 2, true)
        .unwrap();
    finish_shrink(&coordinator, participant_id, &receipt);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(2, 2, 0, 0));

    // Regrowing maps blocks 2 and 3 again while the tail sequence still
    // holds them. Its stand-ins, blocks 0 and 1, become free.
    coordinator
        .request_managed_vllm_resize("vllm", 4, true)
        .unwrap();
    finish_grow(&coordinator, participant_id, &receipt);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 2, 2, 0));
    assert_eq!(pools.available_blocks(ELASTIC_POOL), 2);

    release_sequence(&coordinator, participant_id, &tail);
    assert_eq!(pools.block_usage(ELASTIC_POOL), usage(4, 0, 4, 0));
    assert_eq!(fill_until_exhausted(&coordinator, participant_id).0, 2);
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

#[test]
fn reservation_an_elastic_pool_cannot_fit_asks_for_growth() {
    let (_memory, coordinator, _backing, registration, _receipt) = elastic_coordinator();
    let unmet = || {
        coordinator
            .managed_vllm_resize_snapshot("vllm")
            .unwrap()
            .unwrap()
            .unmet_demand_blocks
    };
    assert_eq!(unmet(), 0);

    let (filled, _turned_away) = fill_until_exhausted(&coordinator, &registration.participant_id);
    assert!(filled > 0, "the mapped pool held no sequence at all");
    // 32 tokens at 16 tokens per block.
    assert_eq!(unmet(), 2);

    // Demand nobody repeats is no longer a reason to grow.
    if let Some(stale) = Instant::now().checked_sub(UNMET_KV_DEMAND_TTL * 2) {
        coordinator
            .state
            .lock()
            .participants
            .get_mut(&registration.participant_id)
            .unwrap()
            .unmet_demand = Some((2, stale));
        assert_eq!(unmet(), 0);
        fill_until_exhausted(&coordinator, &registration.participant_id);
        assert_eq!(unmet(), 2);
    }

    // Growth answers the demand recorded so far.
    coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .unwrap();
    assert_eq!(unmet(), 0);

    // The connector keeps repeating its reservation until the new blocks
    // are mapped and activated. Those refusals belong to the growth that
    // is already under way and must not start a second one.
    fill_until_exhausted(&coordinator, &registration.participant_id);
    assert_eq!(unmet(), 0);
}

#[test]
fn fixed_pool_exhaustion_does_not_ask_for_growth() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (coordinator, _provisioner, entered, proceed) = gated_coordinator();
    proceed.send(()).unwrap();
    let registration = shared_registration();
    let receipt = coordinator.register(&registration).unwrap();
    entered.recv().unwrap();
    coordinator
        .attach(&registration.participant_id, &shared_attachment(&receipt))
        .unwrap();
    coordinator
        .activate(&registration.participant_id, receipt.participant_epoch)
        .unwrap();

    let (filled, _turned_away) = fill_until_exhausted(&coordinator, &registration.participant_id);
    assert!(filled > 0);
    assert!(coordinator
        .state
        .lock()
        .participants
        .get(&registration.participant_id)
        .unwrap()
        .unmet_demand
        .is_none());
}

#[tokio::test]
async fn unmet_demand_wakes_a_waiting_supervisor() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (_memory, coordinator, _backing, registration, _receipt) = elastic_coordinator();
    let waiter = tokio::spawn({
        let coordinator = coordinator.clone();
        async move { coordinator.wait_for_unmet_kv_demand().await }
    });
    let (_filled, turned_away) = fill_until_exhausted(&coordinator, &registration.participant_id);

    // A connector repeats the reservation while its request waits; the
    // supervisor is woken by whichever repeat finds it listening.
    for _ in 0..100 {
        tokio::task::yield_now().await;
        if waiter.is_finished() {
            break;
        }
        let error = coordinator
            .reserve(&registration.participant_id, &turned_away)
            .expect_err("the pool is still full");
        assert!(matches!(error, KvContractError::CapacityExhausted { .. }));
    }
    assert!(waiter.is_finished(), "unmet KV demand woke nobody");
    waiter.await.unwrap();
}

#[test]
fn registration_provisions_pools_without_holding_the_coordinator_lock() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (coordinator, provisioner, entered, proceed) = gated_coordinator();
    let mut other = registration();
    other.participant_id = "other:engine".to_string();
    coordinator.register(&other).unwrap();

    let first = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.register(&shared_registration())
    });
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("registration reached provisioning");

    // The pool is still being provisioned. Another participant's lease
    // traffic must not wait for it: connectors give up after two seconds.
    assert!(
        coordinator.state.try_lock().is_some(),
        "registration held the coordinator lock while provisioning"
    );
    let lease = coordinator
        .reserve("other:engine", &reservation(None))
        .unwrap();
    coordinator
        .commit(
            "other:engine",
            &KvCommitRequest {
                lease_id: lease.lease_id.clone(),
                computed_tokens: 16,
                prefix: None,
            },
        )
        .unwrap();
    coordinator.heartbeat("other:engine").unwrap();
    coordinator
        .release("other:engine", &lease.lease_id, None)
        .unwrap();

    // The identity is occupied even though it is not registered yet.
    let Err(error) = coordinator.reserve_provisional_kv_grant(&provisional_request(vec![
        ProvisionalKvCandidate {
            block_count: 4,
            bytes_per_block: 4096,
            effective_target_concurrency: 2,
        },
    ])) else {
        panic!("a registering identity must not receive a second grant");
    };
    assert!(error.contains("already has a live participant"), "{error}");

    // A second rank registering the same identity waits for the first
    // one's pools and receives the same receipt.
    let second = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.register(&shared_registration())
    });
    std::thread::sleep(Duration::from_millis(100));
    assert!(!second.is_finished());

    proceed.send(()).unwrap();
    let first = first.join().unwrap().unwrap();
    let second = second.join().unwrap().unwrap();
    assert_eq!(first, second);
    assert_eq!(provisioner.calls.load(Ordering::Acquire), 1);
    assert_eq!(coordinator.participant_count(), 2);
}

#[test]
fn failed_provisioning_releases_the_registering_identity() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (coordinator, provisioner, entered, proceed) = gated_coordinator();
    provisioner.fail_next.store(true, Ordering::Release);

    let failed = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.register(&shared_registration())
    });
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("registration reached provisioning");
    proceed.send(()).unwrap();
    assert!(failed.join().unwrap().is_err());
    assert!(coordinator.state.lock().registering.is_empty());
    assert_eq!(coordinator.participant_count(), 0);

    // The identity is free again for a registration that can succeed.
    let retry = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.register(&shared_registration())
    });
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("retry reached provisioning");
    proceed.send(()).unwrap();
    retry.join().unwrap().unwrap();
    assert_eq!(provisioner.calls.load(Ordering::Acquire), 2);
    assert_eq!(coordinator.participant_count(), 1);
}

#[test]
fn supervised_retirement_waits_for_a_registration_that_is_still_provisioning() {
    use kapsl_kv_abi::KvCoordinator as _;

    let (coordinator, _provisioner, entered, proceed) = gated_coordinator();
    let register = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.register(&shared_registration())
    });
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("registration reached provisioning");

    // The backend that asked for these pools has been reaped. Retiring
    // "nothing" now would leave the pools behind once they are published.
    let retire = std::thread::spawn({
        let coordinator = coordinator.clone();
        move || coordinator.retire_participants_after_backend_exit("vllm")
    });
    std::thread::sleep(Duration::from_millis(100));
    assert!(!retire.is_finished());

    proceed.send(()).unwrap();
    register.join().unwrap().unwrap();
    assert_eq!(retire.join().unwrap().unwrap(), 1);
    assert_eq!(coordinator.participant_count(), 0);
}

#[test]
fn failed_physical_growth_rolls_back_the_provisional_authority_charge() {
    let (memory, coordinator, backing, _registration, _receipt) = elastic_coordinator();
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    backing.fail_grow.store(true, Ordering::Release);

    let error = coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .expect_err("injected physical growth must fail");
    assert!(error
        .to_string()
        .contains("injected backing growth failure"));
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    assert_eq!(backing.released_to_blocks.load(Ordering::Acquire), 4);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
    assert!(coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .is_some_and(|snapshot| snapshot.pending_target_block_count.is_none()));
}

#[test]
fn ambiguous_growth_rollback_retains_the_authority_charge_until_retirement() {
    let (memory, coordinator, backing, _registration, _receipt) = elastic_coordinator();
    backing.fail_grow.store(true, Ordering::Release);
    backing.fail_tail_release.store(true, Ordering::Release);

    let error = coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .expect_err("ambiguous physical growth must fail closed");
    assert!(error.contains("rollback retained the charge/backing"));
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    assert_eq!(kv_snapshot_bytes(&memory), (8 * 4096, 4 * 4096));
    assert!(!coordinator.managed_participant_is_active("vllm").unwrap());

    backing.fail_tail_release.store(false, Ordering::Release);
    assert_eq!(
        coordinator
            .retire_participants_after_backend_exit("vllm")
            .unwrap(),
        1
    );
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));
}

#[test]
fn live_resize_timeout_fences_participant_and_retains_ambiguous_capacity() {
    let (memory, coordinator, backing, registration, _receipt) = elastic_coordinator();
    let fence = Arc::new(ManagedVllmKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("vllm", Arc::downgrade(&fence))
        .unwrap();
    coordinator
        .request_managed_vllm_resize("vllm", 8, false)
        .unwrap();
    {
        let mut state = coordinator.state.lock();
        state
            .participants
            .get_mut(&registration.participant_id)
            .and_then(|participant| participant.resize.as_mut())
            .expect("pending resize")
            .deadline = Instant::now();
    }

    assert_eq!(coordinator.expire_stale(), 1);
    let failed = coordinator
        .managed_vllm_resize_snapshot("vllm")
        .unwrap()
        .unwrap();
    assert!(failed
        .failure
        .as_deref()
        .is_some_and(|message| message.contains("deadline")));
    assert!(!coordinator.managed_participant_is_active("vllm").unwrap());
    assert_eq!(fence.snapshot(), 1);
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 8);
    assert_eq!(kv_snapshot_bytes(&memory), (8 * 4096, 4 * 4096));
}

#[test]
fn failed_backing_release_quarantines_authority_charge_until_retry() {
    let (memory, coordinator, backing, _registration, _receipt) = elastic_coordinator();
    backing.fail_release.store(true, Ordering::Release);

    let error = coordinator
        .retire_participants_after_backend_exit("vllm")
        .unwrap_err();
    assert!(error.contains("quarantined"));
    assert_eq!(coordinator.participant_count(), 1);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
    assert_eq!(backing.release_attempts.load(Ordering::Acquire), 1);

    backing.fail_release.store(false, Ordering::Release);
    assert_eq!(
        coordinator
            .retire_participants_after_backend_exit("vllm")
            .unwrap(),
        1
    );
    assert_eq!(coordinator.participant_count(), 0);
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));
    assert_eq!(backing.release_attempts.load(Ordering::Acquire), 2);
}

#[test]
fn coordinator_drop_is_not_an_importer_fence_or_permission_to_release_a_grant() {
    let (memory, coordinator, backing, _registration, _receipt) = elastic_coordinator();
    drop(coordinator);
    assert_eq!(backing.release_attempts.load(Ordering::Acquire), 0);
    assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 4);
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 4 * 4096));
}

#[test]
fn rejected_unpublished_backing_releases_its_grant_only_after_cleanup() {
    for fail in [false, true] {
        let memory = test_memory();
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::external(
            MemoryDomain::Host,
            MemoryOwner::new(99, 1),
            MemoryAllocationClass::KvCache,
            "rejected-setup",
            4096,
        ));
        let lease = memory.admit(&plan).unwrap();
        let backing = Arc::new(TestElasticBacking::default());
        backing.mapped_blocks.store(1, Ordering::Release);
        backing.fail_release.store(fail, Ordering::Release);
        drop(ProvisionedSharedPools {
            descriptors: Vec::new(),
            backing: backing.clone(),
            memory_lease: Some(lease),
        });
        assert_eq!(backing.release_attempts.load(Ordering::Acquire), 1);
        if fail {
            assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 1);
            assert_eq!(kv_snapshot_bytes(&memory), (4096, 4096));
        } else {
            assert_eq!(backing.mapped_blocks.load(Ordering::Acquire), 0);
            assert_eq!(kv_snapshot_bytes(&memory), (0, 0));
        }
    }
}

#[test]
fn provisional_grant_falls_back_to_the_first_whole_block_candidate_that_fits() {
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let request = provisional_request(vec![
        ProvisionalKvCandidate {
            block_count: 1_000_000_000_000,
            bytes_per_block: 4096,
            effective_target_concurrency: 16,
        },
        ProvisionalKvCandidate {
            block_count: 4,
            bytes_per_block: 4096,
            effective_target_concurrency: 1,
        },
    ]);

    let grant = coordinator.reserve_provisional_kv_grant(&request).unwrap();

    assert_eq!(grant.selected_candidate_index, 1);
    assert_eq!(grant.selected_candidate.block_count, 4);
    assert_eq!(grant.selected_candidate.effective_target_concurrency, 1);
}

#[test]
fn provisional_candidate_validation_allows_the_full_u64_block_count_shape() {
    let request = provisional_request(vec![ProvisionalKvCandidate {
        block_count: u64::MAX,
        bytes_per_block: 1,
        effective_target_concurrency: 1,
    }]);

    validate_provisional_grant_request(&request).unwrap();
}

#[test]
fn striped_grant_requests_need_an_elastic_grant_and_whole_stripes() {
    let mut request = provisional_request(vec![ProvisionalKvCandidate {
        block_count: 4,
        bytes_per_block: 4096,
        effective_target_concurrency: 1,
    }]);
    request.maximum_block_count = Some(8);
    request.stripe_count = Some(4);
    validate_provisional_grant_request(&request).unwrap();

    for (stripes, maximum, expected) in [
        (1, Some(8), "between 2 and"),
        (KV_MAX_POOL_STRIPES + 1, Some(8), "between 2 and"),
        (4, None, "elastic"),
        (3, Some(8), "does not divide"),
    ] {
        let mut invalid = request.clone();
        invalid.stripe_count = Some(stripes);
        invalid.maximum_block_count = maximum;
        let error = validate_provisional_grant_request(&invalid).unwrap_err();
        assert!(error.contains(expected), "{stripes} stripes: {error}");
    }

    let mut anonymous = request.clone();
    anonymous.backend = " ".to_string();
    assert!(validate_provisional_grant_request(&anonymous)
        .unwrap_err()
        .contains("backend"));
}

#[test]
fn a_grant_binds_its_backend_and_stripe_layout() {
    use kapsl_kv_abi::KvCoordinator as _;

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let candidate = ProvisionalKvCandidate {
        block_count: 4,
        bytes_per_block: 4096,
        effective_target_concurrency: 2,
    };
    let grant = coordinator
        .reserve_provisional_kv_grant(&provisional_request(vec![candidate.clone()]))
        .unwrap();
    let mut other_backend = registration_with_grant(grant.proof.clone());
    other_backend.backend = "sglang".to_string();
    let error = coordinator
        .register(&other_backend)
        .unwrap_err()
        .to_string();
    assert!(error.contains("model/backend/profile"), "{error}");
    assert_eq!(coordinator.provisional_grant_count(), 1);
    coordinator
        .register(&registration_with_grant(grant.proof))
        .expect("the vLLM registration the grant was planned for");

    // A grant planned for stripes refuses a participant that cannot map
    // them, and stays reserved for the one that can.
    let mut striped = provisional_request(vec![candidate]);
    striped.participant_base = "vllm-striped".to_string();
    striped.maximum_block_count = Some(8);
    striped.stripe_count = Some(2);
    let grant = coordinator.reserve_provisional_kv_grant(&striped).unwrap();
    let mut contiguous = elastic_registration_with_grant(grant.proof);
    contiguous.participant_id = "vllm-striped:engine-1".to_string();
    let error = coordinator.register(&contiguous).unwrap_err().to_string();
    assert!(error.contains("striped"), "{error}");
    assert_eq!(coordinator.provisional_grant_count(), 1);
}

#[test]
fn mismatched_registration_does_not_consume_provisional_grant() {
    use kapsl_kv_abi::KvCoordinator as _;

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let grant = coordinator
        .reserve_provisional_kv_grant(&provisional_request(vec![ProvisionalKvCandidate {
            block_count: 4,
            bytes_per_block: 4096,
            effective_target_concurrency: 2,
        }]))
        .unwrap();
    let mut mismatched = registration_with_grant(grant.proof.clone());
    mismatched.capacity_model.groups[0].max_allocations = Some(3);
    assert!(matches!(
        coordinator.register(&mismatched),
        Err(KvContractError::InvalidCapabilities { .. })
    ));
    assert_eq!(coordinator.provisional_grant_count(), 1);

    coordinator
        .register(&registration_with_grant(grant.proof))
        .expect("the intended registration still consumes the grant");
    assert_eq!(coordinator.provisional_grant_count(), 0);
}

#[test]
fn provisional_grant_expiry_and_supervised_cancel_release_authority() {
    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        memory.clone(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let request = provisional_request(vec![ProvisionalKvCandidate {
        block_count: 4,
        bytes_per_block: 4096,
        effective_target_concurrency: 1,
    }]);
    let first = coordinator.reserve_provisional_kv_grant(&request).unwrap();
    {
        let mut state = coordinator.state.lock();
        state
            .provisional_grants
            .get_mut(&first.proof.token)
            .expect("provisional record")
            .expires_at = Instant::now() - Duration::from_millis(1);
    }
    assert_eq!(coordinator.expire_provisional_grants(), 1);
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));

    coordinator.reserve_provisional_kv_grant(&request).unwrap();
    assert_eq!(kv_snapshot_bytes(&memory), (4 * 4096, 0));
    assert_eq!(
        coordinator
            .retire_participants_after_backend_exit("vllm")
            .unwrap(),
        0
    );
    assert_eq!(coordinator.provisional_grant_count(), 0);
    assert_eq!(kv_snapshot_bytes(&memory), (0, 0));
}

#[test]
fn shared_pool_profile_allowlist_is_exact_and_validated() {
    use kapsl_kv_abi::KvCoordinator as _;

    let values = vec!["kapsl-vllm-connector,0.4.0,0.10.2,vllm-v1-packed-cuda-ipc".to_string()];
    let profiles = parse_shared_pool_profiles(&values).unwrap();
    assert!(profiles.contains(&KvAdapterProfile {
        adapter_id: "kapsl-vllm-connector".to_string(),
        adapter_version: "0.4.0".to_string(),
        backend_version: "0.10.2".to_string(),
        profile_id: "vllm-v1-packed-cuda-ipc".to_string(),
    }));
    assert!(parse_shared_pool_profiles(&["missing,fields".to_string()]).is_err());
    assert!(parse_shared_pool_profiles(&["adapter,,backend,profile".to_string()]).is_err());

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        BTreeSet::new(),
    )
    .unwrap();
    assert!(matches!(
        coordinator.register(&shared_registration()),
        Err(KvContractError::InvalidCapabilities { .. })
    ));

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        profiles,
    )
    .unwrap();
    assert!(matches!(
        coordinator.register(&shared_registration()),
        Err(KvContractError::InvalidCapabilities { .. })
    ));
    assert_eq!(coordinator.participant_count(), 0);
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

#[test]
fn coordinator_lifecycle_is_reflected_in_memory_authority() {
    use kapsl_kv_abi::KvCoordinator as _;

    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new(memory.clone(), Duration::from_secs(30)).unwrap();
    coordinator.register(&registration()).unwrap();
    assert_eq!(coordinator.participant_count(), 1);

    let lease = coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    let duplicate = coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    assert_eq!(lease.lease_id, duplicate.lease_id);
    assert_eq!(coordinator.lease_count(), 1);
    let row = memory
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner.is_external_kv())
        .expect("external KV memory row");
    assert_eq!(row.reserved_bytes, 8192);

    coordinator
        .commit(
            "vllm:test:scheduler",
            &KvCommitRequest {
                lease_id: lease.lease_id.clone(),
                computed_tokens: 17,
                prefix: None,
            },
        )
        .unwrap();
    let committed = memory
        .snapshot()
        .rows
        .into_iter()
        .find(|row| row.owner.is_external_kv())
        .unwrap();
    assert_eq!(committed.committed_bytes, 8192);

    coordinator
        .touch("vllm:test:scheduler", &lease.lease_id)
        .unwrap();
    coordinator.heartbeat("vllm:test:scheduler").unwrap();
    coordinator
        .release("vllm:test:scheduler", &lease.lease_id, None)
        .unwrap();
    assert_eq!(coordinator.lease_count(), 0);
    assert!(memory
        .snapshot()
        .rows
        .iter()
        .all(|row| !row.owner.is_external_kv()));
}

#[test]
fn shared_pool_is_not_reservable_until_every_binding_is_activated() {
    use kapsl_kv_abi::KvCoordinator as _;

    let provisioner = Arc::new(TestSharedProvisioner {
        backing: Arc::new(TestSharedBacking::default()),
    });
    let mut allowed_profiles = allowed_test_profiles();
    allowed_profiles.insert(KvAdapterProfile {
        adapter_id: "kapsl-test-adapter".to_string(),
        adapter_version: "1.0.0".to_string(),
        backend_version: "untested-build".to_string(),
        profile_id: "test-direct-v1".to_string(),
    });
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(provisioner),
        allowed_profiles,
    )
    .unwrap();
    let receipt = coordinator.register(&shared_registration()).unwrap();

    assert!(matches!(
        coordinator.reserve("vllm:test:scheduler", &reservation(None)),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert!(matches!(
        coordinator.activate("vllm:test:scheduler", receipt.participant_epoch),
        Err(KvContractError::InvalidRequest { .. })
    ));

    let attachment = shared_attachment(&receipt);
    let mut untested_attachment = attachment.clone();
    untested_attachment.profile.backend_version = "untested-build".to_string();
    assert!(matches!(
        coordinator.attach("vllm:test:scheduler", &untested_attachment),
        Err(KvContractError::InvalidRequest { .. })
    ));
    coordinator
        .attach("vllm:test:scheduler", &attachment)
        .unwrap();
    coordinator
        .activate("vllm:test:scheduler", receipt.participant_epoch)
        .unwrap();
    let lease = coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    assert!(matches!(
        coordinator.detach(
            "vllm:test:scheduler",
            &KvSharedPoolDetachRequest {
                participant_epoch: receipt.participant_epoch,
                binding_ids: vec![attachment.binding_id.clone()],
                shard: attachment.shard,
                completion: KvReleaseCompletion::BackendSynchronized,
            },
        ),
        Err(KvContractError::InvalidRequest { .. })
    ));
    coordinator
        .release(
            "vllm:test:scheduler",
            &lease.lease_id,
            Some(&KvReleaseCompletion::BackendSynchronized),
        )
        .unwrap();
    coordinator
        .detach(
            "vllm:test:scheduler",
            &KvSharedPoolDetachRequest {
                participant_epoch: receipt.participant_epoch,
                binding_ids: vec![attachment.binding_id],
                shard: attachment.shard,
                completion: KvReleaseCompletion::BackendSynchronized,
            },
        )
        .unwrap();
    assert_eq!(coordinator.participant_count(), 0);
}

#[test]
fn supervised_backend_retirement_releases_participant_pool_and_leases() {
    use kapsl_kv_abi::KvCoordinator as _;

    let backing = Arc::new(TestSharedBacking::default());
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: backing.clone(),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let baseline_refs = Arc::strong_count(&backing);
    let receipt = coordinator.register(&shared_registration()).unwrap();
    activate_shared(&coordinator, &receipt);
    coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    assert_eq!(coordinator.participant_count(), 1);
    assert_eq!(coordinator.lease_count(), 1);
    assert!(Arc::strong_count(&backing) > baseline_refs);

    assert!(coordinator
        .retire_participant_after_backend_exit("vllm:test:scheduler")
        .unwrap());
    assert_eq!(coordinator.participant_count(), 0);
    assert_eq!(coordinator.lease_count(), 0);
    assert_eq!(Arc::strong_count(&backing), baseline_refs);
    assert!(!coordinator
        .retire_participant_after_backend_exit("vllm:test:scheduler")
        .unwrap());
}

#[test]
fn supervised_base_retirement_matches_engine_suffix_but_not_prefix_collision() {
    use kapsl_kv_abi::KvCoordinator as _;

    let backing = Arc::new(TestSharedBacking::default());
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: backing.clone(),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let baseline_refs = Arc::strong_count(&backing);
    let target_fence = Arc::new(ManagedVllmKvReadinessFence::new());
    let collision_fence = Arc::new(ManagedVllmKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("kapsl-model-1", Arc::downgrade(&target_fence))
        .unwrap();
    coordinator
        .register_managed_readiness_fence("kapsl-model-10", Arc::downgrade(&collision_fence))
        .unwrap();

    let mut target = shared_registration();
    target.participant_id = "kapsl-model-1:engine-uuid".to_string();
    coordinator.register(&target).unwrap();
    let mut collision = shared_registration();
    collision.participant_id = "kapsl-model-10:engine-uuid".to_string();
    coordinator.register(&collision).unwrap();
    assert_eq!(coordinator.participant_count(), 2);

    assert_eq!(
        coordinator
            .retire_participants_after_backend_exit("kapsl-model-1")
            .unwrap(),
        1
    );
    assert_eq!(coordinator.participant_count(), 1);
    assert!(coordinator
        .state
        .lock()
        .participants
        .contains_key("kapsl-model-10:engine-uuid"));
    assert_eq!(target_fence.snapshot(), 1);
    assert_eq!(collision_fence.snapshot(), 0);
    assert_eq!(Arc::strong_count(&backing), baseline_refs + 1);
}

#[test]
fn validated_detach_fences_managed_readiness_but_invalid_detach_does_not() {
    use kapsl_kv_abi::KvCoordinator as _;

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let fence = Arc::new(ManagedVllmKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("kapsl-model-1", Arc::downgrade(&fence))
        .unwrap();

    let mut registration = shared_registration();
    registration.participant_id = "kapsl-model-1:engine-a".to_string();
    let receipt = coordinator.register(&registration).unwrap();
    let attachment = shared_attachment(&receipt);
    coordinator
        .attach(&registration.participant_id, &attachment)
        .unwrap();
    coordinator
        .activate(&registration.participant_id, receipt.participant_epoch)
        .unwrap();

    let valid = KvSharedPoolDetachRequest {
        participant_epoch: receipt.participant_epoch,
        binding_ids: vec![attachment.binding_id.clone()],
        shard: attachment.shard,
        completion: KvReleaseCompletion::BackendSynchronized,
    };
    let mut stale_epoch = valid.clone();
    stale_epoch.participant_epoch += 1;
    assert!(coordinator
        .detach(&registration.participant_id, &stale_epoch)
        .is_err());
    assert_eq!(fence.snapshot(), 0);
    assert!(coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap());

    let mut unknown_binding = valid.clone();
    unknown_binding.binding_ids = vec!["not-attached".to_string()];
    assert!(coordinator
        .detach(&registration.participant_id, &unknown_binding)
        .is_err());
    assert_eq!(fence.snapshot(), 0);
    assert!(coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap());

    coordinator
        .detach(&registration.participant_id, &valid)
        .unwrap();
    assert_eq!(fence.snapshot(), 1);
    assert_eq!(coordinator.participant_count(), 0);
}

#[test]
fn managed_readiness_registration_is_weak_and_reuses_an_expired_base() {
    let coordinator = ExternalKvCoordinator::new(test_memory(), Duration::from_secs(30))
        .expect("test coordinator");
    let original = Arc::new(ManagedVllmKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("kapsl-model-1", Arc::downgrade(&original))
        .unwrap();
    assert_eq!(Arc::strong_count(&original), 1);
    drop(original);

    let replacement = Arc::new(ManagedVllmKvReadinessFence::new());
    coordinator
        .register_managed_readiness_fence("kapsl-model-1", Arc::downgrade(&replacement))
        .unwrap();
    assert_eq!(Arc::strong_count(&replacement), 1);
}

#[test]
fn managed_participant_readiness_requires_one_active_generation() {
    use kapsl_kv_abi::KvCoordinator as _;

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    assert!(!coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap());

    let mut registration = shared_registration();
    registration.participant_id = "kapsl-model-1:engine-a".to_string();
    let receipt = coordinator.register(&registration).unwrap();
    assert!(!coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap());
    coordinator
        .attach(&registration.participant_id, &shared_attachment(&receipt))
        .unwrap();
    coordinator
        .activate(&registration.participant_id, receipt.participant_epoch)
        .unwrap();
    assert!(coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap());

    let mut second = shared_registration();
    second.participant_id = "kapsl-model-1:engine-b".to_string();
    coordinator.register(&second).unwrap();
    assert!(coordinator
        .managed_participant_is_active("kapsl-model-1")
        .unwrap_err()
        .contains("multiple live"));
}

#[test]
fn managed_vllm_snapshot_distinguishes_backing_active_and_idle_blocks() {
    use kapsl_kv_abi::KvCoordinator as _;

    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(Arc::new(TestSharedProvisioner {
            backing: Arc::new(TestSharedBacking::default()),
        })),
        allowed_test_profiles(),
    )
    .unwrap();
    let mut registration = shared_registration();
    registration.participant_id = "kapsl-model-7:engine-a".to_string();
    registration.capacity_model.groups[0].memory_domains =
        vec![KvMemoryDomain::Cuda { device_id: 0 }];
    let receipt = coordinator.register(&registration).unwrap();
    coordinator
        .attach(&registration.participant_id, &shared_attachment(&receipt))
        .unwrap();
    coordinator
        .activate(&registration.participant_id, receipt.participant_epoch)
        .unwrap();

    let initial = coordinator
        .managed_vllm_kv_snapshot("kapsl-model-7")
        .unwrap();
    assert_eq!(initial.len(), 1);
    assert_eq!(initial[0].backing_bytes, 4 * 4096);
    assert_eq!(initial[0].total_blocks, 4);
    assert_eq!(initial[0].idle_blocks, 4);
    assert_eq!(initial[0].active_blocks, 0);
    assert!(initial[0].participant_active);

    let lease = coordinator
        .reserve(&registration.participant_id, &reservation(None))
        .unwrap();
    let occupied = coordinator
        .managed_vllm_kv_snapshot("kapsl-model-7")
        .unwrap();
    assert_eq!(occupied[0].active_blocks, 2);
    assert_eq!(occupied[0].idle_blocks, 2);
    assert_eq!(occupied[0].logical_leased_bytes, 2 * 4096);
    assert_eq!(occupied[0].active_sequences, 1);

    coordinator
        .release(
            &registration.participant_id,
            &lease.lease_id,
            Some(&KvReleaseCompletion::BackendSynchronized),
        )
        .unwrap();
    let released = coordinator
        .managed_vllm_kv_snapshot("kapsl-model-7")
        .unwrap();
    assert_eq!(released[0].active_blocks, 0);
    assert_eq!(released[0].idle_blocks, 4);
    assert_eq!(released[0].active_sequences, 0);
}

#[test]
fn shared_pool_issues_runtime_handles_and_requires_synchronized_release() {
    use kapsl_kv_abi::KvCoordinator as _;

    let backing = Arc::new(TestSharedBacking::default());
    let provisioner = Arc::new(TestSharedProvisioner {
        backing: backing.clone(),
    });
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(provisioner),
        allowed_test_profiles(),
    )
    .unwrap();
    let receipt = coordinator.register(&shared_registration()).unwrap();
    assert_eq!(receipt.shared_pools.len(), 1);
    activate_shared(&coordinator, &receipt);
    let pools = coordinator
        .state
        .lock()
        .participants
        .get("vllm:test:scheduler")
        .unwrap()
        .shared_pools
        .clone()
        .unwrap();

    let lease = coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    assert_eq!(lease.groups[0].blocks.len(), 2);
    assert!(lease.groups[0].blocks.iter().all(|handle| matches!(
        handle,
        KvBlockHandle::RuntimePool {
            pool_id,
            generation: 1,
            ..
        } if pool_id == "test-binding-1"
    )));
    assert_eq!(backing.zeroed_blocks.load(Ordering::Relaxed), 2);
    assert_eq!(pools.available_blocks("vllm.pool.0"), 2);

    assert!(matches!(
        coordinator.release("vllm:test:scheduler", &lease.lease_id, None),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert_eq!(coordinator.lease_count(), 1);
    coordinator
        .release(
            "vllm:test:scheduler",
            &lease.lease_id,
            Some(&KvReleaseCompletion::BackendSynchronized),
        )
        .unwrap();
    assert_eq!(coordinator.lease_count(), 0);
    assert_eq!(pools.available_blocks("vllm.pool.0"), 4);
}

#[test]
fn participant_managed_pool_leases_capacity_without_rewriting_backend_indices() {
    use kapsl_kv_abi::KvCoordinator as _;

    let backing = Arc::new(TestSharedBacking::default());
    let provisioner = Arc::new(TestSharedProvisioner {
        backing: backing.clone(),
    });
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_secs(30),
        Some(provisioner),
        allowed_test_profiles(),
    )
    .unwrap();
    let mut registration = shared_registration();
    registration
        .capabilities
        .features
        .insert(kapsl_kv_abi::KvFeature::ParticipantBlockSelection);
    let receipt = coordinator.register(&registration).unwrap();
    assert_eq!(
        receipt.shared_pools[0].allocation_mode,
        KvSharedPoolAllocationMode::ParticipantManaged
    );
    activate_shared(&coordinator, &receipt);
    let pools = coordinator
        .state
        .lock()
        .participants
        .get("vllm:test:scheduler")
        .unwrap()
        .shared_pools
        .clone()
        .unwrap();

    let lease = coordinator
        .reserve("vllm:test:scheduler", &reservation(None))
        .unwrap();
    assert!(lease.groups[0].blocks.is_empty());
    assert_eq!(backing.zeroed_blocks.load(Ordering::Relaxed), 0);
    assert_eq!(pools.available_blocks("vllm.pool.0"), 2);
    coordinator
        .release("vllm:test:scheduler", &lease.lease_id, None)
        .unwrap();
    assert_eq!(pools.available_blocks("vllm.pool.0"), 4);
}

#[test]
fn expired_shared_pool_blocks_are_quarantined_instead_of_reused() {
    use kapsl_kv_abi::KvCoordinator as _;

    let provisioner = Arc::new(TestSharedProvisioner {
        backing: Arc::new(TestSharedBacking::default()),
    });
    let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
        test_memory(),
        Duration::from_millis(5),
        Some(provisioner),
        allowed_test_profiles(),
    )
    .unwrap();
    let receipt = coordinator.register(&shared_registration()).unwrap();
    activate_shared(&coordinator, &receipt);
    let pools = coordinator
        .state
        .lock()
        .participants
        .get("vllm:test:scheduler")
        .unwrap()
        .shared_pools
        .clone()
        .unwrap();
    coordinator
        .reserve("vllm:test:scheduler", &reservation(Some(5)))
        .unwrap();
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(coordinator.expire_stale(), 1);
    assert_eq!(pools.available_blocks("vllm.pool.0"), 2);
    assert_eq!(pools.quarantined_blocks("vllm.pool.0"), 2);

    let mut too_large = reservation(Some(5));
    too_large.sequence.request_id = "request-2".to_string();
    too_large.sequence.sequence_id = "request-2".to_string();
    too_large.groups[0].token_capacity = 48;
    assert!(matches!(
        coordinator.reserve("vllm:test:scheduler", &too_large),
        Err(KvContractError::CapacityExhausted { .. })
    ));
}

#[test]
fn stale_lease_returns_capacity_to_the_authority() {
    use kapsl_kv_abi::KvCoordinator as _;

    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new(memory.clone(), Duration::from_millis(5)).unwrap();
    coordinator.register(&registration()).unwrap();
    coordinator
        .reserve("vllm:test:scheduler", &reservation(Some(5)))
        .unwrap();
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(coordinator.expire_stale(), 1);
    assert_eq!(coordinator.lease_count(), 0);
    assert!(memory
        .snapshot()
        .rows
        .iter()
        .all(|row| !row.owner.is_external_kv()));
}

#[test]
fn registration_and_ttl_fail_closed_without_bounded_authority() {
    use kapsl_kv_abi::KvCoordinator as _;

    let memory = test_memory();
    let coordinator = ExternalKvCoordinator::new(memory.clone(), Duration::from_secs(30)).unwrap();
    let mut cuda_registration = registration();
    cuda_registration.capacity_model.groups[0].memory_domains =
        vec![KvMemoryDomain::Cuda { device_id: 0 }];
    assert!(matches!(
        coordinator.register(&cuda_registration),
        Err(KvContractError::InvalidCapabilities { .. })
    ));
    assert!(matches!(
        coordinator.register(&shared_registration()),
        Err(KvContractError::InvalidCapabilities { .. })
    ));

    coordinator.register(&registration()).unwrap();
    assert!(matches!(
        coordinator.reserve("vllm:test:scheduler", &reservation(Some(30_001))),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert_eq!(coordinator.lease_count(), 0);
    assert!(memory
        .snapshot()
        .rows
        .iter()
        .all(|row| !row.owner.is_external_kv()));
}

#[cfg(unix)]
#[tokio::test]
async fn unix_server_dispatches_the_versioned_wire_envelope() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixStream;

    let coordinator = ExternalKvCoordinator::new(test_memory(), Duration::from_secs(30)).unwrap();
    let path = std::env::temp_dir().join(format!(
        "kapsl-kv-control-test-{}-{}.sock",
        std::process::id(),
        coordinator.next_lease_id.load(Ordering::Relaxed)
    ));
    let server = KvControlServer::bind(&path, coordinator.clone())
        .await
        .unwrap();
    let task = tokio::spawn(server.run());

    let envelope = KvControlRequestEnvelope {
        abi_version: KAPSL_KV_ABI_VERSION,
        request_id: "rpc-register".to_string(),
        request: KvControlRequest::Register {
            registration: registration(),
        },
    };
    let mut stream = UnixStream::connect(&path).await.unwrap();
    let mut frame = serde_json::to_vec(&envelope).unwrap();
    frame.push(b'\n');
    stream.write_all(&frame).await.unwrap();
    let mut reader = BufReader::new(stream);
    let mut response = Vec::new();
    reader.read_until(b'\n', &mut response).await.unwrap();
    let response: KvControlResponseEnvelope = serde_json::from_slice(&response).unwrap();
    assert_eq!(response.request_id, "rpc-register");
    assert!(matches!(
        response.response,
        KvControlResponse::Registered { .. }
    ));
    assert_eq!(coordinator.participant_count(), 1);

    task.abort();
    let _ = task.await;
}
