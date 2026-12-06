//! The vocabulary the memory modules share: which domain a byte belongs to,
//! what class of allocation it is, and which model or replica owns it.

use crate::runtime::memory::{normalize_provider_name, MemoryClaim};
use kapsl_engine_api::{
    MemoryAllocationClass as BackendMemoryAllocationClass, MemoryDomain as BackendMemoryDomain,
};
use std::fmt;

/// An independently-budgeted memory domain.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum MemoryDomain {
    Host,
    HostPinned {
        provider: String,
        device_id: Option<usize>,
    },
    HostMapped {
        provider: String,
        device_id: Option<usize>,
    },
    Cuda {
        device_id: usize,
    },
    /// A provider that is not managed by the host or CUDA allocators.
    Provider {
        provider: String,
        device_id: Option<usize>,
    },
}

impl fmt::Display for MemoryDomain {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Host => formatter.write_str("host"),
            Self::HostPinned {
                provider,
                device_id: Some(device_id),
            } => write!(formatter, "host-pinned:{provider}:{device_id}"),
            Self::HostPinned {
                provider,
                device_id: None,
            } => write!(formatter, "host-pinned:{provider}"),
            Self::HostMapped {
                provider,
                device_id: Some(device_id),
            } => write!(formatter, "host-mapped:{provider}:{device_id}"),
            Self::HostMapped {
                provider,
                device_id: None,
            } => write!(formatter, "host-mapped:{provider}"),
            Self::Cuda { device_id } => write!(formatter, "cuda:{device_id}"),
            Self::Provider {
                provider,
                device_id: Some(device_id),
            } => write!(formatter, "{provider}:{device_id}"),
            Self::Provider {
                provider,
                device_id: None,
            } => formatter.write_str(provider),
        }
    }
}

impl MemoryDomain {
    pub(super) fn from_backend(domain: &BackendMemoryDomain) -> Self {
        match domain {
            BackendMemoryDomain::Host => Self::Host,
            BackendMemoryDomain::HostPinned {
                provider,
                device_id,
            } => Self::HostPinned {
                provider: provider.clone(),
                device_id: *device_id,
            },
            BackendMemoryDomain::HostMapped {
                provider,
                device_id,
            } => Self::HostMapped {
                provider: provider.clone(),
                device_id: *device_id,
            },
            BackendMemoryDomain::Cuda { device_id } => Self::Cuda {
                device_id: *device_id,
            },
            BackendMemoryDomain::Provider {
                provider,
                device_id,
            } => {
                let provider = normalize_provider_name(provider);
                Self::Provider {
                    provider,
                    device_id: *device_id,
                }
            }
        }
    }

    pub(crate) fn for_provider(provider: &str, device_id: usize) -> Self {
        match normalize_provider_name(provider).as_str() {
            "cpu" => Self::Host,
            "cuda" | "tensorrt" => Self::Cuda { device_id },
            "metal" => Self::Provider {
                provider: "metal".to_string(),
                device_id: Some(device_id),
            },
            provider => Self::Provider {
                provider: provider.to_string(),
                device_id: Some(device_id),
            },
        }
    }
}

/// Why an allocation exists. Budgets and metrics can aggregate these without
/// knowing which backend produced them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MemoryAllocationClass {
    PersistentWeights,
    ModelSession,
    KvCache,
    TransientWorkspace,
    BlockTable,
    RequestTransient,
    ExternallyOwned,
    /// Per-process overhead owned by the runtime (CUDA context and the like).
    RuntimeOverhead,
}

impl MemoryAllocationClass {
    pub(super) fn from_backend(class: BackendMemoryAllocationClass) -> Self {
        match class {
            BackendMemoryAllocationClass::PersistentWeights => Self::PersistentWeights,
            BackendMemoryAllocationClass::ModelSession => Self::ModelSession,
            BackendMemoryAllocationClass::KvCache => Self::KvCache,
            BackendMemoryAllocationClass::TransientWorkspace => Self::TransientWorkspace,
            BackendMemoryAllocationClass::BlockTable => Self::BlockTable,
            BackendMemoryAllocationClass::RequestTransient => Self::RequestTransient,
            BackendMemoryAllocationClass::ExternallyOwned => Self::ExternallyOwned,
        }
    }
}

impl fmt::Display for MemoryAllocationClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::PersistentWeights => "persistent-weights",
            Self::ModelSession => "model-session",
            Self::KvCache => "kv-cache",
            Self::TransientWorkspace => "transient-workspace",
            Self::BlockTable => "block-table",
            Self::RequestTransient => "request-transient",
            Self::ExternallyOwned => "externally-owned",
            Self::RuntimeOverhead => "runtime-overhead",
        })
    }
}

/// Stable workload identity carried through every admission adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MemoryOwnerKind {
    Model,
    ExternalKv,
    /// The runtime process itself (CUDA context, library workspaces), not any
    /// model or participant it hosts.
    Runtime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MemoryOwner {
    kind: MemoryOwnerKind,
    pub(crate) model_id: u32,
    pub(crate) replica_id: u32,
}

impl MemoryOwner {
    pub(crate) const EXTERNAL_KV_BASE: u32 = 1 << 31;
    /// Runtime-owned rows live in their own id range (below external KV, far
    /// above real model ids) so they can never be mistaken for a model.
    pub(crate) const RUNTIME_BASE: u32 = 1 << 30;

    pub(crate) const fn new(model_id: u32, replica_id: u32) -> Self {
        Self {
            kind: MemoryOwnerKind::Model,
            model_id,
            replica_id,
        }
    }

    pub(crate) fn external_kv(participant_slot: u32) -> Option<Self> {
        (participant_slot < Self::EXTERNAL_KV_BASE).then_some(Self {
            kind: MemoryOwnerKind::ExternalKv,
            model_id: Self::EXTERNAL_KV_BASE | participant_slot,
            replica_id: 0,
        })
    }

    /// The runtime's own per-process overhead on one accelerator device.
    pub(crate) const fn runtime(device_id: u32) -> Self {
        Self {
            kind: MemoryOwnerKind::Runtime,
            model_id: Self::RUNTIME_BASE | (device_id & (Self::RUNTIME_BASE - 1)),
            replica_id: 0,
        }
    }

    pub(crate) const fn is_runtime(self) -> bool {
        matches!(self.kind, MemoryOwnerKind::Runtime)
    }

    /// Device id of a runtime-owned row.
    pub(crate) const fn runtime_device(self) -> Option<u32> {
        if self.is_runtime() {
            Some(self.model_id & !Self::RUNTIME_BASE)
        } else {
            None
        }
    }

    pub(crate) const fn is_external_kv(self) -> bool {
        matches!(self.kind, MemoryOwnerKind::ExternalKv)
    }

    pub(crate) const fn external_kv_slot(self) -> Option<u32> {
        if self.is_external_kv() {
            Some(self.model_id & !Self::EXTERNAL_KV_BASE)
        } else {
            None
        }
    }
}

impl fmt::Display for MemoryOwner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(slot) = self.external_kv_slot() {
            write!(formatter, "external KV participant {slot}")
        } else if let Some(device) = self.runtime_device() {
            write!(formatter, "runtime (device {device})")
        } else {
            write!(
                formatter,
                "model {} replica {}",
                self.model_id, self.replica_id
            )
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct MemoryRowKey {
    pub(super) domain: MemoryDomain,
    pub(super) owner: MemoryOwner,
    pub(super) class: MemoryAllocationClass,
}

impl MemoryRowKey {
    pub(super) fn from_claim(claim: &MemoryClaim) -> Self {
        Self {
            domain: claim.domain.clone(),
            owner: claim.owner,
            class: claim.class,
        }
    }
}

#[cfg(any(feature = "gpu-device-pool", test))]
pub(crate) fn classify_external_allocation(allocation_id: &str) -> MemoryAllocationClass {
    let lowered = allocation_id.to_ascii_lowercase();
    if lowered.contains("block-table") || lowered.contains("block_table") {
        MemoryAllocationClass::BlockTable
    } else if lowered.contains("scratch") || lowered.contains("workspace") {
        MemoryAllocationClass::TransientWorkspace
    } else if lowered.contains("kv") || lowered.contains("past") || lowered.contains("present") {
        MemoryAllocationClass::KvCache
    } else if lowered.contains("session") {
        MemoryAllocationClass::ModelSession
    } else if lowered.contains("weight")
        || lowered.contains("model")
        || lowered.contains("gguf")
        || lowered.contains("native")
    {
        MemoryAllocationClass::PersistentWeights
    } else {
        MemoryAllocationClass::ExternallyOwned
    }
}
