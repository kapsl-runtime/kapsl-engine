//! Provider domains: the limits an operator sets per execution provider and
//! the ledger that accounts allocations the provider itself owns.

use crate::app::config::constants::PROVIDER_MEMORY_LIMITS_ENV;
use crate::runtime::memory::device_limits::parse_cuda_memory_limit;
use crate::runtime::memory::{
    MemoryAllocationClass, MemoryClaim, MemoryClaimSource, MemoryDomain, MemoryOwner,
};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

pub(super) fn normalize_provider_name(provider: &str) -> String {
    match provider.trim().to_ascii_lowercase().as_str() {
        "coreml" => "metal".to_string(),
        "dml" => "directml".to_string(),
        provider => provider.to_string(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct ProviderLimitKey {
    provider: String,
    device_id: Option<usize>,
}

impl ProviderLimitKey {
    pub(super) fn domain(&self) -> MemoryDomain {
        MemoryDomain::Provider {
            provider: self.provider.clone(),
            device_id: self.device_id,
        }
    }
}

/// Operator-declared hard ceilings for accounting-only provider adapters.
/// Exact device entries take precedence over provider-wide fallbacks.
#[derive(Debug, Clone, Default)]
pub(super) struct ProviderMemoryLimits {
    pub(super) bytes: HashMap<ProviderLimitKey, usize>,
}

impl ProviderMemoryLimits {
    pub(super) fn from_env() -> Result<Self, String> {
        let Some(raw) = std::env::var(PROVIDER_MEMORY_LIMITS_ENV)
            .ok()
            .filter(|value| !value.trim().is_empty())
        else {
            return Ok(Self::default());
        };
        Self::parse(&raw)
    }

    pub(super) fn parse(raw: &str) -> Result<Self, String> {
        let mut bytes = HashMap::new();
        for raw_entry in raw.split(',') {
            let entry = raw_entry.trim();
            if entry.is_empty() {
                continue;
            }
            let (raw_domain, raw_limit) = entry.split_once('=').ok_or_else(|| {
                format!(
                    "invalid {PROVIDER_MEMORY_LIMITS_ENV} entry `{entry}`; expected provider[:device]=size"
                )
            })?;
            let raw_domain = raw_domain.trim();
            let (provider, device_id) = match raw_domain.rsplit_once(':') {
                Some((provider, device)) => {
                    let device_id = device.trim().parse::<usize>().map_err(|_| {
                        format!(
                            "invalid provider device `{raw_domain}` in {PROVIDER_MEMORY_LIMITS_ENV}"
                        )
                    })?;
                    (provider, Some(device_id))
                }
                None => (raw_domain, None),
            };
            let provider = normalize_provider_name(provider);
            if provider.is_empty() {
                return Err(format!(
                    "empty provider name in {PROVIDER_MEMORY_LIMITS_ENV} entry `{entry}`"
                ));
            }
            if matches!(provider.as_str(), "cpu" | "cuda" | "tensorrt") {
                return Err(format!(
                    "{PROVIDER_MEMORY_LIMITS_ENV} does not configure `{provider}`; use the dedicated CPU/CUDA memory limit"
                ));
            }
            let limit = parse_cuda_memory_limit(raw_limit).ok_or_else(|| {
                format!(
                    "invalid provider memory size `{}` in {PROVIDER_MEMORY_LIMITS_ENV}; use a positive byte count or k/m/g suffix",
                    raw_limit.trim()
                )
            })?;
            let key = ProviderLimitKey {
                provider,
                device_id,
            };
            if bytes.insert(key.clone(), limit).is_some() {
                return Err(format!(
                    "duplicate provider memory limit for {} in {PROVIDER_MEMORY_LIMITS_ENV}",
                    key.domain()
                ));
            }
        }
        Ok(Self { bytes })
    }

    pub(super) fn limit_for_domain(&self, domain: &MemoryDomain) -> Option<usize> {
        let MemoryDomain::Provider {
            provider,
            device_id,
        } = domain
        else {
            return None;
        };
        self.bytes
            .get(&ProviderLimitKey {
                provider: normalize_provider_name(provider),
                device_id: *device_id,
            })
            .copied()
            .or_else(|| {
                self.bytes
                    .get(&ProviderLimitKey {
                        provider: normalize_provider_name(provider),
                        device_id: None,
                    })
                    .copied()
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ProviderAllocationKey {
    domain: MemoryDomain,
    allocation_id: String,
}

#[derive(Debug)]
struct ProviderAllocation {
    class: MemoryAllocationClass,
    bytes: usize,
    owners: HashMap<MemoryOwner, ProviderOwnership>,
}

#[derive(Debug, Clone, Copy)]
struct ProviderOwnership {
    refs: usize,
    bytes: usize,
}

pub(super) struct ProviderMemoryLedger {
    allocations: Mutex<HashMap<ProviderAllocationKey, ProviderAllocation>>,
    budgets: HashMap<MemoryDomain, usize>,
    next_transient_allocation: std::sync::atomic::AtomicU64,
}

impl Default for ProviderMemoryLedger {
    fn default() -> Self {
        Self::with_budgets(HashMap::new())
    }
}

impl ProviderMemoryLedger {
    pub(super) fn with_budgets(budgets: HashMap<MemoryDomain, usize>) -> Self {
        Self {
            allocations: Mutex::new(HashMap::new()),
            budgets,
            next_transient_allocation: AtomicU64::new(0),
        }
    }

    fn budget_for_domain(&self, domain: &MemoryDomain) -> Option<usize> {
        self.budgets.get(domain).copied().or_else(|| {
            let MemoryDomain::Provider { provider, .. } = domain else {
                return None;
            };
            self.budgets
                .get(&MemoryDomain::Provider {
                    provider: provider.clone(),
                    device_id: None,
                })
                .copied()
        })
    }

    fn domain_bytes(
        allocations: &HashMap<ProviderAllocationKey, ProviderAllocation>,
        domain: &MemoryDomain,
    ) -> usize {
        allocations
            .iter()
            .filter(|(key, _)| &key.domain == domain)
            .map(|(_, allocation)| allocation.bytes)
            .fold(0usize, usize::saturating_add)
    }

    fn enforce_budget(
        &self,
        allocations: &HashMap<ProviderAllocationKey, ProviderAllocation>,
        domain: &MemoryDomain,
        current_allocation_bytes: usize,
        target_allocation_bytes: usize,
    ) -> Result<(), String> {
        let Some(budget) = self.budget_for_domain(domain) else {
            return Ok(());
        };
        let current = Self::domain_bytes(allocations, domain);
        let projected = current
            .saturating_sub(current_allocation_bytes)
            .saturating_add(target_allocation_bytes);
        if projected > budget {
            return Err(format!(
                "provider memory admission rejected in {domain}: current={current} allocation_current={current_allocation_bytes} allocation_target={target_allocation_bytes} projected={projected} budget={budget} bytes"
            ));
        }
        Ok(())
    }

    pub(super) fn reserve(
        self: &Arc<Self>,
        claim: &MemoryClaim,
    ) -> Result<Option<ProviderMemoryLease>, String> {
        let MemoryDomain::Provider { .. } = claim.domain else {
            return Ok(None);
        };
        if claim.bytes == 0 {
            return Ok(None);
        }
        let mut allocation_id = match &claim.source {
            MemoryClaimSource::External { allocation_id } => allocation_id.clone(),
            MemoryClaimSource::Runtime { allocation_id } => {
                allocation_id.clone().unwrap_or_else(|| {
                    format!(
                        "runtime:{}:{}:{}",
                        claim.owner.model_id, claim.owner.replica_id, claim.class
                    )
                })
            }
        };
        if claim.class == MemoryAllocationClass::RequestTransient {
            use std::sync::atomic::Ordering;
            allocation_id = format!(
                "{}:request:{}",
                allocation_id,
                self.next_transient_allocation
                    .fetch_add(1, Ordering::Relaxed)
            );
        }
        let key = ProviderAllocationKey {
            domain: claim.domain.clone(),
            allocation_id,
        };
        let mut allocations = self.allocations.lock();
        if let Some(existing) = allocations.get(&key) {
            if existing.class != claim.class {
                return Err(format!(
                    "provider allocation `{}` in {} is already classified as {}, not {} for {}",
                    key.allocation_id, key.domain, existing.class, claim.class, claim.owner
                ));
            }
            let current_owner_bytes = existing
                .owners
                .get(&claim.owner)
                .map(|ownership| ownership.bytes)
                .unwrap_or(0);
            let target_owner_bytes = current_owner_bytes.saturating_add(claim.bytes);
            let other_owner_bytes = existing
                .owners
                .iter()
                .filter(|(owner, _)| **owner != claim.owner)
                .map(|(_, ownership)| ownership.bytes)
                .max()
                .unwrap_or(0);
            let target_allocation_bytes = target_owner_bytes.max(other_owner_bytes);
            self.enforce_budget(
                &allocations,
                &key.domain,
                existing.bytes,
                target_allocation_bytes,
            )?;
            let existing = allocations
                .get_mut(&key)
                .expect("provider allocation checked above");
            let ownership = existing
                .owners
                .entry(claim.owner)
                .or_insert(ProviderOwnership { refs: 0, bytes: 0 });
            ownership.refs = ownership.refs.saturating_add(1);
            ownership.bytes = ownership.bytes.saturating_add(claim.bytes);
            existing.bytes = existing
                .owners
                .values()
                .map(|owner| owner.bytes)
                .max()
                .unwrap_or(0);
        } else {
            self.enforce_budget(&allocations, &key.domain, 0, claim.bytes)?;
            let mut owners = HashMap::new();
            owners.insert(
                claim.owner,
                ProviderOwnership {
                    refs: 1,
                    bytes: claim.bytes,
                },
            );
            allocations.insert(
                key.clone(),
                ProviderAllocation {
                    class: claim.class,
                    bytes: claim.bytes,
                    owners,
                },
            );
        }
        Ok(Some(ProviderMemoryLease {
            ledger: Arc::clone(self),
            key,
            owner: claim.owner,
            class: claim.class,
            bytes: claim.bytes,
        }))
    }

    fn release(&self, key: &ProviderAllocationKey, owner: MemoryOwner, bytes: usize) {
        let mut allocations = self.allocations.lock();
        let remove = allocations.get_mut(key).is_some_and(|allocation| {
            let remove_owner = allocation.owners.get_mut(&owner).is_some_and(|ownership| {
                ownership.refs = ownership.refs.saturating_sub(1);
                ownership.bytes = ownership.bytes.saturating_sub(bytes);
                ownership.refs == 0 || ownership.bytes == 0
            });
            if remove_owner {
                allocation.owners.remove(&owner);
            }
            allocation.bytes = allocation
                .owners
                .values()
                .map(|owner| owner.bytes)
                .max()
                .unwrap_or(0);
            allocation.owners.is_empty()
        });
        if remove {
            allocations.remove(key);
        }
    }

    fn resize(
        &self,
        key: &ProviderAllocationKey,
        owner: MemoryOwner,
        current_bytes: usize,
        target_bytes: usize,
    ) -> Result<(), String> {
        let mut allocations = self.allocations.lock();
        let allocation = allocations.get(key).ok_or_else(|| {
            format!(
                "provider allocation `{}` in {} no longer exists for {}",
                key.allocation_id, key.domain, owner
            )
        })?;
        let ownership = allocation.owners.get(&owner).ok_or_else(|| {
            format!(
                "provider allocation `{}` in {} is not owned by {}",
                key.allocation_id, key.domain, owner
            )
        })?;
        let target_owner_bytes = ownership
            .bytes
            .saturating_sub(current_bytes)
            .saturating_add(target_bytes);
        let other_owner_bytes = allocation
            .owners
            .iter()
            .filter(|(candidate, _)| **candidate != owner)
            .map(|(_, ownership)| ownership.bytes)
            .max()
            .unwrap_or(0);
        let target_allocation_bytes = target_owner_bytes.max(other_owner_bytes);
        self.enforce_budget(
            &allocations,
            &key.domain,
            allocation.bytes,
            target_allocation_bytes,
        )?;
        let allocation = allocations
            .get_mut(key)
            .expect("provider allocation checked above");
        let ownership = allocation
            .owners
            .get_mut(&owner)
            .expect("provider ownership checked above");
        ownership.bytes = target_owner_bytes;
        allocation.bytes = allocation
            .owners
            .values()
            .map(|owner| owner.bytes)
            .max()
            .unwrap_or(0);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn allocation_count(&self) -> usize {
        self.allocations.lock().len()
    }
}

pub(super) struct ProviderMemoryLease {
    ledger: Arc<ProviderMemoryLedger>,
    key: ProviderAllocationKey,
    owner: MemoryOwner,
    class: MemoryAllocationClass,
    bytes: usize,
}

impl ProviderMemoryLease {
    pub(super) fn matches(&self, claim: &MemoryClaim) -> bool {
        self.key.domain == claim.domain && self.owner == claim.owner && self.class == claim.class
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) fn resize(&mut self, target_bytes: usize) -> Result<(), String> {
        self.ledger
            .resize(&self.key, self.owner, self.bytes, target_bytes)?;
        self.bytes = target_bytes;
        Ok(())
    }
}

impl Drop for ProviderMemoryLease {
    fn drop(&mut self) {
        self.ledger.release(&self.key, self.owner, self.bytes);
    }
}
