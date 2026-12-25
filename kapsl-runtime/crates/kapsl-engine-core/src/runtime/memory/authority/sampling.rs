//! What the authority is told about real memory use: process and GPU
//! samples, how fresh they are, and the pressure other processes add.

use super::ceiling_is_squeezed;
use crate::runtime::memory::device_limits::smooth_ceiling_bytes;
use crate::runtime::memory::{
    AuthorityAccounting, CeilingSample, CudaSamplingState, MemoryAuthority, MemoryDomain,
    MemoryPlan,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

impl MemoryAuthority {
    /// The monitor is about to sample the GPU every cycle. From now on, observed
    /// CUDA memory that stops refreshing is treated as stale (see
    /// [`CudaSamplingState`]); a sampler that never succeeds counts from here.
    pub(crate) fn expect_cuda_sampling(&self) {
        self.accounting
            .lock()
            .cuda_sampling_armed_at
            .get_or_insert_with(Instant::now);
    }

    /// Gate for a NEW model load's CUDA claims against the sampling state:
    /// refused outright when sampling has failed, and held to the room left
    /// after the safety margin while samples are stale. Not a request-time
    /// check: running models are never affected. Callers mark the refusal
    /// unreclaimable, since evicting a model cannot make samples fresh.
    pub(crate) fn check_cuda_load_sampling(&self, plan: &MemoryPlan) -> Result<(), String> {
        let state = self.cuda_sampling_state();
        if state == CudaSamplingState::Fresh {
            return Ok(());
        }
        let mut requested = HashMap::<usize, usize>::new();
        for claim in plan.claims().iter().filter(|claim| claim.bytes > 0) {
            if let MemoryDomain::Cuda { device_id } = claim.domain {
                let bytes = requested.entry(device_id).or_default();
                *bytes = bytes.saturating_add(claim.bytes);
            }
        }
        if requested.is_empty() {
            return Ok(());
        }
        let age = state.age().map_or(0, |age| age.as_secs());
        if matches!(state, CudaSamplingState::Failed { .. }) {
            return Err(format!(
                "GPU memory sampling has failed for {age}s, so observed device memory is unknown; no new CUDA load is admitted until sampling recovers"
            ));
        }
        let snapshot = self.snapshot();
        for (device_id, bytes) in requested {
            let domain = MemoryDomain::Cuda { device_id };
            let Some(row) = snapshot.domain(&domain) else {
                continue;
            };
            let room = state.clamp_available(row.available_bytes, row.budget_bytes);
            if bytes > room {
                return Err(format!(
                    "GPU memory samples are {age}s old, so a safety margin is held back on {domain}: requested={bytes} available={} after the margin (without it {}) budget={} bytes",
                    room, row.available_bytes, row.budget_bytes
                ));
            }
        }
        Ok(())
    }

    pub fn cuda_sampling_state(&self) -> CudaSamplingState {
        Self::sampling_state_of(&self.accounting.lock(), Instant::now())
    }

    fn sampling_state_of(accounting: &AuthorityAccounting, now: Instant) -> CudaSamplingState {
        let reference = accounting
            .cuda_last_observed_at
            .or(accounting.cuda_sampling_armed_at);
        CudaSamplingState::from_ages(
            reference.map(|at| now.checked_duration_since(at).unwrap_or_default()),
        )
    }

    pub(crate) fn observe_process_memory(&self, bytes: usize) {
        self.accounting
            .lock()
            .observed_domains
            .insert(MemoryDomain::Host, bytes);
    }

    pub(crate) fn observe_cuda_memory_total(&self, bytes: usize) {
        let devices: Vec<_> = self
            .device_domains
            .iter()
            .filter_map(|(&device_id, policy)| {
                matches!(policy.domain, MemoryDomain::Cuda { .. })
                    .then_some((device_id, policy.budget_bytes))
            })
            .collect();
        let total_budget = devices
            .iter()
            .map(|(_, budget)| *budget)
            .fold(0usize, usize::saturating_add);
        if total_budget == 0 {
            return;
        }
        let mut accounting = self.accounting.lock();
        accounting.cuda_last_observed_at = Some(Instant::now());
        let mut assigned = 0usize;
        for (index, (device_id, budget)) in devices.iter().enumerate() {
            let observed = if index + 1 == devices.len() {
                bytes.saturating_sub(assigned)
            } else {
                bytes.saturating_mul(*budget) / total_budget
            };
            assigned = assigned.saturating_add(observed);
            #[cfg(feature = "gpu-device-pool")]
            let observed = observed.saturating_sub(
                self.cuda
                    .as_ref()
                    .map(|manager| manager.pool_capacity_bytes(*device_id))
                    .unwrap_or(0),
            );
            accounting.observed_domains.insert(
                MemoryDomain::Cuda {
                    device_id: *device_id,
                },
                observed,
            );
        }
    }

    /// Observed CUDA bytes per device (engine id), from per-device sampling:
    /// this process's bytes on the device, or the device's used bytes minus other
    /// processes'. An idle device therefore reports its own near-zero figure
    /// instead of a share of every GPU's total. Devices without a domain are
    /// ignored; managed devices missing from `per_device` keep their last value.
    pub(crate) fn observe_cuda_memory_by_device(&self, per_device: &HashMap<usize, usize>) {
        let mut accounting = self.accounting.lock();
        if !per_device.is_empty() {
            accounting.cuda_last_observed_at = Some(Instant::now());
        }
        for (&device_id, policy) in &self.device_domains {
            if !matches!(policy.domain, MemoryDomain::Cuda { .. }) {
                continue;
            }
            let Some(&bytes) = per_device.get(&device_id) else {
                continue;
            };
            #[cfg(feature = "gpu-device-pool")]
            let bytes = bytes.saturating_sub(
                self.cuda
                    .as_ref()
                    .map(|manager| manager.pool_capacity_bytes(device_id))
                    .unwrap_or(0),
            );
            accounting
                .observed_domains
                .insert(MemoryDomain::Cuda { device_id }, bytes);
        }
    }

    /// Reconcile externally-observed device pressure into the authority. This
    /// is the only source of the live ceiling that is a CUDA domain's budget.
    pub(crate) fn reconcile_external_device_memory(
        &self,
        foreign: &HashMap<usize, usize>,
    ) -> Vec<CeilingSample> {
        let _operation = self.operations.lock();
        let mut changed = false;
        let mut samples = Vec::with_capacity(self.device_domains.len());
        {
            let mut live = self.live_ceiling.lock();
            for (&device_id, policy) in &self.device_domains {
                if !matches!(policy.domain, MemoryDomain::Cuda { .. }) {
                    continue;
                }
                let declared = policy.budget_bytes;
                let foreign_bytes = foreign.get(&device_id).copied().unwrap_or(0);
                let target = declared.saturating_sub(foreign_bytes);
                let atom = live
                    .entry(device_id)
                    .or_insert_with(|| Arc::new(AtomicUsize::new(declared)));
                let previous = atom.load(Ordering::Relaxed);
                let smoothed = smooth_ceiling_bytes(previous, target);
                if smoothed != previous {
                    atom.store(smoothed, Ordering::Relaxed);
                    changed = true;
                }
                samples.push(CeilingSample {
                    device_id,
                    foreign_bytes,
                    target_bytes: target,
                    smoothed_bytes: smoothed,
                    previous_bytes: previous,
                    squeezed: ceiling_is_squeezed(device_id, declared, smoothed),
                });
            }
        }
        if changed {
            log::debug!("[memory-authority] external device ceilings reconciled");
        }
        samples
    }

    pub(crate) fn foreign_pressure_active(&self) -> bool {
        let live = self.live_ceiling.lock();
        live.iter().any(|(device_id, value)| {
            self.device_domains.get(device_id).is_some_and(|policy| {
                ceiling_is_squeezed(
                    *device_id,
                    policy.budget_bytes,
                    value.load(Ordering::Relaxed),
                )
            })
        })
    }
}
