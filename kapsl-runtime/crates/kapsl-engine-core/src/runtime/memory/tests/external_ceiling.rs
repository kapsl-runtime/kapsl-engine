//! The live ceiling of a CUDA domain: a configured cap bounds the device's
//! budget, and memory that other processes hold on the device lowers it at
//! once and gives it back slowly.

use crate::runtime::env::CUDA_DEVICE_MEMORY_LIMIT_ENV;
use crate::runtime::memory::tests::GIB;
use crate::runtime::memory::{effective_ceiling_bytes, MemoryAuthority, MemoryDomain};
use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
use std::collections::HashMap;
use std::sync::Arc;

fn cuda_device(id: usize, memory_mb: u64) -> Device {
    Device {
        id,
        name: format!("test-gpu-{id}"),
        backend: DeviceBackend::Cuda,
        memory_mb,
        compute_units: 1,
        pci_bus_id: None,
        partition_id: None,
        driver_version: None,
        cuda_version: None,
        compute_capability: None,
        utilization_gpu_pct: None,
        temperature_c: None,
        supports_fp16: true,
        supports_int8: true,
    }
}

/// An authority for one synthetic CUDA device; no device is touched.
fn authority_for(device: Device) -> Arc<MemoryAuthority> {
    let info = DeviceInfo {
        cpu_cores: 1,
        total_memory: 0,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: true,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: vec![device],
    };
    #[cfg(feature = "gpu-device-pool")]
    let authority = MemoryAuthority::new_accounting_only_for_test(&info).unwrap();
    #[cfg(not(feature = "gpu-device-pool"))]
    let authority = MemoryAuthority::new(&info).unwrap();
    authority
}

fn budget(authority: &MemoryAuthority, device_id: usize) -> usize {
    authority.domain_budget_bytes(&MemoryDomain::Cuda { device_id })
}

#[test]
fn a_device_without_a_cap_keeps_its_whole_budget() {
    // Device id 4242 has no per-device cap env, and the bare
    // CUDA_DEVICE_MEMORY_LIMIT / KAPSL_GPU_MEMORY_LIMIT_MB globals are never
    // set by any test, so the cooperative clamp is a no-op here.
    let authority = authority_for(cuda_device(4242, 24576));
    assert_eq!(
        budget(&authority, 4242),
        effective_ceiling_bytes(4242, 24 * GIB, 0)
    );
}

#[test]
fn a_configured_cap_bounds_the_device_budget() {
    // Unique device index so the per-device env never collides with other
    // tests running in parallel.
    let device_id = 4243;
    let var = format!("{CUDA_DEVICE_MEMORY_LIMIT_ENV}_{device_id}");
    std::env::set_var(&var, "8g");
    let authority = authority_for(cuda_device(device_id, 24576));
    std::env::remove_var(&var);
    // The budget is the 8 GiB slice, not the 24 GiB physical card.
    assert_eq!(
        budget(&authority, device_id),
        effective_ceiling_bytes(device_id, 8 * GIB, 0)
    );
}

#[test]
fn another_process_shrinks_the_budget_at_once_and_it_recovers_slowly() {
    // 40 GiB card, no cap env: the authority keeps a tenth as its reserve.
    let device_id = 4245;
    let authority = authority_for(cuda_device(device_id, 40 * 1024));
    assert_eq!(budget(&authority, device_id), 36 * GIB);

    // A 6 GiB trainer appears: 40 - 6 - 4 (reserve) = 30 GiB, and a shrink is
    // applied immediately (no damping on the safety side).
    authority.reconcile_external_device_memory(&HashMap::from([(device_id, 6 * GIB)]));
    assert_eq!(budget(&authority, device_id), 30 * GIB);

    // Trainer exits: the target recovers to 36 GiB but growth is damped to a
    // quarter of the gap: 30 + (36 - 30) / 4 = 31.5 GiB.
    authority.reconcile_external_device_memory(&HashMap::new());
    assert_eq!(budget(&authority, device_id), 30 * GIB + (6 * GIB) / 4);
}

#[test]
fn the_ceiling_samples_show_the_smoothing_gap_and_the_squeeze() {
    // Same 40 GiB card as the shrink/recover test; the returned samples must
    // mirror the stored arithmetic so metrics can't drift from behavior.
    let device_id = 4247;
    let authority = authority_for(cuda_device(device_id, 40 * 1024));

    // A 12 GiB trainer: target = 40 - 12 - 4 (reserve) = 24 GiB, shrink is
    // immediate so smoothed == target, and the device reads as squeezed —
    // the same predicate the autoscaler suppression uses.
    let samples =
        authority.reconcile_external_device_memory(&HashMap::from([(device_id, 12 * GIB)]));
    assert_eq!(samples.len(), 1);
    let sample = samples[0];
    assert_eq!(sample.device_id, device_id);
    assert_eq!(sample.foreign_bytes, 12 * GIB);
    assert_eq!(sample.target_bytes, 24 * GIB);
    assert_eq!(sample.smoothed_bytes, 24 * GIB);
    assert_eq!(sample.previous_bytes, 36 * GIB);
    assert!(sample.squeezed);
    assert_eq!(
        sample.squeezed,
        authority.snapshot().foreign_pressure_active
    );

    // Trainer exits: target snaps back to the 36 GiB idle ceiling but the
    // smoothed value only closes a quarter of the gap — the sample exposes
    // exactly that lag (24 + 12/4 = 27 GiB) while still reading squeezed.
    let samples = authority.reconcile_external_device_memory(&HashMap::new());
    let sample = samples[0];
    assert_eq!(sample.foreign_bytes, 0);
    assert_eq!(sample.target_bytes, 36 * GIB);
    assert_eq!(sample.previous_bytes, 24 * GIB);
    assert_eq!(sample.smoothed_bytes, 24 * GIB + 3 * GIB);
    assert!(sample.squeezed);

    // Once recovery converges the squeeze clears in the sample and in the
    // autoscaler signal together.
    let mut last = sample;
    for _ in 0..16 {
        last = authority.reconcile_external_device_memory(&HashMap::new())[0];
    }
    assert!(!last.squeezed);
    assert!(!authority.snapshot().foreign_pressure_active);
}

#[test]
fn foreign_pressure_tracks_the_squeeze_and_releases_with_hysteresis() {
    let device_id = 4246;
    let authority = authority_for(cuda_device(device_id, 40 * 1024));
    let pressure = || authority.snapshot().foreign_pressure_active;

    // Guard off / never refreshed → never "under pressure".
    assert!(!pressure());

    // Idle refresh (no co-tenant): the reserve alone must not read as
    // pressure, or the autoscaler would be permanently suppressed.
    authority.reconcile_external_device_memory(&HashMap::new());
    assert!(!pressure());

    // A 12 GiB trainer squeezes the ceiling well below 90% of idle.
    authority.reconcile_external_device_memory(&HashMap::from([(device_id, 12 * GIB)]));
    assert!(pressure());

    // Trainer exits: grow-slow recovery keeps pressure asserted for a few
    // ticks (scale-up hysteresis), then releases.
    authority.reconcile_external_device_memory(&HashMap::new());
    assert!(pressure());
    for _ in 0..16 {
        authority.reconcile_external_device_memory(&HashMap::new());
    }
    assert!(!pressure());
}
