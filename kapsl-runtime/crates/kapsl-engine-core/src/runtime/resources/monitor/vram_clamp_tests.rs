use super::aggregate_gpu_samples;

const MIB: f64 = 1024.0 * 1024.0;
const GIB: usize = 1024 * 1024 * 1024;

// One GPU reporting 4 GiB used of a 24 GiB physical card.
const ONE_GPU_CSV: &str = "30, 4096, 24576";

#[test]
fn no_cap_reports_physical_total() {
    let (util, used, total) = aggregate_gpu_samples(ONE_GPU_CSV, |_| None).unwrap();
    assert!((util - 0.30).abs() < 1e-9);
    assert_eq!(used, (4096.0 * MIB) as usize);
    // Physical 24 GiB is reported unchanged when no cap is configured.
    assert_eq!(total, (24576.0 * MIB) as usize);
}

#[test]
fn cap_clamps_reported_total_to_the_slice() {
    // An 8 GiB software-vGPU slice on the same 24 GiB card.
    let (_, _, total) = aggregate_gpu_samples(ONE_GPU_CSV, |_| Some(8 * GIB)).unwrap();
    assert_eq!(total, 8 * GIB);
}

#[test]
fn cap_larger_than_card_never_inflates_total() {
    // A cap above the physical card is ignored (clamp is a min).
    let (_, _, total) = aggregate_gpu_samples(ONE_GPU_CSV, |_| Some(64 * GIB)).unwrap();
    assert_eq!(total, (24576.0 * MIB) as usize);
}

#[test]
fn per_device_caps_are_applied_by_index() {
    // Two GPUs; only device 1 is capped to 8 GiB.
    let csv = "10, 2048, 24576\n20, 2048, 24576";
    let (_, _, total) = aggregate_gpu_samples(csv, |id| (id == 1).then_some(8 * GIB)).unwrap();
    // device 0 physical (24 GiB) + device 1 capped (8 GiB).
    assert_eq!(total, (24576.0 * MIB) as usize + 8 * GIB);
}
