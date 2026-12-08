use super::LatencyWindow;
use super::LATENCY_WINDOW_CAPACITY;

#[test]
fn empty_window_reports_zero() {
    let window = LatencyWindow::default();
    assert_eq!(window.average_ms(), 0.0);
    assert_eq!(window.p99_ms(), 0.0);
}

#[test]
fn computes_average_and_nearest_rank_p99() {
    let mut window = LatencyWindow::default();
    for ms in 1..=100 {
        window.record(ms as f64);
    }
    assert!((window.average_ms() - 50.5).abs() < 1e-9);
    // Nearest-rank p99 of 1..=100 is rank ceil(0.99*100)=99 -> value 99.
    assert_eq!(window.p99_ms(), 99.0);
    assert_eq!(window.percentile_ms(0.5), 50.0);
    assert_eq!(window.percentile_ms(1.0), 100.0);
}

#[test]
fn discards_invalid_samples() {
    let mut window = LatencyWindow::default();
    window.record(f64::NAN);
    window.record(-5.0);
    window.record(f64::INFINITY);
    assert_eq!(window.average_ms(), 0.0);
    window.record(10.0);
    assert_eq!(window.average_ms(), 10.0);
}

#[test]
fn evicts_oldest_beyond_capacity() {
    let mut window = LatencyWindow::default();
    for _ in 0..LATENCY_WINDOW_CAPACITY {
        window.record(1.0);
    }
    // Newer, larger samples push out the old 1.0 values.
    for _ in 0..LATENCY_WINDOW_CAPACITY {
        window.record(9.0);
    }
    assert_eq!(window.average_ms(), 9.0);
}
