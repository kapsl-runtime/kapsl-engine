use super::CotenancyCeilingExporter;
use crate::runtime::memory::CeilingSample;

const GIB: usize = 1024 * 1024 * 1024;

fn gauge_value(registry: &prometheus::Registry, name: &str, device: &str) -> Option<i64> {
    registry
        .gather()
        .iter()
        .find(|family| family.name() == name)?
        .get_metric()
        .iter()
        .find(|metric| {
            metric
                .get_label()
                .iter()
                .any(|label| label.name() == "device" && label.value() == device)
        })
        .map(|metric| metric.get_gauge().value() as i64)
}

#[test]
fn exports_ceiling_gauges_per_device_and_tracks_recovery() {
    let registry = prometheus::Registry::new();
    let mut exporter = CotenancyCeilingExporter::new(&registry);

    // A 12 GiB trainer squeezes device 0 to a 24 GiB ceiling.
    exporter.observe(&[CeilingSample {
        device_id: 0,
        foreign_bytes: 12 * GIB,
        target_bytes: 24 * GIB,
        smoothed_bytes: 24 * GIB,
        previous_bytes: 40 * GIB,
        squeezed: true,
    }]);
    let ceiling = |name: &str| gauge_value(&registry, name, "0");
    assert_eq!(
        ceiling("kapsl_cotenancy_kv_ceiling_bytes"),
        Some((24 * GIB) as i64)
    );
    assert_eq!(
        ceiling("kapsl_cotenancy_kv_ceiling_target_bytes"),
        Some((24 * GIB) as i64)
    );
    assert_eq!(
        ceiling("kapsl_cotenancy_foreign_vram_bytes"),
        Some((12 * GIB) as i64)
    );
    assert_eq!(ceiling("kapsl_cotenancy_squeeze_active"), Some(1));

    // Trainer exits: the smoothed gauge lags the target (grow-slow), which
    // is exactly the gap a dashboard should show, and the squeeze clears.
    exporter.observe(&[CeilingSample {
        device_id: 0,
        foreign_bytes: 0,
        target_bytes: 36 * GIB,
        smoothed_bytes: 27 * GIB,
        previous_bytes: 24 * GIB,
        squeezed: false,
    }]);
    assert_eq!(
        ceiling("kapsl_cotenancy_kv_ceiling_bytes"),
        Some((27 * GIB) as i64)
    );
    assert_eq!(
        ceiling("kapsl_cotenancy_kv_ceiling_target_bytes"),
        Some((36 * GIB) as i64)
    );
    assert_eq!(ceiling("kapsl_cotenancy_foreign_vram_bytes"), Some(0));
    assert_eq!(ceiling("kapsl_cotenancy_squeeze_active"), Some(0));
}
