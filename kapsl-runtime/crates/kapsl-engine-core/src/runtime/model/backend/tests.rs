use kapsl_hal::device::DeviceInfo;

mod tracked;

const MIB: usize = 1024 * 1024;

fn device_info() -> DeviceInfo {
    DeviceInfo {
        cpu_cores: 1,
        total_memory: 10 * 1024 * 1024,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: Vec::new(),
    }
}

/// The estimate stands in for a device the backend reports no weights on, so
/// it has to hold the weights an ONNX graph keeps in another file.
#[test]
fn the_estimate_of_an_onnx_model_holds_the_weights_beside_its_graph() {
    let graph = std::path::Path::new(crate::runtime::model::ONNX_WITH_EXTERNAL_DATA);
    let stored = std::fs::metadata(graph).unwrap().len() as usize + 1536;
    let estimate = super::estimated_model_memory(graph).unwrap();
    assert_eq!(estimate.session_bytes, stored * 5 / 4);
    assert_eq!(estimate.workspace_bytes, 256 * MIB);
}

#[test]
fn queue_waits_reach_the_models_histogram() {
    let registry = std::sync::Arc::new(prometheus::Registry::new());
    let metrics = kapsl_monitor::metrics::KapslMetrics::new(&registry);
    let observer = super::queue_wait_observer(7, &metrics);
    observer.observe_queue_wait(
        kapsl_scheduler::Priority::Throughput,
        "wire",
        std::time::Duration::from_millis(250),
    );
    let waits = metrics.queue_wait_hist.with_label_values(&["7"]);
    assert_eq!(waits.get_sample_count(), 1);
    assert!((waits.get_sample_sum() - 0.25).abs() < 1e-9);
    assert_eq!(
        metrics
            .queue_wait_hist
            .with_label_values(&["8"])
            .get_sample_count(),
        0
    );
}
