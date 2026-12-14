//! What the bridge reports about a request: its stages, its outcome
//! and the kind of error it ended with.

use crate::bridge::ManagedVllmBridgeError;
use crate::telemetry::VLLM_BACKEND;
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone)]
pub(crate) struct ManagedVllmBridgeTelemetry {
    metrics: kapsl_monitor::metrics::KapslMetrics,
    model: String,
    replica: String,
}

impl ManagedVllmBridgeTelemetry {
    pub(crate) fn new(
        metrics: kapsl_monitor::metrics::KapslMetrics,
        model: String,
        replica: impl ToString,
    ) -> Arc<Self> {
        Arc::new(Self {
            metrics,
            model,
            replica: replica.to_string(),
        })
    }

    pub(super) fn request(&self, mode: &'static str, streaming: bool) {
        self.metrics
            .managed_backend
            .bridge_requests_total
            .with_label_values(&[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                mode,
                if streaming { "true" } else { "false" },
            ])
            .inc();
    }

    pub(super) fn stage(&self, mode: &'static str, stage: &'static str, elapsed: Duration) {
        self.metrics
            .managed_backend
            .bridge_stage_seconds
            .with_label_values(&[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                mode,
                stage,
            ])
            .observe(elapsed.as_secs_f64());
    }

    pub(super) fn relayed(&self, mode: &'static str, bytes: usize) {
        let labels = &[
            VLLM_BACKEND,
            self.model.as_str(),
            self.replica.as_str(),
            mode,
        ];
        self.metrics
            .managed_backend
            .bridge_relayed_bytes_total
            .with_label_values(labels)
            .inc_by(u64::try_from(bytes).unwrap_or(u64::MAX));
        self.metrics
            .managed_backend
            .bridge_relayed_chunks_total
            .with_label_values(labels)
            .inc();
    }

    pub(super) fn stream_started(&self, mode: &'static str) {
        self.metrics
            .managed_backend
            .bridge_active_streams
            .with_label_values(&[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                mode,
            ])
            .inc();
    }

    pub(super) fn stream_finished(&self, mode: &'static str) {
        self.metrics
            .managed_backend
            .bridge_active_streams
            .with_label_values(&[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                mode,
            ])
            .dec();
    }

    pub(super) fn cancellation(&self, mode: &'static str) {
        self.metrics
            .managed_backend
            .bridge_cancellations_total
            .with_label_values(&[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                mode,
            ])
            .inc();
    }

    pub(super) fn error(&self, mode: &'static str, error: &ManagedVllmBridgeError) {
        self.metrics
            .managed_backend
            .bridge_upstream_errors_total
            .with_label_values(&[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                mode,
                bridge_error_kind(error),
            ])
            .inc();
    }

    pub(super) fn connection_attempt(&self) {
        self.metrics
            .managed_backend
            .bridge_connection_attempts_total
            .with_label_values(&[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                "async",
            ])
            .inc();
    }

    pub(super) fn connection_opened(&self) {
        self.metrics
            .managed_backend
            .bridge_open_connections
            .with_label_values(&[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                "async",
            ])
            .inc();
    }

    pub(super) fn connection_closed(&self) {
        self.metrics
            .managed_backend
            .bridge_open_connections
            .with_label_values(&[
                VLLM_BACKEND,
                self.model.as_str(),
                self.replica.as_str(),
                "async",
            ])
            .dec();
    }
}

fn bridge_error_kind(error: &ManagedVllmBridgeError) -> &'static str {
    match error {
        ManagedVllmBridgeError::HeaderTimeout => "header_timeout",
        ManagedVllmBridgeError::IdleBodyTimeout => "idle_timeout",
        ManagedVllmBridgeError::TotalTimeout => "total_timeout",
        ManagedVllmBridgeError::Cancelled => "cancelled",
        ManagedVllmBridgeError::UpstreamStatus { .. } => "upstream_status",
        ManagedVllmBridgeError::SseBufferExceeded { .. }
        | ManagedVllmBridgeError::ResponseBodyExceeded { .. } => "limit",
        ManagedVllmBridgeError::Body(_) => "body",
        ManagedVllmBridgeError::Request(_) => "transport",
        ManagedVllmBridgeError::InvalidEndpoint(_)
        | ManagedVllmBridgeError::InvalidPath(_)
        | ManagedVllmBridgeError::InvalidTimeout(_)
        | ManagedVllmBridgeError::InvalidLimit(_)
        | ManagedVllmBridgeError::BuildRequest(_) => "local",
    }
}
