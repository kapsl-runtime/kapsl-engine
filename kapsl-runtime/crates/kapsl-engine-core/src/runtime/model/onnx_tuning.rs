//! ONNX Runtime session settings, as the operator configures them.
//!
//! The engine owns this type so the signed ONNX packs and isolated workers can
//! carry the settings without the embedded ONNX Runtime being compiled in.
//! Only the embedded route converts it into `kapsl_backends`'s own type.

/// ONNX Runtime session settings for one model. `None` leaves a setting to the
/// backend's default.
#[derive(Debug, Clone, Default)]
pub struct OnnxRuntimeTuning {
    pub memory_pattern: Option<bool>,
    pub disable_cpu_mem_arena: Option<bool>,
    pub session_buckets: Option<usize>,
    pub bucket_dim_granularity: Option<usize>,
    pub bucket_max_dims: Option<usize>,
    pub peak_concurrency_hint: Option<u32>,
    /// Intra-op threads of each ONNX Runtime session. A backend opens up to
    /// `peak_concurrency_hint` sessions, each with a thread pool of its own.
    pub intra_op_threads: Option<usize>,
}

#[cfg(feature = "embedded-backends")]
impl From<&OnnxRuntimeTuning> for kapsl_backends::OnnxRuntimeTuning {
    fn from(tuning: &OnnxRuntimeTuning) -> Self {
        Self {
            memory_pattern: tuning.memory_pattern,
            disable_cpu_mem_arena: tuning.disable_cpu_mem_arena,
            session_buckets: tuning.session_buckets,
            bucket_dim_granularity: tuning.bucket_dim_granularity,
            bucket_max_dims: tuning.bucket_max_dims,
            peak_concurrency_hint: tuning.peak_concurrency_hint,
            intra_op_threads: tuning.intra_op_threads,
        }
    }
}
