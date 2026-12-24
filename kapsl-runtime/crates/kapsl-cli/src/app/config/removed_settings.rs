//! Environment variables that an earlier release read and this one does
//! not. Setting one changes nothing, so the operator is told at startup
//! instead of finding out from what the engine does.

/// A removed variable, the release that stopped reading it, and what to set
/// instead. The GPU quota variables were also read with a `_<device>`
/// suffix; that form is recognised for every entry.
const REMOVED_VARIABLES: &[(&str, &str, &str)] = &[
    (
        "KAPSL_GPU_ONNX_GUARANTEED_BYTES",
        "0.3.4",
        "KAPSL_GPU_PACK_GUARANTEED_BYTES=onnx=<bytes>",
    ),
    (
        "KAPSL_GPU_ONNX_MAX_BYTES",
        "0.3.4",
        "KAPSL_GPU_PACK_MAX_BYTES=onnx=<bytes>",
    ),
    (
        "KAPSL_GPU_GGUF_GUARANTEED_BYTES",
        "0.3.4",
        "KAPSL_GPU_PACK_GUARANTEED_BYTES=llama-cpp=<bytes>",
    ),
    (
        "KAPSL_GPU_GGUF_MAX_BYTES",
        "0.3.4",
        "KAPSL_GPU_PACK_MAX_BYTES=llama-cpp=<bytes>",
    ),
    (
        "KAPSL_GPU_NATIVE_GUARANTEED_BYTES",
        "0.3.4",
        "KAPSL_GPU_PACK_GUARANTEED_BYTES=<pack id>=<bytes>",
    ),
    (
        "KAPSL_GPU_NATIVE_MAX_BYTES",
        "0.3.4",
        "KAPSL_GPU_PACK_MAX_BYTES=<pack id>=<bytes>",
    ),
    (
        "KAPSL_ORT_MEMORY_PATTERN",
        "0.3.4",
        "onnx_tuning.memory_pattern in the onnx pack's settings (--pack-setting 'onnx_tuning={...}')",
    ),
    (
        "KAPSL_ORT_DISABLE_CPU_MEM_ARENA",
        "0.3.4",
        "onnx_tuning.disable_cpu_mem_arena in the onnx pack's settings (--pack-setting 'onnx_tuning={...}')",
    ),
    (
        "KAPSL_ORT_SESSION_BUCKETS",
        "0.3.4",
        "onnx_tuning.session_buckets in the onnx pack's settings (--pack-setting 'onnx_tuning={...}')",
    ),
    (
        "KAPSL_ORT_BUCKET_DIM_GRANULARITY",
        "0.3.4",
        "onnx_tuning.bucket_dim_granularity in the onnx pack's settings (--pack-setting 'onnx_tuning={...}')",
    ),
    (
        "KAPSL_ORT_BUCKET_MAX_DIMS",
        "0.3.4",
        "onnx_tuning.bucket_max_dims in the onnx pack's settings (--pack-setting 'onnx_tuning={...}')",
    ),
    (
        "KAPSL_MODEL_PEAK_CONCURRENCY",
        "0.3.4",
        "onnx_tuning.peak_concurrency_hint in the onnx pack's settings (--pack-setting 'onnx_tuning={...}')",
    ),
    (
        "KAPSL_ORT_INTRA_OP_THREADS",
        "0.3.4",
        "onnx_tuning.intra_op_threads in the onnx pack's settings (--pack-setting 'onnx_tuning={...}')",
    ),
];

/// Whether `variable` is the removed variable `removed`, for every device
/// or with a `_<device>` suffix.
fn is_form_of(variable: &str, removed: &str) -> bool {
    variable.strip_prefix(removed).is_some_and(|rest| {
        rest.is_empty()
            || rest.strip_prefix('_').is_some_and(|device| {
                !device.is_empty() && device.bytes().all(|b| b.is_ascii_digit())
            })
    })
}

/// One warning for each variable in `set` that was removed. `set` holds the
/// variables that have a value.
fn warnings<'a>(set: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut warnings = Vec::new();
    for variable in set {
        for (removed, release, instead) in REMOVED_VARIABLES {
            if is_form_of(variable, removed) {
                warnings.push(format!(
                    "{variable} is not read since Kapsl {release} and changes nothing; set {instead}"
                ));
            }
        }
    }
    warnings.sort();
    warnings
}

/// Warn about each removed variable that has a value: an empty one clears
/// it. Run once logging is set up.
pub(crate) fn warn_about_removed_variables() {
    let set: Vec<String> = std::env::vars_os()
        .filter(|(_, value)| !value.to_string_lossy().trim().is_empty())
        .filter_map(|(name, _)| name.into_string().ok())
        .collect();
    for warning in warnings(set.iter().map(String::as_str)) {
        log::warn!("{warning}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_removed_variable_that_is_set_is_named_with_what_replaces_it() {
        assert!(warnings(["KAPSL_GPU_PACK_MAX_BYTES", "PATH"]).is_empty());
        assert_eq!(
            warnings(["KAPSL_GPU_GGUF_MAX_BYTES"]),
            [
                "KAPSL_GPU_GGUF_MAX_BYTES is not read since Kapsl 0.3.4 and changes nothing; \
              set KAPSL_GPU_PACK_MAX_BYTES=llama-cpp=<bytes>"
            ]
        );
        // The per-device form is found too, and named as it was written.
        assert_eq!(
            warnings(["KAPSL_GPU_ONNX_GUARANTEED_BYTES_1"]),
            [
                "KAPSL_GPU_ONNX_GUARANTEED_BYTES_1 is not read since Kapsl 0.3.4 and changes \
              nothing; set KAPSL_GPU_PACK_GUARANTEED_BYTES=onnx=<bytes>"
            ]
        );
        // The ONNX Runtime settings of `kapsl run` are pack settings now.
        assert_eq!(
            warnings(["KAPSL_ORT_SESSION_BUCKETS"]),
            [
                "KAPSL_ORT_SESSION_BUCKETS is not read since Kapsl 0.3.4 and changes nothing; \
              set onnx_tuning.session_buckets in the onnx pack's settings \
              (--pack-setting 'onnx_tuning={...}')"
            ]
        );
        // A longer name that only starts with a removed one is not it.
        assert!(warnings(["KAPSL_GPU_ONNX_MAX_BYTES_X", "KAPSL_GPU_ONNX_MAX_BYTES_"]).is_empty());
    }

    #[test]
    fn each_removed_variable_is_listed_once() {
        let mut names: Vec<&str> = REMOVED_VARIABLES.iter().map(|(name, ..)| *name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), REMOVED_VARIABLES.len());
        assert!(names.iter().all(|name| name.starts_with("KAPSL_")));
    }
}
