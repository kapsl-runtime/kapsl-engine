//! Backend selection, signed pack management, and offline bundle support.

mod bundle;
pub mod http_client;
mod llama_cpp;
mod manager;
mod model_path;
mod native;
mod onnx;
pub(crate) mod request_profile;
mod selection;
#[cfg(test)]
mod test_package;

pub use bundle::*;
pub use llama_cpp::*;
pub use manager::*;
pub use model_path::*;
pub use native::*;
pub use onnx::*;
pub use selection::*;

/// `DeviceInfo::total_memory` is reported in KiB, while pack manifests and
/// memory-governance snapshots use bytes.
pub(crate) fn guarded_host_memory_bytes(total_memory_kib: u64, guard_percent: u64) -> u64 {
    total_memory_kib
        .saturating_mul(1024)
        .saturating_mul(100_u64.saturating_sub(guard_percent))
        .saturating_div(100)
}

#[cfg(test)]
mod tests {
    use super::guarded_host_memory_bytes;

    #[test]
    fn guarded_host_memory_converts_kib_to_bytes() {
        assert_eq!(
            guarded_host_memory_bytes(16 * 1024 * 1024, 10),
            16 * 1024 * 1024 * 1024 * 9 / 10
        );
    }
}
