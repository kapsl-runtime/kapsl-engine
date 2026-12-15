use super::{evaluate_authority_pressure_state, RuntimePressureConfig, RuntimePressureState};
use crate::runtime::memory::{MemoryDomain, MemoryDomainSnapshot, MemorySnapshot};

/// One GPU with a budget of 1000 bytes, `used` of them taken.
fn gpu_memory(used: usize) -> MemorySnapshot {
    MemorySnapshot {
        rows: Vec::new(),
        domains: vec![MemoryDomainSnapshot {
            domain: MemoryDomain::Cuda { device_id: 0 },
            budget_bytes: 1000,
            planned_bytes: 0,
            reserved_bytes: 0,
            committed_bytes: 0,
            observed_bytes: used,
            available_bytes: 1000 - used,
        }],
        foreign_pressure_active: false,
    }
}

#[test]
fn a_busy_gpu_with_free_memory_is_no_emergency_by_default() {
    // One chat is enough to hold a GPU at 100 %. Emergency cuts replies to
    // 128 tokens and refuses throughput requests, so it must mean a shortage.
    let config = RuntimePressureConfig::from_env();
    let state = evaluate_authority_pressure_state(&gpu_memory(500), 1.0, &config);
    assert_eq!(state, RuntimePressureState::Conserve);
    assert_eq!(config.max_new_tokens_cap(state), None);
}

#[test]
fn full_gpu_memory_is_an_emergency_however_busy_the_gpu_is() {
    let config = RuntimePressureConfig::from_env();
    for utilization in [0.0, 1.0] {
        assert_eq!(
            evaluate_authority_pressure_state(&gpu_memory(960), utilization, &config),
            RuntimePressureState::Emergency
        );
    }
}

#[test]
fn an_operator_threshold_makes_a_busy_gpu_an_emergency() {
    let config = RuntimePressureConfig {
        gpu_util_emergency_ratio: Some(0.95),
        ..RuntimePressureConfig::from_env()
    };
    let state =
        |utilization| evaluate_authority_pressure_state(&gpu_memory(500), utilization, &config);
    assert_eq!(state(0.94), RuntimePressureState::Conserve);
    assert_eq!(state(0.95), RuntimePressureState::Emergency);
}
