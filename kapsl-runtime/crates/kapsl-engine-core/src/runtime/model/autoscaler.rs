//! Autoscaler task wiring around the model runtime facade.

use crate::runtime::model::pack_replica::pack_replica_limit;
use crate::runtime::model::serving_backend::serving_backend_strategy_for_device;
use crate::runtime::model::ModelRuntime;
use crate::runtime::resources::{CpuThreadBudget, CPU_THREADS_PER_REPLICA_ENV, GGUF_THREADS_ENV};
use kapsl_core::{AutoScaler, ModelInfo, ModelStatus};
use kapsl_engine_api::EngineMetrics;
use kapsl_scheduler::ReplicaScheduler;
use parking_lot::RwLock;
use std::sync::Arc;

pub struct AutoScalerTaskConfig {
    pub auto_scaler: Arc<RwLock<AutoScaler>>,
    pub model_runtime: Arc<ModelRuntime>,
}

pub fn spawn_auto_scaler_task(config: AutoScalerTaskConfig) -> tokio::task::JoinHandle<()> {
    let AutoScalerTaskConfig {
        auto_scaler: auto_scaler_clone,
        model_runtime,
    } = config;
    let models_for_scaler = model_runtime.models().clone();
    let shared_metrics_for_scaler = model_runtime.shared_metrics().clone();

    tokio::spawn(async move {
        use std::time::Duration;
        let mut interval = tokio::time::interval(Duration::from_secs(10));
        let mut last_check = std::time::Instant::now();
        // Models already told once that they stay at a single replica.
        let mut single_replica_notified = std::collections::HashSet::new();
        // CPU models already told once that the thread budget holds them back.
        let mut cpu_capped_notified = std::collections::HashSet::new();
        // Models already told once that their backend pack runs no more
        // replicas.
        let mut pack_capped_notified = std::collections::HashSet::new();

        loop {
            interval.tick().await;
            let elapsed = last_check.elapsed();
            last_check = std::time::Instant::now();

            // Check each model for scaling needs
            for model_info in models_for_scaler.registry().list() {
                let base_model_id = model_info.base_model_id;

                // Only process primary models (not replicas)
                if model_info.replica_id != 0 {
                    continue;
                }

                let current_replicas = models_for_scaler
                    .registry()
                    .count_active_replicas(base_model_id)
                    as u32;

                // Calculate pool state and update metrics.
                let (total_queue_depth, healthy_replicas, pool_metrics) = if let Some(pool) =
                    models_for_scaler.pool(base_model_id)
                {
                    let (high, low) = pool.get_queue_depth();
                    let healthy = pool.get_healthy_replica_count();
                    let metrics = pool.get_metrics();

                    // Update pool metrics
                    let model_id_str = base_model_id.to_string();
                    shared_metrics_for_scaler
                        .pool_active_replicas
                        .with_label_values(&[&model_id_str])
                        .set(current_replicas as i64);
                    shared_metrics_for_scaler
                        .pool_queue_depth_high
                        .with_label_values(&[&model_id_str])
                        .set(high as i64);
                    shared_metrics_for_scaler
                        .pool_queue_depth_low
                        .with_label_values(&[&model_id_str])
                        .set(low as i64);
                    shared_metrics_for_scaler
                        .pool_healthy_replicas
                        .with_label_values(&[&model_id_str])
                        .set(healthy as i64);

                    // kapsl-monitor owns the EngineMetrics -> Prometheus mapping.
                    // Keeping that translation in one place makes newly added
                    // engine fields visible to every runtime caller together.
                    // Some series carry the backend: the pack that serves the
                    // model, or the package's framework where no pack
                    // manifest describes the route.
                    let backend = models_for_scaler
                        .serving_pack(base_model_id)
                        .map_or_else(|| model_info.framework.clone(), |pack| pack.backend.clone());
                    shared_metrics_for_scaler.set_engine_metrics(&backend, &model_id_str, &metrics);

                    (high + low, healthy as u32, Some(metrics))
                } else {
                    (0, 0, None)
                };
                let metrics_available = pool_metrics.is_some();

                // Check for scale-up
                let (should_scale_up, scale_up_enforces_minimum, minimum_replicas) = {
                    let mut auto_scaler = auto_scaler_clone.write();
                    let minimum_replicas = auto_scaler.get_policy(base_model_id).min_replicas;
                    let decision = auto_scaler.should_scale_up(
                        base_model_id,
                        current_replicas,
                        healthy_replicas,
                        total_queue_depth,
                        elapsed,
                        metrics_available,
                    );
                    let enforces_minimum = current_replicas >= 1
                        && current_replicas < minimum_replicas
                        && decision.is_some_and(|target| target >= minimum_replicas);
                    (decision, enforces_minimum, minimum_replicas)
                };

                if let Some(target_replicas) = should_scale_up {
                    if !autoscaler_may_add_replica(&model_info) {
                        if single_replica_notified.insert(base_model_id) {
                            log::warn!(
                                "Auto-scaler: managed SGLang model {} stays at one replica (policy wanted {}); a second SGLang replica is not supported in this release",
                                base_model_id,
                                target_replicas,
                            );
                        }
                        continue;
                    }
                    let live_resize_headroom =
                        model_runtime.has_in_place_kv_headroom(&model_info, base_model_id);
                    if healthy_replicas == current_replicas
                        && should_defer_process_replication(
                            &model_info,
                            pool_metrics.as_ref(),
                            live_resize_headroom,
                            scale_up_enforces_minimum,
                        )
                    {
                        let (active, target) = pool_metrics.as_ref().map_or((0, 0), |metrics| {
                            (metrics.kv_cache_sequences, metrics.batch_size)
                        });
                        log::info!(
                            "Auto-scaler: deferring managed {} model {} process replication; internal continuous batching has {}/{} active sequences (live_resize_headroom={})",
                            model_info.device,
                            base_model_id,
                            active,
                            target,
                            live_resize_headroom,
                        );
                        continue;
                    }
                    // Queue depth driven by a co-tenant squeezing the GPU is not
                    // load growth: a new replica would land on the same starved
                    // device and thrash. Skip and re-evaluate next tick — the
                    // ceiling's grow-slow recovery provides the hysteresis.
                    let memory_snapshot = model_runtime.memory_snapshot();
                    if memory_snapshot.foreign_pressure_active {
                        log::warn!(
                            "Auto-scaler: model {} queue depth {} exceeds threshold, but a \
                             co-tenant GPU process is limiting the KV ceiling; suppressing \
                             scale-up from {} to {} replicas",
                            base_model_id,
                            total_queue_depth,
                            current_replicas,
                            target_replicas
                        );
                        continue;
                    }
                    let capped_target = memory_snapshot.cap_replica_target(
                        base_model_id,
                        current_replicas,
                        target_replicas,
                    );
                    if capped_target < target_replicas {
                        log::warn!(
                        "Auto-scaler: Capping model {} scale-up target {} -> {} due to memory headroom",
                        base_model_id,
                        target_replicas,
                        capped_target
                    );
                    }
                    // Every CPU replica runs threads of its own, so replicas
                    // past the CPU thread budget would only compete for the
                    // same cores.
                    let cpu_threads = model_runtime.cpu_threads();
                    let cpu_target = cap_cpu_replica_target(
                        &model_info,
                        current_replicas,
                        capped_target,
                        minimum_replicas,
                        cpu_threads,
                    );
                    if cpu_target < capped_target && cpu_capped_notified.insert(base_model_id) {
                        let replica_threads = cpu_replica_threads(&model_info, cpu_threads);
                        log::warn!(
                            "Auto-scaler: CPU model {} stays at {} replica(s) (policy wanted {}): they run {} of {} CPU threads and another replica needs {}; lower {} (or {} for a GGUF model) to run more, smaller replicas",
                            base_model_id,
                            cpu_target.max(current_replicas),
                            capped_target,
                            (current_replicas as usize).saturating_mul(replica_threads),
                            cpu_threads.total(),
                            replica_threads,
                            CPU_THREADS_PER_REPLICA_ENV,
                            GGUF_THREADS_ENV,
                        );
                    }
                    // A backend pack may run only so many replicas of a model.
                    let pack_limit = models_for_scaler
                        .serving_pack(base_model_id)
                        .and_then(|pack| pack_replica_limit(&pack));
                    let capped_target = match pack_limit {
                        Some(limit) if limit < cpu_target => {
                            if pack_capped_notified.insert(base_model_id) {
                                log::warn!(
                                    "Auto-scaler: model {} stays at {} replica(s) (policy wanted {}): its backend pack runs at most {} of a model",
                                    base_model_id,
                                    limit.max(current_replicas),
                                    cpu_target,
                                    limit,
                                );
                            }
                            limit
                        }
                        _ => cpu_target,
                    };

                    if capped_target <= current_replicas {
                        continue;
                    }

                    let replicas_to_add = capped_target.saturating_sub(current_replicas);
                    log::info!(
                    "Auto-scaler: Model {} queue depth {} exceeds threshold, scaling from {} to {} replicas",
                    base_model_id, total_queue_depth, current_replicas, capped_target
                );

                    for _ in 0..replicas_to_add {
                        // Lifecycle operations for one model are serialized so
                        // stop/remove/swap cannot interleave with replica load.
                        let _operation = models_for_scaler.lock_lifecycle(base_model_id).await;
                        let Some(model_path) = models_for_scaler.model_path(base_model_id) else {
                            continue;
                        };
                        if models_for_scaler.pool(base_model_id).is_none() {
                            continue;
                        }

                        // Get existing replica IDs to avoid collision
                        let replicas = models_for_scaler.registry().list_replicas(base_model_id);
                        let existing_replica_ids: Vec<u32> =
                            replicas.iter().map(|r| r.replica_id).collect();

                        let next_replica_id = auto_scaler_clone
                            .read()
                            .get_next_replica_id(base_model_id, &existing_replica_ids);
                        let unique_id = models_for_scaler.next_replica_unique_id();

                        match model_runtime
                            .scale_up_model(base_model_id, next_replica_id, unique_id, &model_path)
                            .await
                        {
                            Ok((scheduler, handle)) => {
                                // Add new replica to the pool
                                // Clone the pool to avoid holding the lock across await
                                let pool = models_for_scaler.pool(base_model_id);
                                if let Some(pool) = pool {
                                    pool.add_replica(next_replica_id, scheduler);
                                }
                                // Register engine handle for hot-swap
                                models_for_scaler.add_swap_handle(base_model_id, handle);
                            }
                            Err(e) => {
                                log::error!("Failed to scale up model {}: {}", base_model_id, e);
                            }
                        }
                    }

                    // Do not evaluate scale-down in the same cycle after scale-up.
                    continue;
                }

                // Check for scale-down
                let should_scale_down = auto_scaler_clone.write().should_scale_down(
                    base_model_id,
                    current_replicas,
                    healthy_replicas,
                    total_queue_depth,
                    elapsed,
                    metrics_available,
                );

                if let Some(target_replicas) = should_scale_down {
                    let replicas_to_remove = current_replicas.saturating_sub(target_replicas);
                    log::info!(
                    "Auto-scaler: Model {} queue depth {} below threshold, scaling from {} to {} replicas",
                    base_model_id, total_queue_depth, current_replicas, target_replicas
                );

                    // Remove replicas (highest replica_id first)
                    let replicas = models_for_scaler.registry().list_replicas(base_model_id);
                    let mut replica_ids: Vec<_> = replicas
                        .iter()
                        .filter(|r| r.replica_id > 0 && r.status == ModelStatus::Active)
                        .map(|r| (r.replica_id, r.id))
                        .collect();
                    replica_ids.sort_by_key(|a| std::cmp::Reverse(a.0)); // Sort descending

                    for (replica_id, unique_id) in
                        replica_ids.iter().take(replicas_to_remove as usize)
                    {
                        let _operation = models_for_scaler.lock_lifecycle(base_model_id).await;
                        if let Err(e) = model_runtime
                            .scale_down_model(base_model_id, *replica_id, *unique_id)
                            .await
                        {
                            log::error!("Failed to scale down model {}: {}", base_model_id, e);
                        }
                    }
                }
            }
        }
    })
}

/// Managed SGLang runs one replica per model: only one CUDA device and one
/// scheduler rank have been exercised, and a second SGLang process on the same
/// GPU never has. Lift this once an autoscaled SGLang replica is GPU-verified.
fn autoscaler_may_add_replica(model: &ModelInfo) -> bool {
    model.device != "sglang"
}

/// Threads one CPU replica of `model` runs: a llama.cpp context its own
/// count, any other backend the per-replica share.
fn cpu_replica_threads(model: &ModelInfo, budget: CpuThreadBudget) -> usize {
    let gguf = model.framework.eq_ignore_ascii_case("gguf")
        || model
            .format
            .as_deref()
            .is_some_and(|format| format.eq_ignore_ascii_case("gguf"));
    if gguf {
        budget.gguf_threads()
    } else {
        budget.threads_per_replica()
    }
}

/// Scale-up target once the CPU thread budget is applied. Only a CPU model is
/// capped: it gets another replica only while the threads of its own replicas
/// leave room for one under the budget. A configured minimum is still met.
///
/// The count is per model, not over every CPU model. A model gains nothing
/// from replicas past the host's cores, whatever else is loaded, but a model
/// that is busy while its neighbours idle can use the cores they leave.
fn cap_cpu_replica_target(
    model: &ModelInfo,
    current_replicas: u32,
    target_replicas: u32,
    minimum_replicas: u32,
    budget: CpuThreadBudget,
) -> u32 {
    if model.device != "cpu" {
        return target_replicas;
    }
    let replica_threads = cpu_replica_threads(model, budget);
    let used_threads = (current_replicas as usize).saturating_mul(replica_threads);
    let room = budget.room_for_replicas(used_threads, replica_threads);
    let within_budget = current_replicas.saturating_add(u32::try_from(room).unwrap_or(u32::MAX));
    target_replicas.min(within_budget.max(minimum_replicas))
}

/// Whether a replica that batches requests itself still has room under its
/// batch target. Always `false` for a backend that leaves batching to Kapsl.
fn has_internal_batching_headroom(model: &ModelInfo, metrics: Option<&EngineMetrics>) -> bool {
    let batches_internally = serving_backend_strategy_for_device(&model.device)
        .is_some_and(|backend| backend.batches_internally());
    if !batches_internally {
        return false;
    }
    let Some(metrics) = metrics else {
        return true;
    };
    metrics.batch_size == 0 || metrics.kv_cache_sequences < metrics.batch_size
}

fn should_defer_process_replication(
    model: &ModelInfo,
    metrics: Option<&EngineMetrics>,
    live_resize_headroom: bool,
    scale_up_enforces_minimum: bool,
) -> bool {
    !scale_up_enforces_minimum
        && (live_resize_headroom || has_internal_batching_headroom(model, metrics))
}

#[cfg(test)]
mod managed_server_autoscaling_tests {
    use super::*;
    use crate::runtime::resources::CpuThreadSettings;

    fn model(device: &str) -> ModelInfo {
        ModelInfo::new(
            1,
            "model".to_string(),
            "1".to_string(),
            "safetensors".to_string(),
            device.to_string(),
            "basic".to_string(),
            "/tmp/model".to_string(),
        )
    }

    #[test]
    fn managed_server_replication_waits_for_internal_target_saturation() {
        let managed = model("vllm");
        assert!(has_internal_batching_headroom(
            &managed,
            Some(&EngineMetrics {
                batch_size: 16,
                kv_cache_sequences: 15,
                ..Default::default()
            })
        ));
        assert!(!has_internal_batching_headroom(
            &managed,
            Some(&EngineMetrics {
                batch_size: 16,
                kv_cache_sequences: 16,
                ..Default::default()
            })
        ));
        assert!(has_internal_batching_headroom(&managed, None));
        assert!(!has_internal_batching_headroom(
            &model("CUDAExecutionProvider"),
            Some(&EngineMetrics::default())
        ));
        let sglang = model("sglang");
        assert!(has_internal_batching_headroom(
            &sglang,
            Some(&EngineMetrics {
                batch_size: 4,
                kv_cache_sequences: 3,
                ..Default::default()
            })
        ));
        assert!(!has_internal_batching_headroom(
            &sglang,
            Some(&EngineMetrics {
                batch_size: 4,
                kv_cache_sequences: 4,
                ..Default::default()
            })
        ));
    }

    #[test]
    fn autoscaler_never_adds_a_managed_sglang_replica() {
        assert!(!autoscaler_may_add_replica(&model("sglang")));
        assert!(autoscaler_may_add_replica(&model("vllm")));
        assert!(autoscaler_may_add_replica(&model("CUDAExecutionProvider")));
    }

    fn sixteen_threads() -> CpuThreadSettings {
        CpuThreadSettings {
            host_threads: 16,
            ..CpuThreadSettings::default()
        }
    }

    #[test]
    fn cpu_replicas_stop_at_the_thread_budget() {
        let cpu = model("cpu");
        // Default budget: the one startup replica runs every thread.
        let full = CpuThreadBudget::new(sixteen_threads(), 1, true);
        assert_eq!(cap_cpu_replica_target(&cpu, 1, 4, 1, full), 1);
        // A share of 4 threads leaves room for three more replicas.
        let settings = CpuThreadSettings {
            per_replica: Some(4),
            ..sixteen_threads()
        };
        let shared = CpuThreadBudget::new(settings, 1, true);
        assert_eq!(cap_cpu_replica_target(&cpu, 1, 4, 1, shared), 4);
        assert_eq!(cap_cpu_replica_target(&cpu, 3, 8, 1, shared), 4);
        assert_eq!(cap_cpu_replica_target(&cpu, 4, 8, 1, shared), 4);
        // Two models start on the CPU with 8 threads each: either may grow to
        // two replicas, whether or not the other one is busy.
        let two_models = CpuThreadBudget::new(sixteen_threads(), 2, true);
        assert_eq!(cap_cpu_replica_target(&cpu, 1, 4, 1, two_models), 2);
        // A configured minimum is met even past the budget.
        assert_eq!(cap_cpu_replica_target(&cpu, 1, 4, 3, full), 3);
        // Other devices are not the budget's business.
        assert_eq!(cap_cpu_replica_target(&model("cuda"), 1, 4, 1, full), 4);
    }

    #[test]
    fn a_llama_cpp_replica_counts_the_threads_its_context_runs() {
        // The operator keeps llama.cpp at 4 threads on a 16-thread budget, so
        // four GGUF replicas fit without any other setting.
        let settings = CpuThreadSettings {
            gguf_threads: Some(4),
            ..sixteen_threads()
        };
        let budget = CpuThreadBudget::new(settings, 1, true);
        let mut gguf = model("cpu");
        gguf.framework = "gguf".to_string();
        assert_eq!(cpu_replica_threads(&gguf, budget), 4);
        assert_eq!(cpu_replica_threads(&model("cpu"), budget), 16);
        assert_eq!(cap_cpu_replica_target(&gguf, 1, 4, 1, budget), 4);
        // A model of another backend counts the whole share and stays at one.
        assert_eq!(cap_cpu_replica_target(&model("cpu"), 1, 4, 1, budget), 1);
    }

    #[test]
    fn configured_minimum_replica_floor_is_never_deferred() {
        let managed = model("vllm");
        let idle = EngineMetrics {
            batch_size: 16,
            kv_cache_sequences: 0,
            ..Default::default()
        };
        assert!(should_defer_process_replication(
            &managed,
            Some(&idle),
            true,
            false,
        ));
        assert!(!should_defer_process_replication(
            &managed,
            Some(&idle),
            true,
            true,
        ));
    }
}
