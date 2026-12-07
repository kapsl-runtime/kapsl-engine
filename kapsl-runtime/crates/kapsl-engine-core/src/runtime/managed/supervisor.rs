//! Supervising a managed process: health, restarts and live KV resize.

use crate::runtime::managed::{
    kv_sizing, ManagedVllmDeployment, ManagedVllmProcess, KV_DEMAND_SUPERVISION_GAP,
    MAX_CONSECUTIVE_HEALTH_FAILURES, MAX_RESTARTS, SUPERVISOR_BACKOFF, SUPERVISOR_INTERVAL,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

pub(super) fn start_managed_vllm_supervisor(
    process: Arc<ManagedVllmProcess>,
    deployment: Arc<ManagedVllmDeployment>,
    participant_id: String,
) {
    tokio::spawn(async move {
        let mut consecutive_health_failures = 0u8;
        let mut low_kv_utilization_since = None;
        let mut next_tick = tokio::time::Instant::now() + SUPERVISOR_INTERVAL;
        let mut regular_tick_ran = false;
        loop {
            // A regular tick is due one interval after the previous one
            // finished. Demand wake-ups in between leave that deadline alone,
            // so a pool that keeps refusing a request cannot starve the
            // health probe.
            if regular_tick_ran {
                next_tick = tokio::time::Instant::now() + SUPERVISOR_INTERVAL;
            }
            let demand = wait_for_supervision_tick(&process, &deployment, next_tick).await;
            regular_tick_ran = !demand;
            if process.shutdown.load(Ordering::Acquire) {
                break;
            }
            if demand {
                // A request is waiting for KV capacity the pool can still
                // grow into. Grow now; liveness stays with the regular tick,
                // which also reports whatever this attempt could not do.
                if matches!(deployment.participant_is_active(&participant_id), Ok(true)) {
                    if let Err(error) = supervise_managed_vllm_live_resize(
                        &process,
                        &deployment,
                        &participant_id,
                        &mut low_kv_utilization_since,
                    )
                    .await
                    {
                        log::debug!(
                            "[vllm-supervisor] demand-driven KV growth for model {} deferred to the next tick: {}",
                            process.spec.served_model_name,
                            error,
                        );
                    }
                }
                tokio::time::sleep(KV_DEMAND_SUPERVISION_GAP).await;
                continue;
            }

            let exited = matches!(process.try_wait(), Ok(Some(_)) | Err(_));
            if !exited {
                // Bind the probe to the exact lifecycle revision observed
                // before dispatch. A response from an old process, or one that
                // overlaps a request transport failure, must not restore
                // Routable on a newer/suspect revision.
                let (generation, readiness_epoch, kv_readiness_epoch) =
                    process.readiness_snapshot();
                if process.probe_health().await.is_ok()
                    && matches!(deployment.participant_is_active(&participant_id), Ok(true))
                {
                    match supervise_managed_vllm_live_resize(
                        &process,
                        &deployment,
                        &participant_id,
                        &mut low_kv_utilization_since,
                    )
                    .await
                    {
                        Ok(()) => {
                            consecutive_health_failures = 0;
                            process.mark_routable(generation, readiness_epoch, kv_readiness_epoch);
                            continue;
                        }
                        Err(error) => {
                            log::error!(
                                "[vllm-supervisor] live KV resize policy failed for model {}: {}",
                                process.spec.served_model_name,
                                error,
                            );
                            process.mark_suspect();
                            consecutive_health_failures = MAX_CONSECUTIVE_HEALTH_FAILURES;
                        }
                    }
                }
                process.mark_suspect();
                consecutive_health_failures = consecutive_health_failures.saturating_add(1);
                if consecutive_health_failures < MAX_CONSECUTIVE_HEALTH_FAILURES {
                    continue;
                }
                log::error!(
                    "[vllm-supervisor] endpoint {} failed {} consecutive HTTP/KV readiness checks",
                    process.spec.endpoint,
                    consecutive_health_failures
                );
            }

            // A restart is a lifecycle boundary: reap the complete old process
            // group, then retire its connector registration and isolated IPC
            // pool before a new vLLM engine UUID can register. If either fence
            // fails, retaining authority is safer than starting a second
            // backend against memory that may still be imported.
            // Process-group fencing may spend several seconds waiting through
            // TERM/KILL grace periods. Keep that synchronous OS lifecycle work
            // off Tokio's async workers while preserving the exact boolean
            // fence before participant retirement and restart.
            let stopped = match tokio::task::spawn_blocking({
                let process = process.clone();
                move || process.stop_child()
            })
            .await
            {
                Ok(stopped) => stopped,
                Err(error) => {
                    log::error!(
                        "[vllm-supervisor] model {} process-group fence task failed; restart is disabled and its shared pool remains charged: {}",
                        process.spec.served_model_name,
                        error,
                    );
                    break;
                }
            };
            if !stopped {
                log::error!(
                    "[vllm-supervisor] model {} process group could not be reaped; restart is disabled and its shared pool remains charged",
                    process.spec.served_model_name,
                );
                break;
            }
            if let Err(error) = deployment.retire_participants_after_backend_exit(&participant_id) {
                log::error!(
                    "[vllm-supervisor] model {} participant retirement failed; restart is disabled: {}",
                    process.spec.served_model_name,
                    error,
                );
                break;
            }

            if process.restarts.load(Ordering::Acquire) >= MAX_RESTARTS {
                log::error!(
                    "[vllm-supervisor] model {} exceeded {} restarts; giving up (log: {})",
                    process.spec.served_model_name,
                    MAX_RESTARTS,
                    process.spec.log_path.display()
                );
                break;
            }
            let attempt = process.restarts.fetch_add(1, Ordering::AcqRel) + 1;
            log::warn!(
                "[vllm-supervisor] restarting model {} (attempt {}/{})",
                process.spec.served_model_name,
                attempt,
                MAX_RESTARTS
            );
            tokio::time::sleep(SUPERVISOR_BACKOFF).await;
            if process.shutdown.load(Ordering::Acquire) {
                break;
            }
            if let Err(error) = process
                .prepare_exact_launch(&deployment, &participant_id)
                .await
            {
                log::error!(
                    "[vllm-supervisor] model {} could not obtain a fresh exact KV grant: {}",
                    process.spec.served_model_name,
                    error,
                );
                continue;
            }
            match process.spawn_child() {
                Ok(()) => match process.wait_ready(&deployment, &participant_id).await {
                    Ok(()) => {
                        consecutive_health_failures = 0;
                        log::info!(
                            "[vllm-supervisor] model {} restarted successfully",
                            process.spec.served_model_name
                        );
                    }
                    Err(error) => log::error!(
                        "[vllm-supervisor] model {} did not become ready: {}",
                        process.spec.served_model_name,
                        error
                    ),
                },
                Err(error) => {
                    log::error!(
                        "[vllm-supervisor] failed to restart model {}: {}",
                        process.spec.served_model_name,
                        error
                    );
                    if let Err(retire_error) =
                        deployment.retire_participants_after_backend_exit(&participant_id)
                    {
                        log::error!(
                            "[vllm-supervisor] failed to cancel the unstarted generation for model {}: {}",
                            process.spec.served_model_name,
                            retire_error,
                        );
                        break;
                    }
                }
            }
        }
    });
}

/// Sleeps until the supervision tick due at `next_tick`. Returns `true` when
/// unmet KV demand on a live-resize deployment ended the wait early. A tick
/// that is already due wins over pending demand.
async fn wait_for_supervision_tick(
    process: &ManagedVllmProcess,
    deployment: &ManagedVllmDeployment,
    next_tick: tokio::time::Instant,
) -> bool {
    let coordinator = process
        .spec
        .settings
        .live_resize
        .as_ref()
        .and_then(|_| deployment.coordinator().ok());
    let Some(coordinator) = coordinator else {
        tokio::time::sleep_until(next_tick).await;
        return false;
    };
    tokio::select! {
        biased;
        _ = tokio::time::sleep_until(next_tick) => false,
        _ = coordinator.wait_for_unmet_kv_demand() => true,
    }
}

async fn supervise_managed_vllm_live_resize(
    process: &Arc<ManagedVllmProcess>,
    deployment: &Arc<ManagedVllmDeployment>,
    participant_base: &str,
    low_utilization_since: &mut Option<Instant>,
) -> Result<(), String> {
    let Some(policy) = process.spec.settings.live_resize.as_ref() else {
        return Ok(());
    };
    let coordinator = deployment.coordinator()?;
    let Some(resize) = coordinator.managed_vllm_resize_snapshot(participant_base)? else {
        return Ok(());
    };
    if let Some(failure) = resize.failure {
        return Err(format!("coordinator fenced the pending resize: {failure}"));
    }
    if resize.pending_generation.is_some() {
        *low_utilization_since = None;
        if resize.pending_shrink_cancellable && resize.unmet_demand_blocks != 0 {
            // A shrink caps leases at its target while its tail drains, and a
            // reservation was just turned away for it. Give the tail back;
            // the reservation's next attempt either fits or asks for growth.
            let cancel_coordinator = coordinator.clone();
            let participant_base = participant_base.to_string();
            let cancelled = tokio::task::spawn_blocking(move || {
                cancel_coordinator.cancel_managed_vllm_shrink(
                    &participant_base,
                    "a reservation needs the capacity it was retiring",
                )
            })
            .await
            .map_err(|error| format!("live KV shrink cancellation task failed: {error}"))??;
            if let Some(generation) = cancelled {
                log::info!(
                    "[vllm-supervisor] cancelled draining live KV shrink model={} generation={} unmet_demand_blocks={}",
                    process.spec.served_model_name,
                    generation,
                    resize.unmet_demand_blocks,
                );
            }
        }
        return Ok(());
    }
    let devices = coordinator.managed_vllm_kv_snapshot(participant_base)?;
    if devices.is_empty() || devices.iter().any(|device| device.allocated_blocks == 0) {
        return Ok(());
    }
    let utilization_percent = devices
        .iter()
        .map(|device| {
            device
                .active_blocks
                .saturating_mul(100)
                .div_ceil(device.allocated_blocks)
        })
        .max()
        .unwrap_or_default();
    let template = process
        .exact_plan
        .lock()
        .clone()
        .ok_or_else(|| "live KV resize has no certified exact plan".to_string())?;
    let reading = kv_sizing::PoolReading {
        current: resize.current_block_count,
        floor: resize.minimum_block_count,
        maximum: resize.maximum_block_count,
        alignment: resize.resize_alignment_blocks,
        active: devices
            .iter()
            .map(|device| device.active_blocks)
            .max()
            .unwrap_or_default(),
        unmet: resize.unmet_demand_blocks,
        sequence_blocks: template.sequence_blocks,
    };

    // A reservation the pool turned away is demand that leased utilization
    // does not show: two requests can fill 70% of a small pool and leave no
    // room for a third. Grow for it without waiting for the threshold.
    let targets = if (utilization_percent >= policy.grow_utilization_percent as u64
        || resize.unmet_demand_blocks != 0)
        && resize.current_block_count < resize.maximum_block_count
    {
        *low_utilization_since = None;
        reading.growth_targets()
    } else if utilization_percent <= policy.shrink_utilization_percent as u64 {
        let since = low_utilization_since.get_or_insert_with(Instant::now);
        if since.elapsed() >= policy.shrink_idle
            && resize.current_block_count > resize.minimum_block_count
        {
            // The idle timer is cleared once the shrink is admitted. A shrink
            // that is not admitted (a connector that cannot drain its tail
            // while a sequence runs, or leases that do not fit the target) is
            // retried every tick.
            let target = reading.shrink_target(
                policy.grow_utilization_percent as u64,
                policy.shrink_utilization_percent as u64,
            );
            if target.is_none() {
                // The pool already holds no more than it should keep; start
                // a fresh idle window.
                *low_utilization_since = None;
            }
            target.into_iter().collect()
        } else {
            Vec::new()
        }
    } else {
        *low_utilization_since = None;
        Vec::new()
    };

    let drain_tail = process.spec.connector_capabilities.live_resize_drains_tail;
    let mut refused_target = None;
    for target in targets {
        let resize_coordinator = coordinator.clone();
        let resize_participant = participant_base.to_string();
        let requested = tokio::task::spawn_blocking(move || {
            resize_coordinator.request_managed_vllm_resize(&resize_participant, target, drain_tail)
        })
        .await
        .map_err(|error| format!("live KV resize task failed: {error}"))?;
        match requested {
            Ok(generation) => {
                *low_utilization_since = None;
                log::info!(
                    "[vllm-supervisor] requested live KV resize model={} generation={} target_blocks={} utilization_percent={} unmet_demand_blocks={}",
                    process.spec.served_model_name,
                    generation,
                    target,
                    utilization_percent,
                    resize.unmet_demand_blocks,
                );
                return Ok(());
            }
            Err(error) if error.contains("resize was not admitted") => {
                log::debug!(
                    "[vllm-supervisor] deferred live KV resize model={} target_blocks={}: {}",
                    process.spec.served_model_name,
                    target,
                    error,
                );
                refused_target = Some(target);
            }
            Err(error) => return Err(error),
        }
    }
    // Every growth target was refused, the last being the least a waiting
    // reservation needs. Ask the reclaim task for that much, and only when a
    // reservation is in fact waiting: room for requests that may come is not
    // worth another model's KV.
    if let Some(target) = refused_target.filter(|target| *target > resize.current_block_count) {
        if resize.unmet_demand_blocks != 0 {
            deployment.report_kv_growth_refused(
                participant_base,
                &devices,
                target - resize.current_block_count,
            );
        }
    }
    Ok(())
}
