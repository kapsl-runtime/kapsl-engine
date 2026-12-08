//! The supervisor task of one managed server: health checks, KV
//! supervision and restarts.

use crate::runtime::managed::server::{ManagedServerDeployment, ManagedServerProcess};
use crate::runtime::managed::{
    KV_DEMAND_SUPERVISION_GAP, MAX_CONSECUTIVE_HEALTH_FAILURES, MAX_RESTARTS, SUPERVISOR_BACKOFF,
    SUPERVISOR_INTERVAL,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Keep one managed server routable: probe it, and restart it under the
/// process-group and participant fences when it exits or stops answering.
pub(super) fn start_managed_server_supervisor(
    process: Arc<ManagedServerProcess>,
    deployment: Arc<ManagedServerDeployment>,
) {
    tokio::spawn(async move {
        let name = process.name();
        let model = process.spec.served_model_name.clone();
        let participant_base = process.spec.participant_base.clone();
        let mut consecutive_failures = 0u8;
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
                // A request is waiting for KV capacity the pool may still
                // grow into. Liveness stays with the regular tick, which also
                // reports whatever this attempt could not do.
                if let Err(error) = process.supervise_kv(&deployment).await {
                    log::debug!(
                        "[managed-supervisor] {name} model {model} demand-driven KV policy deferred to the next tick: {error}"
                    );
                }
                tokio::time::sleep(KV_DEMAND_SUPERVISION_GAP).await;
                continue;
            }

            let exited = matches!(process.try_wait(), Ok(Some(_)) | Err(_));
            if !exited {
                // Bind the probe to the lifecycle revision observed before
                // dispatch, so a response that overlaps a transport failure
                // cannot restore Routable on a newer or suspect revision.
                let (generation, readiness_epoch, kv_readiness_epoch) =
                    process.readiness_snapshot();
                if process.probe_health().await.is_ok() {
                    match process.kv_status(&deployment) {
                        Ok(Some(status)) => {
                            if process.mark_routable(
                                generation,
                                readiness_epoch,
                                kv_readiness_epoch,
                                status.revision,
                            ) {
                                match process.supervise_kv(&deployment).await {
                                    Ok(()) => {
                                        consecutive_failures = 0;
                                        continue;
                                    }
                                    Err(error) => {
                                        log::error!(
                                            "[managed-supervisor] {name} model {model} KV policy failed; restarting: {error}"
                                        );
                                        consecutive_failures = MAX_CONSECUTIVE_HEALTH_FAILURES;
                                    }
                                }
                            } else {
                                let published =
                                    process.published_kv_revision.load(Ordering::Acquire);
                                if published == 0 || published == status.revision {
                                    // A concurrent lifecycle transition fenced
                                    // this probe; the next one decides.
                                    continue;
                                }
                                log::error!(
                                    "[managed-supervisor] {name} model {model} registered KV participant revision {} while revision {published} was routable; restarting",
                                    status.revision,
                                );
                                consecutive_failures = MAX_CONSECUTIVE_HEALTH_FAILURES;
                            }
                        }
                        Ok(None) => {}
                        Err(error) => {
                            log::error!(
                                "[managed-supervisor] {name} model {model} KV participant is not acceptable; restarting: {error}"
                            );
                            consecutive_failures = MAX_CONSECUTIVE_HEALTH_FAILURES;
                        }
                    }
                }
                process.mark_suspect();
                consecutive_failures = consecutive_failures.saturating_add(1);
                if consecutive_failures < MAX_CONSECUTIVE_HEALTH_FAILURES {
                    continue;
                }
                log::error!(
                    "[managed-supervisor] {name} endpoint {} failed its HTTP/KV readiness checks",
                    process.spec.endpoint,
                );
            }

            // A restart is a lifecycle boundary: reap the whole old process
            // group, then retire its participant, before a new process can
            // register. The fence may wait through TERM/KILL grace periods, so
            // it runs off the async workers.
            let stopped = match tokio::task::spawn_blocking({
                let process = process.clone();
                move || process.stop_child()
            })
            .await
            {
                Ok(stopped) => stopped,
                Err(error) => {
                    log::error!(
                        "[managed-supervisor] {name} model {model} process-group fence task failed; restart is disabled: {error}"
                    );
                    break;
                }
            };
            if !stopped {
                log::error!(
                    "[managed-supervisor] {name} model {model} process group could not be reaped; restart is disabled"
                );
                break;
            }
            if let Err(error) = deployment.retire_participants_after_backend_exit(&participant_base)
            {
                log::error!(
                    "[managed-supervisor] {name} model {model} participant retirement failed; restart is disabled: {error}"
                );
                break;
            }

            if process.restarts.load(Ordering::Acquire) >= MAX_RESTARTS {
                log::error!(
                    "[managed-supervisor] {name} model {model} exceeded {MAX_RESTARTS} restarts; giving up (log: {})",
                    process.spec.log_path.display()
                );
                break;
            }
            let attempt = process.restarts.fetch_add(1, Ordering::AcqRel) + 1;
            log::warn!(
                "[managed-supervisor] restarting {name} model {model} (attempt {attempt}/{MAX_RESTARTS})"
            );
            tokio::time::sleep(SUPERVISOR_BACKOFF).await;
            if process.shutdown.load(Ordering::Acquire) {
                break;
            }
            match process.spawn_child() {
                Ok(()) => match process.wait_ready(&deployment).await {
                    Ok(()) => {
                        consecutive_failures = 0;
                        log::info!(
                            "[managed-supervisor] {name} model {model} restarted successfully"
                        );
                    }
                    Err(error) => log::error!(
                        "[managed-supervisor] {name} model {model} did not become ready: {error}"
                    ),
                },
                Err(error) => log::error!(
                    "[managed-supervisor] failed to restart {name} model {model}: {error}"
                ),
            }
        }
    });
}

/// Wait for the next regular tick. `true` means a refused KV reservation
/// ended the wait early, for a driver that supervises KV. A tick that is
/// already due wins over pending demand.
async fn wait_for_supervision_tick(
    process: &ManagedServerProcess,
    deployment: &ManagedServerDeployment,
    next_tick: tokio::time::Instant,
) -> bool {
    let coordinator = process
        .driver
        .supervises_kv()
        .then(|| deployment.coordinator().ok())
        .flatten();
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
