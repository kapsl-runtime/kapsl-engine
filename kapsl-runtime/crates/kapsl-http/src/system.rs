use crate::memory_views::{MemoryAuthorityView, MemoryDomainUsage, ModelMemoryUsage};
use crate::reply::reply_into_response;
use kapsl_engine_core::runtime::memory::{
    MemoryDomain, MemoryOwner, MemorySnapshot, ReclaimModel, ReleaseLevel,
};
use kapsl_engine_core::runtime::model::{reclaim_models, MemoryReclaimConfig, ModelManager};
use kapsl_engine_core::runtime::resources::{
    cuda_versions, CudaVersions, RuntimePressureState, RuntimeResources, RuntimeSamples,
};
use kapsl_hal::device::DeviceInfo;
use kapsl_scheduler::ReplicaScheduler;
use parking_lot::RwLock;
use serde::Serialize;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Instant;
use warp::Filter;

/// What reclaim may release now, and under which settings.
#[derive(Debug, Serialize)]
struct MemoryReclaimResponse {
    /// Idle seconds after which a model may be unloaded for another of the
    /// same priority weight; `null` allows only lower weights.
    equal_weight_idle_floor_seconds: Option<u64>,
    /// Whether memory pressure releases memory (`--reclaim-on-pressure`).
    on_pressure: bool,
    models: Vec<ReclaimableModelResponse>,
}

#[derive(Debug, Serialize)]
struct ReclaimableModelResponse {
    model_id: u32,
    priority_weight: u32,
    /// Seconds since its last request; `null` while one is in flight.
    idle_seconds: Option<u64>,
    queued: bool,
    /// Expected seconds to load it again: its last measured load, or a
    /// typical one on this host.
    reload_seconds: f64,
    /// Bytes each release level would free now, by level name (`kv`,
    /// `unload`).
    releasable_bytes: BTreeMap<&'static str, usize>,
}

fn summarize_memory_reclaim(
    config: &MemoryReclaimConfig,
    models: &[ReclaimModel],
) -> MemoryReclaimResponse {
    let total = |bytes: &[(MemoryDomain, usize)]| {
        bytes
            .iter()
            .map(|(_, bytes)| *bytes)
            .fold(0usize, usize::saturating_add)
    };
    MemoryReclaimResponse {
        equal_weight_idle_floor_seconds: config
            .equal_weight_idle_floor
            .map(|floor| floor.as_secs()),
        on_pressure: config.on_pressure,
        models: models
            .iter()
            .map(|model| {
                let kv = model
                    .replicas
                    .iter()
                    .filter_map(|replica| replica.kv_trim.as_ref())
                    .map(|trim| total(&trim.bytes))
                    .fold(0usize, usize::saturating_add);
                let unload = model
                    .replicas
                    .iter()
                    .map(|replica| total(&replica.bytes))
                    .fold(0usize, usize::saturating_add);
                ReclaimableModelResponse {
                    model_id: model.model_id,
                    priority_weight: model.priority_weight,
                    idle_seconds: model.idle_for.map(|idle| idle.as_secs()),
                    queued: model.queued,
                    reload_seconds: model.reload.as_secs_f64(),
                    releasable_bytes: BTreeMap::from([
                        (ReleaseLevel::Kv.as_str(), kv),
                        (ReleaseLevel::Unload.as_str(), unload),
                    ]),
                }
            })
            .collect(),
    }
}

#[derive(Default)]
struct ModelMemoryAggregate {
    replicas: BTreeSet<u32>,
    planned_bytes: usize,
    reserved_bytes: usize,
    committed_bytes: usize,
    observed_bytes: usize,
    used_bytes: usize,
}

fn is_host_domain(domain: &MemoryDomain) -> bool {
    matches!(
        domain,
        MemoryDomain::Host | MemoryDomain::HostPinned { .. } | MemoryDomain::HostMapped { .. }
    )
}

/// `owner_kind` reported for a memory owner in `/api/system/stats`.
fn owner_kind_label(owner: MemoryOwner) -> &'static str {
    if owner.is_external_kv() {
        "external_kv_participant"
    } else if owner.is_runtime() {
        "runtime"
    } else {
        "model"
    }
}

fn summarize_memory_authority(
    models: &ModelManager,
    snapshot: MemorySnapshot,
    grantable: impl Fn(&MemoryDomain, usize) -> usize,
) -> MemoryAuthorityView {
    let mut by_model = BTreeMap::<(&'static str, u32), ModelMemoryAggregate>::new();
    for row in &snapshot.rows {
        let aggregate = by_model
            .entry((owner_kind_label(row.owner), row.owner.model_id))
            .or_default();
        aggregate.replicas.insert(row.owner.replica_id);
        aggregate.planned_bytes = aggregate.planned_bytes.saturating_add(row.planned_bytes);
        aggregate.reserved_bytes = aggregate.reserved_bytes.saturating_add(row.reserved_bytes);
        aggregate.committed_bytes = aggregate
            .committed_bytes
            .saturating_add(row.committed_bytes);
        aggregate.observed_bytes = aggregate.observed_bytes.saturating_add(row.observed_bytes);
        aggregate.used_bytes = aggregate.used_bytes.saturating_add(row.used_bytes());
    }

    let model_bytes = by_model.values().fold(0usize, |total, model| {
        total.saturating_add(model.used_bytes)
    });
    let mut model_usage = by_model
        .into_iter()
        .map(|((owner_kind, model_id), aggregate)| {
            let name = if owner_kind == "external_kv_participant" {
                format!(
                    "External KV participant {}",
                    model_id & !MemoryOwner::EXTERNAL_KV_BASE
                )
            } else if owner_kind == "runtime" {
                format!(
                    "Runtime overhead (CUDA {})",
                    model_id & !MemoryOwner::RUNTIME_BASE
                )
            } else {
                models
                    .registry()
                    .get(model_id)
                    .map(|model| model.name)
                    .unwrap_or_else(|| format!("Model {model_id}"))
            };
            let percentage = if model_bytes == 0 {
                0.0
            } else {
                aggregate.used_bytes as f64 * 100.0 / model_bytes as f64
            };
            ModelMemoryUsage {
                model_id,
                owner_kind: owner_kind.to_string(),
                name,
                replica_count: aggregate.replicas.len(),
                planned_bytes: aggregate.planned_bytes,
                reserved_bytes: aggregate.reserved_bytes,
                committed_bytes: aggregate.committed_bytes,
                observed_bytes: aggregate.observed_bytes,
                used_bytes: aggregate.used_bytes,
                percentage,
            }
        })
        .collect::<Vec<_>>();
    model_usage.sort_by(|left, right| {
        right
            .used_bytes
            .cmp(&left.used_bytes)
            .then_with(|| left.model_id.cmp(&right.model_id))
    });

    let mut domain_used_bytes = 0usize;
    let mut domain_budget_bytes = 0usize;
    let mut domain_available_bytes = 0usize;
    // Host, pinned-host, and mapped-host rows share one physical manager and
    // budget. Collapse that family for the headline totals exactly as the
    // authority's pressure calculation does, while retaining each raw domain
    // below for diagnostics.
    let host_budget = snapshot
        .domain(&MemoryDomain::Host)
        .map(|domain| domain.budget_bytes)
        .or_else(|| {
            snapshot
                .domains
                .iter()
                .find(|domain| is_host_domain(&domain.domain))
                .map(|domain| domain.budget_bytes)
        });
    let (host_reserved, host_committed, host_attributed_observed) = snapshot
        .rows
        .iter()
        .filter(|row| is_host_domain(&row.domain))
        .fold((0usize, 0usize, 0usize), |totals, row| {
            (
                totals.0.saturating_add(row.reserved_bytes),
                totals.1.saturating_add(row.committed_bytes),
                totals.2.saturating_add(row.observed_bytes),
            )
        });
    let host_sampled_observed = snapshot
        .domain(&MemoryDomain::Host)
        .map(|domain| domain.observed_bytes)
        .unwrap_or(0);
    let host_used = host_reserved
        .max(host_committed)
        .max(host_attributed_observed.max(host_sampled_observed));
    let mut host_accounted = false;
    let domains = snapshot
        .domains
        .into_iter()
        .map(|domain| {
            let used_bytes = domain.used_bytes();
            if is_host_domain(&domain.domain) {
                if !host_accounted {
                    let budget_bytes = host_budget.unwrap_or(domain.budget_bytes);
                    domain_used_bytes = domain_used_bytes.saturating_add(host_used);
                    domain_budget_bytes = domain_budget_bytes.saturating_add(budget_bytes);
                    domain_available_bytes = domain_available_bytes
                        .saturating_add(budget_bytes.saturating_sub(host_used));
                    host_accounted = true;
                }
            } else {
                domain_used_bytes = domain_used_bytes.saturating_add(used_bytes);
                domain_budget_bytes = domain_budget_bytes.saturating_add(domain.budget_bytes);
                domain_available_bytes = domain_available_bytes
                    .saturating_add(grantable(&domain.domain, domain.available_bytes));
            }
            MemoryDomainUsage {
                domain: domain.domain.to_string(),
                budget_bytes: domain.budget_bytes,
                planned_bytes: domain.planned_bytes,
                reserved_bytes: domain.reserved_bytes,
                committed_bytes: domain.committed_bytes,
                observed_bytes: domain.observed_bytes,
                used_bytes,
                available_bytes: if is_host_domain(&domain.domain) {
                    domain.available_bytes
                } else {
                    grantable(&domain.domain, domain.available_bytes)
                },
                authority_available_bytes: domain.available_bytes,
            }
        })
        .collect();

    MemoryAuthorityView {
        model_bytes,
        domain_used_bytes,
        domain_budget_bytes,
        domain_available_bytes,
        foreign_pressure_active: snapshot.foreign_pressure_active,
        models: model_usage,
        domains,
    }
}

#[derive(Serialize)]
struct SystemStatsResponse {
    pid: u32,
    process_memory_bytes: usize,
    total_system_memory_bytes: Option<usize>,
    gpu_utilization: f64,
    gpu_memory_bytes: Option<usize>,
    gpu_memory_total_bytes: Option<usize>,
    /// VRAM held by co-tenant processes sharing the GPU. `None` when
    /// the co-tenancy probe is disabled or unavailable.
    foreign_gpu_memory_bytes: Option<usize>,
    pressure_state: String,
    collected_at_ms: u64,
    /// CUDA driver / runtime versions (fields are `null` when unknown).
    cuda: CudaVersions,
    /// Freshness of the GPU samples behind CUDA admission: `fresh`, `stale`
    /// (a safety margin is applied) or `failed` (no new CUDA growth admitted).
    gpu_sampling: &'static str,
    /// Seconds since the last GPU sample when `gpu_sampling` is not `fresh`.
    gpu_sampling_age_secs: Option<u64>,
    memory_authority: MemoryAuthorityView,
    memory_reclaim: MemoryReclaimResponse,
}

/// Model counts behind `/api/health`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModelHealthCounts {
    total: usize,
    healthy: usize,
    /// Models with an unhealthy worker pool, plus the `failed` ones.
    unhealthy: usize,
    /// Models without a worker pool whose last load failed (`load_error`).
    failed: usize,
}

impl ModelHealthCounts {
    fn collect(models: &ModelManager) -> Self {
        let mut counts = Self {
            total: models.registry().count(),
            healthy: 0,
            unhealthy: 0,
            failed: 0,
        };
        for model in models.registry().list() {
            match models.pool(model.id) {
                Some(pool) if pool.is_healthy() => counts.healthy += 1,
                Some(_) => counts.unhealthy += 1,
                // A model whose load failed stays registered without a pool
                // (#344) and cannot serve until it is started again.
                None if models.load_error(model.base_model_id).is_some() => {
                    counts.unhealthy += 1;
                    counts.failed += 1;
                }
                // Stopped or idle-unloaded: it starts on demand or on request.
                None => counts.healthy += 1,
            }
        }
        counts
    }

    fn status(&self) -> &'static str {
        if self.unhealthy == 0 {
            "healthy"
        } else {
            "degraded"
        }
    }
}

pub(crate) fn build_system_routes(
    models: Arc<ModelManager>,
    device_info_for_api: Arc<DeviceInfo>,
    runtime_samples_clone: Arc<RwLock<RuntimeSamples>>,
    runtime_pressure_state: Arc<AtomicU8>,
    resources: Arc<RuntimeResources>,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let models_for_health = models.clone();
    let health = warp::path!("api" / "health").and(warp::get()).map(move || {
        let counts = ModelHealthCounts::collect(&models_for_health);
        let response = json!({
            "status": counts.status(),
            "total_models": counts.total,
            "healthy_models": counts.healthy,
            "unhealthy_models": counts.unhealthy,
            "failed_models": counts.failed,
        });
        warp::reply::json(&response)
    });

    // Hardware info endpoint
    let device_info_for_hw = device_info_for_api.clone();
    let hardware = warp::path!("api" / "hardware")
        .and(warp::get())
        .map(move || warp::reply::json(&*device_info_for_hw));

    // System-level runtime stats (process RSS, GPU utilization, etc).
    let runtime_samples_for_system_stats = runtime_samples_clone.clone();
    let runtime_pressure_state_for_system_stats = runtime_pressure_state.clone();
    let models_for_system_stats = models.clone();
    let resources_for_system_stats = resources.clone();
    let system_stats = warp::path!("api" / "system" / "stats")
        .and(warp::get())
        .map(move || {
            let samples = runtime_samples_for_system_stats.read().clone();
            let pressure_state = RuntimePressureState::from_u8(
                runtime_pressure_state_for_system_stats.load(Ordering::Relaxed),
            );
            let memory = resources_for_system_stats.memory();
            let sampling = memory.cuda_sampling_state();
            let snapshot = memory.snapshot();
            let memory_reclaim = summarize_memory_reclaim(
                &models_for_system_stats.reclaim_config(),
                &reclaim_models(
                    &models_for_system_stats,
                    &resources_for_system_stats,
                    &snapshot,
                    Instant::now(),
                ),
            );
            let memory_authority = summarize_memory_authority(
                &models_for_system_stats,
                snapshot,
                |domain, available| memory.grantable_bytes(domain, available),
            );
            warp::reply::json(&SystemStatsResponse {
                pid: std::process::id(),
                process_memory_bytes: samples.process_memory_bytes,
                total_system_memory_bytes: samples.total_system_memory_bytes,
                gpu_utilization: samples.gpu_utilization,
                gpu_memory_bytes: samples.gpu_memory_bytes,
                gpu_memory_total_bytes: samples.gpu_memory_total_bytes,
                foreign_gpu_memory_bytes: samples.foreign_gpu_memory_bytes,
                pressure_state: pressure_state.as_str().to_string(),
                collected_at_ms: samples.collected_at_ms,
                cuda: cuda_versions().clone(),
                gpu_sampling: sampling.as_str(),
                gpu_sampling_age_secs: sampling.age().map(|age| age.as_secs()),
                memory_authority,
                memory_reclaim,
            })
        });

    health
        .or(hardware)
        .or(system_stats)
        .map(reply_into_response)
        .boxed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_core::ModelRegistry;
    use kapsl_engine_core::runtime::memory::{
        KvTrimCandidate, MemoryDomainSnapshot, ReclaimReplica,
    };
    use std::time::Duration;

    #[test]
    fn reclaim_summary_totals_each_level_across_replicas_and_devices() {
        let cuda = |device_id| MemoryDomain::Cuda { device_id };
        let model = ReclaimModel {
            model_id: 3,
            priority_weight: 2,
            idle_for: Some(Duration::from_secs(90)),
            queued: false,
            reload: Duration::from_millis(37_500),
            replicas: vec![
                ReclaimReplica {
                    replica_id: 0,
                    unique_id: 3,
                    bytes: vec![(cuda(0), 10), (cuda(1), 5)],
                    kv_trim: Some(KvTrimCandidate {
                        participant_id: "kapsl-m-3-0".to_string(),
                        current_block_count: 8,
                        target_block_count: 2,
                        alignment_blocks: 1,
                        grew_ago: None,
                        bytes: vec![(cuda(0), 4)],
                    }),
                },
                ReclaimReplica {
                    replica_id: 1,
                    unique_id: 1001,
                    bytes: vec![(cuda(0), 7)],
                    kv_trim: None,
                },
            ],
        };
        let summary = summarize_memory_reclaim(&MemoryReclaimConfig::default(), &[model]);
        assert_eq!(summary.equal_weight_idle_floor_seconds, Some(300));
        assert!(!summary.on_pressure);
        let row = &summary.models[0];
        assert_eq!(row.idle_seconds, Some(90));
        assert_eq!(row.reload_seconds, 37.5);
        assert_eq!(
            row.releasable_bytes,
            BTreeMap::from([("kv", 4), ("unload", 22)])
        );
    }

    #[test]
    fn owner_kinds_are_labelled_for_the_stats_response() {
        assert_eq!(owner_kind_label(MemoryOwner::new(3, 0)), "model");
        assert_eq!(owner_kind_label(MemoryOwner::runtime(0)), "runtime");
        assert_eq!(
            owner_kind_label(MemoryOwner::external_kv(2).unwrap()),
            "external_kv_participant"
        );
    }

    #[test]
    fn available_bytes_is_what_the_ledger_would_grant_not_the_authority_figure() {
        // The 2026-10-24 L4 numbers (MEM-12): authority room 18_267_513_642,
        // ledger room 17_410_267_546 (it also charges the idle pool backing).
        const AUTHORITY: usize = 18_267_513_642;
        const LEDGER: usize = 17_410_267_546;
        let cuda = MemoryDomain::Cuda { device_id: 0 };
        let snapshot = MemorySnapshot {
            rows: Vec::new(),
            domains: vec![MemoryDomainSnapshot {
                domain: cuda.clone(),
                budget_bytes: 22_000_000_000,
                planned_bytes: 0,
                reserved_bytes: 0,
                committed_bytes: 0,
                observed_bytes: 0,
                available_bytes: AUTHORITY,
                working_bytes: 0,
            }],
            foreign_pressure_active: false,
        };
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));
        let response = summarize_memory_authority(&models, snapshot, |domain, available| {
            assert_eq!(domain, &cuda);
            kapsl_engine_core::runtime::memory::stricter_available(available, Some(LEDGER))
        });
        assert_eq!(response.domains[0].available_bytes, LEDGER);
        assert_eq!(response.domains[0].authority_available_bytes, AUTHORITY);
        assert_eq!(response.domain_available_bytes, LEDGER);
    }

    /// The memory authority in the bytes it had before its types were shared
    /// with clients (`crate::memory_views`): each struct's fields in the
    /// order it declared them, and the host family counted once in the
    /// totals.
    #[test]
    fn the_memory_authority_keeps_its_bytes() {
        let snapshot = MemorySnapshot {
            rows: Vec::new(),
            domains: vec![
                MemoryDomainSnapshot {
                    domain: MemoryDomain::Host,
                    budget_bytes: 64,
                    planned_bytes: 1,
                    reserved_bytes: 2,
                    committed_bytes: 3,
                    observed_bytes: 4,
                    available_bytes: 60,
                    working_bytes: 0,
                },
                MemoryDomainSnapshot {
                    domain: MemoryDomain::Cuda { device_id: 0 },
                    budget_bytes: 100,
                    planned_bytes: 10,
                    reserved_bytes: 20,
                    committed_bytes: 30,
                    observed_bytes: 0,
                    available_bytes: 70,
                    working_bytes: 0,
                },
            ],
            foreign_pressure_active: true,
        };
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));
        let authority = summarize_memory_authority(&models, snapshot, |_, available| available - 5);
        assert_eq!(
            serde_json::to_string(&authority).unwrap(),
            concat!(
                r#"{"model_bytes":0,"domain_used_bytes":34,"domain_budget_bytes":164,"#,
                r#""domain_available_bytes":125,"foreign_pressure_active":true,"models":[],"#,
                r#""domains":[{"domain":"host","budget_bytes":64,"planned_bytes":1,"#,
                r#""reserved_bytes":2,"committed_bytes":3,"observed_bytes":4,"used_bytes":4,"#,
                r#""available_bytes":60,"authority_available_bytes":60},"#,
                r#"{"domain":"cuda:0","budget_bytes":100,"planned_bytes":10,"#,
                r#""reserved_bytes":20,"committed_bytes":30,"observed_bytes":0,"used_bytes":30,"#,
                r#""available_bytes":65,"authority_available_bytes":70}]}"#,
            )
        );
    }

    #[test]
    fn stricter_available_takes_the_smaller_gate() {
        use kapsl_engine_core::runtime::memory::stricter_available;
        assert_eq!(stricter_available(10, Some(7)), 7);
        assert_eq!(stricter_available(5, Some(7)), 5);
        assert_eq!(stricter_available(10, None), 10);
    }
}
