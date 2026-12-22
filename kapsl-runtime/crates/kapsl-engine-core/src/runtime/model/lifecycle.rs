use crate::runtime::memory::{MemorySnapshot, MemorySnapshotRow};
use crate::runtime::model::manager::ModelManager;
use crate::runtime::resources::{RuntimeResources, TearDown};
use kapsl_core::{ModelInfo, ModelStatus};

pub(super) fn model_authority_bytes(snapshot: &MemorySnapshot, model_id: u32) -> usize {
    snapshot
        .rows
        .iter()
        .filter(|row| row.owner.model_id == model_id)
        .map(MemorySnapshotRow::used_bytes)
        .fold(0usize, usize::saturating_add)
}

/// How the replicas of a model that is stopped end.
#[derive(Clone, Copy)]
enum Release {
    /// The model is expected to serve again: its replicas are idled.
    Idle,
    /// The model was stopped or removed: its replicas are torn down.
    TearDown,
}

/// Stop every runtime replica for one logical model and retain its registry
/// entries and package path so it can be started again.
///
/// Callers must hold the model's lifecycle lock. Both the stop and remove HTTP
/// paths delegate here so pool teardown, KV detachment, and registry status
/// transitions cannot drift apart.
pub(crate) fn stop_model_and_replicas(
    base_model_id: u32,
    models: &ModelManager,
    resources: &RuntimeResources,
) -> Result<Vec<ModelInfo>, String> {
    release_model_and_replicas(base_model_id, models, resources, Release::TearDown)
}

/// Stop every runtime replica of a model that serves nothing and is expected
/// to serve again: one the idle unloader or the memory reclaim stops. Its
/// replicas are idled, so each placement keeps what makes the next start
/// sooner. Otherwise as [`stop_model_and_replicas`].
pub(crate) fn idle_model_and_replicas(
    base_model_id: u32,
    models: &ModelManager,
    resources: &RuntimeResources,
) -> Result<Vec<ModelInfo>, String> {
    release_model_and_replicas(base_model_id, models, resources, Release::Idle)
}

fn release_model_and_replicas(
    base_model_id: u32,
    models: &ModelManager,
    resources: &RuntimeResources,
    release: Release,
) -> Result<Vec<ModelInfo>, String> {
    let replicas = models.registry().list_replicas(base_model_id);

    // A replica may run outside this process and import Kapsl-owned CUDA
    // memory. Its lifecycle proves that nothing of it is left before the
    // scheduler and engine handles that release ordinary model authority
    // are removed. If the proof fails, keep the runtime and its charges.
    let mut ended = 0_usize;
    for lifecycle in resources.replica_lifecycles(base_model_id) {
        let (outcome, verb) = match release {
            Release::Idle => (lifecycle.idle(), "idled"),
            Release::TearDown => (lifecycle.tear_down(), "torn down"),
        };
        if let TearDown::Unproven(reason) = outcome {
            return Err(format!(
                "replica {} of model {base_model_id} ({}) could not be {verb}: {reason}",
                lifecycle.replica_id(),
                lifecycle.placement().as_str()
            ));
        }
        ended += 1;
    }
    if ended > 0 {
        log::info!("Ended {ended} replica(s) of model {base_model_id} through their lifecycles");
    }

    for replica in &replicas {
        if let Err(error) = models
            .registry()
            .set_status(replica.id, ModelStatus::Stopping)
        {
            log::warn!(
                "Failed to set model {} replica {} to Stopping: {}",
                base_model_id,
                replica.replica_id,
                error
            );
        }
    }

    if let Some(pool) = models.pool(base_model_id) {
        for replica in &replicas {
            if !pool.remove_replica(replica.replica_id) {
                log::debug!(
                    "Replica {} for model {} was not present while stopping",
                    replica.replica_id,
                    base_model_id
                );
            }
        }
    }

    models.stop_runtime(base_model_id);
    resources.kv().detach_engine_for_model(base_model_id);

    for replica in &replicas {
        if let Err(error) = models
            .registry()
            .set_status(replica.id, ModelStatus::Inactive)
        {
            log::warn!(
                "Failed to set model {} replica {} to Inactive: {}",
                base_model_id,
                replica.replica_id,
                error
            );
        }
    }

    Ok(replicas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::memory::{
        MemoryAdmissionFailure, MemoryAllocationClass, MemoryClaim, MemoryDomain, MemoryLease,
        MemoryOwner, MemoryPlan, ModelPriorityLease,
    };
    use crate::runtime::memory::{ReclaimAction, ReclaimPlan, ReclaimStep, ReleaseLevel};
    use crate::runtime::model::manager::MemoryReclaimConfig;
    use crate::runtime::model::reclaim::{
        execute_reclaim_plan, has_room_for, loading_requester, reclaim_for_load, AdmissionReclaim,
        LoadReclaim, StopRules,
    };
    use crate::runtime::model::NoBackendPacks;
    use kapsl_core::ModelRegistry;
    use kapsl_engine_api::{
        BinaryTensorPacket, CancellationToken, Engine, EngineError, EngineHandle, EngineMetrics,
        InferenceRequest,
    };
    use kapsl_hal::device::DeviceInfo;
    use kapsl_scheduler::{ReplicaPool, Scheduler};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    struct LeasedTestEngine {
        lease: std::sync::Mutex<Option<MemoryLease>>,
        priority: std::sync::Mutex<Option<ModelPriorityLease>>,
    }

    #[async_trait::async_trait]
    impl Engine for LeasedTestEngine {
        async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
            Ok(())
        }

        fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
            Ok(request.input.clone())
        }

        fn infer_stream(&self, request: &InferenceRequest) -> kapsl_engine_api::EngineStream {
            let packet = request.input.clone();
            Box::pin(futures::stream::once(async move { Ok(packet) }))
        }

        fn unload(&mut self) {
            self.lease.get_mut().unwrap().take();
            self.priority.get_mut().unwrap().take();
        }

        fn metrics(&self) -> EngineMetrics {
            EngineMetrics::default()
        }

        fn health_check(&self) -> Result<(), EngineError> {
            Ok(())
        }
    }

    fn test_device_info() -> DeviceInfo {
        DeviceInfo {
            cpu_cores: 1,
            total_memory: 1024,
            os_type: "test".to_string(),
            os_release: "test".to_string(),
            has_cuda: false,
            has_metal: false,
            has_rocm: false,
            has_directml: false,
            devices: Vec::new(),
        }
    }

    #[tokio::test]
    async fn stop_transitions_primary_and_autoscaled_replicas_together() {
        let registry = Arc::new(ModelRegistry::new());
        registry.register(ModelInfo::new(
            7,
            "model".to_string(),
            "1".to_string(),
            "onnx".to_string(),
            "cpu".to_string(),
            "basic".to_string(),
            "/tmp/model.aimod".to_string(),
        ));
        registry.register(ModelInfo::new_replica(
            1001,
            1,
            7,
            "model".to_string(),
            "1".to_string(),
            "onnx".to_string(),
            "cpu".to_string(),
            "basic".to_string(),
            "/tmp/model.aimod".to_string(),
        ));

        let models = ModelManager::new(registry.clone());
        let pool: Arc<ReplicaPool<Scheduler>> = Arc::new(ReplicaPool::new());
        models.install_loaded(7, PathBuf::from("/tmp/model.aimod"), pool, Vec::new());
        let resources = RuntimeResources::new(&test_device_info(), NoBackendPacks::shared())
            .expect("runtime resources");
        let _lifecycle_guard = models.lock_lifecycle(7).await;

        let stopped = stop_model_and_replicas(7, &models, &resources).unwrap();
        let mut stopped_ids: Vec<_> = stopped.into_iter().map(|model| model.id).collect();
        stopped_ids.sort_unstable();

        assert_eq!(stopped_ids, vec![7, 1001]);
        assert_eq!(registry.count_active_replicas(7), 0);
        assert_eq!(registry.get(7).unwrap().status, ModelStatus::Inactive);
        assert_eq!(registry.get(1001).unwrap().status, ModelStatus::Inactive);
        assert!(!models.contains_pool(7));
        assert_eq!(
            models.model_path(7),
            Some(PathBuf::from("/tmp/model.aimod"))
        );
    }

    /// A replica is ended through its lifecycle before the model's handles
    /// go: a replica that cannot be proven gone keeps the model as it is.
    #[tokio::test]
    async fn a_replica_is_torn_down_before_its_model_stops() {
        use crate::runtime::resources::ScriptedPackHost;

        let registry = Arc::new(ModelRegistry::new());
        registry.register(ModelInfo::new(
            7,
            "model".to_string(),
            "1".to_string(),
            "safetensors".to_string(),
            "example".to_string(),
            "basic".to_string(),
            "/tmp/model.aimod".to_string(),
        ));
        let models = ModelManager::new(registry.clone());
        let pool: Arc<ReplicaPool<Scheduler>> = Arc::new(ReplicaPool::new());
        models.install_loaded(7, PathBuf::from("/tmp/model.aimod"), pool, Vec::new());
        let resources = RuntimeResources::new(&test_device_info(), NoBackendPacks::shared())
            .expect("runtime resources");
        let host = Arc::new(ScriptedPackHost::default());
        resources.install_pack_host(host.clone()).unwrap();
        let _lifecycle_guard = models.lock_lifecycle(7).await;

        *host.tear_down_error.lock().unwrap() = Some("the adapter is still running".to_string());
        assert_eq!(
            stop_model_and_replicas(7, &models, &resources).unwrap_err(),
            "replica 0 of model 7 (process) could not be torn down: the adapter is still running"
        );
        assert_eq!(
            idle_model_and_replicas(7, &models, &resources).unwrap_err(),
            "replica 0 of model 7 (process) could not be idled: the adapter is still running"
        );
        assert!(models.contains_pool(7));
        assert_eq!(registry.count_active_replicas(7), 1);

        *host.tear_down_error.lock().unwrap() = None;
        stop_model_and_replicas(7, &models, &resources).unwrap();
        assert_eq!(host.calls(), ["tear down model 7"]);
        assert!(!models.contains_pool(7));
        assert_eq!(registry.count_active_replicas(7), 0);
    }

    /// A model that is stopped to serve again later has its replicas idled,
    /// not torn down.
    #[tokio::test]
    async fn a_model_that_will_serve_again_has_its_replicas_idled() {
        use crate::runtime::resources::ScriptedPackHost;

        let registry = Arc::new(ModelRegistry::new());
        registry.register(ModelInfo::new(
            7,
            "model".to_string(),
            "1".to_string(),
            "safetensors".to_string(),
            "example".to_string(),
            "basic".to_string(),
            "/tmp/model.aimod".to_string(),
        ));
        let models = ModelManager::new(registry.clone());
        let pool: Arc<ReplicaPool<Scheduler>> = Arc::new(ReplicaPool::new());
        models.install_loaded(7, PathBuf::from("/tmp/model.aimod"), pool, Vec::new());
        let resources = RuntimeResources::new(&test_device_info(), NoBackendPacks::shared())
            .expect("runtime resources");
        let host = Arc::new(ScriptedPackHost::default());
        resources.install_pack_host(host.clone()).unwrap();
        let _lifecycle_guard = models.lock_lifecycle(7).await;

        idle_model_and_replicas(7, &models, &resources).unwrap();
        assert_eq!(host.calls(), ["idle model 7"]);
        assert!(!models.contains_pool(7));
        assert_eq!(registry.count_active_replicas(7), 0);
    }

    /// Load a model that holds `bytes` of host memory at priority `weight`.
    fn install_host_model(
        models: &ModelManager,
        resources: &RuntimeResources,
        model_id: u32,
        weight: u32,
        bytes: usize,
    ) {
        models.registry().register(ModelInfo::new(
            model_id,
            format!("model-{model_id}"),
            "1".to_string(),
            "onnx".to_string(),
            "cpu".to_string(),
            "basic".to_string(),
            format!("/tmp/model-{model_id}.aimod"),
        ));
        let owner = MemoryOwner::new(model_id, 0);
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::runtime(
            MemoryDomain::Host,
            owner,
            MemoryAllocationClass::PersistentWeights,
            bytes,
        ));
        let lease = resources.memory().admit(&plan).expect("lease");
        let priority = resources.priority().register(owner, weight);
        let engine: EngineHandle = Arc::new(LeasedTestEngine {
            lease: std::sync::Mutex::new(Some(lease)),
            priority: std::sync::Mutex::new(Some(priority)),
        });
        let scheduler = Arc::new(Scheduler::new(vec![engine], 1, 1, 8, true, 1, 0, None));
        let pool = ReplicaPool::new();
        pool.add_replica(0, scheduler);
        models.install_loaded(
            model_id,
            PathBuf::from(format!("/tmp/model-{model_id}.aimod")),
            Arc::new(pool),
            Vec::new(),
        );
    }

    /// What the start API and an idle reload do for a refused load.
    async fn reclaim_for_admission(
        failure: &MemoryAdmissionFailure,
        models: &ModelManager,
        resources: &RuntimeResources,
    ) -> AdmissionReclaim {
        reclaim_for_load(failure, LoadReclaim::KvThenModels, models, resources).await
    }

    fn host_available(resources: &RuntimeResources) -> usize {
        resources
            .memory()
            .snapshot()
            .domain(&MemoryDomain::Host)
            .expect("host domain")
            .available_bytes
    }

    fn refused_load(model_id: u32, weight: u32, bytes: usize) -> MemoryAdmissionFailure {
        let owner = MemoryOwner::new(model_id, 0);
        let mut plan = MemoryPlan::new();
        plan.push(MemoryClaim::runtime(
            MemoryDomain::Host,
            owner,
            MemoryAllocationClass::PersistentWeights,
            bytes,
        ));
        MemoryAdmissionFailure::new(owner, weight, &plan, "synthetic pressure")
    }

    fn host_fixture() -> (Arc<ModelManager>, Arc<RuntimeResources>, usize) {
        let device_info = DeviceInfo {
            total_memory: 64 * 1024 * 1024,
            ..test_device_info()
        };
        let resources = RuntimeResources::new(&device_info, NoBackendPacks::shared())
            .expect("runtime resources");
        let models = ModelManager::new(Arc::new(ModelRegistry::new()));
        models.attach_priority(resources.priority().clone());
        let room = host_available(&resources);
        (models, resources, room)
    }

    fn stop_plan(model_id: u32, priority_weight: u32, bytes: usize) -> ReclaimPlan {
        ReclaimPlan {
            steps: vec![ReclaimStep {
                model_id,
                priority_weight,
                level: ReleaseLevel::Unload,
                action: ReclaimAction::StopModel,
                bytes: vec![(MemoryDomain::Host, bytes)],
            }],
            shortfall: Vec::new(),
        }
    }

    /// The model was planned as idle and then served a request: the stop is
    /// judged again when it runs, and a model that is not quiet stays.
    #[tokio::test]
    async fn a_stop_for_pressure_leaves_a_model_that_had_a_request_a_moment_ago() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 4, room / 2);
        let rules = StopRules {
            idle_floor: Duration::from_secs(30),
            requester: Some(9),
        };
        let outcomes = execute_reclaim_plan(
            &stop_plan(1, 4, room / 2),
            "test",
            &models,
            &resources,
            rules,
            |_| false,
        )
        .await;
        assert!(outcomes.is_empty());
        assert!(models.contains_pool(1));
        assert_eq!(models.preempted_by(1), None);
        assert_eq!(
            models.registry().get(1).unwrap().status,
            ModelStatus::Active
        );
    }

    /// Without `--idle-reload` nothing loads a stopped model on a request,
    /// and a model that is neither loaded nor marked is a 404. A model that
    /// pressure from a load stops is marked as stopped for that load, so its
    /// requests are told to retry and the runtime loads it again.
    #[tokio::test]
    async fn a_model_stopped_for_pressure_from_a_load_is_preempted_not_gone() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 2);
        let rules = StopRules {
            idle_floor: Duration::ZERO,
            requester: Some(9),
        };
        let outcomes = execute_reclaim_plan(
            &stop_plan(1, 1, room / 2),
            "test",
            &models,
            &resources,
            rules,
            |_| false,
        )
        .await;
        assert_eq!(outcomes.len(), 1);
        assert!(!models.contains_pool(1));
        assert_eq!(models.preempted_by(1), Some(9));
        assert!(!models.is_idle_unloaded(1));
        assert!(models.can_serve(1), "its requests must not be a 404");
        assert_eq!(models.preempted_models().len(), 1);
    }

    #[tokio::test]
    async fn the_loading_model_is_the_one_whose_registration_is_not_finished() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 0, 4, room / 4);
        assert_eq!(loading_requester(&resources), None);

        let _loading = resources.priority().register(MemoryOwner::new(1, 0), 3);
        let _lighter = resources.priority().register(MemoryOwner::new(2, 0), 1);
        // The lowest weight decides, so no resident is stopped that any
        // load outranks.
        assert_eq!(loading_requester(&resources), Some((2, 1)));
    }

    /// A load registers its weight before it asks for memory, and its engine
    /// is built well before the model is installed. The model is a load
    /// until `install_loaded` has run: the steps between (the scheduler, the
    /// pool, the registry) are still the load.
    #[tokio::test]
    async fn a_model_counts_as_loading_until_install_loaded_completes() {
        let (models, resources, _room) = host_fixture();
        let lease = resources.priority().register(MemoryOwner::new(5, 0), 2);
        // The engine exists and the pool is built: still loading.
        let pool = Arc::new(ReplicaPool::new());
        assert_eq!(loading_requester(&resources), Some((5, 2)));
        models.install_loaded(5, PathBuf::from("/tmp/model-5.aimod"), pool, Vec::new());
        assert_eq!(loading_requester(&resources), None);
        // The engine, and its registration, go on serving.
        assert_eq!(resources.priority().model_weights().get(&5), Some(&2));
        drop(lease);
    }

    /// A replica an autoscaler adds registers like a load of its own, and
    /// its engine handle is added to the model once it is in the pool.
    #[tokio::test]
    async fn a_replica_counts_as_loading_until_its_handle_is_added() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 0, 4, room / 4);
        assert_eq!(loading_requester(&resources), None);
        let _replica = resources.priority().register(MemoryOwner::new(0, 1), 4);
        assert_eq!(loading_requester(&resources), Some((0, 4)));
        let handle: EngineHandle = Arc::new(LeasedTestEngine {
            lease: std::sync::Mutex::new(None),
            priority: std::sync::Mutex::new(None),
        });
        models.add_swap_handle(0, handle);
        assert_eq!(loading_requester(&resources), None);
    }

    #[tokio::test]
    async fn a_load_that_failed_is_not_loading() {
        let (_models, resources, _room) = host_fixture();
        let failed = resources.priority().register(MemoryOwner::new(5, 0), 1);
        assert_eq!(loading_requester(&resources), Some((5, 1)));
        // A failed load returns its error and drops its registration.
        drop(failed);
        assert_eq!(loading_requester(&resources), None);
    }

    /// A stopped model keeps its registration until its engine is dropped,
    /// which waits for its scheduler queue: for those moments it has a
    /// weight and no pool, as a model that loads does.
    #[tokio::test]
    async fn a_stopped_model_whose_engine_is_still_winding_down_is_not_loading() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 2);
        models.stop_runtime(1);
        assert!(!models.contains_pool(1));
        assert_eq!(loading_requester(&resources), None);
    }

    #[tokio::test]
    async fn a_preempted_model_and_an_idle_unloaded_model_are_not_loading() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 4);
        install_host_model(&models, &resources, 2, 1, room / 4);
        models.begin_preemption(
            1,
            crate::runtime::model::Preempted {
                by_model: Some(9),
                held: Vec::new(),
            },
        );
        models.stop_runtime(1);
        models.begin_idle_unload(2);
        models.stop_runtime(2);
        assert!(models.is_preempted(1) && models.is_idle_unloaded(2));
        // Both engines are still alive here, so both registrations exist.
        assert_eq!(loading_requester(&resources), None);
    }

    /// With nothing loading, pressure has no model to name. Without
    /// `--idle-reload` the model it stops is still preempted, and its
    /// requests are told to retry.
    #[tokio::test]
    async fn a_pressure_stop_with_nothing_loading_is_preempted_without_a_cause() {
        use crate::runtime::resources::{
            ModelTelemetry, ResourcePressure, RuntimePressureConfig, RuntimePressureState,
        };
        use crate::runtime::serving::InferenceService;
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 2);
        let rules = StopRules {
            idle_floor: Duration::ZERO,
            requester: None,
        };
        let outcomes = execute_reclaim_plan(
            &stop_plan(1, 1, room / 2),
            "test",
            &models,
            &resources,
            rules,
            |_| false,
        )
        .await;
        assert_eq!(outcomes.len(), 1);
        assert!(models.is_preempted(1));
        assert_eq!(models.preempted_by(1), None);
        assert!(!models.is_idle_unloaded(1));
        assert!(models.can_serve(1));
        let pressure = ResourcePressure::new(
            Arc::new(std::sync::atomic::AtomicU8::new(
                RuntimePressureState::Normal as u8,
            )),
            Arc::new(RuntimePressureConfig {
                memory_conserve_ratio: 0.8,
                memory_emergency_ratio: 0.9,
                gpu_util_conserve_ratio: 0.8,
                gpu_util_emergency_ratio: Some(0.9),
                gpu_mem_conserve_ratio: 0.8,
                gpu_mem_emergency_ratio: 0.9,
                conserve_max_new_tokens: Some(11),
                emergency_max_new_tokens: Some(5),
            }),
        );
        let service = InferenceService::new(models, pressure, Arc::new(ModelTelemetry::default()));
        assert!(matches!(
            service.ensure_loaded(1).await,
            Err(crate::runtime::model::IdleReloadError::Preempted { .. })
        ));
    }

    #[tokio::test]
    async fn with_idle_reload_a_pressure_stop_with_nothing_loading_is_idle_unloaded() {
        let (models, resources, room) = host_fixture();
        models.configure_idle_unload(crate::runtime::model::IdleUnloadConfig {
            reload_on_request: true,
            ..crate::runtime::model::IdleUnloadConfig::default()
        });
        install_host_model(&models, &resources, 1, 1, room / 2);
        let rules = StopRules {
            idle_floor: Duration::ZERO,
            requester: None,
        };
        execute_reclaim_plan(
            &stop_plan(1, 1, room / 2),
            "test",
            &models,
            &resources,
            rules,
            |_| false,
        )
        .await;
        assert!(models.is_idle_unloaded(1));
        assert!(!models.is_preempted(1));
    }

    #[tokio::test]
    async fn a_refused_load_unloads_an_idle_lower_weight_model_that_covers_it() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 2);

        let failure = refused_load(9, 5, room * 3 / 4);
        assert_eq!(
            reclaim_for_admission(&failure, &models, &resources).await,
            AdmissionReclaim::Released
        );

        assert!(!models.contains_pool(1));
        assert_eq!(
            models.registry().get(1).unwrap().status,
            ModelStatus::Inactive
        );
        // Nothing reloads it on a request without `--idle-reload`, so it is
        // marked as stopped for the load: its requests are told to retry,
        // not told it does not exist.
        assert_eq!(models.preempted_by(1), Some(9));
        assert!(!models.is_idle_unloaded(1));
        assert!(resources
            .memory()
            .snapshot()
            .rows
            .iter()
            .all(|row| row.owner.model_id != 1));
        assert!(host_available(&resources) >= room * 3 / 4);
    }

    /// With `--idle-reload` the stop keeps its idle-unload marking, and the
    /// next request reloads the model, as before.
    #[tokio::test]
    async fn with_idle_reload_a_stopped_model_is_idle_unloaded_and_not_preempted() {
        let (models, resources, room) = host_fixture();
        models.configure_idle_unload(crate::runtime::model::IdleUnloadConfig {
            reload_on_request: true,
            ..crate::runtime::model::IdleUnloadConfig::default()
        });
        install_host_model(&models, &resources, 1, 1, room / 2);
        let failure = refused_load(9, 5, room * 3 / 4);
        assert_eq!(
            reclaim_for_admission(&failure, &models, &resources).await,
            AdmissionReclaim::Released
        );
        assert!(models.is_idle_unloaded(1));
        assert_eq!(models.preempted_by(1), None);
    }

    /// What the serving layer says to a request for the model that a stop
    /// left: without a reloader it is told to retry, and was `NotLoaded`
    /// (a 404 on the routes) when the stop marked it as an idle unload.
    #[tokio::test]
    async fn a_request_for_a_model_reclaim_stopped_is_told_to_retry_not_that_it_is_gone() {
        use crate::runtime::resources::{
            ModelTelemetry, ResourcePressure, RuntimePressureConfig, RuntimePressureState,
        };
        use crate::runtime::serving::InferenceService;
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 2);
        let failure = refused_load(9, 5, room * 3 / 4);
        assert_eq!(
            reclaim_for_admission(&failure, &models, &resources).await,
            AdmissionReclaim::Released
        );
        let pressure = ResourcePressure::new(
            Arc::new(std::sync::atomic::AtomicU8::new(
                RuntimePressureState::Normal as u8,
            )),
            Arc::new(RuntimePressureConfig {
                memory_conserve_ratio: 0.8,
                memory_emergency_ratio: 0.9,
                gpu_util_conserve_ratio: 0.8,
                gpu_util_emergency_ratio: Some(0.9),
                gpu_mem_conserve_ratio: 0.8,
                gpu_mem_emergency_ratio: 0.9,
                conserve_max_new_tokens: Some(11),
                emergency_max_new_tokens: Some(5),
            }),
        );
        let service = InferenceService::new(models, pressure, Arc::new(ModelTelemetry::default()));
        assert!(matches!(
            service.ensure_loaded(1).await,
            Err(crate::runtime::model::IdleReloadError::Preempted { .. })
        ));
    }

    /// A model that starts with the runtime takes idle KV memory only: the
    /// model a refused load of the start API unloads stays up for it.
    #[tokio::test]
    async fn a_refused_startup_load_stops_no_model() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 2);

        let failure = refused_load(9, 5, room * 3 / 4);
        assert_eq!(
            reclaim_for_load(&failure, LoadReclaim::KvOnly, &models, &resources).await,
            AdmissionReclaim::CannotCover
        );
        assert!(models.contains_pool(1));
        assert_eq!(
            models.registry().get(1).unwrap().status,
            ModelStatus::Active
        );
    }

    #[tokio::test]
    async fn nothing_is_released_when_everything_allowed_would_not_be_enough() {
        let (models, resources, room) = host_fixture();
        // Weights may take at most half of host memory, so keep the two
        // models under that.
        install_host_model(&models, &resources, 1, 1, room / 8);
        install_host_model(&models, &resources, 2, 9, room / 4);

        // Model 1 may go, but freeing it leaves the load short; model 2 has
        // a higher weight than the load and must not go.
        let failure = refused_load(9, 5, room * 7 / 8);
        assert_eq!(
            reclaim_for_admission(&failure, &models, &resources).await,
            AdmissionReclaim::CannotCover
        );
        assert!(models.contains_pool(1));
        assert!(models.contains_pool(2));
    }

    #[tokio::test]
    async fn an_equal_weight_model_goes_only_once_idle_past_the_floor() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 5, room / 2);
        let failure = refused_load(9, 5, room * 3 / 4);

        // Just loaded: idle for less than the 5-minute default floor.
        assert_eq!(
            reclaim_for_admission(&failure, &models, &resources).await,
            AdmissionReclaim::CannotCover
        );
        assert!(models.contains_pool(1));

        models.configure_reclaim(MemoryReclaimConfig {
            equal_weight_idle_floor: Some(Duration::ZERO),
            ..MemoryReclaimConfig::default()
        });
        assert_eq!(
            reclaim_for_admission(&failure, &models, &resources).await,
            AdmissionReclaim::Released
        );
        assert!(!models.contains_pool(1));
    }

    #[tokio::test]
    async fn a_load_that_fits_already_releases_nothing() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 4);
        let failure = refused_load(9, 5, room / 2);
        assert_eq!(
            reclaim_for_admission(&failure, &models, &resources).await,
            AdmissionReclaim::NothingShort
        );
        assert!(models.contains_pool(1));
    }

    fn preempt_after(models: &ModelManager, grace: Option<Duration>) {
        models.configure_reclaim(MemoryReclaimConfig {
            preempt_grace: grace,
            ..MemoryReclaimConfig::default()
        });
    }

    #[tokio::test]
    async fn a_refused_load_drains_a_busy_model_of_a_lower_weight() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 2);
        preempt_after(&models, Some(Duration::from_secs(30)));
        let (pool, request) = models.pool_for_request(1).expect("loaded");
        drop(pool);
        let failure = refused_load(9, 5, room * 3 / 4);

        // The request ends well inside the grace period, and the load that
        // waits for it goes on as soon as it has.
        let ends = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            drop(request);
        });
        assert_eq!(
            reclaim_for_admission(&failure, &models, &resources).await,
            AdmissionReclaim::Released
        );
        ends.await.expect("the request ended");

        assert!(!models.contains_pool(1));
        assert_eq!(
            models.registry().get(1).unwrap().status,
            ModelStatus::Inactive
        );
        // Preempted, not idle: a request does not load it again, and it
        // still answers for its ID with the reason.
        assert_eq!(models.preempted_by(1), Some(9));
        assert!(!models.is_idle_unloaded(1));
        assert!(models.can_serve(1));
        assert!(host_available(&resources) >= room * 3 / 4);

        // It comes back once what it held is free, which it is here: the
        // refused load of this test never took the room.
        let held = models.preempted_models().remove(0).1.held;
        assert!(!held.is_empty());
        assert!(has_room_for(&resources, &held));
        assert!(!has_room_for(
            &resources,
            &[(MemoryDomain::Host, host_available(&resources) + 1)]
        ));
    }

    #[tokio::test]
    async fn requests_that_outlast_the_grace_period_are_cancelled() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 2);
        preempt_after(&models, Some(Duration::from_millis(50)));
        let (pool, mut request) = models.pool_for_request(1).expect("loaded");
        drop(pool);
        let cancellation = CancellationToken::new();
        request.cancel_on_drain(&cancellation);
        let failure = refused_load(9, 5, room * 3 / 4);

        // The request runs until it is cancelled, like a long generation.
        let ends = tokio::spawn(async move {
            while !cancellation.is_cancelled() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            request.drained()
        });
        assert_eq!(
            reclaim_for_admission(&failure, &models, &resources).await,
            AdmissionReclaim::Released
        );
        assert!(ends.await.expect("the request ended"));

        assert!(!models.contains_pool(1));
        assert_eq!(models.preempted_by(1), Some(9));
    }

    #[tokio::test]
    async fn a_busy_model_keeps_serving_with_preemption_off_or_an_equal_weight() {
        let (models, resources, room) = host_fixture();
        install_host_model(&models, &resources, 1, 1, room / 2);
        let (pool, request) = models.pool_for_request(1).expect("loaded");
        drop(pool);

        preempt_after(&models, None);
        let higher = refused_load(9, 5, room * 3 / 4);
        assert!(higher.holders().is_empty());
        assert_eq!(
            reclaim_for_admission(&higher, &models, &resources).await,
            AdmissionReclaim::CannotCover
        );
        // The refusal now says who is in the way.
        let [holder] = higher.holders() else {
            panic!("one model holds the memory: {:?}", higher.holders());
        };
        assert_eq!((holder.model_id, holder.priority_weight), (1, 1));
        assert!(holder.busy);
        assert_eq!(holder.domain, MemoryDomain::Host);
        assert!(
            higher
                .to_string()
                .contains("; the memory is held by: model 1, weight 1, busy, holds "),
            "{higher}"
        );

        preempt_after(&models, Some(Duration::ZERO));
        let equal = refused_load(9, 1, room * 3 / 4);
        assert_eq!(
            reclaim_for_admission(&equal, &models, &resources).await,
            AdmissionReclaim::CannotCover
        );

        assert!(models.contains_pool(1));
        assert_eq!(models.preempted_by(1), None);
        assert!(models.pool_for_request(1).is_some());
        drop(request);
    }
}
