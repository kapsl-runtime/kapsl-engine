#[cfg(feature = "gpu-device-pool")]
use crate::runtime::model::load_plan::device_memory_bootstrap_plan;
use crate::runtime::model::load_plan::ModelLoadPlan;
use crate::runtime::model::manager::ModelManager;
use crate::runtime::model::pack_replica::pack_replica_limit;
use crate::runtime::model::replica::{load_replica, LoadedReplica, ReplicaLoadRole};
use crate::runtime::model::ModelRuntime;
use crate::DynError;
use kapsl_core::ModelStatus;
use kapsl_engine_api::EngineHandle;
use kapsl_scheduler::Scheduler;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

impl ModelRuntime {
    /// Scale up a model by adding a new replica.
    pub(crate) async fn scale_up_model(
        &self,
        base_model_id: u32,
        replica_id: u32,
        unique_id: u32,
        model_path: &Path,
    ) -> Result<(Arc<Scheduler>, EngineHandle), DynError> {
        let started = Instant::now();
        #[cfg(feature = "gpu-device-pool")]
        self.resources
            .attach_device_memory_metrics(self.shared_metrics.clone());
        log::info!(
            "Scaling up Model ID {} - Creating replica #{}",
            base_model_id,
            replica_id
        );

        let plan = self
            .plan_scale_up_replica(base_model_id, replica_id, unique_id, model_path)
            .await?;
        if let Some(route) = plan.pack_route() {
            let running = self
                .models
                .pool(base_model_id)
                .map_or(0, |pool| pool.size());
            let reached =
                pack_replica_limit(route.pack()).filter(|&limit| running >= limit as usize);
            if let Some(limit) = reached {
                return Err(format!(
                    "backend pack {} runs at most {limit} replica(s) of a model, and model \
                     {base_model_id} has {running}",
                    route.pack_name()
                )
                .into());
            }
        }
        #[cfg(feature = "gpu-device-pool")]
        {
            let bootstrap = device_memory_bootstrap_plan(
                std::iter::once(&plan),
                self.device_info(),
                self.resources.backend_packs(),
            )?;
            self.resources.ensure_device_pools(&bootstrap)?;
        }
        let LoadedReplica {
            scheduler,
            mut swap_handles,
            model_info,
        } = load_replica(
            plan,
            ReplicaLoadRole::Autoscaled,
            self.device_info(),
            self.resources.clone(),
            &self.shared_metrics,
        )
        .await?;
        if swap_handles.len() != 1 {
            return Err(format!(
                "Autoscaled replica {} for model {} produced {} engines; exactly one is required",
                replica_id,
                base_model_id,
                swap_handles.len()
            )
            .into());
        }
        let swap_handle = swap_handles.pop().expect("length checked above");
        self.models.registry().upsert(model_info);
        self.models
            .record_load_duration(base_model_id, started.elapsed());

        log::info!(
            "✓ Replica #{} started for Model ID {}",
            replica_id,
            base_model_id
        );

        Ok((scheduler, swap_handle))
    }

    /// Scale down a model by removing a replica.
    pub(crate) async fn scale_down_model(
        &self,
        base_model_id: u32,
        replica_id: u32,
        unique_id: u32,
    ) -> Result<(), DynError> {
        scale_down_model(base_model_id, replica_id, unique_id, &self.models).await
    }

    /// Plan a scale-up replica with the options its model was loaded with, so
    /// every replica of a model runs the same engine and topology as the first.
    /// A model started from the command line has none remembered and takes the
    /// runtime's defaults, which are what it was loaded with.
    pub(crate) async fn plan_scale_up_replica(
        &self,
        base_model_id: u32,
        replica_id: u32,
        unique_id: u32,
        model_path: &Path,
    ) -> Result<ModelLoadPlan, DynError> {
        let planner = Arc::clone(&self.load_planner);
        let options = self.models.load_options(base_model_id);
        let package_path = model_path.to_path_buf();
        run_off_runtime("replica load planning", move || {
            planner.prepare(
                base_model_id,
                unique_id,
                replica_id,
                &package_path,
                options.as_ref(),
            )
        })
        .await
    }
}

/// Runs blocking lifecycle work on the blocking pool instead of the calling
/// async worker.
///
/// Planning a replica opens its package, which unpacks the whole archive:
/// about twenty seconds for a 3 GB model. The autoscaler's timer wakes it on
/// the worker that was polling the runtime's I/O and timer driver, and a
/// worker with a single task does not wake a sleeping peer to take the driver
/// over. Blocking there stops every socket and timer in the process until the
/// work returns. That includes the KV control socket, whose clients give up
/// after two seconds, so a busy vLLM replica lost its leases and died whenever
/// a second replica was being prepared.
async fn run_off_runtime<T, F>(what: &'static str, work: F) -> Result<T, DynError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, DynError> + Send + 'static,
{
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| format!("{what} task failed before completion: {error}"))?
}

/// Internal implementation retained for priority-reclamation paths that run
/// before a complete [`ModelRuntime`] is available in unit tests.
pub(crate) async fn scale_down_model(
    base_model_id: u32,
    replica_id: u32,
    unique_id: u32,
    models: &ModelManager,
) -> Result<(), DynError> {
    log::info!(
        "Scaling down Model ID {} - Removing replica #{}",
        base_model_id,
        replica_id
    );

    if let Err(error) = models
        .registry()
        .set_status(unique_id, ModelStatus::Stopping)
    {
        log::error!("Failed to set status to Stopping for {unique_id}: {error}");
    }

    let pool = models.pool(base_model_id);
    if let Some(pool) = pool {
        let removed = pool.remove_replica(replica_id);
        if !removed {
            let _ = models.registry().set_status(unique_id, ModelStatus::Active);
            return Err(format!(
                "Replica #{} was not present in pool for model {}",
                replica_id, base_model_id
            )
            .into());
        }
    } else {
        let _ = models.registry().set_status(unique_id, ModelStatus::Active);
        return Err(format!("Replica pool not found for model {base_model_id}").into());
    }

    // Scale-up appends one hot-swap handle per replica; scale-down removes
    // replicas in descending ID order, so the matching handle is the tail.
    models.pop_swap_handle(base_model_id);

    if let Err(error) = models
        .registry()
        .set_status(unique_id, ModelStatus::Inactive)
    {
        log::error!("Failed to set status to Inactive for {unique_id}: {error}");
    }

    log::info!(
        "✓ Replica #{} stopped for Model ID {}",
        replica_id,
        base_model_id
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    mod replica_options {
        use crate::runtime::model::load_plan::{
            BackendLoadTuning, BackendTuningProvider, ModelLoadDefaults, ModelLoadOptions,
            ModelLoadPlanner,
        };
        use crate::runtime::model::manager::ModelManager;
        use crate::runtime::model::{
            ModelRuntime, NoBackendPacks, ResolvedServingBackend, ServingBackendPolicy,
            ServingBackendSource,
        };
        use crate::runtime::resources::RuntimeResources;
        use kapsl_core::{EngineKind, ModelRegistry};
        use kapsl_hal::device::{Device, DeviceBackend, DeviceInfo};
        use std::path::PathBuf;
        use std::sync::Arc;

        const MODEL_ID: u32 = 3;

        struct NoTuning;

        impl BackendTuningProvider for NoTuning {
            fn resolve(&self, _model_id: u32, _engine_kind: EngineKind) -> BackendLoadTuning {
                BackendLoadTuning::None
            }
        }

        fn cpu_host() -> DeviceInfo {
            DeviceInfo {
                cpu_cores: 4,
                total_memory: 8 * 1024 * 1024 * 1024,
                os_type: "linux".to_string(),
                os_release: "test".to_string(),
                has_cuda: false,
                has_metal: false,
                has_rocm: false,
                has_directml: false,
                devices: vec![Device {
                    id: 0,
                    name: "test-cpu".to_string(),
                    backend: DeviceBackend::Cpu,
                    memory_mb: 0,
                    compute_units: 4,
                    pci_bus_id: None,
                    partition_id: None,
                    driver_version: None,
                    cuda_version: None,
                    compute_capability: None,
                    utilization_gpu_pct: None,
                    temperature_c: None,
                    supports_fp16: false,
                    supports_int8: false,
                }],
            }
        }

        /// A runtime whose defaults name no serving backend, and a raw GGUF
        /// model file, which names none either.
        fn runtime_and_model() -> (ModelRuntime, PathBuf) {
            let device_info = Arc::new(cpu_host());
            let planner = Arc::new(ModelLoadPlanner::new(
                device_info.clone(),
                ModelLoadDefaults {
                    batch_size: 1,
                    scheduler_queue_size: 1,
                    scheduler_max_micro_batch: 1,
                    scheduler_queue_delay_ms: 0,
                    options: ModelLoadOptions::new("data-parallel", 1),
                },
                Arc::new(NoTuning),
            ));
            let resources =
                RuntimeResources::new(device_info.as_ref(), NoBackendPacks::shared()).unwrap();
            let models = ModelManager::new(Arc::new(ModelRegistry::new()));
            let metrics =
                kapsl_monitor::metrics::KapslMetrics::new(&Arc::new(prometheus::Registry::new()));
            let runtime = ModelRuntime::new(planner, resources, models, metrics);

            let dir = std::env::temp_dir().join(format!(
                "kapsl-replica-options-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let model = dir.join("model.gguf");
            std::fs::write(&model, b"GGUF").unwrap();
            (runtime, model)
        }

        /// A replica asks for the engine its model was loaded with, not the
        /// runtime's default: the first load asked for vLLM, which a GGUF model
        /// cannot have, so the replica's plan is refused the same way.
        #[tokio::test]
        async fn a_scale_up_replica_plans_with_its_models_load_options() {
            let (runtime, model) = runtime_and_model();

            let plan = runtime
                .plan_scale_up_replica(MODEL_ID, 1, 1001, &model)
                .await
                .expect("a replica of a command-line model takes the runtime defaults");
            assert_eq!(plan.serving_backend.source, ServingBackendSource::Package);
            assert_eq!(
                plan.serving_backend.selected,
                ResolvedServingBackend::Builtin
            );

            runtime.models().remember_load_options(
                MODEL_ID,
                ModelLoadOptions::new("data-parallel", 1).with_serving_backend(Some(
                    crate::runtime::model::BackendRequest::Pack("vllm".to_string()),
                )),
            );
            let error = runtime
                .plan_scale_up_replica(MODEL_ID, 2, 1002, &model)
                .await
                .err()
                .expect("the replica must ask for vLLM too")
                .to_string();
            assert!(
                error.contains("the requested serving backend `vllm`"),
                "{error}"
            );

            // An engine the model can have: the replica gets it.
            runtime.models().remember_load_options(
                MODEL_ID,
                ModelLoadOptions::new("data-parallel", 1)
                    .with_serving_backend(Some(ServingBackendPolicy::LlamaCpp.into())),
            );
            let plan = runtime
                .plan_scale_up_replica(MODEL_ID, 3, 1003, &model)
                .await
                .expect("a replica on llama.cpp");
            assert_eq!(
                plan.serving_backend.source,
                ServingBackendSource::LoadRequest
            );
            assert_eq!(
                plan.serving_backend.selected,
                ResolvedServingBackend::LlamaCpp
            );
        }
    }

    /// On a single-threaded runtime nothing else runs while a task blocks its
    /// thread, so a ticker that keeps advancing proves the work left it.
    #[tokio::test]
    async fn blocking_lifecycle_work_leaves_the_runtime_running() {
        let ticks = Arc::new(AtomicUsize::new(0));
        let ticker = tokio::spawn({
            let ticks = Arc::clone(&ticks);
            async move {
                loop {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    ticks.fetch_add(1, Ordering::Relaxed);
                }
            }
        });

        let value = run_off_runtime("test work", || {
            std::thread::sleep(Duration::from_millis(250));
            Ok(7)
        })
        .await
        .unwrap();
        ticker.abort();

        assert_eq!(value, 7);
        assert!(
            ticks.load(Ordering::Relaxed) >= 10,
            "the runtime stalled while lifecycle work ran"
        );
    }

    #[tokio::test]
    async fn failed_lifecycle_work_names_the_step() {
        let error = run_off_runtime::<(), _>("test work", || panic!("lifecycle work panicked"))
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("test work task failed before completion"),
            "{error}"
        );
    }
}
