//! Starting a model on request: the ID it runs under, the package and options
//! it is loaded with, and what becomes of the load.

use crate::runtime::config::DeviceUnavailable;
use crate::runtime::memory::{MemoryAdmissionFailure, MemoryDomain, MemoryHolder};
use crate::runtime::model::load_plan::ModelLoadOptions;
use crate::runtime::model::{BackendRequest, ModelRuntime, SettingOverride};
use crate::runtime::resources::Placement;
use kapsl_core::{ModelInfo, ModelStatus};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::task::JoinHandle;

/// A request to start a model. What it leaves out is as the package or the
/// model's last load says.
#[derive(Debug)]
pub struct StartModel {
    pub target: StartTarget,
    pub topology: Option<String>,
    pub tp_degree: Option<usize>,
    pub serving_backend: Option<BackendRequest>,
    pub placement: Option<Placement>,
    pub pack_settings: Vec<SettingOverride>,
    pub max_queue_wait: Option<Duration>,
    /// Idle timeout for this model only; 0 keeps it loaded.
    pub idle_unload_seconds: Option<u64>,
}

/// Which model a request starts.
#[derive(Debug)]
pub enum StartTarget {
    /// The package at `path`, under `model_id` or under a free ID.
    Package {
        path: PathBuf,
        model_id: Option<u32>,
    },
    /// The stopped model `model_id` again: the package it had, with the
    /// options it had.
    Stopped { model_id: u32 },
}

/// Why a start request loads nothing.
#[derive(Debug)]
pub enum StartModelError {
    /// The ID is taken. `status` is that of a model that is listed under it
    /// but has no replicas.
    AlreadyExists {
        model_id: u32,
        status: Option<ModelStatus>,
    },
    AlreadyStarting {
        model_id: u32,
    },
    /// The model to start again has no package this runtime knows of.
    NoPackage {
        model_id: u32,
    },
    PathNotFound {
        path: PathBuf,
    },
    InvalidPath {
        path: PathBuf,
        error: std::io::Error,
    },
}

impl std::fmt::Display for StartModelError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyExists {
                model_id,
                status: None,
            } => write!(formatter, "Model ID {model_id} already exists"),
            Self::AlreadyExists {
                model_id,
                status: Some(status),
            } => write!(
                formatter,
                "Model ID {model_id} already exists (status: {status:?})"
            ),
            Self::AlreadyStarting { model_id } => {
                write!(formatter, "Model ID {model_id} is already starting")
            }
            Self::NoPackage { model_id } => write!(
                formatter,
                "Model ID {model_id} has no package to start again"
            ),
            Self::PathNotFound { path } => {
                write!(formatter, "Model path does not exist: {path:?}")
            }
            Self::InvalidPath { path, error } => {
                write!(formatter, "Invalid model path {path:?}: {error}")
            }
        }
    }
}

impl std::error::Error for StartModelError {}

/// Why the load of a model that was started failed.
#[derive(Debug)]
pub enum ModelLoadFailure {
    /// Refused by the memory authority. `held_by` is the models that hold the
    /// `requested` memory, when releasing what the load may take did not make
    /// room.
    MemoryDenied {
        message: String,
        requested: Vec<(MemoryDomain, usize)>,
        held_by: Vec<MemoryHolder>,
    },
    /// The model names a CUDA device this process cannot use.
    DeviceUnavailable {
        message: String,
        device_id: usize,
    },
    Failed {
        message: String,
    },
}

impl ModelLoadFailure {
    fn from_load_error(error: &(dyn std::error::Error + 'static)) -> Self {
        let message = error.to_string();
        if let Some(unavailable) = error.downcast_ref::<DeviceUnavailable>() {
            return Self::DeviceUnavailable {
                message,
                device_id: unavailable.device_id,
            };
        }
        match error.downcast_ref::<MemoryAdmissionFailure>() {
            Some(failure) => Self::MemoryDenied {
                message,
                requested: failure.requested_bytes().to_vec(),
                held_by: failure.holders().to_vec(),
            },
            None => Self::Failed { message },
        }
    }

    /// The task that loads the model panicked or was cancelled.
    fn from_task_error(error: &tokio::task::JoinError) -> Self {
        Self::Failed {
            message: format!("loader task failed: {error}"),
        }
    }
}

/// A model that is being loaded. The load goes on when this is dropped.
#[derive(Debug)]
pub struct StartingModel {
    model_id: u32,
    load: JoinHandle<Result<(), ModelLoadFailure>>,
}

impl StartingModel {
    pub fn model_id(&self) -> u32 {
        self.model_id
    }

    /// Wait until the model is active, or its load has failed.
    pub async fn loaded(self) -> Result<(), ModelLoadFailure> {
        self.load
            .await
            .unwrap_or_else(|error| Err(ModelLoadFailure::from_task_error(&error)))
    }
}

/// The registry entry of a model whose package was not read, or cannot be:
/// it goes by the file name of `package`.
pub fn unread_model_info(model_id: u32, package: &Path, device: &str) -> ModelInfo {
    let name = package
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("unknown");
    ModelInfo::new(
        model_id,
        name.to_string(),
        "unknown".to_string(),
        "unknown".to_string(),
        device.to_string(),
        "basic".to_string(),
        crate::paths::display_path(package),
    )
}

impl ModelRuntime {
    /// Start a model: list it as starting and load it in a task of its own.
    ///
    /// The model's lifecycle lock is held from here until that task is done.
    /// An ID this gives the model is given back when the model does not load.
    pub async fn start_model(
        self: &Arc<Self>,
        request: StartModel,
    ) -> Result<StartingModel, StartModelError> {
        let (model_id, assigned) = match &request.target {
            StartTarget::Package { model_id: None, .. } => (self.models.allocate_model_id(), true),
            StartTarget::Package {
                model_id: Some(model_id),
                ..
            }
            | StartTarget::Stopped { model_id } => (*model_id, false),
        };
        let lifecycle = self.models.lock_lifecycle(model_id).await;
        let idle_unload_seconds = request.idle_unload_seconds;
        let (package, options) = match self.package_to_start(model_id, request) {
            Ok(load) => load,
            Err(refusal) => {
                if assigned {
                    self.models.release_model_id(model_id);
                }
                return Err(refusal);
            }
        };

        let runtime = Arc::clone(self);
        let load = tokio::spawn(async move {
            let _lifecycle = lifecycle;
            runtime
                .load_started_model(model_id, assigned, package, options, idle_unload_seconds)
                .await
        });
        Ok(StartingModel { model_id, load })
    }

    /// Check that `model_id` can be started as `request` asks, and list it as
    /// starting. Returns the package and the options to load it with.
    fn package_to_start(
        &self,
        model_id: u32,
        request: StartModel,
    ) -> Result<(PathBuf, ModelLoadOptions), StartModelError> {
        let registry = self.models.registry();
        if self.models.contains_pool(model_id) {
            return Err(StartModelError::AlreadyExists {
                model_id,
                status: None,
            });
        }
        match registry.get(model_id).map(|listed| listed.status) {
            None | Some(ModelStatus::Inactive) => {}
            Some(ModelStatus::Starting | ModelStatus::Loading) => {
                return Err(StartModelError::AlreadyStarting { model_id });
            }
            Some(status) => {
                return Err(StartModelError::AlreadyExists {
                    model_id,
                    status: Some(status),
                });
            }
        }

        let (package, options) = match request.target {
            StartTarget::Package { path, .. } => (path, ModelLoadOptions::new("data-parallel", 1)),
            StartTarget::Stopped { .. } => self
                .kept_load(model_id)
                .ok_or(StartModelError::NoPackage { model_id })?,
        };
        let options = options.overridden_by(
            request.topology,
            request.tp_degree,
            request.serving_backend,
            request.placement,
            request.pack_settings,
            request.max_queue_wait,
        );
        log::info!("Attempting to start model {model_id} from path: {package:?}");

        if !package.exists() {
            log::error!("Model path does not exist: {package:?}");
            return Err(StartModelError::PathNotFound { path: package });
        }
        let absolute_path = match package.canonicalize() {
            Ok(path) => path,
            Err(error) => {
                log::error!("Failed to canonicalize model path {package:?}: {error}");
                return Err(StartModelError::InvalidPath {
                    path: package,
                    error,
                });
            }
        };

        // The load selects the provider. Do not claim that the detected
        // fastest device is it while the model is still starting.
        let mut listed = unread_model_info(model_id, &absolute_path, "pending");
        listed.status = ModelStatus::Starting;
        // A model that is listed already keeps its status through the update.
        if registry.get(model_id).is_some() {
            let _ = registry.set_status(model_id, ModelStatus::Starting);
        }
        registry.upsert(listed);
        Ok((package, options))
    }

    /// Load a model [`Self::start_model`] listed as starting and record what
    /// became of it. The caller holds the model's lifecycle lock.
    async fn load_started_model(
        self: &Arc<Self>,
        model_id: u32,
        assigned: bool,
        package: PathBuf,
        options: ModelLoadOptions,
        idle_unload_seconds: Option<u64>,
    ) -> Result<(), ModelLoadFailure> {
        let models = &self.models;
        let registry = models.registry();
        let loaded = self
            .load_model_with_reclaim(model_id, &package, &options)
            .await;
        match loaded {
            Ok(Ok((pool, handles))) => {
                models.install_loaded(model_id, package, pool, handles);
                // An idle reload repeats this load, so keep what the request
                // asked for.
                models.remember_load_options(model_id, options);
                if let Some(seconds) = idle_unload_seconds {
                    models.set_idle_timeout_override(
                        model_id,
                        (seconds > 0).then(|| Duration::from_secs(seconds)),
                    );
                }
                let _ = registry.set_status(model_id, ModelStatus::Active);
                Ok(())
            }
            Ok(Err(error)) => {
                log::error!("Failed to load model {model_id}: {error}");
                self.end_failed_start(model_id, assigned);
                if !assigned {
                    // The model stays listed as inactive; show why with it.
                    // Starting it again repeats this load, except that a
                    // model the next request reloads keeps the package that
                    // reload loads.
                    let attempted = (!models.reloads_on_request(model_id)).then_some(package);
                    if attempted.is_some() {
                        models.remember_load_options(model_id, options);
                    }
                    models.record_load_failure(model_id, attempted, error.to_string());
                }
                Err(ModelLoadFailure::from_load_error(error.as_ref()))
            }
            Err(error) => {
                log::error!("Loader task panicked/cancelled for {model_id}: {error}");
                self.end_failed_start(model_id, assigned);
                Err(ModelLoadFailure::from_task_error(&error))
            }
        }
    }

    /// List a model that did not load as inactive, or no longer when the
    /// start gave it its ID.
    fn end_failed_start(&self, model_id: u32, assigned: bool) {
        let registry = self.models.registry();
        let _ = registry.set_status(model_id, ModelStatus::Inactive);
        if assigned {
            registry.unregister(model_id);
            self.models.release_model_id(model_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hidden_device_is_no_memory_denial() {
        let error: Box<dyn std::error::Error + Send + Sync> = Box::new(DeviceUnavailable {
            device_id: 1,
            detail: "engine CUDA device 1 is not visible to this process".to_string(),
        });

        let failure = ModelLoadFailure::from_load_error(error.as_ref());

        let ModelLoadFailure::DeviceUnavailable { message, device_id } = failure else {
            panic!("{failure:?}");
        };
        assert_eq!(device_id, 1);
        assert_eq!(message, error.to_string());
    }
}
