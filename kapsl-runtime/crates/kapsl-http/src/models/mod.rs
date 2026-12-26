use crate::reply::reply_into_response;
use kapsl_auth::AuthService;
use kapsl_core::AutoScaler;
use kapsl_engine_core::runtime::model::ModelRuntime;
use kapsl_engine_core::runtime::resources::ModelTelemetry;
use kapsl_engine_core::runtime::serving::InferenceService;
use kapsl_retrieval::rag::RagService;
use parking_lot::RwLock;
use std::sync::Arc;
use warp::Filter;

mod infer;
mod infer_stream;
mod lifecycle;
mod reader;
mod scaling;
mod swap;

pub(crate) use infer::{build_model_infer_route, ModelInferRouteConfig};
pub(crate) use infer_stream::build_model_infer_stream_route;
pub(crate) use lifecycle::{build_model_lifecycle_routes, ModelLifecycleRoutesConfig};
use reader::{build_model_reader_routes, ModelReaderRoutesConfig};
use scaling::{build_model_scaling_routes, ModelScalingRoutesConfig};
pub(crate) use swap::{build_model_swap_routes, ModelSwapRoutesConfig};

pub(crate) struct ModelRoutes {
    pub(crate) reader: warp::filters::BoxedFilter<(warp::reply::Response,)>,
    pub(crate) admin: warp::filters::BoxedFilter<(warp::reply::Response,)>,
}

pub(crate) struct ModelRoutesConfig {
    pub(crate) model_runtime: Arc<ModelRuntime>,
    pub(crate) inference: Arc<InferenceService>,
    pub(crate) telemetry: Arc<ModelTelemetry>,
    pub(crate) rag: RagService,
    pub(crate) auto_scaler: Arc<RwLock<AutoScaler>>,
    pub(crate) log_sensitive_ids: bool,
    /// Authorizes the inference routes' callers.
    pub(crate) auth: AuthService,
}

pub(crate) fn build_model_routes(config: ModelRoutesConfig) -> ModelRoutes {
    let ModelRoutesConfig {
        model_runtime,
        inference,
        telemetry,
        rag,
        auto_scaler: auto_scaler_api,
        log_sensitive_ids: log_sensitive_ids_for_api,
        auth,
    } = config;
    let models = model_runtime.models().clone();
    let shared_metrics_clone = model_runtime.shared_metrics().clone();

    let reader_routes = build_model_reader_routes(ModelReaderRoutesConfig {
        models: models.clone(),
        shared_metrics: shared_metrics_clone.clone(),
        telemetry,
        replica_state: {
            let runtime = model_runtime.clone();
            Arc::new(move |model_id, replica_id| runtime.replica_state(model_id, replica_id))
        },
    });

    let lifecycle_routes = build_model_lifecycle_routes(ModelLifecycleRoutesConfig {
        model_runtime: model_runtime.clone(),
    });

    let swap_routes = build_model_swap_routes(ModelSwapRoutesConfig {
        models: models.clone(),
    });

    let infer_config = ModelInferRouteConfig {
        models: models.clone(),
        inference,
        log_sensitive_ids: log_sensitive_ids_for_api,
        rag,
        auth,
    };
    let infer_route = build_model_infer_route(infer_config.clone());
    let infer_stream_route = build_model_infer_stream_route(infer_config);

    let scaling_routes = build_model_scaling_routes(ModelScalingRoutesConfig {
        auto_scaler: auto_scaler_api.clone(),
    });

    let reader = reader_routes
        .or(infer_route)
        .or(infer_stream_route)
        .or(scaling_routes.reader)
        .map(reply_into_response)
        .boxed();
    let admin = lifecycle_routes
        .or(swap_routes)
        .or(scaling_routes.admin)
        .map(reply_into_response)
        .boxed();

    ModelRoutes { reader, admin }
}
