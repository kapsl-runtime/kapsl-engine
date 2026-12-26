//! The routes that replace the weights of a loaded model in place.

use crate::reply::reply_into_response;
use kapsl_engine_core::runtime::model::{HotSwapError, ModelManager};
use serde::Serialize;
use std::path::Path;
use std::sync::Arc;
use warp::http::StatusCode;
use warp::reply::{Json, WithStatus};
use warp::Filter;

pub(crate) struct ModelSwapRoutesConfig {
    pub(crate) models: Arc<ModelManager>,
}

fn error_reply(status: StatusCode, error: String) -> WithStatus<Json> {
    #[derive(Serialize)]
    struct SwapErrResp {
        error: String,
    }

    warp::reply::with_status(warp::reply::json(&SwapErrResp { error }), status)
}

/// The reply of a hot-swap request for `model_id`: what it returns, or why it
/// was not done.
fn swap_reply<T: Serialize>(model_id: u32, result: Result<T, HotSwapError>) -> WithStatus<Json> {
    match result {
        Ok(reply) => warp::reply::with_status(warp::reply::json(&reply), StatusCode::OK),
        Err(HotSwapError::NotLoaded) => {
            error_reply(StatusCode::NOT_FOUND, format!("model {model_id} not found"))
        }
        Err(HotSwapError::Unsupported) => error_reply(
            StatusCode::BAD_REQUEST,
            "backend does not support hot-swap".to_string(),
        ),
        Err(HotSwapError::Engine(error)) => {
            error_reply(StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
        }
    }
}

pub(crate) fn build_model_swap_routes(
    config: ModelSwapRoutesConfig,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let models = config.models;

    #[derive(Serialize)]
    struct SwapMsgResp {
        message: String,
    }
    #[derive(Serialize)]
    struct SwapStatusResp {
        model_id: u32,
        supports_swap: bool,
        staged: bool,
    }

    // POST /api/models/:id/stage - Pre-load next model weights into CPU RAM
    let models_for_stage = models.clone();
    let stage_model_route = warp::path!("api" / "models" / u32 / "stage")
        .and(warp::post())
        .and(warp::body::json())
        .then(move |model_id: u32, body: serde_json::Value| {
            let models = models_for_stage.clone();
            async move {
                let Some(path) = body.get("model_path").and_then(|v| v.as_str()) else {
                    return error_reply(StatusCode::BAD_REQUEST, "missing model_path".to_string());
                };
                let staged = models.stage_weights(model_id, Path::new(path)).await;
                swap_reply(
                    model_id,
                    staged.map(|()| SwapMsgResp {
                        message: format!(
                            "model {model_id} staged from {path}; call /swap when ready"
                        ),
                    }),
                )
            }
        });

    // POST /api/models/:id/swap - Activate staged weights (PCIe transfer only)
    let models_for_swap = models.clone();
    let swap_model_route = warp::path!("api" / "models" / u32 / "swap")
        .and(warp::post())
        .then(move |model_id: u32| {
            let models = models_for_swap.clone();
            async move {
                let swapped = models.swap_weights(model_id).await;
                swap_reply(
                    model_id,
                    swapped.map(|()| SwapMsgResp {
                        message: format!("model {model_id} swapped to staged weights"),
                    }),
                )
            }
        });

    // GET /api/models/:id/swap-status - Check hot-swap staging readiness
    let swap_status_route = warp::path!("api" / "models" / u32 / "swap-status")
        .and(warp::get())
        .map(move |model_id: u32| {
            swap_reply(
                model_id,
                models.hot_swap_state(model_id).map(|state| SwapStatusResp {
                    model_id,
                    supports_swap: state.supported,
                    staged: state.staged,
                }),
            )
        });

    stage_model_route
        .or(swap_model_route)
        .or(swap_status_route)
        .map(reply_into_response)
        .boxed()
}
