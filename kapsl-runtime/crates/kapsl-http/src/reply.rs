//! Replies shared by the HTTP routes: boxing a reply, a reply whose work
//! blocks, and the status code and body for an engine error or a failed idle
//! reload.

use kapsl_engine_api::EngineError;
use kapsl_engine_core::runtime::model::IdleReloadError;
use kapsl_engine_core::runtime::serving::StartRefused;
use warp::Reply;

pub(crate) fn reply_into_response<R: Reply>(reply: R) -> warp::reply::Response {
    reply.into_response()
}

/// The reply `work` makes. The work blocks its thread - on a download, an
/// archive, another process - so it runs off the async workers, which keep
/// serving other requests meanwhile. It runs to its end even when the client
/// goes away. Work that panics is answered with 500.
pub(crate) async fn reply_from_blocking<R: Reply>(
    work: impl FnOnce() -> R + Send + 'static,
) -> warp::reply::Response {
    match tokio::task::spawn_blocking(move || work().into_response()).await {
        Ok(response) => response,
        Err(error) => {
            let error = format!("Request task failed: {error}");
            log::error!("{error}");
            warp::reply::with_status(
                warp::reply::json(&serde_json::json!({ "error": error })),
                warp::http::StatusCode::INTERNAL_SERVER_ERROR,
            )
            .into_response()
        }
    }
}

pub(crate) fn status_code_for_engine_error(error: &EngineError) -> warp::http::StatusCode {
    use warp::http::StatusCode;

    // A request that got no turn at its model's start gate: the model is
    // busy for a while, so 503 with a retry hint, as for a model whose
    // memory is in use. Other overload refusals shed at once: 429.
    if StartRefused::of(error).is_some() {
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    match error {
        EngineError::InvalidInput { .. } => StatusCode::BAD_REQUEST,
        EngineError::ModelNotLoaded => StatusCode::SERVICE_UNAVAILABLE,
        EngineError::Overloaded { .. } | EngineError::ResourceExhausted { .. } => {
            StatusCode::TOO_MANY_REQUESTS
        }
        EngineError::TimeoutError { .. } => StatusCode::GATEWAY_TIMEOUT,
        EngineError::Cancelled { .. } => StatusCode::REQUEST_TIMEOUT,
        EngineError::Backend { .. }
        | EngineError::ModelLoadError { .. }
        | EngineError::InferenceError { .. } => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// `response` with `Retry-After` when `error` is a request that got no turn
/// at its model's start gate (`--max-queue-wait-seconds`).
pub(crate) fn with_retry_after(
    mut response: warp::reply::Response,
    error: &EngineError,
) -> warp::reply::Response {
    use warp::http::{header::RETRY_AFTER, HeaderValue};

    if let Some(refused) = StartRefused::of(error) {
        response
            .headers_mut()
            .insert(RETRY_AFTER, HeaderValue::from(refused.retry_after_seconds));
    }
    response
}

/// HTTP status and reason for a request whose idle-unloaded model could not
/// be reloaded, or whose model is stopped for one of a higher priority
/// weight. Memory that is in use is a temporary condition, so both are 503
/// with a retry hint rather than the 429 used for request shedding.
pub(crate) fn idle_reload_status_and_reason(
    error: &IdleReloadError,
) -> (warp::http::StatusCode, &'static str) {
    use warp::http::StatusCode;

    match error {
        IdleReloadError::NotLoaded => (StatusCode::SERVICE_UNAVAILABLE, "model_not_loaded"),
        IdleReloadError::MemoryUnavailable { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            "idle_reload_memory_unavailable",
        ),
        IdleReloadError::Failed { .. } => (StatusCode::INTERNAL_SERVER_ERROR, "idle_reload_failed"),
        IdleReloadError::Preempted { .. } => (StatusCode::SERVICE_UNAVAILABLE, "model_preempted"),
    }
}

/// [`idle_reload_status_and_reason`] with the JSON body of the Kapsl routes.
pub(crate) fn idle_reload_error_reply(
    error: &IdleReloadError,
) -> (warp::http::StatusCode, serde_json::Value) {
    let (status, reason) = idle_reload_status_and_reason(error);
    let mut body = serde_json::json!({ "error": error.to_string(), "reason": reason });
    if let Some(seconds) = error.retry_after_seconds() {
        body["retry_after_seconds"] = seconds.into();
    }
    (status, body)
}

/// [`idle_reload_error_reply`] as a response that also carries the `Retry-After`
/// header when the refusal is temporary, as the OpenAI routes do. The JSON body
/// keeps its `retry_after_seconds` field.
pub(crate) fn idle_reload_error_response(error: &IdleReloadError) -> warp::reply::Response {
    use warp::http::{header::RETRY_AFTER, HeaderValue};
    use warp::Reply;

    let (status, body) = idle_reload_error_reply(error);
    let mut response = warp::reply::with_status(warp::reply::json(&body), status).into_response();
    if let Some(seconds) = error.retry_after_seconds() {
        response
            .headers_mut()
            .insert(RETRY_AFTER, HeaderValue::from(seconds));
    }
    response
}

/// Log a request that [`idle_reload_error_response`] answers. A model that
/// is stopped for a higher weight refuses every request until it is back,
/// and the reclaim log already says why, so those stay out of the warnings.
pub(crate) fn log_refused_request(route: &str, model_id: u32, error: &IdleReloadError) {
    if matches!(error, IdleReloadError::Preempted { .. }) {
        log::debug!("{route} request refused for model_id={model_id}: {error}");
    } else {
        log::warn!("{route} request could not reload model_id={model_id}: {error}");
    }
}

#[cfg(test)]
mod tests {
    use super::{
        idle_reload_error_reply, idle_reload_error_response, status_code_for_engine_error,
        with_retry_after,
    };
    use kapsl_engine_api::EngineError;
    use kapsl_engine_core::runtime::model::IdleReloadError;
    use kapsl_engine_core::runtime::serving::StartRefused;
    use std::time::Duration;

    #[test]
    fn a_request_that_got_no_turn_is_503_with_its_retry_hint() {
        let error = StartRefused {
            model_id: 3,
            waited: Duration::from_secs(10),
            running: 8,
            ahead: 20,
            retry_after_seconds: 12,
        }
        .into_engine_error();
        assert_eq!(
            status_code_for_engine_error(&error),
            warp::http::StatusCode::SERVICE_UNAVAILABLE
        );
        let response = with_retry_after(
            super::reply_into_response(warp::reply::with_status(
                "busy",
                status_code_for_engine_error(&error),
            )),
            &error,
        );
        assert_eq!(response.headers()["retry-after"], "12");

        // Any other overload is shed at once, without a hint.
        let other = EngineError::overloaded("Model pool is overloaded");
        let response = with_retry_after(
            super::reply_into_response(warp::reply::with_status(
                "busy",
                status_code_for_engine_error(&other),
            )),
            &other,
        );
        assert_eq!(response.status(), warp::http::StatusCode::TOO_MANY_REQUESTS);
        assert!(response.headers().get("retry-after").is_none());
    }

    #[test]
    fn a_model_stopped_for_a_higher_weight_is_503_with_a_retry_hint() {
        let error = IdleReloadError::Preempted {
            message: "model 1 was stopped to make room for model 2".to_string(),
        };
        let (status, body) = idle_reload_error_reply(&error);
        assert_eq!(status, warp::http::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["reason"], "model_preempted");
        assert_eq!(
            body["error"],
            "model 1 was stopped to make room for model 2"
        );
        assert_eq!(body["retry_after_seconds"], 15);

        let response = idle_reload_error_response(&error);
        assert_eq!(
            response.status(),
            warp::http::StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(response.headers()["retry-after"], "15");
    }

    #[test]
    fn test_status_code_for_engine_error_overloaded_and_timeout() {
        let overloaded = EngineError::overloaded("queue full");
        assert_eq!(
            status_code_for_engine_error(&overloaded),
            warp::http::StatusCode::TOO_MANY_REQUESTS
        );

        let timeout = EngineError::timeout("deadline exceeded");
        assert_eq!(
            status_code_for_engine_error(&timeout),
            warp::http::StatusCode::GATEWAY_TIMEOUT
        );
    }

    #[test]
    fn test_status_code_for_engine_error_backend_and_input() {
        let backend = EngineError::backend("runtime panic");
        assert_eq!(
            status_code_for_engine_error(&backend),
            warp::http::StatusCode::INTERNAL_SERVER_ERROR
        );

        let invalid = EngineError::invalid_input("bad tensor shape");
        assert_eq!(
            status_code_for_engine_error(&invalid),
            warp::http::StatusCode::BAD_REQUEST
        );
    }
}
