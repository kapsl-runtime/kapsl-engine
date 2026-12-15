//! Replies shared by the HTTP routes: boxing a reply, and the status code
//! and body for an engine error or a failed idle reload.

use kapsl_engine_api::EngineError;
use kapsl_engine_core::runtime::model::IdleReloadError;
use warp::Reply;

pub(crate) fn reply_into_response<R: Reply>(reply: R) -> warp::reply::Response {
    reply.into_response()
}

pub(crate) fn status_code_for_engine_error(error: &EngineError) -> warp::http::StatusCode {
    use warp::http::StatusCode;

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

/// HTTP status and JSON body for a request whose idle-unloaded model could
/// not be reloaded. Memory that is in use is a temporary condition, so it is
/// 503 with a retry hint rather than the 429 used for request shedding.
pub(crate) fn idle_reload_error_reply(
    error: &IdleReloadError,
) -> (warp::http::StatusCode, serde_json::Value) {
    use warp::http::StatusCode;

    let (status, reason) = match error {
        IdleReloadError::NotLoaded => (StatusCode::SERVICE_UNAVAILABLE, "model_not_loaded"),
        IdleReloadError::MemoryUnavailable { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            "idle_reload_memory_unavailable",
        ),
        IdleReloadError::Failed { .. } => (StatusCode::INTERNAL_SERVER_ERROR, "idle_reload_failed"),
    };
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

#[cfg(test)]
mod tests {
    use super::status_code_for_engine_error;
    use kapsl_engine_api::EngineError;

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
