//! Warp authentication middleware and rejection mapping.

use kapsl_auth::{ApiAuthorizationError, ApiCaller, ApiRole, ApiScope, AuthService};
use serde_json::json;
use warp::{Filter, Reply};

#[derive(Debug)]
pub(crate) struct ApiUnauthorized;

impl warp::reject::Reject for ApiUnauthorized {}

#[derive(Debug)]
pub(crate) struct ApiForbidden;

impl warp::reject::Reject for ApiForbidden {}

#[derive(Debug)]
pub(crate) struct ApiLocalOnly;

impl warp::reject::Reject for ApiLocalOnly {}

/// Admit a request whose credential and peer pass the API policy for
/// `required_role` and `required_scope`; reject it otherwise
/// ([`map_api_auth_rejection`] answers the rejection).
pub fn api_auth_filter(
    required_role: ApiRole,
    required_scope: ApiScope,
    auth: AuthService,
) -> impl Filter<Extract = (), Error = warp::Rejection> + Clone {
    authorized_caller(required_role, required_scope, auth)
        .map(|_: ApiCaller| ())
        .untuple_one()
}

/// As [`api_auth_filter`], and hand the route the caller the auth module
/// issued: its principal scopes the client's session ids, and its credential
/// decides whether the client may choose the latency-critical queue itself.
/// The credential itself does not travel into route code.
///
/// An inference route puts this after its path and method and before its
/// body, so a client that may not call it is refused before the body is
/// read.
pub(crate) fn authorized_caller(
    required_role: ApiRole,
    required_scope: ApiScope,
    auth: AuthService,
) -> impl Filter<Extract = (ApiCaller,), Error = warp::Rejection> + Clone {
    warp::header::optional::<String>("authorization")
        .and(warp::addr::remote())
        .and_then(
            move |authorization: Option<String>, remote: Option<std::net::SocketAddr>| {
                let auth = auth.clone();
                async move {
                    auth.authorize(
                        required_role,
                        required_scope,
                        authorization.as_deref(),
                        remote.map(|address| address.ip()),
                    )
                    .map(|access| access.caller())
                    .map_err(|error| match error {
                        ApiAuthorizationError::Unauthorized => {
                            warp::reject::custom(ApiUnauthorized)
                        }
                        ApiAuthorizationError::Forbidden => warp::reject::custom(ApiForbidden),
                        ApiAuthorizationError::LocalOnly => warp::reject::custom(ApiLocalOnly),
                    })
                }
            },
        )
}

/// A reader's caller, for the inference routes.
pub(crate) fn reader_caller(
    auth: AuthService,
) -> impl Filter<Extract = (ApiCaller,), Error = warp::Rejection> + Clone {
    authorized_caller(ApiRole::Reader, ApiScope::Read, auth)
}

pub(crate) async fn map_api_auth_rejection(
    rejection: warp::Rejection,
) -> Result<(warp::reply::Response,), warp::Rejection> {
    if rejection.find::<ApiForbidden>().is_some() {
        return Ok((warp::reply::with_status(
            warp::reply::json(&json!({
                "error": "Forbidden"
            })),
            warp::http::StatusCode::FORBIDDEN,
        )
        .into_response(),));
    }
    if rejection.find::<ApiUnauthorized>().is_some() {
        return Ok((warp::reply::with_status(
            warp::reply::json(&json!({
                "error": "Unauthorized"
            })),
            warp::http::StatusCode::UNAUTHORIZED,
        )
        .into_response(),));
    }
    if rejection.find::<ApiLocalOnly>().is_some() {
        return Ok((warp::reply::with_status(
            warp::reply::json(&json!({
                "error": "Unauthorized",
                "detail": "Authentication is disabled; this endpoint is restricted to loopback clients only."
            })),
            warp::http::StatusCode::FORBIDDEN,
        )
        .into_response(),));
    }
    Err(rejection)
}
