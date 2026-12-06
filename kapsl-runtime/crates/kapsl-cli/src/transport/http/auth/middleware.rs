//! Warp authentication middleware and rejection mapping.

use crate::features::auth::{ApiAuthorizationError, ApiPrincipal, ApiRole, ApiScope, AuthService};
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

pub(crate) fn api_auth_filter(
    required_role: ApiRole,
    required_scope: ApiScope,
    auth: AuthService,
) -> impl Filter<Extract = (), Error = warp::Rejection> + Clone {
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
                    .map(|_| ())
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
        .untuple_one()
}

/// The principal of the request's credential, for a route that scopes a
/// client session id.
///
/// The handler receives this in place of the `Authorization` header, so the
/// credential itself does not travel into route code. The auth filter of the
/// route's group has authorized the same header.
pub(crate) fn api_principal(
) -> impl Filter<Extract = (ApiPrincipal,), Error = warp::Rejection> + Clone {
    warp::header::optional::<String>("authorization").map(|authorization: Option<String>| {
        ApiPrincipal::from_authorization(authorization.as_deref())
    })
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
