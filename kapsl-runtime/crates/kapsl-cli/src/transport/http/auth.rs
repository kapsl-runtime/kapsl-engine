//! Authentication HTTP facade and route composition.

use crate::features::auth::{AuthError, AuthService};
use warp::Filter;

mod access;
mod login;
mod middleware;
mod role_tokens;

use access::build_access_routes;
use login::build_login_route;
pub(crate) use middleware::*;
use role_tokens::build_role_token_routes;

pub(crate) struct AuthRoutes {
    pub(crate) login: warp::filters::BoxedFilter<(warp::reply::Response,)>,
    pub(crate) admin: warp::filters::BoxedFilter<(warp::reply::Response,)>,
}

/// Replies to an access-management request that did not go through: 404 when
/// the user or API key it names does not exist, 400 otherwise. The message is
/// in the `error` field.
fn auth_error_reply(error: &AuthError) -> warp::reply::WithStatus<warp::reply::Json> {
    use warp::http::StatusCode;
    let status = match error {
        AuthError::NotFound(_) => StatusCode::NOT_FOUND,
        AuthError::Rejected(_) | AuthError::Failed(_) => StatusCode::BAD_REQUEST,
    };
    warp::reply::with_status(
        warp::reply::json(&serde_json::json!({ "error": error.to_string() })),
        status,
    )
}

pub(crate) fn build_auth_routes(auth: AuthService) -> AuthRoutes {
    let login = build_login_route(auth.clone());
    let admin = build_role_token_routes(auth.clone())
        .or(build_access_routes(auth))
        .unify()
        .boxed();

    AuthRoutes { login, admin }
}
