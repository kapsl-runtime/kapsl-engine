//! Administrative routes for the legacy role-token configuration.

use crate::features::auth::{ApiRoleTokenConfig, AuthService};
use crate::transport::http::reply::reply_into_response;
use warp::Filter;

pub(super) fn build_role_token_routes(
    auth: AuthService,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let auth_for_get = auth.clone();
    let get_role_tokens = warp::path!("api" / "auth" / "roles")
        .and(warp::get())
        .map(move || {
            use warp::http::StatusCode;
            let status = auth_for_get.role_token_status();
            warp::reply::with_status(warp::reply::json(&status), StatusCode::OK)
        });

    let set_role_tokens = warp::path!("api" / "auth" / "roles")
        .and(warp::post())
        .and(warp::body::json())
        .map(move |payload: ApiRoleTokenConfig| {
            use warp::http::StatusCode;

            match auth.update_role_token_config(payload) {
                Ok(status) => warp::reply::with_status(warp::reply::json(&status), StatusCode::OK),
                Err(error) => warp::reply::with_status(
                    warp::reply::json(&serde_json::json!({ "error": error })),
                    StatusCode::BAD_REQUEST,
                ),
            }
        });

    get_role_tokens
        .or(set_role_tokens)
        .map(reply_into_response)
        .boxed()
}
