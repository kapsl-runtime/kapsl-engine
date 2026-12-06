//! Administrative user and API-key management routes.

use crate::features::auth::{
    AuthService, CreateApiKeyRequest, CreateAuthUserRequest, UpdateAuthUserRequest,
};
use crate::transport::http::reply::reply_into_response;
use std::collections::HashMap;
use warp::Filter;

pub(super) fn build_access_routes(
    auth: AuthService,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let auth_for_status = auth.clone();
    let get_access_status = warp::path!("api" / "auth" / "access" / "status")
        .and(warp::get())
        .map(move || {
            use warp::http::StatusCode;
            warp::reply::with_status(warp::reply::json(&auth_for_status.status()), StatusCode::OK)
        });

    let auth_for_roles = auth.clone();
    let get_access_roles = warp::path!("api" / "auth" / "access" / "roles")
        .and(warp::get())
        .map(move || {
            use warp::http::StatusCode;
            warp::reply::with_status(
                warp::reply::json(&auth_for_roles.role_summaries()),
                StatusCode::OK,
            )
        });

    let auth_for_list_users = auth.clone();
    let list_access_users = warp::path!("api" / "auth" / "access" / "users")
        .and(warp::get())
        .map(move || {
            use warp::http::StatusCode;
            warp::reply::with_status(
                warp::reply::json(&auth_for_list_users.list_users()),
                StatusCode::OK,
            )
        });

    let auth_for_create_user = auth.clone();
    let create_access_user = warp::path!("api" / "auth" / "access" / "users")
        .and(warp::post())
        .and(warp::body::json())
        .map(move |payload: CreateAuthUserRequest| {
            use warp::http::StatusCode;
            match auth_for_create_user.create_user(payload) {
                Ok(user) => warp::reply::with_status(warp::reply::json(&user), StatusCode::CREATED),
                Err(error) => warp::reply::with_status(
                    warp::reply::json(&serde_json::json!({ "error": error })),
                    StatusCode::BAD_REQUEST,
                ),
            }
        });

    let auth_for_update_user = auth.clone();
    let update_access_user = warp::path!("api" / "auth" / "access" / "users" / String)
        .and(warp::patch())
        .and(warp::body::json())
        .map(move |user_id: String, payload: UpdateAuthUserRequest| {
            use warp::http::StatusCode;
            match auth_for_update_user.update_user(&user_id, payload) {
                Ok(user) => warp::reply::with_status(warp::reply::json(&user), StatusCode::OK),
                Err(error) if error.contains("not found") => warp::reply::with_status(
                    warp::reply::json(&serde_json::json!({ "error": error })),
                    StatusCode::NOT_FOUND,
                ),
                Err(error) => warp::reply::with_status(
                    warp::reply::json(&serde_json::json!({ "error": error })),
                    StatusCode::BAD_REQUEST,
                ),
            }
        });

    let auth_for_list_keys = auth.clone();
    let list_access_keys = warp::path!("api" / "auth" / "access" / "keys")
        .and(warp::get())
        .and(warp::query::<HashMap<String, String>>())
        .map(move |query: HashMap<String, String>| {
            use warp::http::StatusCode;
            let user_id = query.get("user_id").map(String::as_str);
            warp::reply::with_status(
                warp::reply::json(&auth_for_list_keys.list_keys(user_id)),
                StatusCode::OK,
            )
        });

    let auth_for_create_key = auth.clone();
    let create_access_key = warp::path!("api" / "auth" / "access" / "users" / String / "keys")
        .and(warp::post())
        .and(warp::body::json())
        .map(move |user_id: String, payload: CreateApiKeyRequest| {
            use warp::http::StatusCode;
            match auth_for_create_key.create_api_key(&user_id, payload) {
                Ok(response) => {
                    warp::reply::with_status(warp::reply::json(&response), StatusCode::CREATED)
                }
                Err(error) if error.contains("not found") => warp::reply::with_status(
                    warp::reply::json(&serde_json::json!({ "error": error })),
                    StatusCode::NOT_FOUND,
                ),
                Err(error) => warp::reply::with_status(
                    warp::reply::json(&serde_json::json!({ "error": error })),
                    StatusCode::BAD_REQUEST,
                ),
            }
        });

    let auth_for_revoke_key = auth;
    let revoke_access_key = warp::path!("api" / "auth" / "access" / "keys" / String / "revoke")
        .and(warp::post())
        .map(move |key_id: String| {
            use warp::http::StatusCode;
            match auth_for_revoke_key.revoke_api_key(&key_id) {
                Ok(response) => {
                    warp::reply::with_status(warp::reply::json(&response), StatusCode::OK)
                }
                Err(error) if error.contains("not found") => warp::reply::with_status(
                    warp::reply::json(&serde_json::json!({ "error": error })),
                    StatusCode::NOT_FOUND,
                ),
                Err(error) => warp::reply::with_status(
                    warp::reply::json(&serde_json::json!({ "error": error })),
                    StatusCode::BAD_REQUEST,
                ),
            }
        });

    get_access_status
        .or(get_access_roles)
        .or(list_access_users)
        .or(create_access_user)
        .or(update_access_user)
        .or(list_access_keys)
        .or(create_access_key)
        .or(revoke_access_key)
        .map(reply_into_response)
        .boxed()
}
