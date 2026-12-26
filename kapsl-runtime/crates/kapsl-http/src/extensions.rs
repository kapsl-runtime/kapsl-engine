//! The routes of the extensions: they decode a request, have
//! [`ExtensionService`] do it and encode what came of it.

use crate::reply::{reply_from_blocking, reply_into_response};
use kapsl_retrieval::extensions::{
    fetch_extension_marketplace, ExtensionInstallRequest, ExtensionInstallResponse,
    ExtensionService, LaunchError, SyncError, SyncExtensionRequest,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use warp::http::StatusCode;
use warp::reply::{Json, WithStatus};
use warp::Filter;

/// 200 with what a request returns, or `failure` with why it did not.
fn result_reply<T: Serialize>(
    result: Result<T, impl std::fmt::Display>,
    failure: StatusCode,
) -> WithStatus<Json> {
    match result {
        Ok(reply) => warp::reply::with_status(warp::reply::json(&reply), StatusCode::OK),
        Err(error) => error_reply(error, failure),
    }
}

fn error_reply(error: impl std::fmt::Display, status: StatusCode) -> WithStatus<Json> {
    #[derive(Serialize)]
    struct ErrorResponse {
        error: String,
    }

    warp::reply::with_status(
        warp::reply::json(&ErrorResponse {
            error: error.to_string(),
        }),
        status,
    )
}

/// The reply of an operation that returns nothing.
fn done() -> serde_json::Value {
    json!({ "status": "ok" })
}

fn launch_status(error: &LaunchError) -> StatusCode {
    match error {
        LaunchError::AlreadyRunning => StatusCode::CONFLICT,
        LaunchError::NotInstalled { .. } => StatusCode::NOT_FOUND,
        LaunchError::Unreadable(_) => StatusCode::INTERNAL_SERVER_ERROR,
        LaunchError::Failed { .. } => StatusCode::BAD_REQUEST,
    }
}

fn sync_status(error: &SyncError) -> StatusCode {
    match error {
        SyncError::MissingWorkspace
        | SyncError::NotConfigured { .. }
        | SyncError::Unreadable(_)
        | SyncError::Connector { .. } => StatusCode::BAD_REQUEST,
        SyncError::NotRunning { .. } => StatusCode::CONFLICT,
    }
}

pub(crate) fn build_extension_routes(
    extensions: ExtensionService,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    #[derive(Deserialize)]
    struct ExtensionConfigRequest {
        workspace_id: String,
        config: serde_json::Value,
    }

    #[derive(Deserialize)]
    struct LaunchExtensionRequest {
        workspace_id: String,
    }

    let service = extensions.clone();
    let list_extensions = warp::path!("api" / "extensions")
        .and(warp::get())
        .map(move || {
            let installed = service.installed().map(|extensions| {
                extensions
                    .into_iter()
                    .map(|extension| {
                        json!({
                            "manifest": extension.manifest,
                            "path": extension.path.to_string_lossy()
                        })
                    })
                    .collect::<Vec<_>>()
            });
            result_reply(installed, StatusCode::INTERNAL_SERVER_ERROR)
        });

    let list_marketplace_extensions = warp::path!("api" / "extensions" / "marketplace")
        .and(warp::get())
        .and(warp::query::<HashMap<String, String>>())
        .then(|query: HashMap<String, String>| {
            reply_from_blocking(move || {
                let catalog = fetch_extension_marketplace(
                    query.get("q").map(String::as_str),
                    query.get("marketplace_url").map(String::as_str),
                );
                result_reply(catalog, StatusCode::BAD_GATEWAY)
            })
        });

    let service = extensions.clone();
    let install_extension = warp::path!("api" / "extensions" / "install")
        .and(warp::post())
        .and(warp::body::json())
        .then(move |request: ExtensionInstallRequest| {
            let service = service.clone();
            reply_from_blocking(move || {
                result_reply(
                    service
                        .install(&request)
                        .map(ExtensionInstallResponse::installed),
                    StatusCode::BAD_REQUEST,
                )
            })
        });

    let service = extensions.clone();
    let uninstall_extension = warp::path!("api" / "extensions" / String / "uninstall")
        .and(warp::post())
        .then(move |extension_id: String| {
            let service = service.clone();
            reply_from_blocking(move || {
                result_reply(
                    service.uninstall(&extension_id).map(|()| done()),
                    StatusCode::BAD_REQUEST,
                )
            })
        });

    let service = extensions.clone();
    let set_extension_config = warp::path!("api" / "extensions" / String / "config")
        .and(warp::post())
        .and(warp::body::json())
        .map(
            move |extension_id: String, request: ExtensionConfigRequest| {
                result_reply(
                    service
                        .set_config(&request.workspace_id, &extension_id, &request.config)
                        .map(|()| done()),
                    StatusCode::BAD_REQUEST,
                )
            },
        );

    let service = extensions.clone();
    let get_extension_config = warp::path!("api" / "extensions" / String / "config")
        .and(warp::get())
        .and(warp::query::<HashMap<String, String>>())
        .map(
            move |extension_id: String, query: HashMap<String, String>| match query
                .get("workspace_id")
            {
                Some(workspace_id) if !workspace_id.trim().is_empty() => result_reply(
                    service
                        .config(workspace_id, &extension_id)
                        .map(|config| json!({ "config": config })),
                    StatusCode::BAD_REQUEST,
                ),
                _ => error_reply(
                    "workspace_id query parameter is required",
                    StatusCode::BAD_REQUEST,
                ),
            },
        );

    let service = extensions.clone();
    let launch_extension = warp::path!("api" / "extensions" / String / "launch")
        .and(warp::post())
        .and(warp::body::json())
        .then(
            move |extension_id: String, request: LaunchExtensionRequest| {
                let service = service.clone();
                reply_from_blocking(move || {
                    match service.launch(&request.workspace_id, &extension_id) {
                        Ok(()) => {
                            warp::reply::with_status(warp::reply::json(&done()), StatusCode::OK)
                        }
                        Err(error) => error_reply(&error, launch_status(&error)),
                    }
                })
            },
        );

    let sync_extension = warp::path!("api" / "extensions" / String / "sync")
        .and(warp::post())
        .and(warp::body::json())
        .then(move |extension_id: String, request: SyncExtensionRequest| {
            let service = extensions.clone();
            reply_from_blocking(move || {
                let report = match service.sync(&extension_id, request) {
                    Ok(report) => report,
                    Err(error) => return error_reply(&error, sync_status(&error)),
                };
                warp::reply::with_status(
                    warp::reply::json(&json!({
                        "status": "ok",
                        "workspace_id": report.workspace_id,
                        "extension_id": extension_id,
                        "source_id": report.source_id,
                        "tenant_id": report.tenant_id,
                        "deltas_total": report.deltas,
                        "upserted_docs": report.upserted,
                        "deleted_docs": report.deleted,
                        "skipped_docs": report.skipped,
                        "failed_docs": report.failed,
                        "chunks_upserted": report.chunks,
                        "next_cursor": report.next_cursor,
                    })),
                    StatusCode::OK,
                )
            })
        });

    list_extensions
        .or(list_marketplace_extensions)
        .or(install_extension)
        .or(uninstall_extension)
        .or(set_extension_config)
        .or(get_extension_config)
        .or(launch_extension)
        .or(sync_extension)
        .map(reply_into_response)
        .boxed()
}
