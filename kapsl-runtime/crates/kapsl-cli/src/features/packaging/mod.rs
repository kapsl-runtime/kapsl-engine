mod archive;
mod auth;
mod build;
mod commands;
mod context;
mod remote;
mod staged_upload;
mod target;
mod temp;
mod transfer;
mod types;

use auth::perform_browser_login_flow;
#[cfg(test)]
pub(crate) use auth::{
    auth_base_url_from_remote_url, resolved_remote_token, store_remote_token_for_remote,
};
pub(crate) use auth::{
    is_likely_headless_session, perform_device_code_login_flow, resolved_login_remote_url,
};
#[cfg(test)]
pub(crate) use build::find_model_file_in_context;
pub(crate) use build::{create_kapsl_package, looks_like_model_file_path, resolve_package_loader};
pub(crate) use commands::{
    execute_build_command, execute_login_command, execute_pull_command, execute_push_command,
};
pub(crate) use context::{create_kapsl_package_from_context, AxisOverrides, ContextPackageRequest};
#[cfg(test)]
pub(crate) use context::{
    prompt_model_file_with_default, prompt_non_empty_with_default, prompt_provider_with_default,
    prompt_with_default, resolve_axis_triple,
};
pub(crate) use remote::{pull_kapsl_from_remote, push_kapsl_to_remote};
pub(crate) use target::{parse_model_target, target_uses_default_repo, DEFAULT_REPO};
#[cfg(test)]
pub(crate) use temp::TempDirGuard;
pub(crate) use transfer::fetch_remote_artifact_inventory;
pub(crate) use types::{
    PackageKapslRequest, PackageKapslResponse, PullKapslRequest, PushKapslRequest,
};
