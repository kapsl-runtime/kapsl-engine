//! Packaging for kapsl-engine: building `.aimod` packages, logging in to the
//! registry, and pushing and pulling packages.
//!
//! The `kapsl build`, `push`, `pull` and `login` commands run this code, and
//! so do the package routes of the HTTP adapter. When a person runs it, it
//! asks its questions and reports progress on standard error.

mod archive;
mod auth;
mod build;
mod context;
mod remote;
mod staged_upload;
mod target;
mod temp;
mod transfer;
mod types;

pub use auth::DEFAULT_REMOTE_URL;
pub use auth::{
    is_likely_headless_session, perform_browser_login_flow, perform_device_code_login_flow,
    resolved_login_remote_url, OAuthProvider,
};
pub use build::create_kapsl_package;
#[cfg(test)]
pub(crate) use build::find_model_file_in_context;
pub use context::{create_kapsl_package_from_context, AxisOverrides, ContextPackageRequest};
#[cfg(test)]
pub(crate) use context::{
    prompt_model_file_with_default, prompt_non_empty_with_default, prompt_provider_with_default,
    prompt_with_default, resolve_axis_triple,
};
pub use remote::{pull_kapsl_from_remote, push_kapsl_to_remote};
pub use target::{parse_model_target, target_uses_default_repo, DEFAULT_REPO};
#[cfg(test)]
pub(crate) use temp::TempDirGuard;
pub use transfer::fetch_remote_artifact_inventory;
pub use types::{
    PackageKapslRequest, PackageKapslResponse, PullKapslRequest, PullKapslResponse,
    PushKapslRequest, PushKapslResponse, RuntimeRemoteArtifactInventoryResponse,
};

#[cfg(test)]
mod tests;
