//! Packaging for kapsl-engine: building `.aimod` packages, logging in to the
//! registry, and pushing and pulling packages.
//!
//! The `kapsl build`, `push`, `pull` and `login` commands run this code, and
//! so do the package routes of the HTTP adapter. A build asks nothing: the
//! guided `kapsl build` asks its questions first, from what this crate reads
//! of a build context ([`parse_context_manifest`], [`model_files_in_context`],
//! [`build_contract`]) and the model vocabulary it packages
//! ([`FORMAT_OPTIONS`], [`MODEL_TYPE_OPTIONS`], [`task_options_for_model_type`]).
//! Login and progress talk to the person on standard error.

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
#[cfg(test)]
pub(crate) use build::find_model_file_in_context;
pub use build::{create_kapsl_package, model_files_in_context};
pub use context::{
    build_contract, create_kapsl_package_from_context, default_task_for_model_type,
    parse_context_manifest, resolve_axis_triple, task_options_for_model_type, AxisOverrides,
    ContextManifest, ContextPackageRequest, FORMAT_OPTIONS, MODEL_TYPE_OPTIONS,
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
