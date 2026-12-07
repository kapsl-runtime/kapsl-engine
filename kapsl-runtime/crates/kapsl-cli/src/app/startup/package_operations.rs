//! The packaging feature as the HTTP adapter sees it.

use crate::features::packaging::{
    create_kapsl_package, fetch_remote_artifact_inventory, pull_kapsl_from_remote,
    push_kapsl_to_remote, PackageKapslRequest, PackageKapslResponse, PullKapslRequest,
    PullKapslResponse, PushKapslRequest, PushKapslResponse, RuntimeRemoteArtifactInventoryResponse,
    DEFAULT_REMOTE_URL,
};
use crate::transport::http::engine::PackageOperations;

/// Lets the `/api/engine` routes build, push and pull packages with the code
/// that `kapsl build`, `kapsl push` and `kapsl pull` run.
pub(crate) struct PackagingOperations;

impl PackageOperations for PackagingOperations {
    type PackageRequest = PackageKapslRequest;
    type PackageResponse = PackageKapslResponse;
    type PushRequest = PushKapslRequest;
    type PushResponse = PushKapslResponse;
    type PullRequest = PullKapslRequest;
    type PullResponse = PullKapslResponse;
    type RemoteArtifacts = RuntimeRemoteArtifactInventoryResponse;

    fn default_remote_url(&self) -> &str {
        DEFAULT_REMOTE_URL
    }

    fn package(&self, request: &PackageKapslRequest) -> Result<PackageKapslResponse, String> {
        // A request over HTTP has nobody to answer a metadata prompt.
        create_kapsl_package(request, false)
    }

    fn push(&self, request: &PushKapslRequest) -> Result<PushKapslResponse, String> {
        push_kapsl_to_remote(request)
    }

    fn pull(&self, request: &PullKapslRequest) -> Result<PullKapslResponse, String> {
        pull_kapsl_from_remote(request)
    }

    fn remote_artifacts(
        &self,
        remote_url: Option<&str>,
    ) -> Result<RuntimeRemoteArtifactInventoryResponse, String> {
        fetch_remote_artifact_inventory(remote_url)
    }
}
