//! Extensions: the marketplace, installing an extension, and running its
//! connector.
//!
//! [`ExtensionService`] is what the routes call. The engine performs
//! marketplace I/O, safely extracts the archive, and installs it in the
//! configured extension registry. `kapsl extension`
//! (`app/cli/commands/extension_client.rs`) only sends an install request to
//! a running engine.

mod archive;
mod installer;
mod marketplace;
mod service;
mod sync;
mod types;

pub(crate) use marketplace::{fetch_extension_marketplace, EXTENSION_MARKETPLACE_URL};
pub(crate) use service::{ExtensionService, LaunchError};
pub(crate) use sync::SyncError;
pub(crate) use types::SyncExtensionRequest;
pub use types::{ExtensionInstallRequest, ExtensionInstallResponse};

/// Returns whether an extension ID is non-empty and safe to place in a URL or
/// filesystem-derived registry path.
pub fn is_valid_extension_id(extension_id: &str) -> bool {
    !extension_id.trim().is_empty()
        && extension_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

#[cfg(test)]
mod tests {
    use super::is_valid_extension_id;

    #[test]
    fn validates_extension_ids() {
        assert!(is_valid_extension_id("connector.s3"));
        assert!(is_valid_extension_id("my_connector-2"));
        assert!(!is_valid_extension_id(""));
        assert!(!is_valid_extension_id("connector/s3"));
        assert!(!is_valid_extension_id("connector s3"));
    }
}
