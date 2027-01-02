//! The image of a container pack. A container pack is installed only when
//! Docker has its image, and installing the pack pulls the image by the
//! digest of the signed index, as it downloads the pack's own files.
//! Starting the pack never pulls (kapsl-managed-host).

use super::{BackendManager, BackendManagerError, BackendPackManifest, ManagerResult};

impl BackendManager {
    /// Make sure Docker has the image of a container pack. A pack without
    /// one needs nothing.
    pub(super) fn ensure_container_image(&self, pack: &BackendPackManifest) -> ManagerResult<()> {
        let Some(container) = &pack.container else {
            return Ok(());
        };
        let failed = |reason: String| {
            BackendManagerError::new(format!(
                "backend `{}/{}` runs in the container image {}: {reason}",
                pack.backend, pack.profile, container.image
            ))
        };
        // The signed index pins images by digest (kapsl-pack-manifest). The
        // reference also goes to `docker` as an argument.
        if container.image.starts_with('-') || !container.image.contains("@sha256:") {
            return Err(failed("an image is pulled only by its digest".to_string()));
        }
        imp::ensure(self, pack, container).map_err(failed)
    }

    /// Whether a container pack can run here: this host is Linux, and its
    /// Docker answers.
    pub(crate) fn docker_answers(&self) -> bool {
        imp::docker_answers(self)
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::super::{BackendManager, BackendPackManifest, INSTALL_SPACE_OVERHEAD_BYTES};
    use kapsl_docker::Docker;
    use kapsl_pack_manifest::Container;
    use std::path::PathBuf;
    use std::time::Duration;

    /// The slowest download a pull is given time for, and the time on top.
    const SLOWEST_PULL_BYTES_PER_SECOND: u64 = 2_000_000;
    const PULL_MARGIN: Duration = Duration::from_secs(600);

    pub(super) fn ensure(
        manager: &BackendManager,
        pack: &BackendPackManifest,
        container: &Container,
    ) -> Result<(), String> {
        let docker = Docker::at(&manager.config.docker);
        if docker.has_image(&container.image)? {
            return Ok(());
        }
        if manager.config.offline {
            return Err(format!(
                "Docker does not have it, and Kapsl is offline; run `docker pull {}` while \
                 online, or `docker load` it from a saved copy",
                container.image
            ));
        }
        let required = container
            .image_bytes
            .saturating_add(INSTALL_SPACE_OVERHEAD_BYTES);
        if let Some((root, available)) = free_space(&docker) {
            if available < required {
                return Err(format!(
                    "insufficient disk space to pull it: required {required} bytes, available \
                     {available} at {}",
                    root.display()
                ));
            }
        }
        eprintln!(
            "Pulling the container image of Kapsl backend {}/{} ({} bytes): {}...",
            pack.backend, pack.profile, container.image_bytes, container.image
        );
        docker.pull(&container.image, pull_deadline(container.image_bytes))?;
        if docker.has_image(&container.image)? {
            Ok(())
        } else {
            Err("Docker pulled it, and does not list it".to_string())
        }
    }

    pub(super) fn docker_answers(manager: &BackendManager) -> bool {
        Docker::at(&manager.config.docker)
            .root_dir()
            .map_err(|reason| log::debug!("no containers here: {reason}"))
            .is_ok()
    }

    /// The free space where Docker keeps its images. Docker's folder may be
    /// one this user cannot look into; then Docker says when it runs out.
    fn free_space(docker: &Docker) -> Option<(PathBuf, u64)> {
        let root = docker
            .root_dir()
            .map_err(|reason| log::debug!("free space for an image not checked: {reason}"))
            .ok()?;
        match fs2::available_space(&root) {
            Ok(available) => Some((root, available)),
            Err(error) => {
                log::debug!("free space at {} not checked: {error}", root.display());
                None
            }
        }
    }

    fn pull_deadline(image_bytes: u64) -> Duration {
        PULL_MARGIN + Duration::from_secs(image_bytes / SLOWEST_PULL_BYTES_PER_SECOND)
    }
}

/// Containers run on Linux only, so no other host installs a container pack.
#[cfg(not(target_os = "linux"))]
mod imp {
    use super::super::{BackendManager, BackendPackManifest};
    use kapsl_pack_manifest::Container;

    pub(super) fn ensure(
        _manager: &BackendManager,
        _pack: &BackendPackManifest,
        _container: &Container,
    ) -> Result<(), String> {
        Err("Kapsl runs container packs only on Linux".to_string())
    }

    pub(super) fn docker_answers(_manager: &BackendManager) -> bool {
        false
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests;
