use crate::manager::tests::fixture;
use crate::manager::{BackendManager, BackendPackManifest};
use kapsl_pack_manifest::Container;
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const IMAGE: &str = "registry.example.com/kapsl-backend@sha256:4444444444444444444444444444444444444444444444444444444444444444";

/// A stand-in for `docker`: it writes each call to `calls` and has the image
/// once `has-image` exists. `pull-fails` makes a pull fail.
struct StandIn {
    directory: tempfile::TempDir,
}

impl StandIn {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let script = directory.path().join("docker");
        fs::write(
            &script,
            r#"#!/bin/sh
[ "$1" = probe ] && exit 0
dir="$(dirname "$0")"
echo "$*" >> "$dir/calls"
case "$1 $2" in
  "image inspect")
    if [ -f "$dir/has-image" ]; then echo sha256:abc; exit 0; fi
    echo "Error response from daemon: No such image: $5" >&2
    exit 1 ;;
  "pull --quiet")
    if [ -f "$dir/pull-fails" ]; then echo "pull access denied for $3" >&2; exit 1; fi
    touch "$dir/has-image"
    echo "$3"
    exit 0 ;;
  "info --format")
    echo "$dir"
    exit 0 ;;
esac
echo "unexpected docker call: $*" >&2
exit 2
"#,
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        // Another test's child may still hold the file open for writing
        // until it runs its own program.
        let deadline = Instant::now() + Duration::from_secs(5);
        while let Err(error) = Command::new(&script).arg("probe").output() {
            assert!(
                error.kind() == io::ErrorKind::ExecutableFileBusy && Instant::now() < deadline,
                "{error}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        Self { directory }
    }

    fn program(&self) -> PathBuf {
        self.directory.path().join("docker")
    }

    fn mark(&self, name: &str) {
        fs::write(self.directory.path().join(name), b"").unwrap();
    }

    fn calls(&self) -> Vec<String> {
        fs::read_to_string(self.directory.path().join("calls"))
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    }

    fn pulls(&self) -> usize {
        self.calls()
            .iter()
            .filter(|call| call.starts_with("pull "))
            .count()
    }
}

fn container_pack(image: &str) -> (tempfile::TempDir, BackendManager, BackendPackManifest) {
    let (root, manager, mut pack, _) = fixture();
    pack.container = Some(Container {
        image: image.to_string(),
        image_bytes: 1,
        shm_bytes: None,
    });
    (root, manager, pack)
}

fn with_docker(mut manager: BackendManager, program: &Path) -> BackendManager {
    manager.config.docker = program.into();
    manager
}

#[test]
fn installing_a_container_pack_pulls_its_image_once() {
    let docker = StandIn::new();
    let (_root, manager, pack) = container_pack(IMAGE);
    let manager = with_docker(manager, &docker.program());

    let installed = manager.ensure_pack(&pack).unwrap();
    assert!(installed.join("bin/python").is_file());
    assert!(docker.calls().contains(&format!("pull --quiet {IMAGE}")));
    // Installed and pulled: nothing more to do.
    assert_eq!(manager.ensure_pack(&pack).unwrap(), installed);
    assert_eq!(docker.pulls(), 1);
}

#[test]
fn an_image_docker_has_is_not_pulled() {
    let docker = StandIn::new();
    docker.mark("has-image");
    let (_root, manager, pack) = container_pack(IMAGE);
    let manager = with_docker(manager, &docker.program());

    manager.ensure_pack(&pack).unwrap();
    assert_eq!(docker.pulls(), 0);
}

#[test]
fn an_installed_pack_whose_image_is_gone_pulls_it_again() {
    let docker = StandIn::new();
    let (_root, manager, pack) = container_pack(IMAGE);
    let manager = with_docker(manager, &docker.program());

    manager.ensure_pack(&pack).unwrap();
    fs::remove_file(docker.directory.path().join("has-image")).unwrap();
    manager.ensure_pack(&pack).unwrap();
    assert_eq!(docker.pulls(), 2);
}

#[test]
fn offline_the_image_is_not_pulled_and_the_error_says_how_to_get_it() {
    let docker = StandIn::new();
    let (_root, mut manager, pack) = container_pack(IMAGE);
    manager.config.offline = true;
    let manager = with_docker(manager, &docker.program());

    let error = manager.ensure_pack(&pack).unwrap_err().to_string();
    assert!(error.contains("offline"), "{error}");
    assert!(error.contains(&format!("docker pull {IMAGE}")), "{error}");
    assert_eq!(docker.pulls(), 0);
}

#[test]
fn a_failed_pull_installs_nothing() {
    let docker = StandIn::new();
    docker.mark("pull-fails");
    let (_root, manager, pack) = container_pack(IMAGE);
    let manager = with_docker(manager, &docker.program());

    let error = manager.ensure_pack(&pack).unwrap_err().to_string();
    assert!(error.contains("pull access denied"), "{error}");
    assert!(error.contains(IMAGE), "{error}");
    assert!(!manager.installed_pack_is_valid(&pack).unwrap());
}

#[test]
fn an_image_without_a_digest_is_never_given_to_docker() {
    let docker = StandIn::new();
    for image in [
        "registry.example.com/kapsl-backend:0.3.4",
        "--privileged@sha256:4444",
    ] {
        let (_root, manager, pack) = container_pack(image);
        let manager = with_docker(manager, &docker.program());
        let error = manager.ensure_pack(&pack).unwrap_err().to_string();
        assert!(error.contains("only by its digest"), "{error}");
    }
    assert!(docker.calls().is_empty());
}

#[test]
fn a_host_without_docker_is_told_so_before_the_download() {
    let docker = StandIn::new();
    let (_root, manager, pack) = container_pack(IMAGE);
    let manager = with_docker(manager, &docker.directory.path().join("no-docker"));

    let error = manager.ensure_pack(&pack).unwrap_err().to_string();
    assert!(error.contains("`docker` was not found"), "{error}");
    assert!(!manager.installed_pack_is_valid(&pack).unwrap());
}

#[test]
fn containers_run_where_docker_answers() {
    let docker = StandIn::new();
    let (_root, manager, _, _) = fixture();
    let manager = with_docker(manager, &docker.program());
    assert!(manager.docker_answers());
    let manager = with_docker(manager, &docker.directory.path().join("no-docker"));
    assert!(!manager.docker_answers());
}

#[test]
fn a_pack_without_an_image_never_asks_docker() {
    let docker = StandIn::new();
    let (_root, manager, pack, _) = fixture();
    let manager = with_docker(manager, &docker.program());

    manager.ensure_pack(&pack).unwrap();
    assert!(docker.calls().is_empty());
}
