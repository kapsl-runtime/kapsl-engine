#!/usr/bin/env bash
# Install what the Linux llama.cpp packs and the engine build with, and what
# their smoke tests run with, on Rocky Linux 9: the floor of Kapsl's Linux
# support (glibc 2.34 and the libstdc++ of GCC 11). A library linked on Ubuntu
# 22.04 takes the GCC 12 libstdc++ that Ubuntu ships as its runtime and needs
# GLIBCXX_3.4.30, which the RHEL 9 family lacks (engine #574); one linked here
# loads on both.
#
# Run as root in a rockylinux:9 or nvidia/cuda:*-rockylinux9 container.
set -euo pipefail

epel_repo=/etc/yum.repos.d/epel.repo
epel_main_site_repo=/etc/yum.repos.d/epel-main-site.repo
retry_delay_seconds=10

# Take EPEL from dl.fedoraproject.org instead of its mirrors. Its packages are
# still checked against the EPEL key that epel-release installed.
use_epel_main_site() {
  cat >"$epel_main_site_repo" <<'REPO'
[epel-main-site]
name=Extra Packages for Enterprise Linux 9 - $basearch, from dl.fedoraproject.org
baseurl=https://dl.fedoraproject.org/pub/epel/9/Everything/$basearch/
enabled=1
gpgcheck=1
gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-EPEL-9
REPO
  dnf config-manager --set-disabled epel
}

# dnf -y install, up to three times. dnf picks EPEL's mirrors from a metalink,
# and a run can be handed only mirrors that fail: on engine run 51601580078
# one certificate did not verify and two connections were refused. After a
# failure, dnf fetches the metadata again, and once epel-release is in, EPEL
# comes from its main site.
dnf_install() {
  local attempt
  for attempt in 1 2 3; do
    if dnf -y install "$@"; then
      return 0
    fi
    if [ "$attempt" -eq 3 ]; then
      break
    fi
    echo "dnf install failed (attempt $attempt of 3); trying again." >&2
    dnf clean metadata || true
    if [ -f "$epel_repo" ] && [ ! -f "$epel_main_site_repo" ]; then
      echo "Taking EPEL from dl.fedoraproject.org instead of its mirrors." >&2
      use_epel_main_site
    fi
    sleep $((attempt * retry_delay_seconds))
  done
  echo "dnf install failed 3 times: $*" >&2
  return 1
}

main() {
  # shellcheck disable=SC1091
  . /etc/os-release
  case "${ID:-}:${VERSION_ID:-}" in
    rocky:9* | rhel:9* | almalinux:9*) ;;
    *)
      echo "This installs build tools on the RHEL 9 family, not on ${PRETTY_NAME:-this host}." >&2
      exit 1
      ;;
  esac
  if [ "$(id -u)" -ne 0 ]; then
    echo "Run this as root (it installs packages with dnf)." >&2
    exit 1
  fi

  # patchelf comes from EPEL; clang-devel and other -devel packages may need
  # CodeReady Builder.
  dnf_install dnf-plugins-core epel-release
  dnf config-manager --set-enabled crb
  dnf_install --setopt=install_weak_deps=False \
    binutils ca-certificates clang clang-devel cmake diffutils file findutils gcc gcc-c++ \
    git-core gzip make openssl openssl-devel patchelf pkgconf-pkg-config procps-ng \
    python3.12 tar which xz zstd
  # The base image carries curl-minimal; installing curl beside it conflicts.
  if ! command -v curl >/dev/null 2>&1; then
    dnf_install curl-minimal
  fi
  dnf clean all

  # The release scripts call python3, and Rocky 9's own is 3.9. dnf runs on
  # /usr/bin/python3, which stays as it is.
  ln -sf /usr/bin/python3.12 /usr/local/bin/python3
  python3 --version
  gcc --version | head -n 1
}

# The release tests source this file to try dnf_install with a stub dnf.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
