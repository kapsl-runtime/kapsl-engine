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
dnf -y install dnf-plugins-core epel-release
dnf config-manager --set-enabled crb
dnf -y install --setopt=install_weak_deps=False \
  binutils ca-certificates clang clang-devel cmake diffutils file findutils gcc gcc-c++ \
  git-core gzip make openssl openssl-devel patchelf pkgconf-pkg-config procps-ng \
  python3.12 tar which xz zstd
# The base image carries curl-minimal; installing curl beside it conflicts.
if ! command -v curl >/dev/null 2>&1; then
  dnf -y install curl-minimal
fi
dnf clean all

# The release scripts call python3, and Rocky 9's own is 3.9. dnf runs on
# /usr/bin/python3, which stays as it is.
ln -sf /usr/bin/python3.12 /usr/local/bin/python3
python3 --version
gcc --version | head -n 1
