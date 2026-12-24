#!/usr/bin/env bash
# Build this Linux runner's llama.cpp CPU pack in a Rocky Linux 9 container,
# so it loads on the oldest Linux Kapsl supports. Linked on the Ubuntu 22.04
# host it would take Ubuntu's GCC 12 libstdc++ and need GLIBCXX_3.4.30, which
# the RHEL 9 family lacks (engine #574).
#
# For a job that runs on the host. A job that already runs in a Rocky Linux 9
# container installs install-rocky-linux-9-build-deps.sh and calls
# package-llama-cpp-backend-packs.sh itself.
#
# Takes the same environment as package-llama-cpp-backend-packs.sh, from the
# repository root, with the integrations checkout already verified.
set -euo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
: "${KAPSL_LLAMA_INTEGRATIONS_REF:?KAPSL_LLAMA_INTEGRATIONS_REF is required}"
image="${KAPSL_ROCKY_LINUX_9_IMAGE:-rockylinux:9}"
integrations_dir="${KAPSL_LLAMA_INTEGRATIONS_DIR:-kapsl-integrations-llama}"

if [ "$(uname -s)" != Linux ]; then
  echo "The Rocky Linux 9 build runs on Linux runners only." >&2
  exit 1
fi
if [ ! -f "$integrations_dir/rust-toolchain.toml" ]; then
  echo "Missing the llama.cpp integrations checkout: $integrations_dir" >&2
  exit 1
fi

workspace="$(pwd)"
# Everything the container writes in the workspace goes back to this user.
owner="$(id -u):$(id -g)"
docker run --rm \
  --volume "$workspace:$workspace" \
  --workdir "$workspace" \
  --env KAPSL_VERSION \
  --env KAPSL_LLAMA_INTEGRATIONS_REF \
  --env KAPSL_LLAMA_INTEGRATIONS_DIR="$integrations_dir" \
  --env KAPSL_LLAMA_PACK_PROFILE \
  --env KAPSL_LLAMA_PACK_VERSION \
  --env KAPSL_LLAMA_TARGET_ROOT \
  --env KAPSL_LLAMA_BUILD_ONLY \
  --env KAPSL_PYTHON \
  --env CMAKE_POSITION_INDEPENDENT_CODE \
  --env CMAKE_BUILD_PARALLEL_LEVEL \
  --env CARGO_BUILD_JOBS \
  --env KAPSL_WORKSPACE_OWNER="$owner" \
  "$image" \
  bash -c '
    set -euo pipefail
    restore_owner() { chown -R "$KAPSL_WORKSPACE_OWNER" "$PWD"; }
    trap restore_owner EXIT
    .github/scripts/install-rocky-linux-9-build-deps.sh
    # The checkouts belong to the runner user, not to root in here.
    git config --global --add safe.directory "*"
    curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain none
    export PATH="$HOME/.cargo/bin:$PATH"
    toolchain="$(sed -nE "s/^[[:space:]]*channel[[:space:]]*=[[:space:]]*\"([^\"]+)\".*/\1/p" \
      "$KAPSL_LLAMA_INTEGRATIONS_DIR/rust-toolchain.toml" | head -n 1)"
    rustup toolchain install "$toolchain" --profile minimal
    .github/scripts/package-llama-cpp-backend-packs.sh
  '
