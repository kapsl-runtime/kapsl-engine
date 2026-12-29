#!/usr/bin/env bash
set -euo pipefail

# Build the container image of one managed backend pack from the pack's
# release archive (docker/backend/Dockerfile), then check that it runs the way
# the engine starts a container pack: as an unprivileged user, with every
# capability dropped, no new privileges and no network.
#
#   build-backend-image.sh ARCHIVE BACKEND PROFILE
#
# ARCHIVE is the kapsl-backend-*-linux-x86_64.tar.gz of a vLLM, SGLang or
# Transformers pack. The image is tagged
# $KAPSL_BACKEND_IMAGE_REPOSITORY:$KAPSL_VERSION-BACKEND-PROFILE, the way
# Triton tags one image per backend and release. With
# KAPSL_BACKEND_IMAGE_PUSH=1 it is pushed, after the check, under the same tag
# to $KAPSL_BACKEND_IMAGE_STAGING_REPOSITORY, private, where it waits for its
# release; publish-backend-image.sh then copies it, digest unchanged, to the
# public repository. dist/<archive>.image.json records its tag and size, and
# after a push the staged image and the published one by digest, as a
# container pack's manifest names it.

if [ "$#" -ne 3 ]; then
  echo "usage: build-backend-image.sh ARCHIVE BACKEND PROFILE" >&2
  exit 2
fi
: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
archive="$1"
backend="$2"
profile="$3"
repository="${KAPSL_BACKEND_IMAGE_REPOSITORY:-ghcr.io/kapsl-runtime/kapsl-backend}"
staging="${KAPSL_BACKEND_IMAGE_STAGING_REPOSITORY:-$repository-staging}"

# The module each pack's bootstrap.sh imports to check its own install, and
# the compiler packages the image needs: CUDA backends build small pieces of
# code when they start (docker/backend/Dockerfile).
case "$backend/$profile" in
  vllm/cu130-flash-attn) module=kapsl_vllm_connector; compilers=gcc ;;
  sglang/cu130) module=kapsl_sglang_adapter; compilers="gcc g++" ;;
  transformers/cu130) module=kapsl_transformers_adapter; compilers=gcc ;;
  transformers/cpu) module=kapsl_transformers_adapter; compilers="gcc g++ ninja-build" ;;
  *)
    echo "No backend image for $backend $profile: only managed packs run in a container." >&2
    exit 1
    ;;
esac
if [ ! -f "$archive" ]; then
  echo "Missing backend pack archive: $archive" >&2
  exit 1
fi
tag="$repository:$KAPSL_VERSION-$backend-$profile"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dockerfile="$script_dir/../../docker/backend/Dockerfile"

work_root="${KAPSL_BACKEND_IMAGE_WORK_DIR:-${RUNNER_TEMP:-/tmp}}"
context="$(mktemp -d "$work_root/kapsl-backend-image.XXXXXX")"
cleanup() {
  rm -rf "$context"
}
trap cleanup EXIT INT TERM

# Only the pack's bootstrap payload goes into the build.
tar -xzf "$archive" -C "$context" ./backends
docker build \
  --file "$dockerfile" \
  --build-arg "COMPILERS=$compilers" \
  --build-arg "KAPSL_VERSION=$KAPSL_VERSION" \
  --build-arg "KAPSL_REVISION=${GITHUB_SHA:-}" \
  --build-arg "KAPSL_BACKEND=$backend" \
  --build-arg "KAPSL_PROFILE=$profile" \
  --tag "$tag" \
  "$context"
rm -rf "$context"

# As the engine starts it (kapsl-managed-host, adapter/container.rs), with a
# throwaway HOME in place of the replica's working directory. The pack that
# runs in the image starts the image's install of this pack, which names the
# pack it was installed from.
user="$(id -u):$(id -g)"
as_the_engine=(docker run --rm --init --network none --cap-drop ALL
  --security-opt no-new-privileges --user "$user"
  --env HOME=/tmp --env NVIDIA_VISIBLE_DEVICES=void)
"${as_the_engine[@]}" \
  --env KAPSL_BACKEND="$backend" --env KAPSL_PROFILE="$profile" \
  --entrypoint /bin/sh "$tag" -c '
    set -eu
    python3 -c "import json, os; pack = json.load(open(\"/opt/kapsl/backend/backend-pack.json\")); assert [pack[\"backend\"], pack[\"profile\"]] == [os.environ[\"KAPSL_BACKEND\"], os.environ[\"KAPSL_PROFILE\"]], pack"
    python="$(command -v python3)"
    if [ "$python" != /opt/kapsl/backend/bin/python3 ]; then
      echo "python3 is $python, not /opt/kapsl/backend/bin/python3" >&2
      exit 1
    fi
    python3 -m pip check
    PYTHONPATH=/opt/kapsl/backend/lib python3 -c "import sys, torch, '"$module"'; print(sys.version.split()[0], torch.__version__)"
  '
if [ -n "$compilers" ]; then
  # A C program, as Triton compiles one.
  "${as_the_engine[@]}" --entrypoint /bin/sh "$tag" -c '
    echo "int main(void) { return 0; }" > /tmp/launcher.c
    cc -o /tmp/launcher /tmp/launcher.c && /tmp/launcher
  '
fi
if [[ "$compilers" == *g++* ]]; then
  # A C++ library through PyTorch, as SGLang builds the allocator of an elastic
  # KV pool (sglang/srt/utils/cuda_vmm_utils.py). PyTorch builds it with the
  # pack's ninja.
  "${as_the_engine[@]}" --interactive --entrypoint python3 "$tag" - <<'PY'
import ctypes

import torch.utils.cpp_extension

torch.utils.cpp_extension.load_inline(
    name="allocator",
    cpp_sources='#include <mutex>\nextern "C" int answer(void) { return 42; }',
    with_cuda=False,
    is_python_module=False,
    build_directory="/tmp",
    no_implicit_headers=True,
)
assert ctypes.CDLL("/tmp/allocator.so").answer() == 42
print("the image builds a C++ library")
PY
fi

image_bytes="$(docker image inspect --format '{{.Size}}' "$tag")"
image=null
staged=null
if [ "${KAPSL_BACKEND_IMAGE_PUSH:-0}" = 1 ]; then
  staged_tag="$staging:${tag#"$repository:"}"
  docker tag "$tag" "$staged_tag"
  docker push --quiet "$staged_tag"
  digest="$(docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$staged_tag" \
    | grep -m1 "^$staging@sha256:" | cut -d @ -f 2 || true)"
  if [[ ! "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "Docker names no digest in $staging for $staged_tag after the push." >&2
    exit 1
  fi
  staged="\"$staging@$digest\""
  image="\"$repository@$digest\""
fi
mkdir -p dist
record="dist/$(basename "$archive").image.json"
cat > "$record" <<EOF
{
  "tag": "$tag",
  "image": $image,
  "staged": $staged,
  "backend": "$backend",
  "profile": "$profile",
  "image_bytes": $image_bytes
}
EOF
echo "Built $tag ($image_bytes bytes), image $image"
