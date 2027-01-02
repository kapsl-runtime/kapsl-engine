#!/usr/bin/env bash
set -euo pipefail

# Package the certified managed-vLLM backend, a backend contract v1 pack: the
# kapsl-vllm-adapter that Kapsl starts, a standalone Python, an offline
# wheelhouse resolved from .github/scripts/managed-vllm-cu130.lock, and the
# Kapsl vLLM connector. The adapter, its pack manifest and the connector come
# from the exact kapsl-integrations commit in .github/vllm-integration.lock.
# Kapsl installs the pack with bootstrap.sh.
#
# Next to it goes the pack that runs it in its container image, profile
# cu130-flash-attn-container: an entrypoint that starts the image's install of
# this pack, its payload manifest and the notices. The release names the image
# (docker/backend/Dockerfile, built from this pack) in its manifest.

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
: "${KAPSL_VLLM_INTEGRATIONS_REF:?KAPSL_VLLM_INTEGRATIONS_REF is required and must be an exact 40-hex commit}"

if [ "${RUNNER_OS:-}" != "Linux" ] || [ "${RUNNER_ARCH:-}" != "X64" ]; then
  echo "The managed-vLLM backend bundle is supported only on Linux x86_64." >&2
  exit 1
fi

integrations_dir="${KAPSL_VLLM_INTEGRATIONS_DIR:-kapsl-integrations-vllm}"
integrations_ref="$KAPSL_VLLM_INTEGRATIONS_REF"
connector_version="0.7.3"
connector_profile="vllm-v1-packed-cuda-ipc/flash-attn"
connector_elastic_profile="vllm-v1-packed-cuda-vmm/flash-attn-blnhc"
planner_schema_version="1"
kv_abi_major="1"
kv_abi_minor="5"
connector_root="$integrations_dir/integrations/vllm"
adapter_crate="kapsl-vllm-adapter"
pack_script="$integrations_dir/integrations/vllm/adapter/pack/package.py"
requirements_lock=".github/scripts/managed-vllm-cu130.lock"
.github/scripts/verify-vllm-integration-checkout.sh "$integrations_dir" "$integrations_ref"
if [ ! -f "$connector_root/pyproject.toml" ]; then
  echo "Missing kapsl-vLLM connector checkout at $connector_root" >&2
  exit 1
fi
if [ ! -f "$pack_script" ]; then
  echo "Missing managed-vLLM adapter pack script at $pack_script" >&2
  exit 1
fi
if [ ! -f "$requirements_lock" ]; then
  echo "Missing managed-vLLM dependency lock at $requirements_lock" >&2
  exit 1
fi
python_archive_name="cpython-3.12.3+20240415-x86_64-unknown-linux-gnu-install_only.tar.gz"
python_archive_url="https://github.com/astral-sh/python-build-standalone/releases/download/20240415/cpython-3.12.3%2B20240415-x86_64-unknown-linux-gnu-install_only.tar.gz"
python_archive_sha256="a73ba777b5d55ca89edef709e6b8521e3f3d4289581f174c8699adfb608d09d6"
vllm_wheel_name="vllm-0.26.1rc1.dev1130+g2ec6f0d71-cp38-abi3-manylinux_2_28_x86_64.whl"
vllm_wheel_url="https://wheels.vllm.ai/2ec6f0d71ea3b350952630e310efcda1c744ff4d/vllm-0.26.1rc1.dev1130%2Bg2ec6f0d71-cp38-abi3-manylinux_2_28_x86_64.whl"
vllm_wheel_sha256="3bc943a7ba18c547d8777b14c15640b6f4d8f7bd268a4cec76a1fbbf8d8d3c70"
pytorch_index_url="https://download.pytorch.org/whl/cu130"

runner_temp="${RUNNER_TEMP:-/tmp}"
build_root="$(mktemp -d "$runner_temp/kapsl-vllm-package.XXXXXX")"
cleanup() {
  rm -rf "$build_root"
}
trap cleanup EXIT INT TERM

# Build the adapter before the multi-gigabyte downloads so a broken build fails
# fast. Its target stays outside the integrations checkout, which must stay
# clean.
adapter_target="$build_root/adapter-target"
(cd "$integrations_dir" && CARGO_TARGET_DIR="$adapter_target" cargo build --locked --release -p "$adapter_crate")
adapter_bin="$adapter_target/release/$adapter_crate"
python3 .github/scripts/check-linux-abi-ceiling.py "$adapter_bin"
.github/scripts/verify-vllm-integration-checkout.sh "$integrations_dir" "$integrations_ref"

downloads="$build_root/downloads"
payload="$build_root/payload/backends/vllm-bootstrap"
python_extract="$build_root/python-extract"
mkdir -p "$downloads" "$payload/wheels" "$python_extract" dist
mkdir -p "$payload/licenses"
cp LICENSE NOTICE "$payload/licenses/"

python_archive="$downloads/$python_archive_name"
curl --fail --location --retry 3 --output "$python_archive" "$python_archive_url"
printf '%s  %s\n' "$python_archive_sha256" "$python_archive" | sha256sum --check -
tar -xzf "$python_archive" -C "$python_extract"
if [ ! -x "$python_extract/python/bin/python3.12" ]; then
  echo "The pinned standalone Python archive has an unexpected layout." >&2
  exit 1
fi
mv "$python_extract/python" "$payload/python"
ln -sfn python3.12 "$payload/python/bin/python3"
ln -sfn python3.12 "$payload/python/bin/python"

bootstrap_python="$payload/python/bin/python"
"$bootstrap_python" -m ensurepip --upgrade
"$bootstrap_python" -m pip install \
  --disable-pip-version-check \
  --no-cache-dir \
  "setuptools==80.10.2" \
  "wheel==0.45.1"

vllm_wheel="$downloads/$vllm_wheel_name"
curl --fail --location --retry 3 --output "$vllm_wheel" "$vllm_wheel_url"
printf '%s  %s\n' "$vllm_wheel_sha256" "$vllm_wheel" | sha256sum --check -

# Setuptools writes build/ and *.egg-info next to the sources, so the wheel is
# built from a copy: the integrations checkout must stay clean.
cp -RL "$connector_root" "$build_root/connector-source"
"$bootstrap_python" -m pip wheel \
  --disable-pip-version-check \
  --no-cache-dir \
  --no-deps \
  --no-build-isolation \
  --wheel-dir "$payload/wheels" \
  "$build_root/connector-source"

shopt -s nullglob
connector_wheels=("$payload/wheels/kapsl_vllm_connector-${connector_version}-"*.whl)
shopt -u nullglob
if [ "${#connector_wheels[@]}" -ne 1 ]; then
  echo "Expected exactly one kapsl-vLLM connector $connector_version wheel, found ${#connector_wheels[@]}" >&2
  exit 1
fi
connector_wheel="${connector_wheels[0]}"
.github/scripts/verify-managed-vllm-connector-wheel.py \
  --wheel "$connector_wheel" \
  --connector-version "$connector_version" \
  --profile "$connector_profile" \
  --elastic-profile "$connector_elastic_profile" \
  --planner-schema "$planner_schema_version" \
  --kv-abi-major "$kv_abi_major" \
  --kv-abi-minor "$kv_abi_minor"

"$bootstrap_python" -m pip download \
  --disable-pip-version-check \
  --no-cache-dir \
  --only-binary=:all: \
  --constraint "$requirements_lock" \
  --extra-index-url "$pytorch_index_url" \
  --dest "$payload/wheels" \
  "$vllm_wheel" \
  "torch==2.13.0+cu130" \
  "torchvision==0.28.0+cu130" \
  "torchaudio==2.11.0+cu130"

for required_glob in \
  "kapsl_vllm_connector-${connector_version}-*.whl" \
  'torch-2.13.0+cu130-*.whl' \
  'torchvision-0.28.0+cu130-*.whl' \
  'torchaudio-2.11.0+cu130-*.whl' \
  'vllm-0.26.1rc1.dev1130+g2ec6f0d71-*.whl'; do
  if ! compgen -G "$payload/wheels/$required_glob" >/dev/null; then
    echo "Managed-vLLM wheelhouse is missing $required_glob" >&2
    exit 1
  fi
done
# vLLM runs Triton kernels, and Triton compiles its launcher with the host's C
# compiler unless the pack brings it. A host with only the NVIDIA driver has no
# compiler (#655).
triton_wheels=("$payload/wheels/triton-"*.whl)
"$bootstrap_python" -B .github/scripts/add-triton-launcher.py "${triton_wheels[@]}"
# The host that starts the pack runs this Python and installs these wheels
# with its own pip, and it may be older than this build host (#574).
python3 .github/scripts/check-linux-abi-ceiling.py "$payload/python"
python3 .github/scripts/check-linux-abi-ceiling.py --wheels "$payload/wheels"

# The pinned wheel is now present in the payload and standalone Python has
# already been extracted. Remove duplicate downloads before constructing the
# multi-gigabyte archive so hosted runners retain bounded scratch usage.
rm -f "$python_archive" "$vllm_wheel"

cp .github/scripts/bootstrap-vllm-backend.sh "$payload/bootstrap.sh"
cp "$requirements_lock" "$payload/requirements.lock"
chmod 755 "$payload/bootstrap.sh"
requirements_lock_sha256="$(sha256sum "$requirements_lock" | awk '{ print $1 }')"
cat > "$payload/installed-manifest.json" <<EOF
{
  "schema_version": 1,
  "integrations_ref": "$integrations_ref",
  "python": "3.12.3",
  "torch": "2.13.0+cu130",
  "torchvision": "0.28.0+cu130",
  "torchaudio": "2.11.0+cu130",
  "cuda_runtime": "13.0",
  "vllm": "0.26.1rc1.dev1130+g2ec6f0d71",
  "connector_distribution": "$connector_version",
  "connector": "$connector_version",
  "profile": "$connector_profile",
  "elastic_profile": "$connector_elastic_profile",
  "kv_abi": {"major": $kv_abi_major, "minor": $kv_abi_minor},
  "planner_schema_version": $planner_schema_version
}
EOF
cat > "$payload/manifest.json" <<EOF
{
  "schema_version": 1,
  "kapsl_runtime_version": "$KAPSL_VERSION",
  "integrations_ref": "$integrations_ref",
  "requirements_lock_sha256": "$requirements_lock_sha256",
  "python": "3.12.3",
  "python_archive_sha256": "$python_archive_sha256",
  "torch": "2.13.0+cu130",
  "torchvision": "0.28.0+cu130",
  "torchaudio": "2.11.0+cu130",
  "cuda_runtime": "13.0",
  "vllm": "0.26.1rc1.dev1130+g2ec6f0d71",
  "vllm_wheel_sha256": "$vllm_wheel_sha256",
  "connector_distribution": "$connector_version",
  "connector": "$connector_version",
  "profile": "$connector_profile",
  "elastic_profile": "$connector_elastic_profile",
  "kv_abi": {"major": $kv_abi_major, "minor": $kv_abi_minor},
  "planner_schema_version": $planner_schema_version
}
EOF

archive_name="kapsl-backend-vllm-${KAPSL_VERSION}-linux-x86_64.tar.gz"
archive_path="dist/$archive_name"
container_archive_name="kapsl-backend-vllm-container-${KAPSL_VERSION}-linux-x86_64.tar.gz"
container_root="$build_root/container"
# vLLM's processes share memory through /dev/shm when a model runs on several
# GPUs, and a container gets 64 MiB of it unless its pack asks for more. 2 GiB
# is what vLLM's own Kubernetes example mounts.
container_shm_bytes=2147483648
# The adapter's own pack/package.py states the pack's contract. The helper puts
# its backend-pack.json at the payload root and its files under adapter/, which
# bootstrap.sh installs, and writes the manifest template the index signs.
"$bootstrap_python" -B .github/scripts/package-managed-adapter-pack.py \
  --package-script "$pack_script" \
  --adapter "$adapter_bin" \
  --kapsl-version "$KAPSL_VERSION" \
  --payload "$payload" \
  --installed-manifest kapsl-vllm-backend.json \
  --template "dist/${archive_name}.manifest.json" \
  --container-root "$container_root" \
  --container-template "dist/${container_archive_name}.manifest.json" \
  --container-shm-bytes "$container_shm_bytes"
rm -rf "$adapter_target"
.github/scripts/verify-vllm-integration-checkout.sh "$integrations_dir" "$integrations_ref"

(cd "$payload" && {
  find python wheels adapter -type f -print0
  printf 'requirements.lock\0installed-manifest.json\0'
} | sort -z | xargs -0 sha256sum > SHA256SUMS)

# Wheels are already compressed, so gzip level 1 is materially faster with
# negligible size cost. GNU tar removes each temporary payload file after it
# has entered the archive, keeping peak disk close to one bundle rather than
# retaining both a full wheelhouse and full tarball.
tar --remove-files -C "$build_root/payload" -I 'gzip -1' -cf "$archive_path" .
(cd dist && sha256sum "$archive_name" > "$archive_name.sha256")
tar -C "$container_root" -czf "dist/$container_archive_name" .
(cd dist && sha256sum "$container_archive_name" > "$container_archive_name.sha256")

echo "Packaged $archive_path and dist/$container_archive_name"
du -h "$archive_path" "dist/$container_archive_name"
