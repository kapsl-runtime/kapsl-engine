#!/usr/bin/env bash
set -euo pipefail

# Package the certified managed-SGLang backend, a backend contract v1 pack: the
# kapsl-sglang-managed adapter that Kapsl starts, a standalone Python, an
# offline wheelhouse resolved from .github/scripts/managed-sglang-cu130.lock,
# and the Kapsl SGLang plugin (the kapsl-sglang-adapter wheel). The adapter,
# its pack manifest and the plugin come from the exact kapsl-integrations
# commit in .github/sglang-integration.lock. Kapsl installs the pack with
# bootstrap.sh.
#
# Next to it goes the pack that runs it in its container image, profile
# cu130-container: an entrypoint that starts the image's install of this pack,
# its payload manifest and the notices. The release names the image
# (docker/backend/Dockerfile, built from this pack) in its manifest.

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
: "${KAPSL_SGLANG_INTEGRATIONS_REF:?KAPSL_SGLANG_INTEGRATIONS_REF is required and must be an exact 40-hex commit}"

if [ "${RUNNER_OS:-}" != "Linux" ] || [ "${RUNNER_ARCH:-}" != "X64" ]; then
  echo "The managed-SGLang backend bundle is supported only on Linux x86_64." >&2
  exit 1
fi

integrations_dir="${KAPSL_SGLANG_INTEGRATIONS_DIR:-kapsl-integrations-sglang}"
integrations_ref="$KAPSL_SGLANG_INTEGRATIONS_REF"
adapter_version="0.3.0"
kv_abi_major="1"
kv_abi_minor="5"
participant_config_env="KAPSL_KV_PARTICIPANT_CONFIG"
sglang_version="0.5.23"
torch_version="2.14.1"
torchvision_version="0.29.2"
torchaudio_version="2.11.0"
cuda_runtime="13.0"
adapter_root="$integrations_dir/integrations/sglang"
adapter_crate="kapsl-sglang-managed"
pack_script="$integrations_dir/integrations/sglang/adapter/pack/package.py"
requirements_lock=".github/scripts/managed-sglang-cu130.lock"
.github/scripts/verify-sglang-integration-checkout.sh "$integrations_dir" "$integrations_ref"
if [ ! -f "$adapter_root/pyproject.toml" ]; then
  echo "Missing Kapsl SGLang adapter checkout at $adapter_root" >&2
  exit 1
fi
if [ ! -f "$pack_script" ]; then
  echo "Missing managed-SGLang adapter pack script at $pack_script" >&2
  exit 1
fi
if [ ! -f "$requirements_lock" ]; then
  echo "Missing managed-SGLang dependency lock at $requirements_lock" >&2
  exit 1
fi
# The same pinned standalone Python as the managed-vLLM pack. SGLang
# 0.5.23 requires Python 3.11 or newer.
python_archive_name="cpython-3.12.3+20240415-x86_64-unknown-linux-gnu-install_only.tar.gz"
python_archive_url="https://github.com/astral-sh/python-build-standalone/releases/download/20240415/cpython-3.12.3%2B20240415-x86_64-unknown-linux-gnu-install_only.tar.gz"
python_archive_sha256="a73ba777b5d55ca89edef709e6b8521e3f3d4289581f174c8699adfb608d09d6"

runner_temp="${RUNNER_TEMP:-/tmp}"
build_root="$(mktemp -d "$runner_temp/kapsl-sglang-package.XXXXXX")"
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
.github/scripts/verify-sglang-integration-checkout.sh "$integrations_dir" "$integrations_ref"

downloads="$build_root/downloads"
payload="$build_root/payload/backends/sglang-bootstrap"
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
# Whatever is installed here ships in the pack, so it carries the certified
# lock's pins. The adapter build needs only setuptools; setuptools >= 70.1
# builds wheels without the separate `wheel` package.
"$bootstrap_python" -m pip install \
  --disable-pip-version-check \
  --no-cache-dir \
  "setuptools==84.2.1"

# Setuptools writes build/ and *.egg-info next to the sources, so the wheel is
# built from a copy: the integrations checkout must stay clean.
cp -RL "$adapter_root" "$build_root/adapter-source"
"$bootstrap_python" -m pip wheel \
  --disable-pip-version-check \
  --no-cache-dir \
  --no-deps \
  --no-build-isolation \
  --wheel-dir "$payload/wheels" \
  "$build_root/adapter-source"

shopt -s nullglob
adapter_wheels=("$payload/wheels/kapsl_sglang_adapter-${adapter_version}-"*.whl)
shopt -u nullglob
if [ "${#adapter_wheels[@]}" -ne 1 ]; then
  echo "Expected exactly one Kapsl SGLang adapter $adapter_version wheel, found ${#adapter_wheels[@]}" >&2
  exit 1
fi
.github/scripts/verify-managed-sglang-adapter-wheel.py \
  --wheel "${adapter_wheels[0]}" \
  --adapter-version "$adapter_version" \
  --sglang-version "$sglang_version" \
  --kv-abi-major "$kv_abi_major" \
  --kv-abi-minor "$kv_abi_minor"

# SGLang and its CUDA 13 wheels come from PyPI. The lock pins every package
# of the environment that passed the GPU certification run.
"$bootstrap_python" -m pip download \
  --disable-pip-version-check \
  --no-cache-dir \
  --only-binary=:all: \
  --constraint "$requirements_lock" \
  --dest "$payload/wheels" \
  "sglang==${sglang_version}" \
  "torch==${torch_version}" \
  "torchvision==${torchvision_version}" \
  "torchaudio==${torchaudio_version}"

for required_glob in \
  "kapsl_sglang_adapter-${adapter_version}-*.whl" \
  "sglang-${sglang_version}-*.whl" \
  "torch-${torch_version}-*.whl" \
  "torchvision-${torchvision_version}-*.whl" \
  "torchaudio-${torchaudio_version}-*.whl"; do
  if ! compgen -G "$payload/wheels/$required_glob" >/dev/null; then
    echo "Managed-SGLang wheelhouse is missing $required_glob" >&2
    exit 1
  fi
done
# The host that starts the pack runs this Python and installs these wheels
# with its own pip, and it may be older than this build host (#574).
python3 .github/scripts/check-linux-abi-ceiling.py "$payload/python"
python3 .github/scripts/check-linux-abi-ceiling.py --wheels "$payload/wheels"

rm -f "$python_archive"

cp .github/scripts/bootstrap-sglang-backend.sh "$payload/bootstrap.sh"
cp "$requirements_lock" "$payload/requirements.lock"
chmod 755 "$payload/bootstrap.sh"
requirements_lock_sha256="$(sha256sum "$requirements_lock" | awk '{ print $1 }')"
cat > "$payload/installed-manifest.json" <<EOF
{
  "schema_version": 1,
  "integrations_ref": "$integrations_ref",
  "python": "3.12.3",
  "torch": "$torch_version",
  "torchvision": "$torchvision_version",
  "torchaudio": "$torchaudio_version",
  "cuda_runtime": "$cuda_runtime",
  "sglang": "$sglang_version",
  "adapter_distribution": "$adapter_version",
  "adapter": "$adapter_version",
  "kv_abi": {"major": $kv_abi_major, "minor": $kv_abi_minor},
  "participant_config_env": "$participant_config_env"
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
  "torch": "$torch_version",
  "torchvision": "$torchvision_version",
  "torchaudio": "$torchaudio_version",
  "cuda_runtime": "$cuda_runtime",
  "sglang": "$sglang_version",
  "adapter_distribution": "$adapter_version",
  "adapter": "$adapter_version",
  "kv_abi": {"major": $kv_abi_major, "minor": $kv_abi_minor}
}
EOF

archive_name="kapsl-backend-sglang-${KAPSL_VERSION}-linux-x86_64.tar.gz"
archive_path="dist/$archive_name"
container_archive_name="kapsl-backend-sglang-container-${KAPSL_VERSION}-linux-x86_64.tar.gz"
container_root="$build_root/container"
# SGLang runs as several processes on PyTorch, which shares memory between
# processes through /dev/shm, and a container gets 64 MiB of it unless its
# pack asks for more. SGLang's own Docker example runs with the host's
# /dev/shm and names no size; this is the size the vLLM pack gets.
container_shm_bytes=2147483648
# The adapter's own pack/package.py states the pack's contract. The helper puts
# its backend-pack.json at the payload root and its files under adapter/, which
# bootstrap.sh installs, and writes the manifest template the index signs.
"$bootstrap_python" -B .github/scripts/package-managed-adapter-pack.py \
  --package-script "$pack_script" \
  --adapter "$adapter_bin" \
  --kapsl-version "$KAPSL_VERSION" \
  --payload "$payload" \
  --installed-manifest kapsl-sglang-backend.json \
  --template "dist/${archive_name}.manifest.json" \
  --container-root "$container_root" \
  --container-template "dist/${container_archive_name}.manifest.json" \
  --container-shm-bytes "$container_shm_bytes"
rm -rf "$adapter_target"
.github/scripts/verify-sglang-integration-checkout.sh "$integrations_dir" "$integrations_ref"

(cd "$payload" && {
  find python wheels adapter -type f -print0
  printf 'requirements.lock\0installed-manifest.json\0'
} | sort -z | xargs -0 sha256sum > SHA256SUMS)

# Wheels are already compressed; gzip level 1 is much faster at almost no
# size cost, and --remove-files keeps peak disk close to one bundle.
tar --remove-files -C "$build_root/payload" -I 'gzip -1' -cf "$archive_path" .
(cd dist && sha256sum "$archive_name" > "$archive_name.sha256")
tar -C "$container_root" -czf "dist/$container_archive_name" .
(cd dist && sha256sum "$container_archive_name" > "$container_archive_name.sha256")

echo "Packaged $archive_path and dist/$container_archive_name"
du -h "$archive_path" "dist/$container_archive_name"
