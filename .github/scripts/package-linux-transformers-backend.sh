#!/usr/bin/env bash
set -euo pipefail

# Package one profile of the Transformers backend, a backend contract v1 pack:
# the Python adapter Kapsl starts through bin/kapsl-transformers, a standalone
# Python, and an offline wheelhouse resolved from
# .github/scripts/managed-transformers-<profile>.lock. The adapter and its pack
# manifest come from the exact kapsl-integrations commit in
# .github/transformers-integration.lock. Kapsl installs the pack with
# bootstrap.sh.
#
# Next to it goes the pack that runs it in its container image, profile
# <profile>-container: an entrypoint that starts the image's install of this
# pack, its payload manifest and the notices. The release names the image
# (docker/backend/Dockerfile, built from this pack) in its manifest.

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
: "${KAPSL_TRANSFORMERS_INTEGRATIONS_REF:?KAPSL_TRANSFORMERS_INTEGRATIONS_REF is required and must be an exact 40-hex commit}"
: "${KAPSL_TRANSFORMERS_PACK_PROFILE:?KAPSL_TRANSFORMERS_PACK_PROFILE is required: cpu or cu130}"

if [ "${RUNNER_OS:-}" != "Linux" ] || [ "${RUNNER_ARCH:-}" != "X64" ]; then
  echo "The Transformers backend bundle is supported only on Linux x86_64." >&2
  exit 1
fi

integrations_dir="${KAPSL_TRANSFORMERS_INTEGRATIONS_DIR:-kapsl-integrations-transformers}"
integrations_ref="$KAPSL_TRANSFORMERS_INTEGRATIONS_REF"
profile="$KAPSL_TRANSFORMERS_PACK_PROFILE"
adapter_version="0.1.0"
torch_release="2.14.1"
transformers_version="5.19.0"
sentence_transformers_version="6.3.0"
case "$profile" in
  cpu)
    # PyTorch publishes its CPU-only build on its own index, as a local
    # version of the release.
    torch_version="${torch_release}+cpu"
    cuda_runtime="null"
    pytorch_index_url="https://download.pytorch.org/whl/cpu"
    ;;
  cu130)
    # The PyPI wheel of this PyTorch release is its CUDA 13.0 build.
    torch_version="$torch_release"
    cuda_runtime='"13.0"'
    pytorch_index_url=""
    ;;
  *)
    echo "Unknown Transformers pack profile: $profile (expected cpu or cu130)" >&2
    exit 1
    ;;
esac
adapter_root="$integrations_dir/integrations/transformers"
adapter_launcher="$adapter_root/pack/launcher.sh"
pack_script="$adapter_root/pack/package.py"
pack_requirements="$adapter_root/pack/requirements.txt"
requirements_lock=".github/scripts/managed-transformers-${profile}.lock"
.github/scripts/verify-transformers-integration-checkout.sh "$integrations_dir" "$integrations_ref"
for required in "$adapter_launcher" "$pack_script" "$pack_requirements" "$requirements_lock"; do
  if [ ! -f "$required" ]; then
    echo "Missing Transformers packaging input: $required" >&2
    exit 1
  fi
done

# The pack names the libraries its code was written against, and its own
# version. A checkout with other values needs a new lock and a new bootstrap,
# not a silent change of what ships.
for pin in \
  "torch==$torch_release" \
  "transformers==$transformers_version" \
  "sentence-transformers==$sentence_transformers_version"; do
  if ! grep -Fxq -- "$pin" "$pack_requirements"; then
    echo "$pack_requirements does not pin $pin, which this release resolves." >&2
    exit 1
  fi
done
if [ "$(grep -Evc '^[[:space:]]*(#|$)' "$pack_requirements")" != "3" ]; then
  echo "$pack_requirements names a library this release does not resolve." >&2
  exit 1
fi
if ! grep -Fxq -- "__version__ = \"$adapter_version\"" "$adapter_root/src/kapsl_transformers_adapter/__init__.py"; then
  echo "The Transformers adapter in $integrations_dir is not version $adapter_version." >&2
  exit 1
fi

# The same pinned standalone Python as the managed vLLM and SGLang packs.
python_archive_name="cpython-3.12.3+20240415-x86_64-unknown-linux-gnu-install_only.tar.gz"
python_archive_url="https://github.com/astral-sh/python-build-standalone/releases/download/20240415/cpython-3.12.3%2B20240415-x86_64-unknown-linux-gnu-install_only.tar.gz"
python_archive_sha256="a73ba777b5d55ca89edef709e6b8521e3f3d4289581f174c8699adfb608d09d6"

runner_temp="${RUNNER_TEMP:-/tmp}"
build_root="$(mktemp -d "$runner_temp/kapsl-transformers-package.XXXXXX")"
cleanup() {
  rm -rf "$build_root"
}
trap cleanup EXIT INT TERM

downloads="$build_root/downloads"
payload="$build_root/payload/backends/transformers-bootstrap"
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

# The adapter is plain Python and nothing is built, so only pip goes into the
# pack's Python here. Every library comes from the wheelhouse at install time.
bootstrap_python="$payload/python/bin/python"
"$bootstrap_python" -m ensurepip --upgrade

download_arguments=(
  --disable-pip-version-check
  --no-cache-dir
  --only-binary=:all:
  --constraint "$requirements_lock"
  --dest "$payload/wheels"
)
if [ -n "$pytorch_index_url" ]; then
  download_arguments+=(--extra-index-url "$pytorch_index_url")
fi
"$bootstrap_python" -m pip download \
  "${download_arguments[@]}" \
  "torch==${torch_version}" \
  "transformers==${transformers_version}" \
  "sentence-transformers==${sentence_transformers_version}"

for required_glob in \
  "torch-${torch_version}-*.whl" \
  "transformers-${transformers_version}-*.whl" \
  "sentence_transformers-${sentence_transformers_version}-*.whl"; do
  if ! compgen -G "$payload/wheels/$required_glob" >/dev/null; then
    echo "Transformers wheelhouse is missing $required_glob" >&2
    exit 1
  fi
done

# A constraint pins a package only if the lock names it. A wheel of a package
# the lock does not name would ship in a version nobody chose.
"$bootstrap_python" -B - "$requirements_lock" "$payload/wheels" <<'PY'
import re
import sys
from pathlib import Path


def normal(name):
    return re.sub(r"[-_.]+", "-", name).lower()


pinned = {
    normal(line.split("==")[0])
    for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.lstrip().startswith("#")
}
unpinned = sorted(
    wheel.name
    for wheel in Path(sys.argv[2]).glob("*.whl")
    if normal(wheel.name.split("-")[0]) not in pinned
)
if unpinned:
    raise SystemExit(f"{sys.argv[1]} does not pin: {', '.join(unpinned)}")
PY
# The host that starts the pack runs this Python and installs these wheels
# with its own pip, and it may be older than this build host (#574).
python3 .github/scripts/check-linux-abi-ceiling.py "$payload/python"
python3 .github/scripts/check-linux-abi-ceiling.py --wheels "$payload/wheels"

rm -f "$python_archive"

cp .github/scripts/bootstrap-transformers-backend.sh "$payload/bootstrap.sh"
cp "$requirements_lock" "$payload/requirements.lock"
chmod 755 "$payload/bootstrap.sh"
requirements_lock_sha256="$(sha256sum "$requirements_lock" | awk '{ print $1 }')"
cat > "$payload/installed-manifest.json" <<EOF
{
  "schema_version": 1,
  "integrations_ref": "$integrations_ref",
  "profile": "$profile",
  "python": "3.12.3",
  "torch": "$torch_version",
  "cuda_runtime": $cuda_runtime,
  "transformers": "$transformers_version",
  "sentence_transformers": "$sentence_transformers_version",
  "adapter": "$adapter_version"
}
EOF
cat > "$payload/manifest.json" <<EOF
{
  "schema_version": 1,
  "kapsl_runtime_version": "$KAPSL_VERSION",
  "integrations_ref": "$integrations_ref",
  "requirements_lock_sha256": "$requirements_lock_sha256",
  "profile": "$profile",
  "python": "3.12.3",
  "python_archive_sha256": "$python_archive_sha256",
  "torch": "$torch_version",
  "cuda_runtime": $cuda_runtime,
  "transformers": "$transformers_version",
  "sentence_transformers": "$sentence_transformers_version",
  "adapter": "$adapter_version"
}
EOF

archive_name="kapsl-backend-transformers-${profile}-${KAPSL_VERSION}-linux-x86_64.tar.gz"
archive_path="dist/$archive_name"
container_archive_name="kapsl-backend-transformers-${profile}-container-${KAPSL_VERSION}-linux-x86_64.tar.gz"
container_root="$build_root/container"
# The adapter's own pack/package.py states the pack's contract. The helper puts
# its backend-pack.json at the payload root and its files under adapter/, which
# bootstrap.sh installs, and writes the manifest template the index signs.
"$bootstrap_python" -B .github/scripts/package-managed-adapter-pack.py \
  --package-script "$pack_script" \
  --adapter "$adapter_launcher" \
  --profile "$profile" \
  --kapsl-version "$KAPSL_VERSION" \
  --payload "$payload" \
  --installed-manifest kapsl-transformers-backend.json \
  --template "dist/${archive_name}.manifest.json" \
  --container-root "$container_root" \
  --container-template "dist/${container_archive_name}.manifest.json"
.github/scripts/verify-transformers-integration-checkout.sh "$integrations_dir" "$integrations_ref"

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
