#!/usr/bin/env bash
# Package the portable Unix runtime that installers/install.sh downloads when
# no accelerator is requested: the bare executable, and a .tar.gz bundle that
# adds the ONNX Runtime core libraries beside it.
#
# Every release channel runs this script, so a channel cannot publish its
# installer scripts without the assets they request.
set -euo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"

binary="${KAPSL_PORTABLE_BINARY:-kapsl-runtime/target/release/kapsl}"
sidecar_dir="${KAPSL_PORTABLE_SIDECAR_DIR:-ort-core-libs}"
output_dir="${KAPSL_PORTABLE_OUTPUT_DIR:-dist}"

case "${RUNNER_OS:-$(uname -s)}" in
  Linux) os_name="linux" ;;
  macOS | Darwin) os_name="macos" ;;
  *)
    echo "The portable Unix runtime is packaged only on Linux and macOS." >&2
    exit 1
    ;;
esac
case "${RUNNER_ARCH:-$(uname -m)}" in
  X64 | x86_64 | amd64) arch_name="x86_64" ;;
  ARM64 | aarch64 | arm64) arch_name="aarch64" ;;
  *)
    echo "Unsupported architecture for the portable runtime: ${RUNNER_ARCH:-$(uname -m)}" >&2
    exit 1
    ;;
esac

if [ ! -f "$binary" ]; then
  echo "Portable runtime binary does not exist: $binary" >&2
  exit 1
fi

checksum() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1"
  else
    shasum -a 256 "$1"
  fi
}

mkdir -p "$output_dir"
bin_name="kapsl-${KAPSL_VERSION}-${os_name}-${arch_name}"

# These names are what install.sh requests; verify-installer-assets.sh checks
# them before and after publication.
cp "$binary" "${output_dir}/${bin_name}"
chmod +x "${output_dir}/${bin_name}"
checksum "${output_dir}/${bin_name}" > "${output_dir}/${bin_name}.sha256"

bundle_root="${output_dir}/${bin_name}.bundle"
rm -rf "$bundle_root"
mkdir -p "$bundle_root"
cp "$binary" "${bundle_root}/kapsl"
chmod +x "${bundle_root}/kapsl"
if [ -d "$sidecar_dir" ]; then
  cp -L "$sidecar_dir"/* "${bundle_root}/" 2>/dev/null || true
fi
tar_path="${output_dir}/${bin_name}.tar.gz"
tar -C "$bundle_root" -czf "$tar_path" .
rm -rf "$bundle_root"
checksum "$tar_path" > "${tar_path}.sha256"

echo "Packaged ${output_dir}/${bin_name} and ${tar_path}"
