#!/usr/bin/env bash
set -euo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"

if [ "${RUNNER_OS:-}" != "Linux" ] || [ "${RUNNER_ARCH:-}" != "X64" ]; then
  echo "The CUDA runtime bundle is supported only on Linux x86_64." >&2
  exit 1
fi

binary="kapsl-runtime/target/release/kapsl"
if [ ! -x "$binary" ]; then
  echo "Missing CUDA runtime binary: $binary" >&2
  exit 1
fi

# The accelerator archive must never silently receive the portable build. The
# CUDA build loads the NVIDIA driver at run time, so it names no CUDA library
# as an ELF dependency; its driver bindings carry the names of the entry
# points they resolve, and the portable build has none of them.
if ! grep -aFq 'cuMemAddressReserve' "$binary"; then
  echo "CUDA runtime binary has no CUDA driver bindings; was it built with --features cuda?" >&2
  exit 1
fi
# The engine must load on the oldest Linux Kapsl supports (engine #574).
python3 "$(dirname "${BASH_SOURCE[0]}")/check-linux-abi-ceiling.py" "$binary"

# llama.cpp and ONNX Runtime, and the CUDA libraries they need, come from
# signed backend packs, so the archive holds the runtime alone. It keeps its
# name because the installers download it for --accelerator cuda.
bundle_name="kapsl-${KAPSL_VERSION}-linux-x86_64-cuda12"
bundle_root="${RUNNER_TEMP}/${bundle_name}"
rm -rf "$bundle_root"
mkdir -p dist "$bundle_root"
install -m 755 "$binary" "$bundle_root/kapsl"

tar_path="dist/${bundle_name}.tar.gz"
tar -C "$bundle_root" -czf "$tar_path" .
sha256sum "$tar_path" > "${tar_path}.sha256"

find dist -maxdepth 1 -type f -name "${bundle_name}*" -print | sort
