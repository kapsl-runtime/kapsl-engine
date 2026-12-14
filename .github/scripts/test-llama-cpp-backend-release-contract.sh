#!/usr/bin/env bash
set -euo pipefail

require_literal() {
  file="$1"
  literal="$2"
  if ! grep -Fq -- "$literal" "$file"; then
    echo "$file is missing llama.cpp backend release contract: $literal" >&2
    exit 1
  fi
}

packager=".github/scripts/package-llama-cpp-backend-packs.sh"
integration_lock=".github/llama-cpp-integration.lock"
integration_verifier=".github/scripts/verify-llama-cpp-integration-checkout.sh"
cli_manifest="kapsl-runtime/crates/kapsl-cli/Cargo.toml"

# The pack source and its exact published SDK pins live in kapsl-integrations
# (integrations/llama-cpp), whose CI enforces them. The engine pins one exact
# integrations commit and must not carry a second copy of the crate.
if ! grep -Eq '^[0-9a-f]{40}$' "$integration_lock" \
  || [ "$(wc -l < "$integration_lock" | tr -d ' ')" != "1" ]; then
  echo "$integration_lock must contain exactly one lowercase 40-hex commit." >&2
  exit 1
fi
if [ -e kapsl-runtime/crates/kapsl-backend-llama-cpp ] \
  || grep -Fq 'kapsl-backend-llama-cpp' kapsl-runtime/Cargo.toml; then
  echo "The llama.cpp pack source belongs to kapsl-integrations, not the engine workspace." >&2
  exit 1
fi
require_literal "$integration_verifier" '--ignored=matching'
require_literal "$cli_manifest" 'kapsl-backend-abi = "=0.2.1"'

# llama.cpp packs are backend contract v1 packs: the engine loads them like
# every other pack and keeps no llama.cpp table, route or switch of its own.
if [ -e kapsl-runtime/include/kapsl_llama_cpp_backend.h ] \
  || [ -e kapsl-runtime/crates/kapsl-backend-host/src/llama_cpp ] \
  || grep -rFq 'KAPSL_LLAMA_CPP_ALLOW_NATIVE_KV' kapsl-runtime/crates; then
  echo "The engine must load llama.cpp packs through backend contract v1 only." >&2
  exit 1
fi
require_literal "$packager" 'package_profile cpu cpu cpu'
require_literal "$packager" 'package_profile cuda12 cuda cuda12-shared-pool "${KAPSL_LLAMA_CUDA_LIBRARY:-}" shared_pool'
require_literal "$packager" '--locked'
require_literal "$packager" 'llama_sys_crate="kapsl-llama-cpp-sys-2"'
require_literal "$packager" '"pack_version": "$pack_version"'
require_literal "$packager" '"pack_version": pack_version,'
require_literal "$packager" 'integrations_dir="${KAPSL_LLAMA_INTEGRATIONS_DIR:-kapsl-integrations-llama}"'
require_literal "$packager" '--manifest-path "$integrations_dir/Cargo.toml"'
require_literal "$packager" 'verify-llama-cpp-integration-checkout.sh'
require_literal "$packager" '"kv_mode": kv_mode'
require_literal "$packager" 'KAPSL_LLAMA_CPP_KV_MODE=$kv_mode'
require_literal "$packager" 'copy_runtime_dependencies "$library" "$root/lib" "$accelerator"'
require_literal "$packager" 'NVIDIA-CONTAINER-LICENSE'
require_literal "$packager" 'nvidia_license="${nvidia_license:-/NGC-DL-CONTAINER-LICENSE}"'
require_literal "$packager" 'NVIDIA driver libraries must not be bundled'
require_literal "$packager" '"execution_mode": "native"'
require_literal "$packager" '"adapter_abi": "kapsl-backend-v1"'
require_literal "$packager" 'entrypoint is missing kapsl_backend_v1'
require_literal "$packager" 'the table of an adapter older than backend contract v1'
require_literal "$packager" '"aliases": ["llama_cpp", "llama.cpp"],'
require_literal "$packager" '"formats": ["gguf"],'
require_literal "$packager" '"device_allocation": "none" if accelerator == "cpu" else "backend",'
require_literal "$packager" 'library_name="libkapsl_backend_llama_cpp.so"'
require_literal "$packager" 'library_name="kapsl_backend_llama_cpp.dll"'
require_literal "$packager" 'library_name="libkapsl_backend_llama_cpp.dylib"'
require_literal "$packager" 'entrypoint="lib/$library_name"'
require_literal "$packager" 'check_windows_dependencies "$library"'
require_literal "$packager" 'check_macos_library "$library"'
require_literal "$packager" 'The llama.cpp CPU pack links Metal'
require_literal "$packager" 'The llama.cpp cuda12 pack is published only for linux-x86_64.'

for workflow in \
  .github/workflows/beta-runtime-installers.yml \
  .github/workflows/release-runtime-installers.yml; do
  require_literal "$workflow" './.github/workflows/build-linux-accelerators.yml'
done

build_workflow=".github/workflows/build-linux-accelerators.yml"
require_literal "$build_workflow" '.github/scripts/package-llama-cpp-backend-packs.sh'
require_literal "$build_workflow" 'Package llama.cpp backend packs from published SDK crates'
require_literal "$build_workflow" 'cargo build --manifest-path kapsl-runtime/Cargo.toml --locked'
require_literal "$build_workflow" '.github/llama-cpp-integration.lock'
require_literal "$build_workflow" 'repository: kapsl-runtime/kapsl-integrations'
require_literal "$build_workflow" 'path: kapsl-integrations-llama'
require_literal "$build_workflow" 'verify-llama-cpp-integration-checkout.sh kapsl-integrations-llama'
require_literal "$build_workflow" 'kapsl-integrations-llama -> ../kapsl-runtime/${{ matrix.target }}'
require_literal "$build_workflow" 'KAPSL_NVIDIA_LICENSE_FILE: /NGC-DL-CONTAINER-LICENSE'

if grep -Eq 'KAPSL_LLAMA_SDK_(DIR|REF)|sdk-llama|patch\.crates-io\.kapsl-(llm|engine-api)' \
  "$packager" \
  "$build_workflow" \
  .github/workflows/beta-runtime-installers.yml \
  .github/workflows/release-runtime-installers.yml; then
  echo "llama.cpp release paths must resolve published SDK crates without path patches." >&2
  exit 1
fi

require_literal ".github/workflows/lazy-llama-cpp-backend-pack-gpu-certification.yml" \
  'KAPSL_GPU_TEST_REQUIRE_LAZY_LLAMA_PACK'

echo "llama.cpp backend release contract tests passed."
