#!/usr/bin/env bash
set -euo pipefail

lock_file=".github/scripts/managed-vllm-cu130.lock"
bootstrap=".github/scripts/bootstrap-vllm-backend.sh"
packager=".github/scripts/package-linux-vllm-backend.sh"
index_generator=".github/scripts/generate-backend-index.py"
integration_verifier=".github/scripts/verify-vllm-integration-checkout.sh"
integration_lock=".github/vllm-integration.lock"
wheel_verifier=".github/scripts/verify-managed-vllm-connector-wheel.py"
connector_version="0.7.3"
planner_schema_version="1"
kv_abi_major="1"
kv_abi_minor="5"
rust_sdk_verifier=".github/scripts/verify_published_sdk.py"

require_literal() {
  local file="$1"
  local literal="$2"
  if ! grep -Fq -- "$literal" "$file"; then
    echo "$file is missing certified release contract: $literal" >&2
    exit 1
  fi
}

for pin in \
  'torch==2.13.0+cu130' \
  'torchvision==0.28.0+cu130' \
  'torchaudio==2.11.0+cu130' \
  'vllm==0.26.1rc1.dev1130+g2ec6f0d71' \
  "kapsl-vllm-connector==$connector_version"; do
  require_literal "$lock_file" "$pin"
  require_literal "$bootstrap" "$pin"
done

require_literal "$packager" '--constraint "$requirements_lock"'
require_literal "$bootstrap" '--constraint "$requirements_lock"'
require_literal "$packager" ': "${KAPSL_VLLM_INTEGRATIONS_REF:?'
require_literal "$packager" 'verify-vllm-integration-checkout.sh "$integrations_dir" "$integrations_ref"'
require_literal "$packager" 'connector_root="$integrations_dir/integrations/vllm"'
# A wheel built in the checkout leaves files there, and the packager then
# refuses the checkout.
require_literal "$packager" '"$build_root/connector-source"'
require_literal "$packager" 'verify-managed-vllm-connector-wheel.py'
require_literal "$packager" "connector_version=\"$connector_version\""
require_literal "$packager" "planner_schema_version=\"$planner_schema_version\""
require_literal "$packager" "kv_abi_major=\"$kv_abi_major\""
require_literal "$packager" "kv_abi_minor=\"$kv_abi_minor\""
require_literal "$packager" '"connector_distribution": "$connector_version"'
require_literal "$packager" '"elastic_profile": "$connector_elastic_profile"'
require_literal "$packager" '"kv_abi": {"major": $kv_abi_major, "minor": $kv_abi_minor}'
require_literal "$packager" '"integrations_ref": "$integrations_ref"'
require_literal "$bootstrap" 'manifest.get("integrations_ref")'
require_literal "$bootstrap" "\"connector_distribution\": \"$connector_version\""
require_literal "$bootstrap" "\"planner_schema_version\": $planner_schema_version"
require_literal "$bootstrap" '"elastic_profile": "vllm-v1-packed-cuda-vmm/flash-attn-blnhc"'
require_literal "$bootstrap" "\"kv_abi\": {\"major\": $kv_abi_major, \"minor\": $kv_abi_minor}"
# The pack is the integrations' backend contract v1 adapter: its own
# pack/package.py states the contract, the packager only adds the bootstrap,
# and the bootstrap installs the adapter next to the pack's Python.
require_literal "$packager" 'adapter_crate="kapsl-vllm-adapter"'
require_literal "$packager" 'pack_script="$integrations_dir/integrations/vllm/adapter/pack/package.py"'
require_literal "$packager" 'CARGO_TARGET_DIR="$adapter_target" cargo build --locked --release -p "$adapter_crate"'
require_literal "$packager" '.github/scripts/package-managed-adapter-pack.py'
require_literal "$packager" '--installed-manifest kapsl-vllm-backend.json'
# The release also ships the pack that runs this one in its container image,
# with the /dev/shm vLLM needs on several GPUs.
require_literal "$packager" 'container_archive_name="kapsl-backend-vllm-container-${KAPSL_VERSION}-linux-x86_64.tar.gz"'
require_literal "$packager" '--container-root "$container_root"'
require_literal "$packager" '--container-shm-bytes "$container_shm_bytes"'
require_literal "$packager" 'find python wheels adapter -type f -print0'
# Triton's launcher comes compiled: the host may have no C compiler.
require_literal "$packager" '"$bootstrap_python" -B .github/scripts/add-triton-launcher.py'
require_literal "$packager" 'python3 .github/scripts/check-linux-abi-ceiling.py "$adapter_bin"'
require_literal "$packager" 'python3 .github/scripts/check-linux-abi-ceiling.py "$payload/python"'
require_literal "$packager" 'python3 .github/scripts/check-linux-abi-ceiling.py --wheels "$payload/wheels"'
require_literal "$bootstrap" 'adapter_entrypoint="bin/kapsl-vllm-adapter"'
require_literal "$bootstrap" 'cp -a "$adapter_source/." "$staging_root/"'
require_literal "$bootstrap" 'cp "${BASH_SOURCE[0]}" "$staging_root/bootstrap.sh"'
require_literal .github/scripts/package-managed-adapter-pack.py '"installer": {"kind": "bootstrap", "path": BOOTSTRAP}'
require_literal .github/workflows/build-linux-accelerators.yml 'Install certified managed adapter toolchain'
if grep -Eq '"execution_mode": "external"|"entrypoint": "bin/python"' "$packager"; then
  echo "$packager must ship the backend contract v1 adapter, not an external Python pack." >&2
  exit 1
fi
require_literal "$integration_verifier" '^[0-9a-f]{40}$'
require_literal "$integration_verifier" '--untracked-files=all'
require_literal "$integration_verifier" '--ignored=matching'
# One exact commit and nothing else: the release never follows a branch or a tag.
if [[ ! "$(tr -d '\r' < "$integration_lock")" =~ ^[0-9a-f]{40}$ ]]; then
  echo "$integration_lock must contain exactly one lowercase 40-hex kapsl-integrations commit." >&2
  exit 1
fi
require_literal "$wheel_verifier" '"planner_entry_point": "kapsl_vllm_connector.plan:main"'
require_literal "$index_generator" 'kapsl-backend-index-v1\0'
require_literal "$index_generator" 'kapsl-backend-artifact-v1\0'
require_literal "$rust_sdk_verifier" '"kapsl-engine-api": "0.3.3"'
require_literal "$rust_sdk_verifier" '"kapsl-communication": "0.6.1"'
require_literal "$rust_sdk_verifier" '"kapsl-kv-abi": "0.6.4"'
require_literal "$rust_sdk_verifier" '"kapsl-llm": "0.7.0"'
require_literal "$rust_sdk_verifier" 'package.get("source") != CRATES_IO'

build_workflow=".github/workflows/build-linux-accelerators.yml"
require_literal "$build_workflow" 'vllm-integration.lock'
require_literal "$build_workflow" 'repository: kapsl-runtime/kapsl-integrations'
require_literal "$build_workflow" 'ref: ${{ steps.vllm-integrations.outputs.ref }}'
require_literal "$build_workflow" 'KAPSL_VLLM_INTEGRATIONS_REF'
require_literal "$build_workflow" 'verify-vllm-integration-checkout.sh'
require_literal "$build_workflow" 'KAPSL_VLLM_INTEGRATIONS_DIR: kapsl-integrations-vllm'
require_literal "$build_workflow" '--expected-public-key "$KAPSL_BACKEND_PUBLIC_KEYS"'

for workflow in .github/workflows/release-runtime-installers.yml .github/workflows/beta-runtime-installers.yml; do
  require_literal "$workflow" './.github/workflows/build-linux-accelerators.yml'
  require_literal "$workflow" 'preflight_release_environment.py --signing --vllm-integration'
done

# The lock file is the only source of the connector commit: no repository
# variable, sdk_ref input or shell default may supply or override it.
if grep -Eq 'KAPSL_VLLM_SDK_REF|sdk_ref|KAPSL_VLLM_INTEGRATIONS_REF:-|vars\.KAPSL_VLLM' "$packager" \
  .github/workflows/build-linux-accelerators.yml \
  .github/workflows/release-runtime-installers.yml \
  .github/workflows/beta-runtime-installers.yml; then
  echo "Managed-vLLM release paths must take the connector commit only from $integration_lock." >&2
  exit 1
fi
if grep -Fq 'kapsl-runtime/kapsl-sdk' "$packager" \
  .github/workflows/build-linux-accelerators.yml; then
  echo "The vLLM connector is built from kapsl-integrations, not kapsl-sdk." >&2
  exit 1
fi

awk -F '==' '
  /^[[:space:]]*($|#)/ { next }
  NF != 2 || $1 !~ /^[A-Za-z0-9_.-]+$/ || $2 == "" {
    print "invalid lock entry: " $0 > "/dev/stderr"
    failed = 1
    next
  }
  {
    key = tolower($1)
    gsub(/[._-]+/, "-", key)
    if (seen[key]++) {
      print "duplicate normalized package in lock: " key > "/dev/stderr"
      failed = 1
    }
  }
  END { exit failed }
' "$lock_file"

echo "Managed-vLLM release contract tests passed."
