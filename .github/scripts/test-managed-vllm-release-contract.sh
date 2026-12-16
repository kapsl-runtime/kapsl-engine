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
require_literal "$packager" 'find python wheels adapter -type f -print0'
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
require_literal "$rust_sdk_verifier" '"kapsl-llm": "0.6.1"'
require_literal "$rust_sdk_verifier" 'package.get("source") != CRATES_IO'

for workflow in \
  .github/workflows/build-linux-accelerators.yml \
  .github/workflows/vllm-shared-pool-conformance.yml; do
  require_literal "$workflow" 'vllm-integration.lock'
  require_literal "$workflow" 'repository: kapsl-runtime/kapsl-integrations'
  require_literal "$workflow" 'ref: ${{ steps.vllm-integrations.outputs.ref }}'
  require_literal "$workflow" 'KAPSL_VLLM_INTEGRATIONS_REF'
  require_literal "$workflow" 'verify-vllm-integration-checkout.sh'
  if [ "$workflow" != ".github/workflows/vllm-shared-pool-conformance.yml" ]; then
    require_literal "$workflow" 'KAPSL_VLLM_INTEGRATIONS_DIR: kapsl-integrations-vllm'
    require_literal "$workflow" '--expected-public-key "$KAPSL_BACKEND_PUBLIC_KEYS"'
  else
    require_literal "$workflow" "EXPECTED_CONNECTOR_VERSION: \"$connector_version\""
    require_literal "$workflow" "EXPECTED_PLANNER_SCHEMA_VERSION: \"$planner_schema_version\""
    require_literal "$workflow" 'EXPECTED_ELASTIC_CONNECTOR_PROFILE: "vllm-v1-packed-cuda-vmm/flash-attn-blnhc"'
    require_literal "$workflow" "EXPECTED_KV_ABI_MAJOR: \"$kv_abi_major\""
    require_literal "$workflow" "EXPECTED_KV_ABI_MINOR: \"$kv_abi_minor\""
    require_literal "$workflow" 'EXPECTED_TORCHCODEC_VERSION: "0.16.0+cu130"'
    require_literal "$workflow" '"torchcodec==$EXPECTED_TORCHCODEC_VERSION"'
    require_literal "$workflow" 'ninja-build'
    require_literal "$workflow" '--index-url https://pypi.org/simple'
    require_literal "$workflow" '--extra-index-url "$PYTORCH_INDEX_URL"'
    require_literal "$workflow" 'python3 .github/scripts/verify_published_sdk.py --metadata "$metadata_path"'
    require_literal "$workflow" "key: published-sdk-\${{ hashFiles('engine/kapsl-runtime/Cargo.lock') }}"
    require_literal "$workflow" '${{ env.OUTPUT_DIR }}/*.json'
    require_literal "$workflow" '${{ env.OUTPUT_DIR }}/*.log'
    require_literal "$workflow" '${{ env.OUTPUT_DIR }}/*.txt'
    require_literal "$workflow" '${{ env.OUTPUT_DIR }}/*.sha256'
    require_literal "$workflow" '${{ env.OUTPUT_DIR }}/wheels/*.whl'
    require_literal "$workflow" 'mixed-backend report did not pass'
    require_literal "$workflow" 'llama_owner_usage_bytes'
    require_literal "$workflow" 'general_pool_allocated_bytes'
  fi
done

for workflow in .github/workflows/release-runtime-installers.yml .github/workflows/beta-runtime-installers.yml; do
  require_literal "$workflow" './.github/workflows/build-linux-accelerators.yml'
  require_literal "$workflow" 'preflight_release_environment.py --signing --vllm-integration'
done

if grep -Eq 'engine/\.cargo/config\.toml|\[patch\.crates-io\]|patch\.crates-io\.kapsl-' \
  .github/workflows/vllm-shared-pool-conformance.yml; then
  echo "Managed-vLLM conformance must resolve published Rust SDK crates without path patches." >&2
  exit 1
fi

if grep -Eq "grep .*kv_path=(shared-kv|native).*mixed-runtime\\.log" \
  .github/workflows/vllm-shared-pool-conformance.yml; then
  echo "Managed-vLLM conformance must gate mixed memory from metrics evidence, not log strings." >&2
  exit 1
fi

if [[ "$(grep -F -c -- '--trials 15' \
  .github/workflows/vllm-shared-pool-conformance.yml)" != "4" ]]; then
  echo "Managed-vLLM conformance must declare initial and crossover 15-trial blocks for each bridge target." >&2
  exit 1
fi
require_literal .github/workflows/vllm-shared-pool-conformance.yml \
  'BRIDGE_CROSSOVER_REQUIRED=true'
require_literal .github/workflows/vllm-shared-pool-conformance.yml \
  'managed_vllm_bridge_benchmark.py combine'

if grep -Fxq '            ${{ env.OUTPUT_DIR }}' \
  .github/workflows/vllm-shared-pool-conformance.yml; then
  echo "Managed-vLLM conformance must upload an evidence allowlist, not the artifact root." >&2
  exit 1
fi

if grep -Fq -- '--index-url "$PYTORCH_INDEX_URL"' \
  .github/workflows/vllm-shared-pool-conformance.yml; then
  echo "Managed-vLLM conformance must keep PyPI available for ordinary dependencies." >&2
  exit 1
fi

# The lock file is the only source of the connector commit: no repository
# variable, sdk_ref input or shell default may supply or override it.
if grep -Eq 'KAPSL_VLLM_SDK_REF|sdk_ref|KAPSL_VLLM_INTEGRATIONS_REF:-|vars\.KAPSL_VLLM' "$packager" \
  .github/workflows/build-linux-accelerators.yml \
  .github/workflows/release-runtime-installers.yml \
  .github/workflows/beta-runtime-installers.yml \
  .github/workflows/release-infrastructure-preflight.yml \
  .github/workflows/gpu-device-pool-integration.yml \
  .github/workflows/vllm-shared-pool-conformance.yml; then
  echo "Managed-vLLM release paths must take the connector commit only from $integration_lock." >&2
  exit 1
fi
if grep -Fq 'kapsl-runtime/kapsl-sdk' "$packager" \
  .github/workflows/build-linux-accelerators.yml \
  .github/workflows/vllm-shared-pool-conformance.yml; then
  echo "The vLLM connector is built from kapsl-integrations, not kapsl-sdk." >&2
  exit 1
fi

# The stable vLLM gate qualifies the packs the release publishes: its runtimes
# start offline from the candidate's signed vLLM and llama.cpp packs, never
# from a Python environment the gate assembled itself.
gate=.github/workflows/vllm-shared-pool-conformance.yml
require_literal "$gate" "Install the candidate's signed vLLM and llama.cpp packs"
require_literal "$gate" '"$RUNTIME_BINARY" backend ensure "$bundle" --offline'
require_literal "$gate" '== ["llama-cpp/cuda12", "vllm/cu130-flash-attn"]'
if [[ "$(grep -F -c -- 'KAPSL_OFFLINE=1' "$gate")" != "4" \
  || "$(grep -F -c -- 'KAPSL_BACKEND_CACHE_DIR="$PACK_CACHE_DIR"' "$gate")" != "4" ]]; then
  echo "Every managed-vLLM gate runtime must start offline from the candidate's installed packs." >&2
  exit 1
fi
if grep -Eq 'KAPSL_VLLM_PYTHON=|KAPSL_VLLM_BRIDGE_MODE|KAPSL_GGUF_DISABLE_SHARED_KV' "$gate"; then
  echo "The vLLM gate runs the pack's own Python and adapter; drop the old route's settings." >&2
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
