#!/usr/bin/env bash
set -euo pipefail

require_literal() {
  file="$1"
  literal="$2"
  if ! grep -Fq -- "$literal" "$file"; then
    echo "$file is missing ONNX backend release contract: $literal" >&2
    exit 1
  fi
}

manager="kapsl-runtime/crates/kapsl-backend-host/src/manager.rs"
manager_manifest="kapsl-runtime/crates/kapsl-backend-host/src/manager/manifest.rs"
manager_select="kapsl-runtime/crates/kapsl-backend-host/src/manager/select.rs"
manager_command="kapsl-runtime/crates/kapsl-backend-host/src/manager/command.rs"
activator="kapsl-runtime/crates/kapsl-backend-host/src/onnx.rs"
packager=".github/scripts/package-linux-onnx-backend-packs.sh"
cpu_packager=".github/scripts/package-linux-ort-cpu-backend.sh"
accelerator_packager=".github/scripts/package-linux-ort-accelerator-backends.sh"
integration_verifier=".github/scripts/verify-ort-integration-checkout.sh"
release_importer=".github/scripts/import-signed-backend-release.py"
index_generator=".github/scripts/generate-backend-index.py"
integration_lock=".github/ort-integration.lock"
release_lock=".github/ort-release.lock.json"
parity_lock=".github/ort-cpu-parity.lock.json"
parity_certifier=".github/scripts/certify-ort-cpu-parity.sh"
parity_workflow=".github/workflows/ort-cpu-conformance.yml"
gpu_pool_certifier=".github/scripts/test-gpu-device-pool-integration.sh"
gpu_pack_workflow=".github/workflows/lazy-llama-cpp-backend-pack-gpu-certification.yml"
gpu_entry_workflow=".github/workflows/gpu-device-pool-integration.yml"
stable_gpu_workflow=".github/workflows/vllm-shared-pool-conformance.yml"
installer_workflow=".github/workflows/installer-smoke.yml"
release_workflow=".github/workflows/release-runtime-installers.yml"
build_workflow=".github/workflows/build-linux-accelerators.yml"
runtime_backend="kapsl-runtime/crates/kapsl-engine-core/src/runtime/model/backend.rs"
native_host="kapsl-runtime/crates/kapsl-backend-host/src/native.rs"
native_host_dir="kapsl-runtime/crates/kapsl-backend-host/src/native"
native_instance="$native_host_dir/instance.rs"
native_allocator="kapsl-runtime/crates/kapsl-backend-host/src/native/allocator.rs"
bundle="kapsl-runtime/crates/kapsl-backend-host/src/bundle.rs"
bundle_create="kapsl-runtime/crates/kapsl-backend-host/src/bundle/create.rs"
cli_manifest="kapsl-runtime/crates/kapsl-cli/Cargo.toml"

require_literal "$manager" 'pub(crate) const ONNX_CPU_PACK_PROFILE: &str = "cpu";'
require_literal "$manager" 'pub(crate) const ONNX_CUDA12_PACK_PROFILE: &str = "cuda12";'
require_literal "$manager" 'pub(crate) const ONNX_TENSORRT10_PACK_PROFILE: &str = "tensorrt10";'
require_literal "$activator" 'TensorRT may only be selected when the .aimod explicitly declares it'
require_literal "$activator" '!generic_native_backend_packs_enabled()?'
require_literal "$activator" 'embedded_onnx_rollback_reason_for_this_build(manifest)?'
require_literal "$activator" 'if BUILD_CARRIES_EMBEDDED_BACKENDS {'
require_literal "$activator" 'onnx_backend_pack_requirements('
require_literal "$activator" 'manager.load_index()'
require_literal "$activator" '.select_compatible_pack(&index, &requirements, &target)'
require_literal "$activator" 'selection.manifest.adapter_abi.as_deref()'
require_literal "$activator" 'STANDARD_NATIVE_ADAPTER_ABI'
require_literal "$activator" '.ensure_pack(&selection.manifest)'
require_literal "$activator" 'activate_native_backend_pack(&selection.manifest, &installed)?;'
require_literal "$runtime_backend" 'LLMBackend::with_device(provider.to_owned(), device_id as i32)'
require_literal "$runtime_backend" 'OnnxBackendRoute::SignedPack { identity, reason }'
require_literal "$runtime_backend" 'OnnxBackendRoute::EmbeddedRollback { reason }'
require_literal "$runtime_backend" '.create_onnx_engine('
require_literal "$activator" 'pub(crate) fn create_onnx_pack_engine('
require_literal "$activator" 'create_native_backend_pack_engine('
require_literal "$native_host" 'pub(crate) const GENERIC_NATIVE_PACKS_ENV: &str = "KAPSL_GENERIC_NATIVE_PACKS";'
require_literal "$native_host" 'KAPSL_BACKEND_ENTRYPOINT_SYMBOL'
require_literal "$native_host" 'KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR'
require_literal "$native_host" 'KAPSL_BACKEND_CAP_SCOPED_DEVICE_ALLOCATOR'
require_literal "$native_host" 'KAPSL_BACKEND_DESCRIPTOR_SCHEMA_V1'
require_literal "$native_host" 'mod allocator;'
require_literal "$native_allocator" 'GpuDevicePool'
require_literal "$native_allocator" 'KapslBackendHostScopedAllocatorV1'
require_literal "$native_allocator" 'allocate_device_scoped'
require_literal "$native_instance" '"pack_root": pack.root'
require_literal "$activator" 'pub(crate) fn onnx_adapter_options('
require_literal "$activator" 'onnx_adapter_options(&identity.profile, tuning)'
for native_source in "$native_host" "$native_host_dir"/{bridge,calls,cancel,engine,ffi,instance,stream,tests}.rs; do
  if [ ! -f "$native_source" ]; then
    echo "$native_source is missing from the native host sources" >&2
    exit 1
  fi
  if grep -Eq 'kapsl_backends|OnnxRuntimeTuning|onnx_tuning' "$native_source"; then
    echo "$native_source must not depend on ONNX configuration types or translation" >&2
    exit 1
  fi
done
require_literal "$native_host" 'pointer.cast::<KapslBackendApiPrefixV1>().read()'
require_literal "$native_instance" 'pack.api.shutdown'
require_literal "$cli_manifest" 'kapsl-backend-abi = "=0.2.0"'
require_literal "$packager" 'package_profile cuda12 cuda 2'
require_literal "$packager" 'package_profile tensorrt10 tensorrt 3'
require_literal "$packager" '"execution_mode": "native"'
require_literal "$packager" '"entrypoint": "libkapsl_backend_onnx.so"'
require_literal "$cpu_packager" ': "${KAPSL_ORT_INTEGRATIONS_REF:?'
require_literal "$cpu_packager" 'verify-ort-integration-checkout.sh'
require_literal "$cpu_packager" 'integrations/ort/packaging/build_cpu_pack.sh'
require_literal "$cpu_packager" '"adapter_abi": "kapsl-backend-v1"'
require_literal "$cpu_packager" 'runtime_soname = "libonnxruntime.so.1"'
require_literal "$cpu_packager" 'v1.23.2/onnxruntime-linux-x64-1.23.2.tgz'
require_literal "$cpu_packager" '1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b'
require_literal "$cpu_packager" 'maximum_permitted_glibc'
require_literal "$cpu_packager" 'engine index publisher owns the release key'
require_literal "$accelerator_packager" ': "${KAPSL_ORT_INTEGRATIONS_REF:?'
require_literal "$accelerator_packager" 'verify-ort-integration-checkout.sh'
require_literal "$accelerator_packager" 'integrations/ort/packaging/build_accelerator_packs.sh'
require_literal "$accelerator_packager" 'for profile in cuda12 tensorrt10'
require_literal "$accelerator_packager" '"adapter_abi": "kapsl-backend-v1"'
require_literal "$accelerator_packager" 'v1.23.2/onnxruntime-linux-x64-gpu-1.23.2.tgz'
require_literal "$accelerator_packager" '2083e361072a79ce16a90dcd5f5cb3ab92574a82a3ce0ac01e5cfa3158176f53'
require_literal "$accelerator_packager" 'pack contains host driver libraries'
require_literal "$accelerator_packager" 'engine index publisher owns the release key'
require_literal "$integration_verifier" '^[0-9a-f]{40}$'
require_literal "$integration_verifier" '--untracked-files=all'
require_literal "$integration_verifier" '--ignored=matching'
require_literal "$release_importer" 'kapsl-backend-artifact-v1\0'
require_literal "$release_importer" 'release catalog profiles do not exactly match the pinned required profiles'
require_literal "$release_importer" 'reconstructed archive failed integrity verification'
require_literal "$release_importer" 'signature does not match a trusted release key'
require_literal "$index_generator" 'adapter_abi != "kapsl-backend-v1"'
require_literal "$index_generator" 'validate_standard_native_contract(template, source)'
require_literal "$index_generator" 'standard native packs must explicitly disable implicit CPU fallback'
require_literal "$manager_select" 'pub(crate) fn select_compatible_pack('
require_literal "$manager_select" 'backend selection is ambiguous between equally ranked signed packs'
require_literal "$manager_manifest" 'execution_provider: Option<String>'
require_literal "$manager_manifest" 'synchronize_before_free: bool'
require_literal "$bundle" 'backend_artifacts_dir'
require_literal "$bundle_create" 'manager.verify_pack_archive(pack, &candidate)?;'
require_literal "$manager_command" 'let model_paths = crate::expand_run_bundles(&args.model, &device_info)?;'
require_literal "$parity_certifier" '--target linux-x86_64-cpu'
require_literal "$parity_certifier" 'KAPSL_GENERIC_NATIVE_PACKS=1'
require_literal "$parity_certifier" 'PYTHONDONTWRITEBYTECODE=1'
require_literal "$parity_certifier" 'KAPSL_ORT_PARITY_HARNESS_PATH'
require_literal "$parity_certifier" '"warmup_requests": 40'
require_literal "$parity_certifier" '"requests_per_payload": 1000'
require_literal "$parity_certifier" 'certification_status=0'
require_literal "$parity_certifier" 'rm -f "$evidence_dir/kapsl.sock"'
require_literal "$parity_certifier" 'exit "$certification_status"'
require_literal "$parity_certifier" 'Using embedded ORT rollback for model `ort-cpu-parity`'
require_literal "$parity_certifier" 'Selected signed native backend route onnx/cpu'
require_literal "$parity_certifier" 'Activating signed backend route onnx/cpu'
require_literal "$parity_certifier" 'Activating embedded ORT rollback route'
require_literal "$gpu_pool_certifier" 'KAPSL_GPU_TEST_REQUIRE_SIGNED_ORT_PACK'
require_literal "$gpu_pool_certifier" 'KAPSL_GPU_TEST_ORT_PACK_VERSION'
require_literal "$gpu_pool_certifier" 'KAPSL_GPU_TEST_BUNDLE'
require_literal "$gpu_pool_certifier" 'KAPSL_GPU_TEST_REQUIRE_OFFLINE_BUNDLE'
require_literal "$gpu_pool_certifier" 'KAPSL_GPU_TEST_ORT_BASELINE_RESPONSE'
require_literal "$gpu_pool_certifier" 'onnx:$onnx_model_id:0:'
require_literal "$gpu_pool_certifier" 'gguf:$gguf_model_id:0:'
require_literal "$gpu_pool_certifier" 'Using embedded ORT rollback'
require_literal "$gpu_pack_workflow" 'KAPSL_GPU_TEST_REQUIRE_SIGNED_ORT_PACK: "1"'
require_literal "$gpu_pack_workflow" 'KAPSL_GENERIC_NATIVE_PACKS: "1"'
require_literal "$gpu_entry_workflow" 'candidate_artifact:'
require_literal "$gpu_entry_workflow" 'candidate_artifact: ${{ needs.authorize-stable-release.outputs.candidate_artifact }}'
require_literal "$gpu_entry_workflow" 'KAPSL_GPU_CANDIDATE_ARTIFACT: ${{ inputs.candidate_artifact }}'
require_literal "$gpu_entry_workflow" '[[ "$KAPSL_GPU_CANDIDATE_ARTIFACT" != "runtime-cuda-linux-x86_64" ]]'
require_literal "$gpu_entry_workflow" 'KAPSL_BACKEND_PUBLIC_KEYS: ${{ secrets.KAPSL_BACKEND_PUBLIC_KEYS }}'
require_literal "$stable_gpu_workflow" 'name: Download the exact CUDA release candidate'
require_literal "$stable_gpu_workflow" 'KAPSL_GPU_CANDIDATE_ARTIFACT: ${{ inputs.candidate_artifact }}'
require_literal "$stable_gpu_workflow" '[[ "$KAPSL_GPU_CANDIDATE_ARTIFACT" != "runtime-cuda-linux-x86_64" ]]'
require_literal "$stable_gpu_workflow" 'engine/.github/ort-release.lock.json'
require_literal "$stable_gpu_workflow" '90f61e71d6fa8e571d0ab0f95a637a5d7d8ed52f'
require_literal "$stable_gpu_workflow" 'KAPSL_GPU_TEST_REQUIRE_OFFLINE_BUNDLE=1'
require_literal "$stable_gpu_workflow" 'KAPSL_GPU_TEST_ORT_PROFILE=cuda12'
require_literal "$stable_gpu_workflow" 'KAPSL_GPU_TEST_ORT_PROFILE=tensorrt10'
require_literal "$stable_gpu_workflow" 'KAPSL_GPU_TEST_ORT_BASELINE_RESPONSE='
require_literal "$stable_gpu_workflow" 'engine/.github/scripts/test-gpu-device-pool-integration.sh'
if ! grep -Eq '^[0-9a-f]{40}$' "$integration_lock" \
  || [ "$(wc -l < "$integration_lock" | tr -d ' ')" != "1" ]; then
  echo "$integration_lock must contain exactly one lowercase 40-hex commit." >&2
  exit 1
fi

python3 - "$parity_lock" <<'PY'
import json
import pathlib
import re
import sys

lock = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
assert lock.get("schema_version") == 1
assert lock.get("conformance", {}).get("repository") == "kapsl-runtime/kapsl-integrations"
assert lock.get("model", {}).get("repository") == "kapsl-runtime/kapsl-sdk"
assert re.fullmatch(r"[0-9a-f]{64}", lock["conformance"]["entrypoint_sha256"])
assert re.fullmatch(r"[0-9a-f]{40}", lock["model"]["commit"])
assert re.fullmatch(r"[0-9a-f]{64}", lock["model"]["sha256"])
for entry in (lock["conformance"], lock["model"]):
    path = pathlib.PurePosixPath(entry["path"])
    assert not path.is_absolute() and ".." not in path.parts
PY

python3 - "$release_lock" <<'PY'
import json
import pathlib
import re
import sys

lock = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
assert lock.get("schema_version") == 1
assert lock.get("repository") == "kapsl-runtime/kapsl-integrations"
assert lock.get("backend") == "onnx"
assert lock.get("platform") == "linux-x86_64"
assert lock.get("profiles") == ["cpu", "cuda12", "tensorrt10"]
assert re.fullmatch(r"[0-9a-f]{40}", lock["source_commit"])
assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", lock["pack_version"])
kapsl_version = lock["compatible_kapsl"].removeprefix("=")
assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", kapsl_version)
assert lock["release_tag"] == (
    f"kapsl-ort-packs-v{lock['pack_version']}-kapsl-v{kapsl_version}"
)
catalog = lock["catalog"]
assert re.fullmatch(r"[A-Za-z0-9._-]+\.release\.json", catalog["name"])
assert re.fullmatch(r"[0-9a-f]{64}", catalog["sha256"])
assert catalog["signature"].startswith("ed25519:")
assert re.fullmatch(r"[0-9a-f]{64}", catalog["signature_asset"]["sha256"])
PY

if grep -Fq 'package_profile cpu ' "$packager"; then
  echo "$packager must not publish the legacy provider-only CPU bundle" >&2
  exit 1
fi

python3 - "$runtime_backend" <<'PY'
import pathlib
import sys

source = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
generic = source.index("OnnxBackendRoute::SignedPack { identity, reason }")
rollback = source.index("OnnxBackendRoute::EmbeddedRollback { reason }")
embedded = source.index("if engine_kind.is_onnx_generate()")
if generic >= embedded or rollback >= embedded:
    raise SystemExit("the immutable ONNX route decision must precede every embedded ORT constructor")
PY

if grep -Fq 'LD_LIBRARY_PATH' "$packager"; then
  echo "$packager must not modify LD_LIBRARY_PATH" >&2
  exit 1
fi

for workflow in \
  .github/workflows/beta-runtime-installers.yml \
  "$release_workflow"; do
  if grep -Fq '.github/scripts/package-linux-onnx-backend-packs.sh' "$workflow"; then
    echo "$workflow must not build legacy ONNX accelerator backend packs." >&2
    exit 1
  fi
  require_literal "$workflow" './.github/workflows/build-linux-accelerators.yml'
  # Portable installers retain explicit embedded rollback provider libraries.
  require_literal "$workflow" '.github/scripts/collect-ort-sidecars.sh'
  require_literal "$workflow" '.github/scripts/package-linux-provider-packs.sh'
done

if grep -Fq '.github/scripts/package-linux-onnx-backend-packs.sh' "$build_workflow"; then
  echo "$build_workflow must not build legacy ONNX accelerator backend packs." >&2
  exit 1
fi
require_literal "$build_workflow" '.github/scripts/collect-ort-sidecars.sh'
require_literal "$build_workflow" '.github/scripts/package-linux-ort-cpu-backend.sh'
require_literal "$build_workflow" '.github/ort-integration.lock'
require_literal "$build_workflow" 'ref: ${{ steps.ort-integrations.outputs.ref }}'
require_literal "$build_workflow" 'repository: kapsl-runtime/kapsl-integrations'
require_literal "$build_workflow" 'verify-ort-integration-checkout.sh'
require_literal "$build_workflow" 'Install certified ORT packaging toolchain'
require_literal "$build_workflow" 'rustup toolchain install "$toolchain" --profile minimal'
require_literal "$build_workflow" '.github/scripts/collect-linux-tensorrt-runtime.sh'
require_literal "$build_workflow" 'name: Import immutable signed ORT backend packs'
require_literal "$build_workflow" 'if: inputs.stable_release'
require_literal "$build_workflow" '.github/scripts/import-signed-backend-release.py'
require_literal "$build_workflow" '--lock .github/ort-release.lock.json'
require_literal "$build_workflow" '--expected-public-key "$KAPSL_BACKEND_PUBLIC_KEYS"'
require_literal "$release_workflow" "if: needs.prepare-version.outputs.is_stable_release == 'true'"
require_literal "$release_workflow" "needs.prepare-version.outputs.is_stable_release != 'true'"
require_literal "$release_workflow" 'needs: [prepare-version, build-cuda-runtime]'
require_literal "$release_workflow" 'candidate_artifact: runtime-cuda-linux-x86_64'

require_literal "$parity_workflow" 'name: ORT CPU Smoke and Release Parity'
require_literal "$parity_workflow" "cancel-in-progress: \${{ github.event_name == 'pull_request' }}"
require_literal "$parity_workflow" '.github/ort-cpu-parity.lock.json'
require_literal "$parity_workflow" 'repository: kapsl-runtime/kapsl-sdk'
require_literal "$parity_workflow" '.github/scripts/certify-ort-cpu-parity.sh'
require_literal "$parity_workflow" 'KAPSL_ORT_CONFORMANCE_MODE:'
require_literal "$parity_certifier" 'not_enforced_on_pull_requests'
require_literal "$parity_certifier" 'sequence = ["baseline", "candidate", "candidate", "baseline"] * 10'
require_literal "$parity_certifier" '"readiness_poll_seconds": 0.005'
require_literal "$parity_certifier" '"max_startup_ratio": 1.5'
require_literal "$installer_workflow" '.github/scripts/test-package-linux-ort-accelerator-backends.sh'
require_literal "$installer_workflow" '.github/scripts/test_import_signed_backend_release.py'
if grep -Fq 'Certify embedded versus packaged ORT CPU parity' "$installer_workflow"; then
  echo "$installer_workflow must not run ORT performance conformance." >&2
  exit 1
fi

python3 - "$parity_lock" "$parity_workflow" <<'PY'
import json
import pathlib
import sys

lock = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
workflow = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")
conformance_dir = pathlib.PurePosixPath(lock["conformance"]["path"]).parent
expected = f"uses: ./kapsl-integrations-ort/{conformance_dir}"
if expected not in workflow:
    raise SystemExit("ORT CPU conformance must use parity from the locked integrations checkout")
if "kapsl-runtime/kapsl-benchmarks" in workflow:
    raise SystemExit("public engine CI must not depend on a private benchmark action")
PY

if grep -Eq 'KAPSL_ORT_INTEGRATIONS_REF:-|ref:.*feature/ort|ref:.*(main|develop)' \
  "$cpu_packager" \
  "$build_workflow" \
  .github/workflows/beta-runtime-installers.yml \
  .github/workflows/release-runtime-installers.yml; then
  echo "ORT release paths must use an exact configured integrations commit without a branch fallback." >&2
  exit 1
fi

echo "ONNX backend release contract tests passed."
