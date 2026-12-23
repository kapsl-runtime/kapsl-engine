#!/usr/bin/env bash
# Signed onnx/cpu pack conformance.
#
# Kapsl serves ONNX models only through signed ONNX Runtime packs. This script
# installs the locally packaged, test-signed pack from an offline bundle, then
# has the pinned integrations harness start the model again and again through
# two pack routes: the baseline with installed packs only
# (KAPSL_LAZY_BACKENDS=0), the candidate with the default activation. Both
# must activate the pack and return identical tensors; the performance mode
# also compares their throughput, latency, memory and startup. The smoke mode
# then serves the model once more with the pack in a process of its own
# (`--placement process`), which must answer with the same bytes.
set -euo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
: "${KAPSL_ORT_INTEGRATIONS_REF:?KAPSL_ORT_INTEGRATIONS_REF is required}"
: "${KAPSL_ORT_PARITY_HARNESS:?KAPSL_ORT_PARITY_HARNESS is required}"
: "${KAPSL_ORT_PARITY_HARNESS_PATH:?KAPSL_ORT_PARITY_HARNESS_PATH is required}"
: "${KAPSL_ORT_PARITY_HARNESS_SHA256:?KAPSL_ORT_PARITY_HARNESS_SHA256 is required}"
: "${KAPSL_ORT_PARITY_MODEL_REF:?KAPSL_ORT_PARITY_MODEL_REF is required}"
: "${KAPSL_ORT_PARITY_MODEL_PATH:?KAPSL_ORT_PARITY_MODEL_PATH is required}"
: "${KAPSL_ORT_PARITY_MODEL_SHA256:?KAPSL_ORT_PARITY_MODEL_SHA256 is required}"
: "${KAPSL_ORT_PARITY_PUBLIC_KEY:?KAPSL_ORT_PARITY_PUBLIC_KEY is required}"

conformance_mode="${KAPSL_ORT_CONFORMANCE_MODE:-performance}"
case "$conformance_mode" in
  smoke | performance) ;;
  *)
    echo "KAPSL_ORT_CONFORMANCE_MODE must be smoke or performance." >&2
    exit 1
    ;;
esac

# The PR smoke runs on every platform with an ORT CPU pack (Windows under Git
# Bash); performance parity is certified on Linux x86_64 only.
host_os="${RUNNER_OS:-$(uname -s)}"
host_arch="${RUNNER_ARCH:-$(uname -m)}"
case "$host_os-$host_arch" in
  Linux-X64 | Linux-x86_64) platform=linux-x86_64 ;;
  Linux-ARM64 | Linux-aarch64) platform=linux-aarch64 ;;
  macOS-ARM64 | Darwin-arm64) platform=macos-aarch64 ;;
  Windows-X64 | MINGW64_NT*-x86_64 | MSYS_NT*-x86_64) platform=windows-x86_64 ;;
  *)
    echo "ORT CPU conformance runs on linux-x86_64, linux-aarch64, macos-aarch64 or windows-x86_64, not $host_os $host_arch." >&2
    exit 1
    ;;
esac
if [ "$conformance_mode" = performance ] && [ "$platform" != linux-x86_64 ]; then
  echo "ORT CPU performance parity is certified only on Linux x86_64." >&2
  exit 1
fi
python_bin="${KAPSL_PYTHON:-python3}"
if [ "$platform" = windows-x86_64 ] && [ -z "${KAPSL_PYTHON:-}" ]; then
  python_bin=python
fi
# Kapsl and Python on Windows take C:/... paths, which Git Bash also accepts.
native_path() {
  if [ "$platform" = windows-x86_64 ]; then
    cygpath -m "$1"
  else
    printf '%s\n' "$1"
  fi
}
sha256_of() {
  "$python_bin" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$1"
}

repo_root="$(native_path "$(cd "$(dirname "$0")/../.." && pwd)")"
integrations_repo_dir="$(native_path "${KAPSL_ORT_INTEGRATIONS_REPO_DIR:-$repo_root/kapsl-integrations-ort}")"
model_repo_dir="$(native_path "${KAPSL_ORT_PARITY_MODEL_REPO_DIR:-$repo_root/kapsl-sdk-ort-model}")"
artifacts_dir="$(native_path "${KAPSL_ORT_PARITY_ARTIFACTS_DIR:-$repo_root/dist}")"
evidence_dir="$(native_path "${KAPSL_ORT_PARITY_EVIDENCE_DIR:-$artifacts_dir/ort-cpu-$conformance_mode}")"
index_path="$artifacts_dir/backend-index.json"
archive_name="kapsl-backend-onnx-cpu-${KAPSL_VERSION}-${platform}.tar.gz"
archive_path="$artifacts_dir/$archive_name"
parity_harness="$(native_path "$KAPSL_ORT_PARITY_HARNESS")"
source_model="$model_repo_dir/$KAPSL_ORT_PARITY_MODEL_PATH"
engine_binary="$repo_root/kapsl-runtime/target/release/kapsl"
if [ "$platform" = windows-x86_64 ]; then
  engine_binary="$engine_binary.exe"
fi
work_root="$(native_path "$(mktemp -d)")"
cleanup() {
  rm -rf "$work_root"
}
trap cleanup EXIT INT TERM

for command_name in cargo git "$python_bin"; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "$command_name is required for ORT CPU parity certification." >&2
    exit 1
  fi
done
for required in "$index_path" "${index_path}.sig" "$archive_path" "$parity_harness" "$source_model"; do
  if [ ! -s "$required" ]; then
    echo "ORT CPU parity input is missing or empty: $required" >&2
    exit 1
  fi
done
if [ -e "$evidence_dir" ]; then
  echo "Refusing to reuse ORT CPU parity evidence directory: $evidence_dir" >&2
  exit 1
fi

verify_checkout() {
  checkout="$1"
  expected_ref="$2"
  label="$3"
  actual_ref="$(git -C "$checkout" rev-parse HEAD)"
  if [ "$actual_ref" != "$expected_ref" ]; then
    echo "$label checkout is $actual_ref, expected $expected_ref" >&2
    exit 1
  fi
  dirty="$(git -C "$checkout" status --porcelain=v1 --untracked-files=all)"
  if [ -n "$dirty" ]; then
    echo "$label checkout is not clean:" >&2
    printf '%s\n' "$dirty" >&2
    exit 1
  fi
}

verify_checkout "$integrations_repo_dir" "$KAPSL_ORT_INTEGRATIONS_REF" "Integrations source"
verify_checkout "$model_repo_dir" "$KAPSL_ORT_PARITY_MODEL_REF" "Model source"
expected_parity_harness="$integrations_repo_dir/$KAPSL_ORT_PARITY_HARNESS_PATH"
if [ "$(realpath "$parity_harness")" != "$(realpath "$expected_parity_harness")" ]; then
  echo "ORT parity harness is not the locked integrations checkout entrypoint." >&2
  exit 1
fi
actual_harness_sha256="$(sha256_of "$parity_harness")"
if [ "$actual_harness_sha256" != "$KAPSL_ORT_PARITY_HARNESS_SHA256" ]; then
  echo "Pinned ORT parity harness digest is $actual_harness_sha256, expected $KAPSL_ORT_PARITY_HARNESS_SHA256" >&2
  exit 1
fi
actual_model_sha256="$(sha256_of "$source_model")"
if [ "$actual_model_sha256" != "$KAPSL_ORT_PARITY_MODEL_SHA256" ]; then
  echo "Pinned ORT parity model digest is $actual_model_sha256, expected $KAPSL_ORT_PARITY_MODEL_SHA256" >&2
  exit 1
fi

engine_ref="$(git -C "$repo_root" rev-parse HEAD)"
if [[ ! "$engine_ref" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Engine checkout did not resolve to an exact commit." >&2
  exit 1
fi

KAPSL_VERSION="$KAPSL_VERSION" cargo build \
  --manifest-path "$repo_root/kapsl-runtime/Cargo.toml" \
  --package kapsl \
  --release \
  --locked

model_input_dir="$work_root/model-input"
mkdir -p "$model_input_dir"
model_copy="$model_input_dir/identity_logits.onnx"
cp "$source_model" "$model_copy"
model_package="$work_root/identity-logits.aimod"
# No stdin: `kapsl build` asks for missing metadata when stdin is a terminal.
"$engine_binary" build "$model_copy" \
  --output "$model_package" \
  --project-name ort-cpu-parity \
  --format onnx \
  --model-type opaque \
  --task forward \
  --version 1.0.0 </dev/null
model_package_sha256="$(sha256_of "$model_package")"

bundle_path="$work_root/ort-cpu-parity.kapsl-bundle"
KAPSL_BACKEND_CACHE_DIR="$work_root/bundle-builder-backends" \
KAPSL_BACKEND_INDEX_PATH="$index_path" \
KAPSL_BACKEND_PUBLIC_KEYS="$KAPSL_ORT_PARITY_PUBLIC_KEY" \
  "$engine_binary" bundle "$model_package" \
    --output "$bundle_path" \
    --target "$platform-cpu" \
    --backend-artifacts-dir "$artifacts_dir"

# `backend ensure` installs the bundle's pack and caches its signed index, so
# both routes find everything they need without a network.
backend_cache="$work_root/backends"
KAPSL_BACKEND_CACHE_DIR="$backend_cache" \
KAPSL_BUNDLE_CACHE_DIR="$work_root/ensure-bundles" \
KAPSL_BACKEND_PUBLIC_KEYS="$KAPSL_ORT_PARITY_PUBLIC_KEY" \
  "$engine_binary" backend ensure "$bundle_path" --offline \
    >"$work_root/backend-ensure.log" 2>&1
KAPSL_BACKEND_CACHE_DIR="$backend_cache" \
KAPSL_BACKEND_PUBLIC_KEYS="$KAPSL_ORT_PARITY_PUBLIC_KEY" \
  "$engine_binary" backend list --json >"$work_root/backend-list.json"

"$python_bin" - "$work_root/backend-list.json" <<'PY'
import json
import pathlib
import sys

entries = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
matches = [
    entry
    for entry in entries
    if entry["backend"] == "onnx" and entry["profile"] == "cpu" and entry["valid"]
]
if len(matches) != 1:
    raise SystemExit("offline bundle did not install exactly one valid onnx/cpu pack")
PY

shared_model_cache="$work_root/model-cache"
config_path="$work_root/ort-cpu-parity.json"
"$python_bin" - \
  "$config_path" \
  "$engine_binary" \
  "$repo_root" \
  "$model_package" \
  "$model_package_sha256" \
  "$engine_ref" \
  "$KAPSL_ORT_INTEGRATIONS_REF" \
  "$KAPSL_ORT_PARITY_PUBLIC_KEY" \
  "$backend_cache" \
  "$shared_model_cache" \
  "$conformance_mode" <<'PY'
import json
import pathlib
import sys

(
    config_path,
    engine_binary,
    repo_root,
    model_package,
    model_package_sha256,
    engine_ref,
    integrations_ref,
    public_key,
    backend_cache,
    shared_model_cache,
    conformance_mode,
) = sys.argv[1:]

if conformance_mode == "smoke":
    workload = {
        "model_id": 0,
        "warmup_requests": 0,
        "requests_per_payload": 1,
        "trials": 1,
        "concurrency": [1],
        "timeout_seconds": 30,
        "readiness_timeout_seconds": 120,
        "readiness_poll_seconds": 0.005,
        "cooldown_seconds": 0,
        "rss_sample_seconds": 0,
    }
    # The pinned integrations harness requires numeric performance fields.
    # PR smoke supplies non-restrictive sentinels, then enforces only route,
    # process, request-success, and tensor-correctness evidence below.
    gates = {
        "max_abs_error": 0.000001,
        "max_rel_error": 0.00001,
        "min_throughput_ratio": 0,
        "max_p95_latency_ratio": 1_000_000_000,
        "max_p99_latency_ratio": 1_000_000_000,
        "max_model_memory_ratio": 1_000_000_000,
        "max_model_memory_increase_bytes": 9_223_372_036_854_775_807,
        "max_peak_rss_ratio": 1_000_000_000,
        "max_peak_rss_increase_bytes": 9_223_372_036_854_775_807,
        "max_startup_ratio": 1_000_000_000,
        "require_zero_failures": True,
        "require_model_memory": False,
        "require_process_identity": True,
        "require_process_rss": False,
        "require_route_evidence": True,
        "require_startup_evidence": False,
    }
    sequence = ["baseline", "candidate", "candidate", "baseline"]
else:
    workload = {
        "model_id": 0,
        "warmup_requests": 40,
        "requests_per_payload": 1000,
        "trials": 3,
        "concurrency": [1, 4],
        "timeout_seconds": 30,
        "readiness_timeout_seconds": 120,
        "readiness_poll_seconds": 0.005,
        "cooldown_seconds": 0.25,
        "rss_sample_seconds": 0.05,
    }
    gates = {
        "max_abs_error": 0.000001,
        "max_rel_error": 0.00001,
        "min_throughput_ratio": 0.8,
        "max_p95_latency_ratio": 1.25,
        "max_p99_latency_ratio": 1.35,
        "max_model_memory_ratio": 1.2,
        "max_model_memory_increase_bytes": 67108864,
        "max_peak_rss_ratio": 1.2,
        "max_peak_rss_increase_bytes": 268435456,
        "max_startup_ratio": 1.5,
        "require_zero_failures": True,
        "require_model_memory": False,
        "require_process_identity": True,
        "require_process_rss": True,
        "require_route_evidence": True,
        "require_startup_evidence": True,
    }
    # Twenty starts per route expose scheduler variability across balanced ABBA
    # blocks. Keep every sample and the existing 1.5x median startup gate.
    sequence = ["baseline", "candidate", "candidate", "baseline"] * 10

command = [
    engine_binary,
    "run",
    "--model",
    "{model_path}",
    "--http-bind",
    "127.0.0.1",
    "--metrics-port",
    "19095",
    "--socket",
    # Kapsl's native transport is a named pipe on Windows.
    r"\\.\pipe\kapsl-ort-cpu-conformance" if sys.platform == "win32" else "{output_dir}/kapsl.sock",
    "--offline",
]
common_env = {
    "KAPSL_BACKEND_CACHE_DIR": backend_cache,
    "KAPSL_BACKEND_PUBLIC_KEYS": public_key,
    "KAPSL_MODEL_CACHE_DIR": shared_model_cache,
    "RUST_LOG": "warn,kapsl=debug,kapsl_backends=info",
}
pack_markers = [
    "Backend pack: onnx/cpu version",
    "on backend pack onnx/cpu version",
]
config = {
    "schema_version": 1,
    "suite_id": f"ort-cpu-forward-{conformance_mode}",
    "task_profile": "forward",
    "identity": {
        "engine_commit": engine_ref,
        "integrations_commit": integrations_ref,
        "model_path": model_package,
        "model_sha256": model_package_sha256,
    },
    "payloads": [
        {
            "id": "identity-logits-f32",
            "request": {
                "input": {
                    "shape": [1, 3],
                    "dtype": "float32",
                    "data": [0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64],
                }
            },
        }
    ],
    "workload": workload,
    "gates": gates,
    "sequence": sequence,
    # The pinned harness tells its variants apart by KAPSL_GENERIC_NATIVE_PACKS
    # (0 for the baseline, 1 for the candidate). Kapsl no longer reads it.
    "allowed_variant_env_differences": [
        "KAPSL_GENERIC_NATIVE_PACKS",
        "KAPSL_LAZY_BACKENDS",
    ],
    "baseline": {
        "base_url": "http://127.0.0.1:19095",
        "command": command,
        "cwd": repo_root,
        "env": {
            **common_env,
            "KAPSL_GENERIC_NATIVE_PACKS": "0",
            "KAPSL_LAZY_BACKENDS": "0",
        },
        "required_log_markers": pack_markers,
        "forbidden_log_markers": ["Downloading Kapsl backend"],
    },
    "candidate": {
        "base_url": "http://127.0.0.1:19095",
        "command": command,
        "cwd": repo_root,
        "env": {
            **common_env,
            "KAPSL_GENERIC_NATIVE_PACKS": "1",
            "KAPSL_LAZY_BACKENDS": "1",
        },
        "required_log_markers": pack_markers,
        "forbidden_log_markers": ["Downloading Kapsl backend"],
    },
}
pathlib.Path(config_path).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

certification_status=0
PYTHONDONTWRITEBYTECODE=1 "$python_bin" "$parity_harness" certify \
  --config "$config_path" \
  --output-dir "$evidence_dir" || certification_status=$?

mkdir -p "$evidence_dir"
rm -f "$evidence_dir/kapsl.sock"
cp "$work_root/backend-ensure.log" "$evidence_dir/backend-ensure.log"
cp "$work_root/backend-list.json" "$evidence_dir/backend-list.json"
cp "$config_path" "$evidence_dir/certification-config.json"

if [ "$conformance_mode" = "smoke" ]; then
  smoke_validation_status=0
  "$python_bin" - \
    "$evidence_dir" \
    "$evidence_dir/smoke-validation.json" \
    "$certification_status" <<'PY' || smoke_validation_status=$?
import json
import pathlib
import sys

evidence_dir = pathlib.Path(sys.argv[1])
output_path = pathlib.Path(sys.argv[2])
harness_status = int(sys.argv[3])
failures = []

if harness_status not in (0, 1):
    failures.append(f"conformance harness exited before comparison: {harness_status}")

try:
    report = json.loads((evidence_dir / "report.json").read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as error:
    report = {}
    failures.append(f"read conformance report: {error}")

if report.get("suite_id") != "ort-cpu-forward-smoke":
    failures.append("conformance report is not the PR correctness-smoke suite")
if not report.get("process_identity", {}).get("verified", False):
    failures.append("baseline and candidate routes did not use one owned process identity")
correctness = report.get("correctness", {})
if not correctness or any(
    not result.get("passed", False) for result in correctness.values()
):
    failures.append("installed-only and default pack routes returned different outputs")
captures = report.get("captures", {})
if captures.get("baseline_sessions") != 2 or captures.get("candidate_sessions") != 2:
    failures.append("smoke did not complete the balanced load/unload lifecycle")

capture_paths = sorted(evidence_dir.glob("[0-9][0-9]-*.json"))
if len(capture_paths) != 4:
    failures.append("smoke did not retain all four lifecycle captures")
for capture_path in capture_paths:
    try:
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        failures.append(f"read {capture_path.name}: {error}")
        continue
    if not capture.get("route_evidence", {}).get("verified", False):
        failures.append(f"{capture_path.name} did not prove its selected route")
    if capture.get("warmup_failures"):
        failures.append(f"{capture_path.name} recorded warmup failures")
    if any(int(trial.get("failures", 0)) != 0 for trial in capture.get("trials", [])):
        failures.append(f"{capture_path.name} recorded request failures")

validation = {
    "schema_version": 1,
    "status": "passed" if not failures else "failed",
    "harness_comparison_status": harness_status,
    "enforced": [
        "signed packaged route activation",
        "owned-process identity",
        "zero request failures",
        "tensor correctness",
        "balanced load and unload lifecycle",
    ],
    "not_enforced_on_pull_requests": [
        "throughput",
        "p95 latency",
        "p99 latency",
        "startup latency",
        "model memory",
        "process RSS",
    ],
    "failures": failures,
}
output_path.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
if failures:
    raise SystemExit("; ".join(failures))
PY
  certification_status=$smoke_validation_status

  # One pack, two placements: inside the engine, then in a process of its own.
  placement_status=0
  PYTHONDONTWRITEBYTECODE=1 "$python_bin" "$repo_root/.github/scripts/smoke-pack-placement.py" \
    --config "$config_path" \
    --output-dir "$evidence_dir" || placement_status=$?
  rm -f "$evidence_dir/kapsl.sock"
  if [ "$certification_status" = 0 ]; then
    certification_status=$placement_status
  fi
fi

"$python_bin" - \
  "$evidence_dir/certification-inputs.json" \
  "$engine_ref" \
  "$KAPSL_ORT_INTEGRATIONS_REF" \
  "$KAPSL_ORT_PARITY_HARNESS_PATH" \
  "$KAPSL_ORT_PARITY_HARNESS_SHA256" \
  "$KAPSL_ORT_PARITY_MODEL_REF" \
  "$KAPSL_ORT_PARITY_MODEL_PATH" \
  "$KAPSL_ORT_PARITY_MODEL_SHA256" \
  "$model_package_sha256" \
  "$(sha256_of "$archive_path")" <<'PY'
import json
import pathlib
import sys

(
    output,
    engine_commit,
    integrations_commit,
    conformance_path,
    conformance_sha256,
    model_source_commit,
    model_source_path,
    model_source_sha256,
    model_package_sha256,
    adapter_archive_sha256,
) = sys.argv[1:]
payload = {
    "schema_version": 1,
    "engine_commit": engine_commit,
    "integrations_commit": integrations_commit,
    "conformance_harness": {
        "repository": "kapsl-runtime/kapsl-integrations",
        "commit": integrations_commit,
        "path": conformance_path,
        "sha256": conformance_sha256,
    },
    "model_source": {
        "commit": model_source_commit,
        "path": model_source_path,
        "sha256": model_source_sha256,
    },
    "model_package_sha256": model_package_sha256,
    "adapter_archive_sha256": adapter_archive_sha256,
}
pathlib.Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "ORT CPU host $conformance_mode evidence: $evidence_dir"
exit "$certification_status"
