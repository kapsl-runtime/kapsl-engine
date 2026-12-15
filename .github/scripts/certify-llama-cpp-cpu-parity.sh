#!/usr/bin/env bash
# Signed llama-cpp/cpu pack correctness smoke.
#
# Kapsl serves GGUF models only through signed llama.cpp packs. This script
# builds the default engine once, installs the locally packaged and test-signed
# pack from an offline bundle, and serves the same model twice, each from a
# fresh process with no network: once as a model package with installed packs
# only (KAPSL_LAZY_BACKENDS=0), once as the offline bundle. Both runs must
# activate the pack, and their greedy chat completions must match exactly, so
# the check covers both activation paths and the pack boundary's determinism.
set -Eeuo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
: "${KAPSL_LLAMA_PARITY_MODEL:?KAPSL_LLAMA_PARITY_MODEL is required}"
: "${KAPSL_LLAMA_PARITY_MODEL_SHA256:?KAPSL_LLAMA_PARITY_MODEL_SHA256 is required}"
: "${KAPSL_LLAMA_PARITY_PUBLIC_KEY:?KAPSL_LLAMA_PARITY_PUBLIC_KEY is required}"

# The smoke runs on every platform with a llama.cpp CPU pack (Windows under
# Git Bash).
host_os="${RUNNER_OS:-$(uname -s)}"
host_arch="${RUNNER_ARCH:-$(uname -m)}"
case "$host_os-$host_arch" in
  Linux-X64 | Linux-x86_64) platform=linux-x86_64 ;;
  Linux-ARM64 | Linux-aarch64) platform=linux-aarch64 ;;
  macOS-ARM64 | Darwin-arm64) platform=macos-aarch64 ;;
  Windows-X64 | MINGW64_NT*-x86_64 | MSYS_NT*-x86_64) platform=windows-x86_64 ;;
  *)
    echo "llama.cpp CPU parity runs on linux-x86_64, linux-aarch64, macos-aarch64 or windows-x86_64, not $host_os $host_arch." >&2
    exit 1
    ;;
esac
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
script_dir="$repo_root/.github/scripts"
parity_helper="$script_dir/llama_cpp_cpu_parity.py"
artifacts_dir="$(native_path "${KAPSL_LLAMA_PARITY_ARTIFACTS_DIR:-$repo_root/dist}")"
evidence_dir="$(native_path "${KAPSL_LLAMA_PARITY_EVIDENCE_DIR:-$artifacts_dir/llama-cpp-cpu-smoke}")"
index_path="$artifacts_dir/backend-index.json"
archive_path="$artifacts_dir/kapsl-backend-llama-cpp-cpu-${KAPSL_VERSION}-${platform}.tar.gz"
parity_model="$(native_path "$KAPSL_LLAMA_PARITY_MODEL")"
engine_binary="$repo_root/kapsl-runtime/target/release/kapsl"
if [ "$platform" = windows-x86_64 ]; then
  engine_binary="$engine_binary.exe"
fi
max_tokens="${KAPSL_LLAMA_PARITY_MAX_TOKENS:-32}"
load_timeout="${KAPSL_LLAMA_PARITY_LOAD_TIMEOUT_SECONDS:-300}"
reference_port="${KAPSL_LLAMA_PARITY_REFERENCE_PORT:-19115}"
candidate_port="${KAPSL_LLAMA_PARITY_CANDIDATE_PORT:-19116}"
runtime_pid=""
work_root="$(native_path "$(mktemp -d)")"

stop_runtime() {
  if [[ -n "$runtime_pid" ]] && kill -0 "$runtime_pid" 2>/dev/null; then
    if [ "$platform" = windows-x86_64 ]; then
      # Git Bash signals reach only its own stub; end the native process.
      winpid="$(cat "/proc/$runtime_pid/winpid" 2>/dev/null || true)"
      if [ -n "$winpid" ]; then
        taskkill //F //T //PID "$winpid" >/dev/null 2>&1 || true
      fi
    fi
    kill "$runtime_pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$runtime_pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$runtime_pid" 2>/dev/null || true
    wait "$runtime_pid" 2>/dev/null || true
  fi
  runtime_pid=""
}
cleanup() {
  stop_runtime
  rm -rf "$work_root"
}
trap cleanup EXIT INT TERM

die() {
  echo "FAIL: $*" >&2
  exit 1
}

for command_name in cargo curl "$python_bin"; do
  command -v "$command_name" >/dev/null 2>&1 \
    || die "$command_name is required for llama.cpp CPU parity"
done
for required in "$index_path" "${index_path}.sig" "$archive_path" "$parity_model" "$parity_helper"; do
  [ -s "$required" ] || die "llama.cpp CPU parity input is missing or empty: $required"
done
[ ! -e "$evidence_dir" ] || die "refusing to reuse evidence directory: $evidence_dir"
for value in "$max_tokens" "$load_timeout" "$reference_port" "$candidate_port"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "expected a positive integer, got: $value"
done

actual_model_sha256="$(sha256_of "$parity_model")"
[ "$actual_model_sha256" = "$KAPSL_LLAMA_PARITY_MODEL_SHA256" ] \
  || die "parity model digest is $actual_model_sha256, expected $KAPSL_LLAMA_PARITY_MODEL_SHA256"

# The default feature set is what the portable installers ship.
KAPSL_VERSION="$KAPSL_VERSION" cargo build \
  --manifest-path "$repo_root/kapsl-runtime/Cargo.toml" \
  --package kapsl \
  --release \
  --locked

mkdir -p "$evidence_dir"
model_input_dir="$work_root/model-input"
mkdir -p "$model_input_dir"
# Hosted runners have limited disk; link the verified model when possible.
ln "$parity_model" "$model_input_dir/model.gguf" 2>/dev/null \
  || cp "$parity_model" "$model_input_dir/model.gguf"
model_package="$work_root/llama-cpu-parity.aimod"
# No stdin: `kapsl build` asks for missing metadata when stdin is a terminal.
"$engine_binary" build "$model_input_dir/model.gguf" \
  --output "$model_package" \
  --project-name llama-cpu-parity \
  --format gguf \
  --model-type causal-lm \
  --task generate \
  --version 1.0.0 </dev/null

bundle_path="$work_root/llama-cpu-parity.kapsl-bundle"
KAPSL_BACKEND_CACHE_DIR="$work_root/bundle-builder-backends" \
KAPSL_BACKEND_INDEX_PATH="$index_path" \
KAPSL_BACKEND_PUBLIC_KEYS="$KAPSL_LLAMA_PARITY_PUBLIC_KEY" \
  "$engine_binary" bundle "$model_package" \
    --output "$bundle_path" \
    --target "$platform-cpu" \
    --backend-artifacts-dir "$artifacts_dir"

# `backend ensure` installs the bundle's pack and caches its signed index, so
# both runs below find everything they need without a network.
backend_cache="$work_root/backends"
KAPSL_BACKEND_CACHE_DIR="$backend_cache" \
KAPSL_BUNDLE_CACHE_DIR="$work_root/ensure-bundles" \
KAPSL_BACKEND_PUBLIC_KEYS="$KAPSL_LLAMA_PARITY_PUBLIC_KEY" \
  "$engine_binary" backend ensure "$bundle_path" --offline \
    >"$evidence_dir/backend-ensure.log" 2>&1 \
  || { cat "$evidence_dir/backend-ensure.log" >&2; die "offline bundle did not install its backend packs"; }
KAPSL_BACKEND_CACHE_DIR="$backend_cache" \
KAPSL_BACKEND_PUBLIC_KEYS="$KAPSL_LLAMA_PARITY_PUBLIC_KEY" \
  "$engine_binary" backend list --json >"$evidence_dir/backend-list.json"
"$python_bin" - "$evidence_dir/backend-list.json" <<'PY'
import json
import pathlib
import sys

entries = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
matches = [
    entry
    for entry in entries
    if entry["backend"] == "llama-cpp" and entry["profile"] == "cpu" and entry["valid"]
]
if len(matches) != 1:
    raise SystemExit("offline bundle did not install exactly one valid llama-cpp/cpu pack")
PY

wait_for_model() {
  local base_url="$1"
  local log_file="$2"
  local deadline=$((SECONDS + load_timeout))
  while (( SECONDS < deadline )); do
    if ! kill -0 "$runtime_pid" 2>/dev/null; then
      tail -n 200 "$log_file" >&2 || true
      die "runtime exited before its model became ready"
    fi
    if curl -fsS "$base_url/v1/models" 2>/dev/null | "$python_bin" -c '
import json, sys
body = json.load(sys.stdin)
entries = body.get("data") if isinstance(body, dict) else body
sys.exit(0 if entries else 1)
' 2>/dev/null; then
      return 0
    fi
    sleep 1
  done
  tail -n 200 "$log_file" >&2 || true
  die "runtime model did not become ready within ${load_timeout}s"
}

# run_case LABEL PORT MODEL_OR_BUNDLE [ENV=VALUE...]
run_case() {
  local label="$1"
  local port="$2"
  local input="$3"
  shift 3
  local log_file="$evidence_dir/$label-runtime.log"
  local socket="$work_root/$label.sock"
  if [ "$platform" = windows-x86_64 ]; then
    # Kapsl's native transport is a named pipe on Windows.
    socket='\\.\pipe\kapsl-llama-cpu-'"$label"
  fi
  mkdir -p "$work_root/state-$label" "$work_root/model-cache-$label"

  env \
    "KAPSL_BACKEND_CACHE_DIR=$backend_cache" \
    "KAPSL_BUNDLE_CACHE_DIR=$work_root/bundles-$label" \
    "KAPSL_BACKEND_PUBLIC_KEYS=$KAPSL_LLAMA_PARITY_PUBLIC_KEY" \
    "KAPSL_MODEL_CACHE_DIR=$work_root/model-cache-$label" \
    "KAPSL_API_TOKEN_READER=" \
    "KAPSL_API_TOKEN_WRITER=" \
    "KAPSL_API_TOKEN_ADMIN=" \
    "RUST_LOG=info" \
    "$@" \
    "$engine_binary" run "$input" \
      --offline \
      --transport socket \
      --socket "$socket" \
      --metrics-port "$port" \
      --http-bind 127.0.0.1 \
      --state-dir "$work_root/state-$label" \
      >"$log_file" 2>&1 &
  runtime_pid="$!"

  local base_url="http://127.0.0.1:$port"
  wait_for_model "$base_url" "$log_file"
  "$python_bin" "$parity_helper" run \
    --base-url "$base_url" \
    --label "$label" \
    --max-tokens "$max_tokens" \
    --output "$evidence_dir/$label-results.json"
  stop_runtime

  grep -Fq 'Activated signed llama.cpp backend pack llama-cpp/cpu' "$log_file" \
    || die "the $label run did not activate the signed llama-cpp/cpu pack"
  ! grep -Fq 'Downloading Kapsl backend' "$log_file" \
    || die "the offline $label run tried to download a backend"
}

run_case installed "$reference_port" "$model_package" "KAPSL_LAZY_BACKENDS=0"
run_case bundle "$candidate_port" "$bundle_path"

"$python_bin" "$parity_helper" compare \
  --reference "$evidence_dir/installed-results.json" \
  --candidate "$evidence_dir/bundle-results.json" \
  --output "$evidence_dir/comparison.json"
