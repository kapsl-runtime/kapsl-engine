#!/usr/bin/env bash
# Backend neutrality check.
#
# Kapsl names no backend: a pack for a backend the engine has never heard of
# plugs in through the backend contract. This script proves it with the two
# fake packs of the contract's conformance kit (kapsl-integrations,
# contract/fakes): `fake-native`, a library that exports `kapsl_backend_v1`,
# and `fake-managed`, a program that speaks `kapsl-managed-v1`. Their model is
# a small JSON file that echoes its input, so the check needs no GPU.
#
# The script builds the default engine and the two packs, signs the packs
# into a test index with a throwaway key, and then uses only the engine
# binary: it packages one model per pack, plans both, puts them in an offline
# bundle, installs the bundle's packs, serves both models from a fresh
# process with no network, runs inference on each, and unloads them. The
# packs are named only by the IDs their manifests declare, in the package
# (`kapsl build --serving-backend`) and in a load request.
set -Eeuo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
: "${KAPSL_NEUTRALITY_INTEGRATIONS_DIR:?KAPSL_NEUTRALITY_INTEGRATIONS_DIR is required}"

host_os="${RUNNER_OS:-$(uname -s)}"
host_arch="${RUNNER_ARCH:-$(uname -m)}"
case "$host_os-$host_arch" in
  Linux-X64 | Linux-x86_64) platform=linux-x86_64 ;;
  Linux-ARM64 | Linux-aarch64) platform=linux-aarch64 ;;
  macOS-ARM64 | Darwin-arm64) platform=macos-aarch64 ;;
  Windows-X64 | MINGW64_NT*-x86_64 | MSYS_NT*-x86_64) platform=windows-x86_64 ;;
  *)
    echo "The backend neutrality check runs on linux-x86_64, linux-aarch64, macos-aarch64 or windows-x86_64, not $host_os $host_arch." >&2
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

repo_root="$(native_path "$(cd "$(dirname "$0")/../.." && pwd)")"
script_dir="$repo_root/.github/scripts"
helper="$script_dir/backend_neutrality.py"
integrations_dir="$(native_path "$(cd "$KAPSL_NEUTRALITY_INTEGRATIONS_DIR" && pwd)")"
fakes_dir="$integrations_dir/contract/fakes"
fakes_target="$(native_path "${KAPSL_NEUTRALITY_FAKES_TARGET_DIR:-$integrations_dir/target}")"
evidence_dir="${KAPSL_NEUTRALITY_EVIDENCE_DIR:-$repo_root/dist/backend-neutrality}"
engine_binary="${KAPSL_NEUTRALITY_ENGINE_BINARY:-}"
port="${KAPSL_NEUTRALITY_PORT:-19117}"
load_timeout="${KAPSL_NEUTRALITY_LOAD_TIMEOUT_SECONDS:-120}"
executable_suffix=""
if [ "$platform" = windows-x86_64 ]; then
  executable_suffix=.exe
fi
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

for command_name in cargo openssl "$python_bin"; do
  command -v "$command_name" >/dev/null 2>&1 \
    || die "$command_name is required for the backend neutrality check"
done
for required in "$helper" "$fakes_dir/package_fakes.py" "$fakes_dir/fake-model.json"; do
  [ -s "$required" ] || die "backend neutrality input is missing or empty: $required"
done
[ ! -e "$evidence_dir" ] || die "refusing to reuse evidence directory: $evidence_dir"
for value in "$port" "$load_timeout"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "expected a positive integer, got: $value"
done

if [ -z "$engine_binary" ]; then
  # The default feature set is what the portable installers ship.
  KAPSL_VERSION="$KAPSL_VERSION" cargo build \
    --manifest-path "$repo_root/kapsl-runtime/Cargo.toml" \
    --package kapsl \
    --release \
    --locked
  engine_binary="$repo_root/kapsl-runtime/target/release/kapsl$executable_suffix"
fi
[ -x "$engine_binary" ] || die "the engine binary is missing: $engine_binary"
engine_binary="$(native_path "$(cd "$(dirname "$engine_binary")" && pwd)/$(basename "$engine_binary")")"
mkdir -p "$evidence_dir"
evidence_dir="$(native_path "$(cd "$evidence_dir" && pwd)")"

# The engine was built without the packs: nothing in it names them.
"$python_bin" "$helper" unnamed "$engine_binary" fake-native fake-managed kapsl-fake fake-echo

# The packs come from the contract's own source, built with its toolchain.
(
  cd "$integrations_dir"
  cargo build --locked \
    --target-dir "$fakes_target" \
    --package kapsl-fake-native-pack \
    --package kapsl-fake-managed-pack
)

# A throwaway key signs the test index. Git Bash on Windows rewrites an
# argument or environment value that starts with /, or with plus signs and
# then /, as a Windows path, so the public key never does.
key_file="$work_root/test-key.pem"
public_key=/
while [[ "$public_key" =~ ^\+*/ ]]; do
  openssl genpkey -algorithm ED25519 -out "$key_file"
  public_key="$(openssl pkey -in "$key_file" -pubout -outform DER | tail -c 32 | base64 | tr -d '\n')"
done

# The packs' own packager lays out and archives them; the engine's release
# tool writes their signed index, as it does for every published pack.
packaged="$work_root/fakes"
"$python_bin" "$fakes_dir/package_fakes.py" \
  --target-dir "$fakes_target/debug" \
  --out "$packaged" \
  --kapsl-version "$KAPSL_VERSION" \
  --signing-key "$key_file" \
  --public-key "$public_key" >/dev/null
packs_dir="$packaged/packs"
for backend in fake-native fake-managed; do
  archives=("$packs_dir/kapsl-backend-$backend-cpu-"*"-$platform.tar.gz")
  [ "${#archives[@]}" -eq 1 ] && [ -s "${archives[0]}" ] \
    || die "expected one packaged $backend archive for $platform"
  cp "$packaged/$backend/manifest.json" "${archives[0]}.manifest.json"
done
index_path="$packs_dir/backend-index.json"
"$python_bin" "$script_dir/generate-backend-index.py" \
  --version "$KAPSL_VERSION" \
  --artifacts-dir "$packs_dir" \
  --output "$index_path" \
  --signing-key "$key_file" \
  --expected-public-key "$public_key"
rm -f "$key_file"

# One model package per pack. The package names its backend, because both
# packs serve this format and neither outranks the other.
# No stdin: `kapsl build` asks for missing metadata when stdin is a terminal.
packages=()
for backend in fake-native fake-managed; do
  # A directory of its own: `kapsl build` leaves the metadata it used there.
  model_input_dir="$work_root/model-input-$backend"
  mkdir -p "$model_input_dir"
  cp "$fakes_dir/fake-model.json" "$model_input_dir/fake-model.json"
  package="$work_root/neutrality-$backend.aimod"
  "$engine_binary" build "$model_input_dir/fake-model.json" \
    --output "$package" \
    --project-name "neutrality-$backend" \
    --format kapsl-fake \
    --model-type fake-echo \
    --task generate \
    --version 1.0.0 \
    --serving-backend "$backend" </dev/null
  packages+=("$package")

  # The plan is the pack the signed index chooses, not yet installed.
  KAPSL_BACKEND_CACHE_DIR="$work_root/plan-backends" \
  KAPSL_BACKEND_INDEX_PATH="$index_path" \
  KAPSL_BACKEND_PUBLIC_KEYS="$public_key" \
    "$engine_binary" backend-plan "$package" --cuda false \
      >"$evidence_dir/plan-$backend.json"
  "$python_bin" "$helper" plan "$evidence_dir/plan-$backend.json" "$backend"
done

# A load request names a pack the same way, and replaces the package's choice.
KAPSL_BACKEND_CACHE_DIR="$work_root/plan-backends" \
KAPSL_BACKEND_INDEX_PATH="$index_path" \
KAPSL_BACKEND_PUBLIC_KEYS="$public_key" \
  "$engine_binary" backend-plan "${packages[0]}" --cuda false \
    --serving-backend fake-managed \
    >"$evidence_dir/plan-load-request.json"
"$python_bin" "$helper" plan "$evidence_dir/plan-load-request.json" fake-managed \
  --source load_request

bundle_path="$work_root/neutrality.kapsl-bundle"
KAPSL_BACKEND_CACHE_DIR="$work_root/bundle-builder-backends" \
KAPSL_BACKEND_INDEX_PATH="$index_path" \
KAPSL_BACKEND_PUBLIC_KEYS="$public_key" \
  "$engine_binary" bundle "${packages[@]}" \
    --output "$bundle_path" \
    --target "$platform-cpu" \
    --backend-artifacts-dir "$packs_dir"

# `backend ensure` installs the bundle's packs and caches its signed index, so
# the run below finds everything it needs without a network.
backend_cache="$work_root/backends"
KAPSL_BACKEND_CACHE_DIR="$backend_cache" \
KAPSL_BUNDLE_CACHE_DIR="$work_root/ensure-bundles" \
KAPSL_BACKEND_PUBLIC_KEYS="$public_key" \
  "$engine_binary" backend ensure "$bundle_path" --offline \
    >"$evidence_dir/backend-ensure.log" 2>&1 \
  || { cat "$evidence_dir/backend-ensure.log" >&2; die "the offline bundle did not install its backend packs"; }
KAPSL_BACKEND_CACHE_DIR="$backend_cache" \
KAPSL_BACKEND_PUBLIC_KEYS="$public_key" \
  "$engine_binary" backend list --json >"$evidence_dir/backend-list.json"
"$python_bin" "$helper" installed "$evidence_dir/backend-list.json" fake-native fake-managed

log_file="$evidence_dir/runtime.log"
socket="$work_root/neutrality.sock"
if [ "$platform" = windows-x86_64 ]; then
  # Kapsl's native transport is a named pipe on Windows.
  socket='\\.\pipe\kapsl-backend-neutrality'
fi
mkdir -p "$work_root/state" "$work_root/model-cache"
env \
  "KAPSL_BACKEND_CACHE_DIR=$backend_cache" \
  "KAPSL_BUNDLE_CACHE_DIR=$work_root/bundles" \
  "KAPSL_BACKEND_PUBLIC_KEYS=$public_key" \
  "KAPSL_MODEL_CACHE_DIR=$work_root/model-cache" \
  "KAPSL_API_TOKEN_READER=" \
  "KAPSL_API_TOKEN_WRITER=" \
  "KAPSL_API_TOKEN_ADMIN=" \
  "RUST_LOG=info" \
  "$engine_binary" run "$bundle_path" \
    --offline \
    --transport socket \
    --socket "$socket" \
    --metrics-port "$port" \
    --http-bind 127.0.0.1 \
    --state-dir "$work_root/state" \
    >"$log_file" 2>&1 &
runtime_pid="$!"

base_url="http://127.0.0.1:$port"
# Each model with the pack the engine must list it on.
models=(--model neutrality-fake-native=fake-native --model neutrality-fake-managed=fake-managed)
deadline=$((SECONDS + load_timeout))
until "$python_bin" "$helper" ready --base-url "$base_url" "${models[@]}"; do
  if ! kill -0 "$runtime_pid" 2>/dev/null; then
    tail -n 200 "$log_file" >&2 || true
    die "the runtime exited before its models became ready"
  fi
  if (( SECONDS >= deadline )); then
    tail -n 200 "$log_file" >&2 || true
    die "the models of the fake packs did not become ready within ${load_timeout}s"
  fi
  sleep 1
done

# Infer on both models and unload them. The managed pack's adapter process
# runs while its model is loaded and is gone once the model is unloaded.
# Then a load request alone names the managed pack, for the package that
# names the native one, and gives the pack its settings.
if ! "$python_bin" "$helper" serve \
  --base-url "$base_url" \
  "${models[@]}" \
  --adapter-process "kapsl-fake-managed-pack$executable_suffix" \
  --request-package "${packages[0]}" \
  --request-backend fake-managed \
  --output "$evidence_dir/results.json"; then
  tail -n 200 "$log_file" >&2 || true
  die "the engine did not serve and unload the models of the fake packs"
fi
stop_runtime

! grep -Fq 'Downloading Kapsl backend' "$log_file" \
  || die "the offline run tried to download a backend"
echo "backend neutrality check passed: $evidence_dir"
