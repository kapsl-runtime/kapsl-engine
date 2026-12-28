#!/usr/bin/env bash
# Qualify the exact signed managed-SGLang pack of a release candidate on a GPU.
#
# The candidate runtime serves one SGLang package from an offline bundle, so it
# installs the signed sglang/cu130 pack from the candidate's own artifacts and
# from nowhere else. Against that one server:
#   1. SGLang runs from the pack Kapsl installed, at the pinned versions.
#   2. Eight greedy outputs through Kapsl equal those of plain SGLang started
#      from the same installed environment with the pool and context sizes
#      Kapsl generated.
#   3. Requests at concurrency 1, 8 and 16 all succeed.
#   4. A burst that needs more KV than the pool holds completes.
#   5. No KV capacity lease is held afterwards, and SGLang never restarted.
#   6. Stopping the runtime gives the device memory back.
#
# Required environment:
#   KAPSL_SGLANG_QUAL_BINARY         candidate kapsl binary
#   KAPSL_SGLANG_QUAL_ARTIFACTS_DIR  candidate artifacts: backend-index.json and
#                                    its .sig next to the SGLang pack archive
#   KAPSL_SGLANG_QUAL_MODEL_DIR      SafeTensors causal-LM directory with
#                                    model.safetensors, config.json, tokenizer
#   KAPSL_SGLANG_QUAL_OUTPUT_DIR     evidence directory (created)
#   KAPSL_SGLANG_QUAL_WORK_DIR       scratch directory; absent or empty
# Optional:
#   KAPSL_SGLANG_QUAL_PORT                 Kapsl HTTP port (19097)
#   KAPSL_SGLANG_QUAL_BASELINE_PORT        plain SGLang port (19098)
#   KAPSL_SGLANG_QUAL_LOAD_TIMEOUT_SECONDS pack install plus startup (1800)
#   KAPSL_SGLANG_QUAL_TARGET               bundle target (linux-x86_64-cuda)
#   KAPSL_SGLANG_QUAL_PROFILE              pack profile (cu130)
#   KAPSL_SGLANG_QUAL_SGLANG_VERSION       pinned SGLang (0.5.23)
#   KAPSL_SGLANG_QUAL_ADAPTER_VERSION      pinned adapter (0.3.0)
set -Eeuo pipefail

die() {
  echo "managed-SGLang qualification: $*" >&2
  exit 1
}

for name in KAPSL_SGLANG_QUAL_BINARY KAPSL_SGLANG_QUAL_ARTIFACTS_DIR \
  KAPSL_SGLANG_QUAL_MODEL_DIR KAPSL_SGLANG_QUAL_OUTPUT_DIR KAPSL_SGLANG_QUAL_WORK_DIR; do
  [[ -n "${!name:-}" ]] || die "$name is required"
done

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
probe="$script_dir/managed_sglang_gpu_conformance.py"
binary="$KAPSL_SGLANG_QUAL_BINARY"
artifacts="$KAPSL_SGLANG_QUAL_ARTIFACTS_DIR"
model_dir="$KAPSL_SGLANG_QUAL_MODEL_DIR"
out="$KAPSL_SGLANG_QUAL_OUTPUT_DIR"
work="$KAPSL_SGLANG_QUAL_WORK_DIR"
port="${KAPSL_SGLANG_QUAL_PORT:-19097}"
baseline_port="${KAPSL_SGLANG_QUAL_BASELINE_PORT:-19098}"
load_timeout="${KAPSL_SGLANG_QUAL_LOAD_TIMEOUT_SECONDS:-1800}"
target="${KAPSL_SGLANG_QUAL_TARGET:-linux-x86_64-cuda}"
profile="${KAPSL_SGLANG_QUAL_PROFILE:-cu130}"
expected_sglang="${KAPSL_SGLANG_QUAL_SGLANG_VERSION:-0.5.23}"
expected_adapter="${KAPSL_SGLANG_QUAL_ADAPTER_VERSION:-0.3.0}"
model_name="sglang-qualification"
api="http://127.0.0.1:$port"
baseline_api="http://127.0.0.1:$baseline_port"

[[ -x "$binary" ]] || die "candidate binary is not executable: $binary"
[[ -s "$artifacts/backend-index.json" && -s "$artifacts/backend-index.json.sig" ]] \
  || die "$artifacts has no signed backend index"
[[ -s "$model_dir/model.safetensors" && -s "$model_dir/config.json" ]] \
  || die "$model_dir is not a SafeTensors model directory"
if [[ -e "$work" && -n "$(ls -A "$work")" ]]; then
  die "work directory is not empty: $work"
fi
mkdir -p "$out" "$work/state" "$work/backend-cache" "$work/bundle-cache" "$work/bundle-build-cache"

# The pack under test must be the only SGLang Kapsl can find. An operator
# environment or bundle variable would make it run something else.
unset KAPSL_SGLANG_PYTHON KAPSL_SGLANG_BUNDLE
# Serializing every kernel launch makes SGLang's CUDA-graph capture several
# times slower and is not what users run. The vLLM gates set it job-wide.
unset CUDA_LAUNCH_BLOCKING

runtime_pgid=""
baseline_pgid=""

# Device memory in use, summed over the GPUs this job may use.
gpu_used_mib() {
  local ids=() id total=0
  [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && IFS=, read -ra ids <<<"$CUDA_VISIBLE_DEVICES"
  if (( ${#ids[@]} == 0 )); then
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{ total += $1 } END { print total + 0 }'
    return
  fi
  for id in "${ids[@]}"; do
    total=$(( total + $(nvidia-smi --id="$id" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ') ))
  done
  echo "$total"
}

stop_group() {
  local pgid="$1" label="$2"
  [[ -n "$pgid" ]] || return 0
  kill -0 -- "-$pgid" 2>/dev/null || return 0
  kill -TERM -- "-$pgid" 2>/dev/null || true
  for _ in $(seq 1 60); do
    kill -0 -- "-$pgid" 2>/dev/null || return 0
    sleep 1
  done
  echo "$label did not stop within 60 s; killing its process group" >&2
  kill -KILL -- "-$pgid" 2>/dev/null || true
  sleep 2
}

cleanup() {
  stop_group "$runtime_pgid" "Kapsl runtime"
  stop_group "$baseline_pgid" "plain SGLang"
}
trap cleanup EXIT
# A cancelled step is signalled; turn that into an exit so the cleanup runs.
trap 'exit 143' TERM
trap 'exit 130' INT

wait_for_gpu_release() {
  local ceiling="$1" used=""
  for _ in $(seq 1 90); do
    used="$(gpu_used_mib)"
    (( used <= ceiling )) && { echo "$used"; return 0; }
    sleep 2
  done
  echo "$used"
  return 1
}

"$binary" --version | tee "$out/candidate-version.txt"

# 0. The candidate index names exactly one SGLang pack that runs as a process
#    for its runtime (the pack that runs it in its container image is not what
#    this check serves), and the archive beside it is the one the index signed.
#    The release version comes from the index: `--version` prints the crate
#    version, which a beta's release version extends, and the runtime itself
#    refuses an index built for another release (the bundle step below would
#    fail).
python3 - "$artifacts" "$profile" "$out/candidate-sglang-pack.json" <<'PY'
import hashlib
import json
import pathlib
import sys

artifacts, profile, output = sys.argv[1:]
index = json.loads(pathlib.Path(artifacts, "backend-index.json").read_text(encoding="utf-8"))
version = index.get("runtime_version")
if not isinstance(version, str) or not version:
    raise SystemExit("backend index names no runtime version")
packs = [
    pack for pack in index.get("packs", [])
    if pack.get("backend") == "sglang" and pack.get("container") is None
]
if [pack.get("profile") for pack in packs] != [profile]:
    raise SystemExit(
        f"expected one sglang/{profile} pack that runs as a process, found {[p.get('profile') for p in packs]!r}"
    )
pack = packs[0]
if pack.get("compatible_kapsl") != f"={version}":
    raise SystemExit(f"SGLang pack targets {pack.get('compatible_kapsl')!r}, not ={version}")
if pack.get("execution_mode") != "managed" or pack.get("adapter_abi") != "kapsl-managed-v1":
    raise SystemExit("SGLang pack is not a backend contract v1 managed pack")
archive = pathlib.Path(artifacts, pack["artifact"].rsplit("/", 1)[-1])
digest = hashlib.sha256()
with archive.open("rb") as handle:
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
if digest.hexdigest() != pack.get("sha256"):
    raise SystemExit(f"{archive.name} does not match the sha256 the index signed")
report = {key: pack.get(key) for key in ("backend", "profile", "pack_version", "compatible_kapsl", "sha256", "download_bytes")}
report["archive"] = archive.name
report["runtime_version"] = version
pathlib.Path(output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("candidate pack:", json.dumps(report, sort_keys=True))
PY
runtime_version="$(jq -er .runtime_version "$out/candidate-sglang-pack.json")"

# 1. One SGLang package and an offline bundle carrying the signed pack.
package="$work/$model_name.aimod"
"$binary" build "$model_dir" \
  --model model.safetensors \
  --output "$package" \
  --project-name "$model_name" \
  --format safetensors \
  --model-type causal-lm \
  --task generate \
  --serving-backend sglang \
  --metadata-json '{"serving":{"kv":{"live_resize":false},"sglang":{"max_total_tokens":16384,"context_length":4096,"startup_timeout_seconds":1200}}}' \
  >"$out/package-build.log" 2>&1 || { tail -n 40 "$out/package-build.log" >&2; die "package build failed"; }
bundle="$work/$model_name.kapsl-bundle"
KAPSL_LAZY_BACKENDS=1 \
KAPSL_BACKEND_INDEX_PATH="$artifacts/backend-index.json" \
KAPSL_BACKEND_CACHE_DIR="$work/bundle-build-cache" \
  "$binary" bundle "$package" \
    --target "$target" \
    --backend-artifacts-dir "$artifacts" \
    --output "$bundle" \
  >"$out/bundle-build.log" 2>&1 || { tail -n 40 "$out/bundle-build.log" >&2; die "offline bundle build failed"; }
tar -xOzf "$bundle" bundle-manifest.json >"$out/bundle-manifest.json"
jq -e --arg version "$runtime_version" --arg profile "$profile" '
  .schema_version == 1 and
  .runtime_version == $version and
  .target.accelerator == "cuda" and
  (.models | length) == 1 and
  ([.backends[] | "\(.backend)/\(.profile)"] == ["sglang/" + $profile])
' "$out/bundle-manifest.json" >/dev/null || die "offline bundle does not carry exactly the sglang/$profile pack"
rm -rf "$work/bundle-build-cache"

# 2. Serve it. The runtime installs the pack from the bundle, offline.
idle_before_mib="$(gpu_used_mib)"
echo "device memory before start: ${idle_before_mib} MiB" | tee "$out/gpu-memory.txt"
started="$(date +%s)"
env \
  KAPSL_LAZY_BACKENDS=1 \
  KAPSL_BUNDLE_CACHE_DIR="$work/bundle-cache" \
  KAPSL_BACKEND_CACHE_DIR="$work/backend-cache" \
  KAPSL_ALLOW_INSECURE_HTTP=1 \
  RUST_LOG="${RUST_LOG:-info}" \
  setsid "$binary" run "$bundle" --offline \
    --transport socket \
    --socket "$work/kapsl.sock" \
    --metrics-port "$port" \
    --http-bind 127.0.0.1 \
    --state-dir "$work/state" \
  >"$out/runtime.log" 2>&1 </dev/null &
runtime_pgid="$!"

healthy=0
deadline=$(( started + load_timeout ))
while (( $(date +%s) < deadline )); do
  if curl -fsS --max-time 5 "$api/api/health" 2>/dev/null | grep -q '"healthy_models":1'; then
    healthy=1
    break
  fi
  kill -0 "$runtime_pgid" 2>/dev/null || break
  sleep 5
done
if (( healthy != 1 )); then
  tail -n 80 "$out/runtime.log" >&2 || true
  die "SGLang did not become routable within ${load_timeout} s"
fi
echo "routable after $(( $(date +%s) - started )) s at $(gpu_used_mib) MiB" | tee -a "$out/gpu-memory.txt"

# 3. It runs the pack Kapsl installed, with the pinned versions.
python3 "$probe" launch-args --out "$out/sglang-launch.json"
sglang_python="$(jq -er .python "$out/sglang-launch.json")"
pool_tokens="$(jq -er .max_total_tokens "$out/sglang-launch.json")"
context_length="$(jq -r '.context_length // empty' "$out/sglang-launch.json")"
# BackendManager installs a pack at <cache>/<runtime version>/<backend>/<profile>.
installed_python="$work/backend-cache/$runtime_version/sglang/$profile/bin/python"
[[ "$sglang_python" == "$installed_python" ]] \
  || die "SGLang runs from $sglang_python, not from the pack this runtime installed at $installed_python"
"$sglang_python" -c 'import importlib.metadata as md, kapsl_sglang_adapter as adapter; print(md.version("sglang"), adapter.ADAPTER_VERSION)' \
  >"$out/pack-versions.txt"
read -r actual_sglang actual_adapter <"$out/pack-versions.txt"
[[ "$actual_sglang" == "$expected_sglang" && "$actual_adapter" == "$expected_adapter" ]] \
  || die "pack runs SGLang $actual_sglang with adapter $actual_adapter, expected $expected_sglang and $expected_adapter"

# 4. Greedy outputs first, while SGLang's prefix cache is still cold.
python3 "$probe" outputs --base "$api" --model "$model_name" --out "$out/outputs-kapsl.json"

# 5. Load, then a burst that needs more KV than the pool holds.
for concurrency in 1 8 16; do
  python3 "$probe" load --base "$api" --model "$model_name" \
    --concurrency "$concurrency" --requests $(( concurrency * 4 )) \
    --words 400 --max-tokens 128 --out "$out/load-c$concurrency.json"
done
python3 "$probe" load --base "$api" --model "$model_name" \
  --concurrency 24 --requests 24 --words 300 --max-tokens 512 \
  --out "$out/load-oversubscribed.json"
burst_tokens="$(jq -er '(.prompt_tokens + .max_tokens) * .requests' "$out/load-oversubscribed.json")"
(( burst_tokens > pool_tokens )) \
  || die "the burst needed $burst_tokens KV tokens, which does not oversubscribe the $pool_tokens-token pool"

# 6. Nothing is left holding capacity, and SGLang never restarted.
python3 "$probe" leases --metrics-url "$api/metrics" --timeout 90 --out "$out/leases-after-load.json"
restarts="$(tr '\r' '\n' <"$out/runtime.log" | grep -c '\[managed-supervisor\] restarting SGLang' || true)"
[[ "$restarts" == "0" ]] || die "managed SGLang restarted $restarts times"

# 7. Stopping the runtime gives the device memory back.
stop_group "$runtime_pgid" "Kapsl runtime"
runtime_pgid=""
python3 "$probe" no-launcher
released_mib="$(wait_for_gpu_release $(( idle_before_mib + 512 )))" \
  || die "device memory stayed at ${released_mib} MiB after stop (started at ${idle_before_mib} MiB)"
echo "after runtime stop: ${released_mib} MiB" | tee -a "$out/gpu-memory.txt"

# 8. Plain SGLang from the same installed environment, with Kapsl's pool and
#    context sizes. SGLANG_PLUGINS names no installed plugin, so SGLang skips
#    the Kapsl adapter, which would otherwise refuse to serve ungoverned.
baseline_args=(--model-path "$model_dir" --served-model-name "$model_name"
  --host 127.0.0.1 --port "$baseline_port" --max-total-tokens "$pool_tokens")
[[ -n "$context_length" ]] && baseline_args+=(--context-length "$context_length")
env \
  SGLANG_PLUGINS=kapsl-qualification-baseline \
  SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false \
  PATH="$(dirname "$sglang_python"):$PATH" \
  setsid "$sglang_python" -m sglang.launch_server "${baseline_args[@]}" \
  >"$out/baseline-sglang.log" 2>&1 </dev/null &
baseline_pgid="$!"
baseline_ready=0
for _ in $(seq 1 450); do
  if curl -fsS -o /dev/null --max-time 5 "$baseline_api/health" 2>/dev/null; then
    baseline_ready=1
    break
  fi
  kill -0 "$baseline_pgid" 2>/dev/null || break
  sleep 2
done
if (( baseline_ready != 1 )); then
  tail -n 60 "$out/baseline-sglang.log" >&2 || true
  die "plain SGLang did not start"
fi
python3 "$probe" outputs --base "$baseline_api" --model "$model_name" --flush-cache \
  --out "$out/outputs-baseline.json"
stop_group "$baseline_pgid" "plain SGLang"
baseline_pgid=""
python3 "$probe" compare --kapsl "$out/outputs-kapsl.json" \
  --baseline "$out/outputs-baseline.json" --out "$out/outputs-compare.json"

jq -n \
  --arg version "$runtime_version" \
  --arg python "$sglang_python" \
  --arg sglang "$actual_sglang" \
  --arg adapter "$actual_adapter" \
  --argjson pool_tokens "$pool_tokens" \
  --argjson burst_tokens "$burst_tokens" \
  --argjson idle_before "$idle_before_mib" \
  --argjson released "$released_mib" \
  --slurpfile pack "$out/candidate-sglang-pack.json" \
  --slurpfile compare "$out/outputs-compare.json" \
  '{schema_version: 1, passed: true, runtime_version: $version, pack: $pack[0],
    sglang_python: $python, sglang_version: $sglang, adapter_version: $adapter,
    pool_tokens: $pool_tokens, oversubscribed_burst_kv_tokens: $burst_tokens,
    greedy_identical: $compare[0].identical, greedy_prompts: $compare[0].prompts,
    restarts: 0, gpu_mib: {before_start: $idle_before, after_stop: $released}}' \
  >"$out/qualification.json"
echo "managed-SGLang pack qualified:"
cat "$out/qualification.json"
