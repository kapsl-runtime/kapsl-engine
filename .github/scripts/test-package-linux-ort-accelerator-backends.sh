#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
packager="$repo_root/.github/scripts/package-linux-ort-accelerator-backends.sh"
test_root="$(mktemp -d)"
cleanup() {
  rm -rf "$test_root"
}
trap cleanup EXIT INT TERM

integrations_dir="$test_root/integrations"
packaging="$integrations_dir/integrations/ort/packaging"
build_script="$packaging/build_accelerator_packs.sh"
mkdir -p "$packaging"

# The CUDA collector stand-in: what the pinned image yields, plus its record.
cat > "$packaging/collect_cuda_runtime.sh" <<'COLLECT'
#!/usr/bin/env bash
set -euo pipefail
[ "$#" -eq 2 ]
[ "${KAPSL_CUDA_IMAGE_CLEANUP:-}" = 1 ]
[ ! -e "$1" ] && [ ! -e "$2" ]
mkdir -p "$1"
for name in libcudart.so.12 libcublas.so.12 libcublasLt.so.12 libcudnn.so.9 libz.so.1; do
  printf 'fixture %s\n' "$name" > "$1/$name"
done
printf 'NVIDIA license\n' > "$1/NVIDIA-CONTAINER-LICENSE"
printf 'zlib license\n' > "$1/ZLIB-COPYRIGHT"
printf '{"schema_version": 1}\n' > "$2"
COLLECT
chmod +x "$packaging/collect_cuda_runtime.sh"

cat > "$packaging/fetch_tensorrt_runtime.py" <<'FETCH'
import argparse
import pathlib

parser = argparse.ArgumentParser()
parser.add_argument("--runtime-dir", type=pathlib.Path, required=True)
parser.add_argument("--license-dir", type=pathlib.Path, required=True)
parser.add_argument("--provenance", type=pathlib.Path, required=True)
args = parser.parse_args()
for path in (args.runtime_dir, args.license_dir, args.provenance):
    assert not path.exists(), path
args.runtime_dir.mkdir(parents=True)
args.license_dir.mkdir(parents=True)
(args.runtime_dir / "libnvinfer.so.10").write_text("fixture nvinfer\n")
(args.license_dir / "LICENSE.txt").write_text("TensorRT license\n")
args.provenance.write_text('{"schema_version": 1}\n')
FETCH

cat > "$build_script" <<'BUILD'
#!/usr/bin/env bash
set -euo pipefail
: "${KAPSL_VERSION:?}"
: "${KAPSL_ORT_PACK_OUTPUT_DIR:?}"
: "${KAPSL_ORT_PACK_BUILD_DIR:?}"
# One profile per call, built from the collected inputs, consumed, unsigned.
[ "${KAPSL_ORT_PACK_CONSUME_INPUT_LIBRARIES:-}" = 1 ]
[ -z "${KAPSL_BACKEND_SIGNING_KEY:-}" ] && [ -z "${KAPSL_NVIDIA_LICENSE_FILE:-}" ]
test -f "$KAPSL_CUDA_RUNTIME_ROOT/libcudnn.so.9"
test -f "$KAPSL_CUDA_RUNTIME_ROOT/NVIDIA-CONTAINER-LICENSE"
test -f "$KAPSL_CUDA_RUNTIME_PROVENANCE"
case "$KAPSL_ORT_PACK_PROFILES" in
  cuda12) [ -z "${KAPSL_TENSORRT_RUNTIME_DIR:-}" ] ;;
  tensorrt10)
    test -f "$KAPSL_TENSORRT_RUNTIME_DIR/libnvinfer.so.10"
    test -f "$KAPSL_TENSORRT_LICENSE_DIR/LICENSE.txt"
    test -f "$KAPSL_TENSORRT_RUNTIME_PROVENANCE"
    ;;
  *) exit 1 ;;
esac
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
source_ref="$(git -C "$repo_root" rev-parse HEAD)"
SOURCE_REF="$source_ref" python3 - <<'PY'
import gzip
import hashlib
import io
import json
import os
import pathlib
import tarfile

version = os.environ["KAPSL_VERSION"]
source_ref = os.environ["SOURCE_REF"]
output_dir = pathlib.Path(os.environ["KAPSL_ORT_PACK_OUTPUT_DIR"])
output_dir.mkdir(parents=True, exist_ok=True)
profiles = {
    "cuda12": ("cuda", False),
    "tensorrt10": ("tensorrt", True),
}
selected = os.environ["KAPSL_ORT_PACK_PROFILES"]
for profile, (accelerator, include_tensorrt) in profiles.items():
    if profile != selected:
        continue
    # The GPU pack's own name for ONNX Runtime's core; the CPU pack's name
    # with FIXTURE_CPU_RUNTIME_NAME, which the packager must refuse.
    runtime = (
        "libonnxruntime.so.1"
        if os.environ.get("FIXTURE_CPU_RUNTIME_NAME")
        else f"libonnxruntime_kapsl_{profile}.so.1"
    )
    libraries = {
        "libkapsl_backend_ort.so": b"fixture adapter\n",
        runtime: b"fixture runtime\n",
        "libonnxruntime_providers_shared.so": b"fixture shared provider\n",
        "libonnxruntime_providers_cuda.so": b"fixture CUDA provider\n",
        "libcublas.so.12": b"fixture cuBLAS\n",
        "libcudart.so.12": b"fixture CUDA runtime\n",
        "libcudnn.so.9": b"fixture cuDNN\n",
    }
    if include_tensorrt:
        libraries.update(
            {
                "libonnxruntime_providers_tensorrt.so": b"fixture TensorRT provider\n",
                "libnvinfer.so.10": b"fixture nvinfer\n",
                "libnvonnxparser.so.10": b"fixture parser\n",
            }
        )
    adapter_abi = "invalid" if os.environ.get("FIXTURE_BAD_ADAPTER") else "kapsl-backend-v1"
    execution_providers = ["cuda"]
    if include_tensorrt:
        execution_providers = ["tensorrt", "cuda"]
    contract = {
        "formats": ["onnx"],
        "tasks": ["forward", "embed", "classify", "detect", "transcribe", "generate"],
        "capabilities": {
            "batching": True,
            "streaming": True,
            "cancellation": True,
            "memory_reporting": True,
            "governed_device_allocator": True,
            "scoped_device_allocator": True,
            "kv_participation": False,
            "concurrent_inference": True,
        },
        "accelerator_requirements": {
            "kind": accelerator,
            "execution_providers": execution_providers,
            "implicit_cpu_fallback": False,
        },
        "memory_behavior": {
            "allocation_scope": "kapsl-scoped-device-allocator-v1",
            "device_allocation": "host-governed-scoped",
            "planned_reporting": True,
            "live_reporting": True,
            "request_reporting": True,
            "synchronize_before_free": True,
        },
    }
    payload = {
        "schema_version": 1,
        "backend": "onnx",
        "profile": profile,
        "pack_version": "0.1.0",
        "runtime_abi": 1,
        "adapter_abi": adapter_abi,
        "platform": "linux-x86_64",
        "execution_mode": "native",
        "entrypoint": "libkapsl_backend_ort.so",
        **contract,
    }
    provenance_libraries = {
        name: {
            "sha256": hashlib.sha256(data).hexdigest(),
            "needed_libraries": (
                [runtime] if name == "libkapsl_backend_ort.so" else ["libc.so.6"]
            ),
            "maximum_required_glibc": "2.35",
            "runpath": "$ORIGIN",
        }
        for name, data in libraries.items()
    }
    provenance = {
        "schema_version": 1,
        "source_repository": "https://github.com/kapsl-runtime/kapsl-integrations",
        "source_commit": source_ref,
        "adapter": {"adapter_abi": adapter_abi},
        "profile": {"pack": profile},
        "onnx_runtime": {
            "version": "1.23.2",
            "distribution_url": (
                "https://github.com/microsoft/onnxruntime/releases/download/"
                "v1.23.2/onnxruntime-linux-x64-gpu-1.23.2.tgz"
            ),
            "distribution_sha256": (
                "2083e361072a79ce16a90dcd5f5cb3ab92574a82a3ce0ac01e5cfa3158176f53"
            ),
        },
        "libraries": provenance_libraries,
    }
    entries = {
        **libraries,
        "backend-pack.json": (json.dumps(payload, sort_keys=True) + "\n").encode(),
        "licenses/FIXTURE-LICENSE": b"fixture license\n",
        "provenance.json": (json.dumps(provenance, sort_keys=True) + "\n").encode(),
    }
    name = f"kapsl-backend-onnx-{profile}-{version}-linux-x86_64.tar.gz"
    archive_path = output_dir / name
    with archive_path.open("wb") as output:
        with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=1_700_000_000) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for relative, data in sorted(entries.items()):
                    info = tarfile.TarInfo(relative)
                    info.size = len(data)
                    info.mode = 0o755 if ".so" in relative else 0o644
                    info.mtime = 1_700_000_000
                    archive.addfile(info, io.BytesIO(data))
    manifest = {
        **payload,
        "compatible_kapsl": f"={version}",
        "architecture": "x86_64",
        "accelerator_profile": accelerator,
        "minimum_cuda": "12.0",
        "minimum_driver": "560.28.03",
        "installed_bytes": sum(map(len, entries.values())),
        "memory": {"accelerator_bytes": 1},
        "installer": {"kind": "extract"},
        "files": {key: hashlib.sha256(value).hexdigest() for key, value in entries.items()},
        "licenses": [{"name": "Fixture", "path": "licenses/FIXTURE-LICENSE"}],
        "priority": 200,
    }
    (output_dir / f"{name}.manifest.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n"
    )
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    (output_dir / f"{name}.sha256").write_text(f"{digest}  {name}\n")
    if os.environ.get("FIXTURE_SIGN"):
        (output_dir / f"{name}.sig").write_text("ed25519:fixture\n")
PY
BUILD
chmod +x "$build_script"

git -C "$integrations_dir" init -q
git -C "$integrations_dir" config user.email test@example.invalid
git -C "$integrations_dir" config user.name "Kapsl test"
git -C "$integrations_dir" add .
git -C "$integrations_dir" commit -qm fixture
integrations_ref="$(git -C "$integrations_dir" rev-parse HEAD)"
output_dir="$test_root/dist"
mkdir -p "$test_root/runner" "$test_root/bin"
# The real collector runs Docker; the stand-in above does not, but the
# packager still requires the command.
printf '#!/bin/sh\nexit 0\n' > "$test_root/bin/docker"
chmod +x "$test_root/bin/docker"

run_packager() {
  PATH="$test_root/bin:$PATH" \
  RUNNER_OS=Linux \
  RUNNER_ARCH=X64 \
  RUNNER_TEMP="$test_root/runner" \
  KAPSL_VERSION=1.2.3 \
  KAPSL_ORT_INTEGRATIONS_DIR="$integrations_dir" \
  KAPSL_ORT_INTEGRATIONS_REF="$integrations_ref" \
  KAPSL_ORT_RELEASE_OUTPUT_DIR="$output_dir" \
  KAPSL_ORT_PACK_PROFILE="$1" \
  KAPSL_NVIDIA_LICENSE_FILE=/not/the/collected/license \
    "$packager"
}

for profile in cuda12 tensorrt10; do
  run_packager "$profile"
  artifact="kapsl-backend-onnx-${profile}-1.2.3-linux-x86_64.tar.gz"
  test -s "$output_dir/$artifact"
  test -s "$output_dir/$artifact.manifest.json"
  test -s "$output_dir/$artifact.sha256"
  test ! -e "$output_dir/$artifact.sig"
done
# Inputs and build trees are removed, and the integrations checkout stays clean.
test -z "$(ls -A "$test_root/runner")"
test -z "$(git -C "$integrations_dir" status --porcelain=v1 --untracked-files=all --ignored=matching)"

openssl genpkey -algorithm ED25519 -out "$test_root/key.pem" >/dev/null 2>&1
public_key="$(openssl pkey -in "$test_root/key.pem" -pubout -outform DER \
  | tail -c 32 | base64 | tr -d '\n')"
"$repo_root/.github/scripts/generate-backend-index.py" \
  --version 1.2.3 \
  --artifacts-dir "$output_dir" \
  --output "$output_dir/backend-index.json" \
  --signing-key "$test_root/key.pem" \
  --expected-public-key "$public_key"
python3 - "$output_dir/backend-index.json" <<'PY'
import json
import pathlib
import sys

index = json.loads(pathlib.Path(sys.argv[1]).read_text())
packs = {(pack["backend"], pack["profile"]): pack for pack in index["packs"]}
assert set(packs) == {("onnx", "cuda12"), ("onnx", "tensorrt10")}
assert all(pack["adapter_abi"] == "kapsl-backend-v1" for pack in packs.values())
assert all(pack["capabilities"]["scoped_device_allocator"] for pack in packs.values())
assert all(pack["memory_behavior"]["synchronize_before_free"] for pack in packs.values())
assert packs[("onnx", "tensorrt10")]["accelerator_requirements"]["execution_providers"][0] == "tensorrt"
PY

if run_packager cuda12 >/dev/null 2>&1; then
  echo "ORT GPU packager unexpectedly overwrote release outputs" >&2
  exit 1
fi
rm -rf "$output_dir"
for profile in cpu cuda11 ""; do
  if run_packager "$profile" >/dev/null 2>&1; then
    echo "ORT GPU packager accepted the profile '$profile'" >&2
    exit 1
  fi
done
if FIXTURE_BAD_ADAPTER=1 run_packager tensorrt10 >/dev/null 2>&1; then
  echo "ORT GPU packager accepted an invalid adapter ABI" >&2
  exit 1
fi
rm -rf "$output_dir"
if FIXTURE_CPU_RUNTIME_NAME=1 run_packager cuda12 >/dev/null 2>&1; then
  echo "ORT GPU packager accepted a pack that names its runtime libonnxruntime.so.1 (#539)" >&2
  exit 1
fi
rm -rf "$output_dir"
if FIXTURE_SIGN=1 run_packager cuda12 >/dev/null 2>&1; then
  echo "ORT GPU packager accepted a pack the integrations build signed" >&2
  exit 1
fi

echo "Linux ORT GPU pack handoff tests passed."
