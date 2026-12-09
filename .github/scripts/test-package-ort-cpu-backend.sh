#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
packager="$repo_root/.github/scripts/package-ort-cpu-backend.sh"
test_root="$(mktemp -d)"
cleanup() {
  rm -rf "$test_root"
}
trap cleanup EXIT INT TERM

integrations_dir="$test_root/integrations"
build_script="$integrations_dir/integrations/ort/packaging/build_cpu_pack.sh"
mkdir -p "$(dirname "$build_script")"
# A stand-in for the integrations build: it writes the pack the real build
# writes on the platform the packager runs for (from RUNNER_OS/RUNNER_ARCH).
cat > "$build_script" <<'BUILD'
#!/usr/bin/env bash
set -euo pipefail
: "${KAPSL_VERSION:?}"
: "${KAPSL_ORT_PACK_OUTPUT_DIR:?}"
[ -z "${KAPSL_BACKEND_SIGNING_KEY:-}" ]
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

release = "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/"
platform = {
    ("Linux", "X64"): "linux-x86_64",
    ("Linux", "ARM64"): "linux-aarch64",
    ("macOS", "ARM64"): "macos-aarch64",
    ("Windows", "X64"): "windows-x86_64",
}[(os.environ["RUNNER_OS"], os.environ["RUNNER_ARCH"])]
layout = {
    "linux-x86_64": ("x86_64", "libkapsl_backend_ort.so", "libonnxruntime.so.1",
                     "libonnxruntime.so.1", "onnxruntime-linux-x64-1.23.2.tgz",
                     "1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b"),
    "linux-aarch64": ("aarch64", "libkapsl_backend_ort.so", "libonnxruntime.so.1",
                      "libonnxruntime.so.1", "onnxruntime-linux-aarch64-1.23.2.tgz",
                      "7c63c73560ed76b1fac6cff8204ffe34fe180e70d6582b5332ec094810241e5c"),
    "macos-aarch64": ("aarch64", "libkapsl_backend_ort.dylib", "libonnxruntime.1.23.2.dylib",
                      "@rpath/libonnxruntime.1.23.2.dylib", "onnxruntime-osx-arm64-1.23.2.tgz",
                      "b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856"),
    "windows-x86_64": ("x86_64", "kapsl_backend_ort.dll", "onnxruntime.dll",
                       "onnxruntime.dll", "onnxruntime-win-x64-1.23.2.zip",
                       "0b38df9af21834e41e73d602d90db5cb06dbd1ca618948b8f1d66d607ac9f3cd"),
}
architecture, entrypoint, runtime, reference, upstream, upstream_sha256 = layout[platform]

version = os.environ["KAPSL_VERSION"]
source_ref = os.environ["SOURCE_REF"]
output_dir = pathlib.Path(os.environ["KAPSL_ORT_PACK_OUTPUT_DIR"])
output_dir.mkdir(parents=True, exist_ok=True)
adapter_abi = "invalid-adapter" if os.environ.get("FIXTURE_BAD_ADAPTER") else "kapsl-backend-v1"
entrypoint_bytes = b"fixture standard ABI entrypoint\n"
runtime_bytes = b"fixture pack-local ONNX Runtime\n"
signing = "release-signing-hook" if os.environ.get("KAPSL_ORT_PACK_MACOS_SIGNING_HOOK") else "as-built"
contract = {
    "formats": ["onnx"],
    "tasks": ["forward", "embed", "classify", "detect", "transcribe", "generate"],
    "capabilities": {
        "batching": True,
        "streaming": True,
        "cancellation": True,
        "memory_reporting": True,
        "governed_device_allocator": False,
        "scoped_device_allocator": False,
        "kv_participation": False,
        "concurrent_inference": True,
    },
    "accelerator_requirements": {
        "kind": "cpu",
        "execution_providers": ["cpu"],
        "implicit_cpu_fallback": False,
    },
    "memory_behavior": {
        "allocation_scope": None,
        "device_allocation": "none",
        "planned_reporting": True,
        "live_reporting": True,
        "request_reporting": True,
        "synchronize_before_free": False,
    },
}
payload = {
    "schema_version": 1,
    "backend": "onnx",
    "profile": "cpu",
    "pack_version": "0.1.0",
    "runtime_abi": 1,
    "adapter_abi": adapter_abi,
    "platform": platform,
    "execution_mode": "native",
    "entrypoint": entrypoint,
    **contract,
}
runtime_library = {"path": runtime, "sha256": hashlib.sha256(runtime_bytes).hexdigest()}
entry = {
    "path": entrypoint,
    "sha256": hashlib.sha256(entrypoint_bytes).hexdigest(),
    "needed_libraries": [reference],
}
build = {}
if platform.startswith("linux-"):
    build["maximum_permitted_glibc"] = "2.35"
    runtime_library["maximum_required_glibc"] = "2.27"
    entry["maximum_required_glibc"] = os.environ.get("FIXTURE_ENTRYPOINT_GLIBC", "2.35")
elif platform.startswith("macos-"):
    build["maximum_permitted_macos"] = "13.4"
    for item in (runtime_library, entry):
        item["minimum_macos"] = "13.4"
        item["code_signing"] = signing
provenance = {
    "schema_version": 1,
    "source_repository": "https://github.com/kapsl-runtime/kapsl-integrations",
    "source_commit": source_ref,
    "adapter": {"adapter_abi": adapter_abi},
    "onnx_runtime": {
        "version": "1.23.2",
        "distribution_url": release + upstream,
        "distribution_sha256": (
            "0" * 64 if os.environ.get("FIXTURE_BAD_RUNTIME_SOURCE") else upstream_sha256
        ),
        "library": runtime_library,
    },
    "build": build,
    "entrypoint": entry,
}
entries = {
    "backend-pack.json": (json.dumps(payload, sort_keys=True) + "\n").encode(),
    entrypoint: entrypoint_bytes,
    runtime: runtime_bytes,
    "licenses/FIXTURE-LICENSE": b"fixture license\n",
    "provenance.json": (json.dumps(provenance, sort_keys=True) + "\n").encode(),
}
if os.environ.get("FIXTURE_OMIT_RUNTIME"):
    del entries[runtime]
name = f"kapsl-backend-onnx-cpu-{version}-{platform}.tar.gz"
archive_path = output_dir / name
with archive_path.open("wb") as output:
    with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=1_700_000_000) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for relative, data in sorted(entries.items()):
                info = tarfile.TarInfo(relative)
                info.size = len(data)
                info.mode = 0o755 if relative in (entrypoint, runtime) else 0o644
                info.mtime = 1_700_000_000
                archive.addfile(info, io.BytesIO(data))
manifest = {
    **payload,
    "compatible_kapsl": f"={version}",
    "architecture": architecture,
    "accelerator_profile": "cpu",
    "installed_bytes": sum(map(len, entries.values())),
    "memory": {},
    "installer": {"kind": "extract"},
    "files": {key: hashlib.sha256(value).hexdigest() for key, value in entries.items()},
    "licenses": [{"name": "Fixture", "path": "licenses/FIXTURE-LICENSE"}],
    "priority": 200,
}
(output_dir / f"{name}.manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
(output_dir / f"{name}.sha256").write_text(f"{digest}  {name}\n")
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
# Windows runs convert the output path with cygpath; outside Git Bash it is the identity.
mkdir -p "$test_root/bin"
printf '#!/bin/sh\ncase "$1" in -u | -w | -m) shift ;; esac\nprintf "%%s\\n" "$1"\n' > "$test_root/bin/cygpath"
chmod +x "$test_root/bin/cygpath"

# run_packager OS ARCH: package for the platform of a runner with that OS and arch.
run_packager() {
  PATH="$test_root/bin:$PATH" \
  RUNNER_OS="$1" \
  RUNNER_ARCH="$2" \
  RUNNER_TEMP="$test_root/runner" \
  KAPSL_PYTHON=python3 \
  KAPSL_VERSION=1.2.3 \
  KAPSL_ORT_INTEGRATIONS_DIR="$integrations_dir" \
  KAPSL_ORT_INTEGRATIONS_REF="$integrations_ref" \
  KAPSL_ORT_RELEASE_OUTPUT_DIR="$output_dir" \
  KAPSL_BACKEND_SIGNING_KEY=/not/for/the/handoff \
    "$packager"
}

for runner in "Linux X64 linux-x86_64 libkapsl_backend_ort.so" \
  "Linux ARM64 linux-aarch64 libkapsl_backend_ort.so" \
  "macOS ARM64 macos-aarch64 libkapsl_backend_ort.dylib" \
  "Windows X64 windows-x86_64 kapsl_backend_ort.dll"; do
  set -- $runner
  run_packager "$1" "$2"
  archive="$output_dir/kapsl-backend-onnx-cpu-1.2.3-$3.tar.gz"
  [ -s "$archive" ]
  [ -s "${archive}.manifest.json" ]
  [ -s "${archive}.sha256" ]
  [ ! -e "${archive}.sig" ]
done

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
packs = {pack["platform"]: pack for pack in index["packs"]}
assert set(packs) == {"linux-x86_64", "linux-aarch64", "macos-aarch64", "windows-x86_64"}, packs
assert packs["windows-x86_64"]["entrypoint"] == "kapsl_backend_ort.dll"
assert packs["macos-aarch64"]["entrypoint"] == "libkapsl_backend_ort.dylib"
for pack in packs.values():
    assert pack["adapter_abi"] == "kapsl-backend-v1"
    assert pack["backend"] == "onnx" and pack["profile"] == "cpu"
    assert pack["formats"] == ["onnx"]
    assert pack["accelerator_requirements"]["implicit_cpu_fallback"] is False
    assert pack["memory_behavior"]["request_reporting"] is True
PY

# expect_refusal WHY OS ARCH [VAR=VALUE...]: the packager must fail on a fresh output.
expect_refusal() {
  why="$1"
  os="$2"
  arch="$3"
  shift 3
  rm -rf "$output_dir"
  if ( [ "$#" -eq 0 ] || export "$@"; run_packager "$os" "$arch" ) >/dev/null 2>&1; then
    echo "ORT CPU packager unexpectedly accepted $why" >&2
    exit 1
  fi
}

rm -rf "$output_dir"
run_packager Linux X64
if run_packager Linux X64 >/dev/null 2>&1; then
  echo "ORT CPU packager unexpectedly overwrote an existing release output" >&2
  exit 1
fi
expect_refusal "an unrecognized adapter ABI" Linux X64 FIXTURE_BAD_ADAPTER=1
expect_refusal "a missing pack-local runtime" Windows X64 FIXTURE_OMIT_RUNTIME=1
expect_refusal "unpinned runtime provenance" macOS ARM64 FIXTURE_BAD_RUNTIME_SOURCE=1
expect_refusal "an entrypoint above GLIBC 2.35" Linux ARM64 FIXTURE_ENTRYPOINT_GLIBC=2.39
expect_refusal "an Intel macOS runner" macOS X64
expect_refusal "a macOS signing hook on Linux" Linux X64 KAPSL_ORT_PACK_MACOS_SIGNING_HOOK=/bin/true

# A signing hook is passed through on macOS, and its record is required.
rm -rf "$output_dir"
KAPSL_ORT_PACK_MACOS_SIGNING_HOOK=/bin/true run_packager macOS ARM64

echo "ORT CPU release handoff tests passed."
