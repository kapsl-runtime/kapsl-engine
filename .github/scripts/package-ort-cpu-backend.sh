#!/usr/bin/env bash
# Build the ONNX Runtime CPU pack for this runner's platform (linux-x86_64,
# linux-aarch64, macos-aarch64 or windows-x86_64 under Git Bash) from the
# certified kapsl-integrations checkout, unsigned: the engine's backend index
# signs it. Packs are built natively on each platform; there is no
# cross-compilation.
#
# On macOS, set KAPSL_ORT_PACK_MACOS_SIGNING_HOOK to re-sign the pack's dylibs
# with the Developer ID that signs kapsl (see sign-macos-pack-libraries.sh).
set -euo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
: "${KAPSL_ORT_INTEGRATIONS_REF:?KAPSL_ORT_INTEGRATIONS_REF is required}"

host_os="${RUNNER_OS:-$(uname -s)}"
host_arch="${RUNNER_ARCH:-$(uname -m)}"
case "$host_os-$host_arch" in
  Linux-X64 | Linux-x86_64) platform=linux-x86_64 ;;
  Linux-ARM64 | Linux-aarch64) platform=linux-aarch64 ;;
  macOS-ARM64 | Darwin-arm64) platform=macos-aarch64 ;;
  Windows-X64 | MINGW64_NT*-x86_64 | MSYS_NT*-x86_64) platform=windows-x86_64 ;;
  *)
    echo "ORT CPU packs are built on linux-x86_64, linux-aarch64, macos-aarch64 or windows-x86_64, not $host_os $host_arch." >&2
    exit 1
    ;;
esac
if [ -n "${KAPSL_ORT_PACK_MACOS_SIGNING_HOOK:-}" ] && [ "$platform" != macos-aarch64 ]; then
  echo "KAPSL_ORT_PACK_MACOS_SIGNING_HOOK applies to macOS packs only." >&2
  exit 1
fi
python_bin="${KAPSL_PYTHON:-python3}"
if [ "$platform" = windows-x86_64 ] && [ -z "${KAPSL_PYTHON:-}" ]; then
  python_bin=python
fi

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
integrations_dir="${KAPSL_ORT_INTEGRATIONS_DIR:-$repo_root/kapsl-integrations-ort}"
verifier="$repo_root/.github/scripts/verify-ort-integration-checkout.sh"
build_script="$integrations_dir/integrations/ort/packaging/build_cpu_pack.sh"
output_dir="${KAPSL_ORT_RELEASE_OUTPUT_DIR:-$repo_root/dist}"
build_dir="${KAPSL_ORT_PACK_BUILD_DIR:-}"
if [ "$platform" = windows-x86_64 ]; then
  # Runner variables such as github.workspace are D:\... paths there.
  output_dir="$(cygpath -u "$output_dir")"
  if [ -n "$build_dir" ]; then
    build_dir="$(cygpath -u "$build_dir")"
  fi
fi
archive_name="kapsl-backend-onnx-cpu-${KAPSL_VERSION}-${platform}.tar.gz"
archive="$output_dir/$archive_name"

for command_name in git "$python_bin"; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "$command_name is required to package the ORT CPU adapter." >&2
    exit 1
  fi
done
"$verifier" "$integrations_dir" "$KAPSL_ORT_INTEGRATIONS_REF"
if [ ! -x "$build_script" ]; then
  echo "Certified ORT packaging entrypoint is missing or not executable: $build_script" >&2
  exit 1
fi
for suffix in "" .manifest.json .sha256 .sig; do
  if [ -e "$archive$suffix" ]; then
    echo "Refusing to overwrite an existing ORT CPU release output: $archive$suffix" >&2
    exit 1
  fi
done

temp_root="${RUNNER_TEMP:-/tmp}"
if [ "$platform" = windows-x86_64 ] && [ -n "${RUNNER_TEMP:-}" ]; then
  temp_root="$(cygpath -u "$RUNNER_TEMP")"
fi

mkdir -p "$output_dir"
# The index publisher alone holds the signing key.
env -u KAPSL_BACKEND_SIGNING_KEY \
  KAPSL_ORT_PACK_OUTPUT_DIR="$output_dir" \
  KAPSL_ORT_PACK_BUILD_DIR="${build_dir:-$temp_root/kapsl-ort-cpu-pack}" \
  KAPSL_VERSION="$KAPSL_VERSION" \
  "$build_script"
"$verifier" "$integrations_dir" "$KAPSL_ORT_INTEGRATIONS_REF"

for required in "$archive" "$archive.manifest.json" "$archive.sha256"; do
  if [ ! -s "$required" ]; then
    echo "Certified ORT packaging did not produce $required" >&2
    exit 1
  fi
done
if [ -e "$archive.sig" ]; then
  echo "The integrations handoff must not sign release artifacts; the engine index publisher owns the release key." >&2
  exit 1
fi

native_dir="$output_dir"
if [ "$platform" = windows-x86_64 ]; then
  native_dir="$(cygpath -w "$output_dir")"
fi
signing=as-built
if [ -n "${KAPSL_ORT_PACK_MACOS_SIGNING_HOOK:-}" ]; then
  signing=release-signing-hook
fi
"$python_bin" - "$native_dir" "$archive_name" "$platform" "$KAPSL_VERSION" \
  "$KAPSL_ORT_INTEGRATIONS_REF" "$signing" <<'PY'
import hashlib
import json
import pathlib
import re
import sys
import tarfile

output_dir = pathlib.Path(sys.argv[1])
archive_name, platform, version, source_ref, signing = sys.argv[2:7]
archive_path = output_dir / archive_name
manifest_path = output_dir / f"{archive_name}.manifest.json"

release = "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/"
# Per platform: the pack's entrypoint and ONNX Runtime library, how the entrypoint
# names that library, and the official upstream archive (as pinned in
# integrations/ort/packaging/fetch_ort_platform_runtime.py).
PLATFORMS = {
    "linux-x86_64": {
        "architecture": "x86_64",
        "entrypoint": "libkapsl_backend_ort.so",
        "runtime": "libonnxruntime.so.1",
        "runtime_reference": "libonnxruntime.so.1",
        "archive": "onnxruntime-linux-x64-1.23.2.tgz",
        "archive_sha256": "1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b",
    },
    "linux-aarch64": {
        "architecture": "aarch64",
        "entrypoint": "libkapsl_backend_ort.so",
        "runtime": "libonnxruntime.so.1",
        "runtime_reference": "libonnxruntime.so.1",
        "archive": "onnxruntime-linux-aarch64-1.23.2.tgz",
        "archive_sha256": "7c63c73560ed76b1fac6cff8204ffe34fe180e70d6582b5332ec094810241e5c",
    },
    "macos-aarch64": {
        "architecture": "aarch64",
        "entrypoint": "libkapsl_backend_ort.dylib",
        "runtime": "libonnxruntime.1.23.2.dylib",
        "runtime_reference": "@rpath/libonnxruntime.1.23.2.dylib",
        "archive": "onnxruntime-osx-arm64-1.23.2.tgz",
        "archive_sha256": "b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856",
    },
    "windows-x86_64": {
        "architecture": "x86_64",
        "entrypoint": "kapsl_backend_ort.dll",
        "runtime": "onnxruntime.dll",
        "runtime_reference": "onnxruntime.dll",
        "archive": "onnxruntime-win-x64-1.23.2.zip",
        "archive_sha256": "0b38df9af21834e41e73d602d90db5cb06dbd1ca618948b8f1d66d607ac9f3cd",
    },
}
contract = PLATFORMS[platform]
entrypoint_name = contract["entrypoint"]
runtime_name = contract["runtime"]


def fail(message):
    raise SystemExit(f"{archive_path}: {message}")


digest = hashlib.sha256()
with archive_path.open("rb") as stream:
    while block := stream.read(1024 * 1024):
        digest.update(block)
checksum = (output_dir / f"{archive_name}.sha256").read_text(encoding="utf-8").split()
if not checksum or checksum[0] != digest.hexdigest():
    fail("archive does not match its .sha256 record")

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
expected = {
    "schema_version": 1,
    "backend": "onnx",
    "profile": "cpu",
    "runtime_abi": 1,
    "adapter_abi": "kapsl-backend-v1",
    "compatible_kapsl": f"={version}",
    "platform": platform,
    "architecture": contract["architecture"],
    "accelerator_profile": "cpu",
    "execution_mode": "native",
    "entrypoint": entrypoint_name,
    "priority": 200,
}
for field, value in expected.items():
    if manifest.get(field) != value:
        raise SystemExit(f"{manifest_path}: {field}={manifest.get(field)!r}, expected {value!r}")
for forbidden in ("artifact", "download_bytes", "sha256", "signature"):
    if forbidden in manifest:
        raise SystemExit(f"{manifest_path}: handoff template must omit {forbidden}")

members = {}
with tarfile.open(archive_path, "r:gz") as archive:
    for member in archive.getmembers():
        path = pathlib.PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts:
            fail(f"unsafe member {member.name}")
        normalized = path.as_posix().removeprefix("./")
        if member.isfile():
            if normalized in members:
                fail(f"duplicate member {normalized}")
            stream = archive.extractfile(member)
            if stream is None:
                fail(f"cannot read {normalized}")
            members[normalized] = stream.read()

for required in ("backend-pack.json", "provenance.json", entrypoint_name, runtime_name):
    if required not in members:
        fail(f"missing {required}")
payload = json.loads(members["backend-pack.json"])
for field in ("schema_version", "backend", "profile", "pack_version", "runtime_abi",
              "adapter_abi", "platform", "execution_mode", "entrypoint"):
    if payload.get(field) != manifest.get(field):
        fail(f"payload/template mismatch for {field}")

signed_files = manifest.get("files")
if not isinstance(signed_files, dict) or set(signed_files) != set(members):
    raise SystemExit(f"{manifest_path}: signed file set does not exactly match the archive")
for name, payload_bytes in members.items():
    if signed_files.get(name) != hashlib.sha256(payload_bytes).hexdigest():
        raise SystemExit(f"{manifest_path}: digest mismatch for {name}")

provenance = json.loads(members["provenance.json"])
if provenance.get("source_repository") != "https://github.com/kapsl-runtime/kapsl-integrations":
    fail("unexpected source repository")
if provenance.get("source_commit") != source_ref:
    fail("source commit does not match the certified checkout")
if provenance.get("adapter", {}).get("adapter_abi") != "kapsl-backend-v1":
    fail("provenance does not identify the standard adapter ABI")

onnx_runtime = provenance.get("onnx_runtime")
if not isinstance(onnx_runtime, dict):
    fail("provenance is missing ONNX Runtime metadata")
for field, value in {
    "version": "1.23.2",
    "distribution_url": release + contract["archive"],
    "distribution_sha256": contract["archive_sha256"],
}.items():
    if onnx_runtime.get(field) != value:
        fail(f"onnx_runtime.{field}={onnx_runtime.get(field)!r}, expected {value!r}")
runtime_library = onnx_runtime.get("library")
if not isinstance(runtime_library, dict) or runtime_library.get("path") != runtime_name:
    fail(f"provenance does not name the pack-local {runtime_name}")
if runtime_library.get("sha256") != signed_files[runtime_name]:
    fail("ONNX Runtime provenance digest does not match the signed file")

entrypoint = provenance.get("entrypoint")
if not isinstance(entrypoint, dict) or entrypoint.get("path") != entrypoint_name:
    fail("provenance entrypoint path is invalid")
if entrypoint.get("sha256") != signed_files[entrypoint_name]:
    fail("entrypoint provenance digest does not match the signed file")
needed_libraries = entrypoint.get("needed_libraries")
if not isinstance(needed_libraries, list) or contract["runtime_reference"] not in needed_libraries:
    fail(f"entrypoint does not load the pack-local {contract['runtime_reference']}")

build = provenance.get("build")
if not isinstance(build, dict):
    fail("provenance has no build record")


def parse_version(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", value):
        fail(f"{label} is not a version")
    return tuple(int(component) for component in value.split("."))


if platform.startswith("linux-"):
    # Both Linux packs build on ubuntu-22.04 runners and must load on its glibc.
    if build.get("maximum_permitted_glibc") != "2.35":
        fail("provenance does not enforce the GLIBC 2.35 policy")
    for metadata, label in ((runtime_library, "ONNX Runtime library"), (entrypoint, "ORT adapter")):
        if parse_version(metadata.get("maximum_required_glibc"), label) > (2, 35):
            fail(f"{label} requires GLIBC {metadata['maximum_required_glibc']}, above 2.35")
elif platform.startswith("macos-"):
    if build.get("maximum_permitted_macos") != "13.4":
        fail("provenance does not enforce the macOS 13.4 policy")
    for metadata, label in ((runtime_library, "ONNX Runtime library"), (entrypoint, "ORT adapter")):
        if parse_version(metadata.get("minimum_macos"), label) > (13, 4):
            fail(f"{label} requires macOS {metadata['minimum_macos']}, above 13.4")
        if metadata.get("code_signing") != signing:
            fail(f"{label} code signing is {metadata.get('code_signing')!r}, expected {signing!r}")
PY

echo "Accepted the certified ORT CPU pack for $platform from $KAPSL_ORT_INTEGRATIONS_REF"
