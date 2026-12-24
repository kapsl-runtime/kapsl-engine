#!/usr/bin/env bash
# Build one ONNX Runtime GPU pack (cuda12 or tensorrt10) for linux-x86_64 from
# the certified kapsl-integrations checkout, unsigned: the engine's backend index
# signs it. Betas build these packs; stable imports the signed packs of the
# governed ORT release instead (.github/ort-release.lock.json).
#
# The inputs come from the same pinned integrations tooling as that release: the
# CUDA, cuDNN and zlib libraries from a digest-pinned NVIDIA runtime image (this
# needs Docker, so run it on the host, not in a container), TensorRT from its
# pinned wheel.
set -euo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
: "${KAPSL_ORT_INTEGRATIONS_REF:?KAPSL_ORT_INTEGRATIONS_REF is required}"
: "${KAPSL_ORT_PACK_PROFILE:?KAPSL_ORT_PACK_PROFILE is required: cuda12 or tensorrt10}"

profile="$KAPSL_ORT_PACK_PROFILE"
case "$profile" in
  cuda12 | tensorrt10) ;;
  *)
    echo "Unknown ORT GPU pack profile '$profile'; expected cuda12 or tensorrt10." >&2
    exit 1
    ;;
esac
if [ "${RUNNER_OS:-Linux}" != "Linux" ] || [ "${RUNNER_ARCH:-X64}" != "X64" ]; then
  echo "ORT GPU packs are built only on Linux x86_64." >&2
  exit 1
fi

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
integrations_dir="${KAPSL_ORT_INTEGRATIONS_DIR:-$repo_root/kapsl-integrations-ort}"
verifier="$repo_root/.github/scripts/verify-ort-integration-checkout.sh"
build_script="$integrations_dir/integrations/ort/packaging/build_accelerator_packs.sh"
collect_cuda="$integrations_dir/integrations/ort/packaging/collect_cuda_runtime.sh"
fetch_tensorrt="$integrations_dir/integrations/ort/packaging/fetch_tensorrt_runtime.py"
output_dir="${KAPSL_ORT_RELEASE_OUTPUT_DIR:-$repo_root/dist}"
archive_name="kapsl-backend-onnx-${profile}-${KAPSL_VERSION}-linux-x86_64.tar.gz"

for command_name in docker git python3 sha256sum tar; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "$command_name is required to package an ORT GPU pack." >&2
    exit 1
  fi
done
"$verifier" "$integrations_dir" "$KAPSL_ORT_INTEGRATIONS_REF"
for script in "$build_script" "$collect_cuda"; do
  if [ ! -x "$script" ]; then
    echo "Certified ORT GPU packaging entrypoint is missing or not executable: $script" >&2
    exit 1
  fi
done
if [ "$profile" = tensorrt10 ] && [ ! -f "$fetch_tensorrt" ]; then
  echo "Certified TensorRT runtime fetcher is missing: $fetch_tensorrt" >&2
  exit 1
fi
for suffix in "" .manifest.json .sha256 .sig; do
  if [ -e "$output_dir/${archive_name}${suffix}" ]; then
    echo "Refusing to overwrite an existing ORT GPU release output: $output_dir/${archive_name}${suffix}" >&2
    exit 1
  fi
done

# Inputs and build trees stay outside both checkouts; the integrations checkout
# must still be clean afterwards, so no Python bytecode is written either.
export PYTHONDONTWRITEBYTECODE=1
scratch="$(mktemp -d "${RUNNER_TEMP:?RUNNER_TEMP is required}/kapsl-ort-${profile}.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT INT TERM

cuda_runtime="$scratch/cuda-runtime"
cuda_provenance="$scratch/cuda-runtime-source.json"
KAPSL_CUDA_IMAGE_CLEANUP=1 "$collect_cuda" "$cuda_runtime" "$cuda_provenance"
build_environment=(
  KAPSL_VERSION="$KAPSL_VERSION"
  KAPSL_ORT_PACK_PROFILES="$profile"
  KAPSL_ORT_PACK_CONSUME_INPUT_LIBRARIES=1
  KAPSL_ORT_PACK_OUTPUT_DIR="$output_dir"
  KAPSL_ORT_PACK_BUILD_DIR="$scratch/build"
  KAPSL_CUDA_RUNTIME_ROOT="$cuda_runtime"
  KAPSL_CUDA_RUNTIME_PROVENANCE="$cuda_provenance"
)
if [ "$profile" = tensorrt10 ]; then
  python3 "$fetch_tensorrt" \
    --runtime-dir "$scratch/tensorrt-runtime" \
    --license-dir "$scratch/tensorrt-licenses" \
    --provenance "$scratch/tensorrt-runtime-source.json"
  build_environment+=(
    KAPSL_TENSORRT_RUNTIME_DIR="$scratch/tensorrt-runtime"
    KAPSL_TENSORRT_LICENSE_DIR="$scratch/tensorrt-licenses"
    KAPSL_TENSORRT_RUNTIME_PROVENANCE="$scratch/tensorrt-runtime-source.json"
  )
fi

mkdir -p "$output_dir"
# The licenses come from the collected runtime, and the index publisher alone
# holds the signing key.
env \
  -u KAPSL_BACKEND_SIGNING_KEY \
  -u KAPSL_NVIDIA_LICENSE_FILE \
  -u KAPSL_ZLIB_LICENSE_FILE \
  "${build_environment[@]}" \
  "$build_script"
"$verifier" "$integrations_dir" "$KAPSL_ORT_INTEGRATIONS_REF"

archive="$output_dir/$archive_name"
for required in "$archive" "$archive.manifest.json" "$archive.sha256"; do
  if [ ! -s "$required" ]; then
    echo "Certified ORT GPU packaging did not produce $required" >&2
    exit 1
  fi
done
if [ -e "$archive.sig" ]; then
  echo "The integrations handoff must not sign release artifacts; the engine index publisher owns the release key." >&2
  exit 1
fi
(cd "$output_dir" && sha256sum --check "$archive_name.sha256")

python3 - \
  "$output_dir" \
  "$KAPSL_VERSION" \
  "$KAPSL_ORT_INTEGRATIONS_REF" \
  "$profile" <<'PY'
import hashlib
import json
import pathlib
import re
import sys
import tarfile

output_dir = pathlib.Path(sys.argv[1])
version = sys.argv[2]
source_ref = sys.argv[3]
profile = sys.argv[4]
contract = {
    "cuda12": {
        "accelerator": "cuda",
        "runtime": "libonnxruntime_kapsl_cuda12.so.1",
        "provider": "libonnxruntime_providers_cuda.so",
        "forbidden": "libonnxruntime_providers_tensorrt.so",
        "extra": set(),
    },
    "tensorrt10": {
        "accelerator": "tensorrt",
        "runtime": "libonnxruntime_kapsl_tensorrt10.so.1",
        "provider": "libonnxruntime_providers_tensorrt.so",
        "forbidden": None,
        "extra": {"libnvinfer.so.10", "libnvonnxparser.so.10"},
    },
}[profile]
runtime_distribution_url = (
    "https://github.com/microsoft/onnxruntime/releases/download/"
    "v1.23.2/onnxruntime-linux-x64-gpu-1.23.2.tgz"
)
runtime_distribution_sha256 = (
    "2083e361072a79ce16a90dcd5f5cb3ab92574a82a3ce0ac01e5cfa3158176f53"
)
# A GPU pack carries ONNX Runtime's core under a name of its own: under the
# CPU pack's libonnxruntime.so.1 it would share the CPU build in a process
# that loads both (#539).
cpu_runtime_name = "libonnxruntime.so.1"
common_libraries = {
    "libkapsl_backend_ort.so",
    "libonnxruntime_providers_shared.so",
    "libonnxruntime_providers_cuda.so",
    "libcublas.so.12",
    "libcudart.so.12",
    "libcudnn.so.9",
}
maximum_glibc = (2, 35)


def parse_glibc(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", value):
        raise SystemExit(f"{label} is not a GLIBC version")
    return tuple(int(component) for component in value.split("."))


name = f"kapsl-backend-onnx-{profile}-{version}-linux-x86_64.tar.gz"
archive_path = output_dir / name
manifest_path = output_dir / f"{name}.manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
expected = {
    "schema_version": 1,
    "backend": "onnx",
    "profile": profile,
    "runtime_abi": 1,
    "adapter_abi": "kapsl-backend-v1",
    "compatible_kapsl": f"={version}",
    "platform": "linux-x86_64",
    "architecture": "x86_64",
    "accelerator_profile": contract["accelerator"],
    "minimum_cuda": "12.0",
    "minimum_driver": "560.28.03",
    "execution_mode": "native",
    "entrypoint": "libkapsl_backend_ort.so",
    "priority": 200,
}
for field, value in expected.items():
    if manifest.get(field) != value:
        raise SystemExit(
            f"{manifest_path}: {field}={manifest.get(field)!r}, expected {value!r}"
        )
for forbidden in ("artifact", "download_bytes", "sha256", "signature"):
    if forbidden in manifest:
        raise SystemExit(f"{manifest_path}: handoff template contains {forbidden}")

member_digests = {}
metadata_payloads = {}
with tarfile.open(archive_path, "r:gz") as archive:
    for member in archive.getmembers():
        path = pathlib.PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts:
            raise SystemExit(f"{archive_path}: unsafe member {member.name}")
        if not member.isfile():
            continue
        if member.name in member_digests:
            raise SystemExit(f"{archive_path}: duplicate member {member.name}")
        stream = archive.extractfile(member)
        if stream is None:
            raise SystemExit(f"{archive_path}: cannot read {member.name}")
        digest = hashlib.sha256()
        metadata = bytearray()
        retain_metadata = member.name in {"backend-pack.json", "provenance.json"}
        if retain_metadata and member.size > 16 * 1024 * 1024:
            raise SystemExit(f"{archive_path}: oversized metadata {member.name}")
        observed_size = 0
        while block := stream.read(1024 * 1024):
            observed_size += len(block)
            digest.update(block)
            if retain_metadata:
                metadata.extend(block)
        if observed_size != member.size:
            raise SystemExit(f"{archive_path}: truncated member {member.name}")
        member_digests[member.name] = digest.hexdigest()
        if retain_metadata:
            metadata_payloads[member.name] = bytes(metadata)

required = (
    common_libraries
    | contract["extra"]
    | {contract["runtime"], contract["provider"], "backend-pack.json", "provenance.json"}
)
missing = sorted(required - set(member_digests))
if missing:
    raise SystemExit(f"{archive_path}: missing {', '.join(missing)}")
if cpu_runtime_name in member_digests:
    raise SystemExit(
        f"{archive_path}: carries {cpu_runtime_name}, the CPU pack's runtime name; "
        f"a {profile} pack carries {contract['runtime']}"
    )
if contract["forbidden"] in member_digests:
    raise SystemExit(f"{archive_path}: CUDA profile contains TensorRT provider")
driver_libraries = sorted(
    name
    for name in member_digests
    if re.fullmatch(r"libcuda\.so(?:\..*)?|libnvidia-[^/]+\.so(?:\..*)?", name)
)
if driver_libraries:
    raise SystemExit(
        f"{archive_path}: pack contains host driver libraries {driver_libraries}"
    )

payload = json.loads(metadata_payloads["backend-pack.json"])
for field in (
    "schema_version",
    "backend",
    "profile",
    "pack_version",
    "runtime_abi",
    "adapter_abi",
    "platform",
    "execution_mode",
    "entrypoint",
):
    if payload.get(field) != manifest.get(field):
        raise SystemExit(f"{archive_path}: payload/template mismatch for {field}")
signed_files = manifest.get("files")
if not isinstance(signed_files, dict) or set(signed_files) != set(member_digests):
    raise SystemExit(f"{manifest_path}: signed files do not exactly match archive")
for filename, digest in member_digests.items():
    if signed_files[filename] != digest:
        raise SystemExit(f"{manifest_path}: digest mismatch for {filename}")

provenance = json.loads(metadata_payloads["provenance.json"])
if provenance.get("source_repository") != "https://github.com/kapsl-runtime/kapsl-integrations":
    raise SystemExit(f"{archive_path}: unexpected source repository")
if provenance.get("source_commit") != source_ref:
    raise SystemExit(f"{archive_path}: source commit does not match checkout")
if provenance.get("adapter", {}).get("adapter_abi") != "kapsl-backend-v1":
    raise SystemExit(f"{archive_path}: provenance adapter ABI is invalid")
if provenance.get("profile", {}).get("pack") != profile:
    raise SystemExit(f"{archive_path}: provenance profile is invalid")
runtime = provenance.get("onnx_runtime", {})
if runtime.get("version") != "1.23.2":
    raise SystemExit(f"{archive_path}: provenance runtime version is invalid")
if runtime.get("distribution_url") != runtime_distribution_url:
    raise SystemExit(f"{archive_path}: provenance runtime URL is not approved")
if runtime.get("distribution_sha256") != runtime_distribution_sha256:
    raise SystemExit(f"{archive_path}: provenance runtime digest is not approved")
libraries = provenance.get("libraries")
if not isinstance(libraries, dict) or set(libraries) != {
    name for name in member_digests if ".so" in name
}:
    raise SystemExit(f"{archive_path}: provenance library closure is incomplete")
adapter_needs = libraries.get("libkapsl_backend_ort.so", {}).get("needed_libraries", [])
if contract["runtime"] not in adapter_needs:
    raise SystemExit(f"{archive_path}: the adapter does not link {contract['runtime']}")
for filename, metadata in libraries.items():
    if metadata.get("sha256") != signed_files[filename]:
        raise SystemExit(f"{archive_path}: provenance digest mismatch for {filename}")
    if metadata.get("runpath") != "$ORIGIN":
        raise SystemExit(f"{archive_path}: {filename} is not pack-local")
    if parse_glibc(metadata.get("maximum_required_glibc"), filename) > maximum_glibc:
        raise SystemExit(f"{archive_path}: {filename} exceeds GLIBC 2.35")
    for dependency in metadata.get("needed_libraries", []):
        host_library = dependency in {
            "ld-linux-x86-64.so.2",
            "libatomic.so.1",
            "libc.so.6",
            "libdl.so.2",
            "libgcc_s.so.1",
            "libgomp.so.1",
            "libm.so.6",
            "libpthread.so.0",
            "libresolv.so.2",
            "librt.so.1",
            "libstdc++.so.6",
            "libutil.so.1",
        } or re.fullmatch(
            r"libcuda\.so(?:\..*)?|libnvidia-[^/]+\.so(?:\..*)?",
            dependency,
        )
        if dependency not in libraries and not host_library:
            raise SystemExit(
                f"{archive_path}: {filename} requires unpackaged {dependency}"
            )

print(f"Accepted the certified ORT {profile} pack from {source_ref}")
PY
