#!/usr/bin/env python3
"""Plan host-only release builds and validate their same-run artifact handoff."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re


VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-[0-9A-Za-z.-]+)?")
# The exact kapsl-integrations commit the managed-vLLM connector is built from.
VLLM_INTEGRATION_LOCK = Path(".github/vllm-integration.lock")
# The ONNX Runtime GPU packs a beta builds in the workflow's host-only ort-gpu
# job (outside the CUDA container matrix). Stable imports them instead.
ORT_GPU_PROFILES = ("cuda12", "tensorrt10")
# The platforms whose ONNX Runtime CPU pack every release builds natively in
# the cpu-packs job. On linux-x86_64 a beta builds it in the ort-cpu matrix
# component and stable imports it with the signed ORT release.
ORT_CPU_PLATFORMS = ("linux-aarch64", "macos-aarch64", "windows-x86_64")
# The platforms whose llama.cpp CPU pack the same job builds; linux-x86_64 is
# the llama-cpu matrix component.
LLAMA_CPU_PLATFORMS = ("linux-aarch64", "macos-aarch64", "windows-x86_64")
# The profiles of the Transformers pack, each its own matrix component:
# PyTorch's CPU-only build and its CUDA 13.0 build. Linux x86_64 only.
TRANSFORMERS_PROFILES = ("cpu", "cu130")


def flag(environ, name):
    value = environ.get(name, "false")
    if value not in ("true", "false"):
        raise ValueError(f"{name} must be true or false")
    return value == "true"


def integration_ref(lock):
    """Return the one exact commit an integration lock file pins."""
    try:
        text = lock.read_text()
    except OSError:
        raise ValueError(f"{lock.as_posix()} is missing or unreadable") from None
    if not re.fullmatch(r"[0-9a-f]{40}\n?", text):
        raise ValueError(f"{lock.as_posix()} must contain one exact lowercase 40-hex commit")
    return text.strip()


# The CUDA container each matrix component builds in. The llama.cpp packs
# build on Rocky Linux 9, the oldest Linux they must load on: linked on Ubuntu
# 22.04 they took its GCC 12 libstdc++ and needed GLIBCXX_3.4.30, which the
# RHEL 9 family lacks (engine #574). `distro` names the image in cache keys.
UBUNTU_CUDA_IMAGE = {"image": "nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04", "distro": "ubuntu2204"}
ROCKY_CUDA_IMAGE = {"image": "nvidia/cuda:12.6.3-cudnn-devel-rockylinux9", "distro": "rockylinux9"}


def components(stable, cache_only=False):
    result = [
        {"component": "engine", "target": "target", "profile": ""},
        {"component": "llama-cpu", "target": "target-llama/cpu", "profile": "cpu"},
        {"component": "llama-cuda12", "target": "target-llama/cuda12", "profile": "cuda12"},
    ]
    if not cache_only:
        result.append({"component": "vllm", "target": "", "profile": ""})
        # The stable GPU gate qualifies the signed SGLang pack of the exact
        # candidate (certify-managed-sglang-pack.sh), so stable ships it too.
        result.append({"component": "sglang", "target": "", "profile": ""})
        result.extend(
            {"component": f"transformers-{profile}", "target": "", "profile": profile}
            for profile in TRANSFORMERS_PROFILES
        )
        if not stable:
            result.append({"component": "ort-cpu", "target": "", "profile": ""})
    for item in result:
        item.update(ROCKY_CUDA_IMAGE if item["component"].startswith("llama-") else UBUNTU_CUDA_IMAGE)
    return result


def assembled_components(stable):
    """Every build part the assembly expects: the matrix plus the other jobs' packs."""
    names = [item["component"] for item in components(stable)]
    if not stable:
        names += [f"ort-{profile}" for profile in ORT_GPU_PROFILES]
    names += [f"ort-cpu-{platform}" for platform in ORT_CPU_PLATFORMS]
    names += [f"llama-cpu-{platform}" for platform in LLAMA_CPU_PLATFORMS]
    return names


def plan(environ, manifest, vllm_lock):
    stable = flag(environ, "STABLE_RELEASE")
    cache_only = flag(environ, "CACHE_ONLY")
    if environ.get("RELEASE_CHANNEL") not in ("stable", "beta"):
        raise ValueError("RELEASE_CHANNEL must be stable or beta")
    version = environ.get("RELEASE_VERSION", "")
    cargo_match = re.search(r'^version\s*=\s*"([^"]+)"', manifest.read_text(), re.MULTILINE)
    if not cargo_match:
        raise ValueError("Runtime Cargo version is missing")
    if cache_only:
        if environ.get("GITHUB_REF") != "refs/heads/main" or stable:
            raise ValueError("Cache-only builds are restricted to main and cannot qualify a release")
        version = cargo_match[1]
    else:
        # Every build that is not cache-only packages managed vLLM, so a
        # malformed pin fails here rather than after the component fan-out.
        integration_ref(vllm_lock)
    if not VERSION.fullmatch(version):
        raise ValueError("Release version is invalid")
    if stable and (
        environ.get("GITHUB_EVENT_NAME") != "push"
        or environ.get("GITHUB_REF_TYPE") != "tag"
        or environ.get("GITHUB_REF_NAME") != f"v{version}"
        or version != cargo_match[1]
        or "-" in version
        or environ["RELEASE_CHANNEL"] != "stable"
    ):
        raise ValueError("Stable build requires the exact official tag and matching Cargo version")
    return version, {"include": components(stable, cache_only)}


def image_records(paths):
    """The images job backend-images staged, by `backend/profile`, from the
    records build-backend-image.sh wrote. generate-backend-index.py checks
    that each image is pinned by digest."""
    records = {}
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        image, size = record.get("image"), record.get("image_bytes")
        if not isinstance(image, str) or not image:
            raise ValueError(f"{path.name} names no staged image")
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise ValueError(f"{path.name} names no image size")
        key = f"{record.get('backend')}/{record.get('profile')}"
        if key in records:
            raise ValueError(f"Two image records for {key}")
        records[key] = {"image": image, "image_bytes": size}
    return records


def place_images(templates, records):
    """Name in each container pack's template the image it runs in.

    package-managed-adapter-pack.py leaves {"image_record": "<backend>/<profile>"}
    there, the pack whose image it is, and may size the container's /dev/shm
    next to it ("shm_bytes"), which stays. Returns the templates whose image
    has no record: that image failed to build or to stage, and those packs
    stay out of the release."""
    missing = []
    for path in templates:
        template = json.loads(path.read_text(encoding="utf-8"))
        container = template.get("container")
        if container is None:
            continue
        if not isinstance(container, dict) or not (
            {"image_record"} <= set(container) <= {"image_record", "shm_bytes"}
        ):
            raise ValueError(f"{path.name} names its container image before the release does")
        image = records.get(container["image_record"])
        if image is None:
            missing.append(path)
            continue
        template["container"] = dict(image)
        if "shm_bytes" in container:
            template["container"]["shm_bytes"] = container["shm_bytes"]
        path.write_text(json.dumps(template, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return missing


def assemble(root, output, version, commit, stable, images=None):
    """Move the release's files from `root` to `output` once they all check
    out. `images` holds the image records of job backend-images. Returns the
    container packs left out because their image has no record."""
    if not VERSION.fullmatch(version) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Invalid release version or source commit")
    expected = {f"build-cuda-{name}-{commit}" for name in assembled_components(stable)}
    if {path.name for path in root.iterdir()} != expected:
        raise ValueError("Downloaded component set does not match the release plan")
    if output.exists() and (output.is_symlink() or any(output.iterdir())):
        raise ValueError("Assembly destination must be empty")
    files = {}
    for directory in sorted(root.iterdir()):
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Component must be a real directory")
        entries = list(directory.iterdir())
        if not entries:
            raise ValueError("A release component is empty")
        for source in entries:
            if source.is_symlink() or not source.is_file():
                raise ValueError("Component contains a non-regular file")
            if source.name in files:
                raise ValueError(f"Duplicate component output: {source.name}")
            if f"-{version}-" not in source.name or not source.name.endswith(
                (".tar.gz", ".tar.gz.sha256", ".tar.gz.manifest.json")
            ):
                raise ValueError(f"Unexpected or wrong-version component output: {source.name}")
            files[source.name] = source
        for archive in (path for path in entries if path.name.endswith(".tar.gz")):
            if not directory.name.startswith("build-cuda-engine-"):
                manifest = archive.with_name(archive.name + ".manifest.json")
                if not manifest.is_file() or manifest.is_symlink():
                    raise ValueError(f"Missing backend manifest: {archive.name}")
            checksum = archive.with_name(archive.name + ".sha256")
            if not checksum.is_file() or checksum.is_symlink():
                raise ValueError(f"Missing archive checksum: {archive.name}")
            match = re.fullmatch(r"([0-9a-f]{64})\s+\*?(?:dist/)?([^/\r\n]+)\s*", checksum.read_text())
            if not match or match[2] != archive.name:
                raise ValueError(f"Invalid archive checksum record: {archive.name}")
            digest = hashlib.sha256()
            with archive.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
            if digest.hexdigest() != match[1]:
                raise ValueError(f"Archive checksum mismatch: {archive.name}")
        if not any(path.name.endswith(".tar.gz") for path in entries):
            raise ValueError("Component contains no archives")
    records = image_records(sorted(images.glob("*.image.json"))) if images and images.is_dir() else {}
    templates = [source for name, source in sorted(files.items()) if name.endswith(".manifest.json")]
    left_out = []
    for template in place_images(templates, records):
        archive = template.name.removesuffix(".manifest.json")
        for name in (archive, archive + ".sha256", template.name):
            del files[name]
        left_out.append(archive)
    # Validate everything before moving anything. Moving on the same filesystem
    # avoids doubling the multi-GB payload on disk during assembly.
    output.mkdir(parents=True, exist_ok=True)
    for name, source in files.items():
        source.replace(output / name)
    return left_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble", type=Path)
    parser.add_argument("--images", type=Path, help="the image records of job backend-images")
    parser.add_argument("--output", type=Path, default=Path("dist"))
    args = parser.parse_args()
    try:
        if args.assemble:
            left_out = assemble(args.assemble, args.output, os.environ["RELEASE_VERSION"],
                                os.environ["GITHUB_SHA"], flag(os.environ, "STABLE_RELEASE"), args.images)
            lines = [f"- `{archive}`: its image did not build or stage (job backend-images)"
                     for archive in left_out]
            if lines:
                print("Container packs left out of the release:", *lines, sep="\n")
                if os.environ.get("GITHUB_STEP_SUMMARY"):
                    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
                        summary.write("\n".join(["### Container packs left out of the release", "", *lines, ""]))
        else:
            version, matrix = plan(os.environ, Path("kapsl-runtime/crates/kapsl-cli/Cargo.toml"),
                                   VLLM_INTEGRATION_LOCK)
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
                output.write(f"version={version}\nmatrix={json.dumps(matrix)}\n")
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
