#!/usr/bin/env python3
"""Put a managed adapter (backend contract v1) into a bootstrap payload.

package-linux-vllm-backend.sh, package-linux-sglang-backend.sh and
package-linux-transformers-backend.sh lay out the certified Python environment
in PAYLOAD (python/, wheels/, licenses/, bootstrap.sh,
installed-manifest.json). This script runs the adapter's own pack/package.py
from the certified kapsl-integrations checkout and then:

  PAYLOAD/backend-pack.json  the adapter's payload manifest, unchanged
  PAYLOAD/adapter/           every other file the adapter's pack installs; the
                             bootstrap copies it into the installed tree
  TEMPLATE                   the adapter's manifest, installed by bootstrap.sh:
                             the integrations repository owns every contract
                             field, the release adds only the installer, the
                             files the bootstrap installs, their size, and
                             Kapsl's own license notices

  package-managed-adapter-pack.py --package-script PACKAGE_PY --adapter BIN
      [--profile PROFILE] --kapsl-version V --payload PAYLOAD
      --installed-manifest NAME --template TEMPLATE
      [--container-root DIR --container-template TEMPLATE
       [--container-shm-bytes BYTES]]

--profile is for a pack that comes in several profiles (the Transformers
pack: cpu, cu130): it is handed to pack/package.py, which must answer with
that profile.

--container-root also lays out the pack that runs this one in its container
image, profile <profile>-container. The image (docker/backend/Dockerfile)
holds this pack as bootstrap.sh installs it, at /opt/kapsl/backend, so the
container pack holds only an entrypoint that starts the image's, its payload
manifest and the notices. The entrypoint tells the adapter the profile of the
pack that started it (--kapsl-pack-profile), since the engine knows the
adapter by that one. --container-shm-bytes sizes the container's /dev/shm for
a backend that shares memory between its own processes. Its template names
the image to run as {"image_record": "<backend>/<profile>"}: the release puts
the image of this pack there, by digest, once it is built
(release_build_inputs.py), and the index generator refuses the pack until
then.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PAYLOAD_MANIFEST = "backend-pack.json"
BOOTSTRAP = "bootstrap.sh"
KAPSL_LICENSES = (
    {"name": "Kapsl", "path": "licenses/LICENSE"},
    {"name": "Kapsl notices", "path": "licenses/NOTICE"},
)
# Where the container image of a pack holds the pack, installed.
IMAGE_INSTALL_ROOT = "/opt/kapsl/backend"
# What a launcher puts before the engine's protocol argument to tell an
# adapter the profile of the pack that started it (kapsl-managed-adapter).
PACK_PROFILE_ARGUMENT = "--kapsl-pack-profile="
# An entrypoint or a profile that a shell reads as one plain word.
SHELL_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/+-]*")


class PackError(Exception):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def run_package_script(
    package_script: Path, adapter: Path, profile: str | None, kapsl_version: str, out: Path
) -> dict:
    # The integrations checkout must stay byte-identical to its commit.
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    command = [
        sys.executable, "-B", str(package_script),
        "--adapter", str(adapter), "--out", str(out), "--kapsl-version", kapsl_version,
    ]
    if profile is not None:
        command += ["--profile", profile]
    subprocess.run(command, check=True, env=env)
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def installed_bytes(payload: Path, adapter_files: list[Path], extra: list[Path]) -> int:
    """An upper bound on the bootstrapped tree: the Python, every wheel
    expanded, the adapter, and the small files the bootstrap adds."""
    total = sum(path.stat().st_size for path in (payload / "python").rglob("*") if path.is_file())
    for wheel in (payload / "wheels").glob("*.whl"):
        with zipfile.ZipFile(wheel) as archive:
            total += sum(item.file_size for item in archive.infolist() if not item.is_dir())
    return total + sum(path.stat().st_size for path in [*adapter_files, *extra])


def container_pack(manifest: dict, root: Path, payload: Path, out: Path, template_path: Path,
                   shm_bytes: int | None = None) -> dict:
    """Lay out the pack that runs `manifest`'s pack in its container image
    and write its template. `root` holds the adapter's pack, `payload` the
    Kapsl notices."""
    entrypoint = manifest["entrypoint"]
    profile = f"{manifest['profile']}-container"
    # Both go into a shell script as they are.
    for name, value in (("entrypoint", entrypoint), ("profile", profile)):
        if not SHELL_SAFE.fullmatch(value):
            raise PackError(f"the {name} {value!r} cannot go into the container pack's launcher")
    payload_manifest = json.loads((root / PAYLOAD_MANIFEST).read_text(encoding="utf-8"))
    payload_manifest["profile"] = profile
    launcher = (
        "#!/bin/sh\n"
        "# Kapsl runs this in the pack's container image, which holds the pack as\n"
        "# its bootstrap installs it. The adapter there names itself by that pack's\n"
        "# profile unless it is told which pack started it.\n"
        f'exec {IMAGE_INSTALL_ROOT}/{entrypoint} {PACK_PROFILE_ARGUMENT}{profile} "$@"\n'
    )
    contents = {
        entrypoint: (launcher.encode(), 0o755),
        PAYLOAD_MANIFEST: ((json.dumps(payload_manifest, indent=2, sort_keys=True) + "\n").encode(), 0o644),
    }
    # The adapter's notices: the files at the top of its pack. Its code is in
    # the image.
    for name in manifest["files"]:
        if "/" not in name and name not in contents:
            contents[name] = ((root / name).read_bytes(), 0o644)
    for notice in KAPSL_LICENSES:
        contents[notice["path"]] = ((payload / notice["path"]).read_bytes(), 0o644)
    for name, (data, mode) in contents.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)
    licenses = list(manifest["licenses"])
    licenses.extend(notice for notice in KAPSL_LICENSES if notice not in licenses)
    template = {
        **manifest,
        "profile": profile,
        "installer": {"kind": "extract"},
        "installed_bytes": sum(len(data) for data, _ in contents.values()),
        "files": {name: hashlib.sha256(data).hexdigest() for name, (data, _) in sorted(contents.items())},
        "licenses": licenses,
        "container": {
            "image_record": f"{manifest['backend']}/{manifest['profile']}",
            **({} if shm_bytes is None else {"shm_bytes": shm_bytes}),
        },
    }
    template_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.write_text(json.dumps(template, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return template


def package(args: argparse.Namespace) -> dict:
    payload: Path = args.payload
    for required in ("python/bin/python3.12", "wheels", "licenses/LICENSE", "licenses/NOTICE",
                     BOOTSTRAP, "installed-manifest.json"):
        if not (payload / required).exists():
            raise PackError(f"the payload has no {required}")
    if (payload / PAYLOAD_MANIFEST).exists() or (payload / "adapter").exists():
        raise PackError(f"{payload} already holds an adapter")
    if args.template.exists():
        raise PackError(f"refusing to overwrite {args.template}")
    if (args.container_root is None) != (args.container_template is None):
        raise PackError("--container-root and --container-template go together")
    if args.container_root is not None:
        if args.container_root.exists() or args.container_template.exists():
            raise PackError(f"refusing to overwrite {args.container_root} or {args.container_template}")
    if args.container_shm_bytes is not None and (args.container_root is None or args.container_shm_bytes < 1):
        raise PackError("--container-shm-bytes is a positive size, for the pack of --container-root")

    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        manifest = run_package_script(
            args.package_script, args.adapter, args.profile, args.kapsl_version, out)
        if manifest.get("execution_mode") != "managed":
            raise PackError("the adapter's pack is not a managed pack")
        if args.profile is not None and manifest.get("profile") != args.profile:
            raise PackError(
                f"the adapter's pack is profile {manifest.get('profile')}, not {args.profile}")
        if manifest.get("platform") != "linux-x86_64":
            raise PackError(f"the adapter's pack is for {manifest.get('platform')}, not linux-x86_64")
        if manifest.get("installer", {"kind": "extract"}) != {"kind": "extract"}:
            raise PackError("the adapter's pack already names an installer")
        root = out / "root"
        adapter_files = []
        for name, digest in sorted(manifest["files"].items()):
            source = root / name
            if sha256(source) != digest:
                raise PackError(f"{name} does not match the adapter's manifest")
            if name == PAYLOAD_MANIFEST:
                shutil.copy2(source, payload / PAYLOAD_MANIFEST)
                continue
            target = payload / "adapter" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            adapter_files.append(target)
        if args.container_root is not None:
            container = container_pack(manifest, root, payload, args.container_root, args.container_template,
                                       args.container_shm_bytes)
            print(f"{container['backend']} {container['profile']}: entrypoint {container['entrypoint']}, "
                  f"runs in the image of {container['container']['image_record']}")

    installed_manifest = payload / "installed-manifest.json"
    # What the bootstrap adds to the adapter's own files, as installed.
    added = {
        BOOTSTRAP: payload / BOOTSTRAP,
        "bin/python": payload / "python/bin/python3.12",
        args.installed_manifest: installed_manifest,
        "licenses/LICENSE": payload / "licenses/LICENSE",
        "licenses/NOTICE": payload / "licenses/NOTICE",
    }
    files = dict(manifest["files"])
    for name, path in added.items():
        if name in files:
            raise PackError(f"the adapter's pack already installs {name}")
        files[name] = sha256(path)
    licenses = list(manifest["licenses"])
    licenses.extend(notice for notice in KAPSL_LICENSES if notice not in licenses)
    extra = [payload / PAYLOAD_MANIFEST, payload / BOOTSTRAP, installed_manifest,
             payload / "licenses/LICENSE", payload / "licenses/NOTICE"]
    template = {
        **manifest,
        "installer": {"kind": "bootstrap", "path": BOOTSTRAP},
        "installed_bytes": installed_bytes(payload, adapter_files, extra),
        "files": dict(sorted(files.items())),
        "licenses": licenses,
    }
    args.template.parent.mkdir(parents=True, exist_ok=True)
    args.template.write_text(json.dumps(template, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return template


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package-script", type=Path, required=True, help="the adapter's pack/package.py")
    parser.add_argument("--adapter", type=Path, required=True,
                        help="the built adapter binary, or the launcher of a Python adapter")
    parser.add_argument("--profile", help="the profile to package, for a pack that has several")
    parser.add_argument("--kapsl-version", required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--installed-manifest", required=True,
                        help="where bootstrap.sh installs installed-manifest.json, e.g. kapsl-vllm-backend.json")
    parser.add_argument("--template", type=Path, required=True, help="the release manifest template to write")
    parser.add_argument("--container-root", type=Path,
                        help="where to lay out the pack that runs this one in its container image")
    parser.add_argument("--container-template", type=Path, help="that pack's release manifest template")
    parser.add_argument("--container-shm-bytes", type=int,
                        help="the size of that pack's /dev/shm, for a backend that shares memory between its processes")
    args = parser.parse_args()
    try:
        template = package(args)
    except (PackError, OSError, KeyError, subprocess.CalledProcessError) as error:
        print(f"package-managed-adapter-pack: {error}", file=sys.stderr)
        return 1
    print(f"{template['backend']} {template['profile']} {template['pack_version']}: "
          f"entrypoint {template['entrypoint']}, {template['installed_bytes']} installed bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
