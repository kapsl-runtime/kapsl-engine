#!/usr/bin/env bash
set -euo pipefail

# Install one profile of the Transformers backend from its offline wheelhouse
# into TARGET_ROOT, check every pinned version, and swap it in atomically.

if [ "$#" -ne 2 ]; then
  echo "usage: bootstrap-transformers-backend.sh BOOTSTRAP_ROOT TARGET_ROOT" >&2
  exit 2
fi

bootstrap_root="$(cd "$1" && pwd)"
target_root="$2"
python_source="$bootstrap_root/python"
wheelhouse="$bootstrap_root/wheels"
checksums="$bootstrap_root/SHA256SUMS"
requirements_lock="$bootstrap_root/requirements.lock"
installed_manifest="$bootstrap_root/installed-manifest.json"
# The backend contract v1 adapter Kapsl starts, with its notices: a launcher
# and the Python packages it runs.
adapter_source="$bootstrap_root/adapter"
adapter_entrypoint="bin/kapsl-transformers"
adapter_package="lib/kapsl_transformers_adapter/__init__.py"

for required in \
  "$python_source/bin/python3.12" \
  "$adapter_source/$adapter_entrypoint" \
  "$adapter_source/$adapter_package" \
  "$requirements_lock" \
  "$installed_manifest" \
  "$checksums"; do
  if [ ! -e "$required" ]; then
    echo "Incomplete Transformers bootstrap: missing $required" >&2
    exit 1
  fi
done
if [ ! -d "$wheelhouse" ]; then
  echo "Incomplete Transformers bootstrap: missing $wheelhouse" >&2
  exit 1
fi

if [ ! -x "$adapter_source/$adapter_entrypoint" ]; then
  echo "Incomplete Transformers bootstrap: $adapter_entrypoint is not executable" >&2
  exit 1
fi

(cd "$bootstrap_root" && sha256sum --check SHA256SUMS)

target_parent="$(dirname "$target_root")"
target_name="$(basename "$target_root")"
mkdir -p "$target_parent"
staging_root="$(mktemp -d "$target_parent/.${target_name}.install.XXXXXX")"
backup_root=""

cleanup() {
  if [ -n "$staging_root" ] && [ -d "$staging_root" ]; then
    rm -rf "$staging_root"
  fi
  if [ -n "$backup_root" ] && [ -d "$backup_root" ] && [ ! -e "$target_root" ]; then
    mv "$backup_root" "$target_root"
  fi
}
trap cleanup EXIT INT TERM

cp -a "$python_source/." "$staging_root/"
# The launcher finds the pack's Python as bin/python and the adapter in lib/.
cp -a "$adapter_source/." "$staging_root/"
# The signed pack lists its installer among the installed files.
cp "${BASH_SOURCE[0]}" "$staging_root/bootstrap.sh"
if [ -d "$bootstrap_root/licenses" ]; then
  cp -a "$bootstrap_root/licenses" "$staging_root/licenses"
fi
ln -sfn python3.12 "$staging_root/bin/python3"
ln -sfn python3.12 "$staging_root/bin/python"

staging_python="$staging_root/bin/python"
# The profile decides the PyTorch build: the CPU-only one, or the one for
# CUDA 13.0. The manifest must carry this script's own pins for its profile.
torch_requirement="$("$staging_python" - "$installed_manifest" <<'PY'
import json
import re
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
profiles = {
    "cpu": {"torch": "2.14.1+cpu", "cuda_runtime": None},
    "cu130": {"torch": "2.14.1", "cuda_runtime": "13.0"},
}
profile = manifest.get("profile")
if profile not in profiles:
    raise SystemExit(
        f"Transformers installed manifest names profile {profile!r}, expected cpu or cu130"
    )
expected = {
    "schema_version": 1,
    "python": "3.12.3",
    **profiles[profile],
    "transformers": "5.19.0",
    "sentence_transformers": "6.3.0",
    "adapter": "0.1.0",
}
actual = {key: manifest.get(key) for key in expected}
if actual != expected:
    raise SystemExit(
        f"Transformers installed manifest mismatch: {actual!r} != {expected!r}"
    )
ref = manifest.get("integrations_ref")
if not isinstance(ref, str) or re.fullmatch(r"[0-9a-f]{40}", ref) is None:
    raise SystemExit(
        "Transformers installed manifest integrations_ref must be an exact "
        f"lowercase 40-hex commit, got {ref!r}"
    )
print(f"torch=={expected['torch']}")
PY
)"
"$staging_python" -m pip install \
  --disable-pip-version-check \
  --no-cache-dir \
  --no-index \
  --find-links "$wheelhouse" \
  --constraint "$requirements_lock" \
  "$torch_requirement" \
  "transformers==5.19.0" \
  "sentence-transformers==6.3.0"
"$staging_python" -m pip check

# What is installed must be what the manifest says. Importing the adapter's
# identity needs the standard library only; torch is imported for its build,
# which needs no GPU.
KAPSL_TRANSFORMERS_INSTALLED_MANIFEST="$installed_manifest" \
  PYTHONPATH="$staging_root/lib" \
  "$staging_python" <<'PY'
import importlib.metadata as md
import json
import os
import platform
from pathlib import Path

import torch
from kapsl_transformers_adapter import identity

manifest = json.loads(
    Path(os.environ["KAPSL_TRANSFORMERS_INSTALLED_MANIFEST"]).read_text(encoding="utf-8")
)
actual = {
    "python": platform.python_version(),
    "torch": md.version("torch"),
    "cuda_runtime": torch.version.cuda,
    "transformers": md.version("transformers"),
    "sentence_transformers": md.version("sentence-transformers"),
    "adapter": identity.PACK_VERSION,
    "backend": identity.BACKEND,
    "profile_known_to_adapter": manifest["profile"] in identity.PROFILES,
}
expected = {key: manifest[key] for key in actual if key in manifest} | {
    "backend": "transformers",
    "profile_known_to_adapter": True,
}
if actual != expected:
    raise SystemExit(f"Transformers bundle mismatch: {actual!r} != {expected!r}")
print(json.dumps(actual, sort_keys=True))
PY

# pip-generated entry points embed the temporary absolute prefix. An env-based
# shebang stays relocatable after the atomic rename below.
while IFS= read -r script; do
  if [ "$(head -c 2 "$script" 2>/dev/null || true)" != '#!' ]; then
    continue
  fi
  first_line="$(head -n 1 "$script")"
  case "$first_line" in
    '#!'*python*) sed -i '1c #!/usr/bin/env python3' "$script" ;;
  esac
done < <(find "$staging_root/bin" -maxdepth 1 -type f -perm -u+x -print)

find "$staging_root" -type d -name __pycache__ -prune -exec rm -rf {} +
find "$staging_root" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete

cp "$installed_manifest" "$staging_root/kapsl-transformers-backend.json"

if [ -e "$target_root" ]; then
  backup_root="$(mktemp -d "$target_parent/.${target_name}.previous.XXXXXX")"
  rmdir "$backup_root"
  mv "$target_root" "$backup_root"
fi
mv "$staging_root" "$target_root"
staging_root=""
if [ -n "$backup_root" ] && [ -d "$backup_root" ]; then
  rm -rf "$backup_root"
fi
backup_root=""
trap - EXIT INT TERM

echo "Installed the Transformers backend at $target_root"
