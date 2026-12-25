#!/usr/bin/env bash
set -euo pipefail

# Keep the Transformers pack's pins identical across the two dependency locks,
# the packager, the pack-local bootstrap, and the release build.

cpu_lock=".github/scripts/managed-transformers-cpu.lock"
cu130_lock=".github/scripts/managed-transformers-cu130.lock"
integration_lock=".github/transformers-integration.lock"
bootstrap=".github/scripts/bootstrap-transformers-backend.sh"
packager=".github/scripts/package-linux-transformers-backend.sh"
checkout_verifier=".github/scripts/verify-transformers-integration-checkout.sh"
build_workflow=".github/workflows/build-linux-accelerators.yml"
build_inputs=".github/scripts/release_build_inputs.py"
adapter_version="0.1.0"
torch_release="2.14.1"
transformers_version="5.19.0"
sentence_transformers_version="6.3.0"

require_literal() {
  local file="$1"
  local literal="$2"
  if ! grep -Fq -- "$literal" "$file"; then
    echo "$file is missing certified release contract: $literal" >&2
    exit 1
  fi
}

require_line() {
  local file="$1"
  local line="$2"
  if ! grep -Fxq -- "$line" "$file"; then
    echo "$file is missing certified release pin: $line" >&2
    exit 1
  fi
}

# Each profile's lock pins its own PyTorch build and the same two libraries.
require_line "$cpu_lock" "torch==${torch_release}+cpu"
require_line "$cu130_lock" "torch==$torch_release"
for pin in \
  "transformers==$transformers_version" \
  "sentence-transformers==$sentence_transformers_version"; do
  require_line "$cpu_lock" "$pin"
  require_line "$cu130_lock" "$pin"
  require_literal "$bootstrap" "\"$pin\""
done
require_literal "$bootstrap" "\"cpu\": {\"torch\": \"${torch_release}+cpu\", \"cuda_runtime\": None}"
require_literal "$bootstrap" "\"cu130\": {\"torch\": \"$torch_release\", \"cuda_runtime\": \"13.0\"}"
require_literal "$bootstrap" "\"transformers\": \"$transformers_version\""
require_literal "$bootstrap" "\"sentence_transformers\": \"$sentence_transformers_version\""
require_literal "$bootstrap" "\"adapter\": \"$adapter_version\""
require_literal "$bootstrap" '--no-index'
require_literal "$bootstrap" '--constraint "$requirements_lock"'
require_literal "$bootstrap" '"$torch_requirement"'

# Every lock is a list of exact pins without duplicates.
for lock_file in "$cpu_lock" "$cu130_lock"; do
  awk -F '==' '
    /^[[:space:]]*($|#)/ { next }
    NF != 2 || $1 !~ /^[A-Za-z0-9_.-]+$/ || $2 == "" {
      print "invalid lock entry: " $0 > "/dev/stderr"
      failed = 1
      next
    }
    {
      key = tolower($1)
      gsub(/[._-]+/, "-", key)
      if (seen[key]++) {
        print "duplicate normalized package in lock: " key > "/dev/stderr"
        failed = 1
      }
    }
    END { exit failed }
  ' "$lock_file"
done

# The two profiles differ only in the PyTorch build and the CUDA libraries it
# brings.
python3 - "$cpu_lock" "$cu130_lock" <<'PY'
import re
import sys
from pathlib import Path


def pins(path):
    result = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, version = line.strip().split("==")
            result[re.sub(r"[-_.]+", "-", name).lower()] = version
    return result


cpu, cu130 = (pins(path) for path in sys.argv[1:3])
cuda_only = {name for name in cu130 if name not in cpu}
if not cuda_only or any(
    not name.startswith(("nvidia-", "cuda-")) and name != "triton" for name in cuda_only
):
    raise SystemExit(f"the cu130 lock adds more than CUDA libraries to the cpu lock: {sorted(cuda_only)}")
if set(cpu) - set(cu130):
    raise SystemExit(f"the cpu lock pins what the cu130 lock does not: {sorted(set(cpu) - set(cu130))}")
differing = {
    name: (cpu[name], cu130[name])
    for name in cpu
    if cpu[name] != cu130[name] and name != "torch"
}
if differing:
    raise SystemExit(f"the two Transformers locks disagree: {differing}")
PY

if ! grep -Exq '[0-9a-f]{40}' "$integration_lock" \
  || [ "$(grep -c . "$integration_lock")" != "1" ]; then
  echo "$integration_lock must contain exactly one lowercase 40-hex commit." >&2
  exit 1
fi

require_literal "$packager" ': "${KAPSL_TRANSFORMERS_INTEGRATIONS_REF:?'
require_literal "$packager" ': "${KAPSL_TRANSFORMERS_PACK_PROFILE:?'
require_literal "$packager" 'verify-transformers-integration-checkout.sh "$integrations_dir" "$integrations_ref"'
require_literal "$packager" 'requirements_lock=".github/scripts/managed-transformers-${profile}.lock"'
require_literal "$packager" '--constraint "$requirements_lock"'
require_literal "$packager" '--only-binary=:all:'
require_literal "$packager" "adapter_version=\"$adapter_version\""
require_literal "$packager" "torch_release=\"$torch_release\""
require_literal "$packager" "transformers_version=\"$transformers_version\""
require_literal "$packager" "sentence_transformers_version=\"$sentence_transformers_version\""
require_literal "$packager" 'torch_version="${torch_release}+cpu"'
require_literal "$packager" 'pytorch_index_url="https://download.pytorch.org/whl/cpu"'
require_literal "$packager" '"integrations_ref": "$integrations_ref"'
require_literal "$packager" '"profile": "$profile"'
# The pack's own pins and version are read from the checkout, and no wheel of
# a package the lock does not name may ship.
require_literal "$packager" 'pack_requirements="$adapter_root/pack/requirements.txt"'
require_literal "$packager" '__version__ = \"$adapter_version\"'
require_literal "$packager" 'does not pin: '
require_literal "$checkout_verifier" '^[0-9a-f]{40}$'
require_literal "$checkout_verifier" '--untracked-files=all'
require_literal "$checkout_verifier" '--ignored=matching'

# The packager puts nothing but pip into the pack's Python: every library is
# installed from the wheelhouse, under the lock, when the pack is installed.
if grep -Fq -- '-m pip install' "$packager" || grep -Fq -- 'pip wheel' "$packager"; then
  echo "$packager must not install or build packages into the pack's Python." >&2
  exit 1
fi

require_literal "$build_workflow" "$integration_lock"
require_literal "$build_workflow" 'ref: ${{ steps.transformers-integrations.outputs.ref }}'
require_literal "$build_workflow" 'verify-transformers-integration-checkout.sh kapsl-integrations-transformers "$KAPSL_TRANSFORMERS_INTEGRATIONS_REF"'
require_literal "$build_workflow" 'KAPSL_TRANSFORMERS_PACK_PROFILE: ${{ matrix.profile }}'
require_literal "$build_workflow" '.github/scripts/package-linux-transformers-backend.sh'
require_literal "$build_inputs" 'TRANSFORMERS_PROFILES = ("cpu", "cu130")'
require_literal "$build_inputs" '{"component": f"transformers-{profile}", "target": "", "profile": profile}'

# The pack is the integrations' backend contract v1 adapter: its own
# pack/package.py states the contract for the profile, the packager only adds
# the bootstrap, and the bootstrap installs the adapter next to the pack's
# Python.
require_literal "$packager" 'pack_script="$adapter_root/pack/package.py"'
require_literal "$packager" 'adapter_launcher="$adapter_root/pack/launcher.sh"'
require_literal "$packager" '.github/scripts/package-managed-adapter-pack.py'
require_literal "$packager" '--adapter "$adapter_launcher"'
require_literal "$packager" '--profile "$profile"'
require_literal "$packager" '--installed-manifest kapsl-transformers-backend.json'
require_literal "$packager" 'find python wheels adapter -type f -print0'
require_literal "$packager" 'python3 .github/scripts/check-linux-abi-ceiling.py "$payload/python"'
require_literal "$packager" 'python3 .github/scripts/check-linux-abi-ceiling.py --wheels "$payload/wheels"'
require_literal "$packager" 'archive_name="kapsl-backend-transformers-${profile}-${KAPSL_VERSION}-linux-x86_64.tar.gz"'
# Each profile also ships the pack that runs it in its container image.
require_literal "$packager" 'container_archive_name="kapsl-backend-transformers-${profile}-container-${KAPSL_VERSION}-linux-x86_64.tar.gz"'
require_literal "$packager" '--container-root "$container_root"'
require_literal "$bootstrap" 'adapter_entrypoint="bin/kapsl-transformers"'
require_literal "$bootstrap" 'cp -a "$adapter_source/." "$staging_root/"'
require_literal "$bootstrap" 'cp "${BASH_SOURCE[0]}" "$staging_root/bootstrap.sh"'
require_literal "$bootstrap" 'cp "$installed_manifest" "$staging_root/kapsl-transformers-backend.json"'
require_literal .github/scripts/package-managed-adapter-pack.py '"installer": {"kind": "bootstrap", "path": BOOTSTRAP}'
require_literal .github/scripts/package-managed-adapter-pack.py 'command += ["--profile", profile]'

if grep -Eq 'KAPSL_TRANSFORMERS_INTEGRATIONS_REF:-' "$packager" "$build_workflow"; then
  echo "Transformers release paths must not carry a fallback integrations ref." >&2
  exit 1
fi

echo "Transformers release contract tests passed."
