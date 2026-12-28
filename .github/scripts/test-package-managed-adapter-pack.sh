#!/usr/bin/env bash
set -euo pipefail

# Exercise package-managed-adapter-pack.py against a stand-in for an adapter's
# pack/package.py: the payload gets the adapter's backend-pack.json and files,
# the template keeps every contract field the adapter states and adds the
# bootstrap installer and every file the bootstrap installs, and the backend
# index generator accepts it.

test_root="$(mktemp -d)"
cleanup() {
  rm -rf "$test_root"
}
trap cleanup EXIT INT TERM

helper=.github/scripts/package-managed-adapter-pack.py
payload="$test_root/payload"
template="$test_root/dist/kapsl-backend-test.tar.gz.manifest.json"
mkdir -p "$payload/python/bin" "$payload/wheels" "$payload/licenses"
printf '#!/bin/sh\n' > "$payload/python/bin/python3.12"
python3 - "$payload/wheels/fixture-1.0-py3-none-any.whl" <<'PY'
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1], "w") as wheel:
    wheel.writestr("fixture/__init__.py", "VALUE = 1\n" * 100)
PY
cp LICENSE NOTICE "$payload/licenses/"
printf '#!/usr/bin/env bash\n' > "$payload/bootstrap.sh"
printf '{"schema_version": 1}\n' > "$payload/installed-manifest.json"
printf 'adapter binary\n' > "$test_root/adapter"

# Writes what integrations/managed-adapter/packaging/managed_pack.py writes.
# FAKE_EXECUTION_MODE turns it into a pack the helper must refuse, and so does
# FAKE_PROFILE when the helper asked for another profile.
cat > "$test_root/package.py" <<'PY'
import argparse
import hashlib
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--kapsl-version", required=True)
parser.add_argument("--profile", default="cu130")
args = parser.parse_args()
fields = {
    "schema_version": 1, "backend": "test",
    "profile": os.environ.get("FAKE_PROFILE", args.profile), "pack_version": "0.1.0",
    "runtime_abi": 1, "adapter_abi": "kapsl-managed-v1", "platform": "linux-x86_64",
    "architecture": "x86_64", "compatible_kapsl": f"={args.kapsl_version}",
    "accelerator_profile": "cuda", "minimum_cuda": "13.0",
    "execution_mode": os.environ.get("FAKE_EXECUTION_MODE", "managed"), "kv_mode": "native",
    "entrypoint": "bin/kapsl-test-adapter", "formats": ["safetensors"], "tasks": ["generate"],
    "installer": {"kind": "extract"}, "priority": 7,
    "licenses": [{"name": "Apache-2.0", "path": "LICENSE"}],
}
payload = {key: fields[key] for key in (
    "schema_version", "backend", "profile", "pack_version", "runtime_abi", "adapter_abi",
    "platform", "execution_mode", "entrypoint", "formats", "tasks")}
files = {
    "bin/kapsl-test-adapter": args.adapter.read_bytes(),
    "LICENSE": b"adapter license\n",
    "NOTICE": b"adapter notice\n",
    "backend-pack.json": (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
}
for name, data in files.items():
    path = args.out / "root" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
(args.out / "root/bin/kapsl-test-adapter").chmod(0o755)
manifest = {
    **fields,
    "installed_bytes": sum(len(data) for data in files.values()),
    "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
}
(args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
PY

run_helper() { # extra arguments, e.g. --profile cpu
  python3 "$helper" \
    --package-script "$test_root/package.py" \
    --adapter "$test_root/adapter" \
    --kapsl-version 9.9.9 \
    --payload "$payload" \
    --installed-manifest kapsl-test-backend.json \
    --template "$template" \
    "$@"
}

run_helper

python3 - "$payload" "$template" <<'PY'
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

payload, template_path = Path(sys.argv[1]), Path(sys.argv[2])
template = json.loads(template_path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


files = template["files"]
assert set(files) == {
    "bin/kapsl-test-adapter", "LICENSE", "NOTICE", "backend-pack.json", "bootstrap.sh",
    "bin/python", "kapsl-test-backend.json", "licenses/LICENSE", "licenses/NOTICE",
}, sorted(files)
# The adapter's own files go under adapter/, its payload manifest at the root.
for name in ("bin/kapsl-test-adapter", "LICENSE", "NOTICE"):
    assert files[name] == sha(payload / "adapter" / name), name
assert os.access(payload / "adapter/bin/kapsl-test-adapter", os.X_OK)
assert not (payload / "adapter/backend-pack.json").exists()
assert files["backend-pack.json"] == sha(payload / "backend-pack.json")
# The files the bootstrap adds.
assert files["bootstrap.sh"] == sha(payload / "bootstrap.sh")
assert files["bin/python"] == sha(payload / "python/bin/python3.12")
assert files["kapsl-test-backend.json"] == sha(payload / "installed-manifest.json")
assert files["licenses/LICENSE"] == sha(payload / "licenses/LICENSE")
assert template["installer"] == {"kind": "bootstrap", "path": "bootstrap.sh"}
assert [notice["path"] for notice in template["licenses"]] == [
    "LICENSE", "licenses/LICENSE", "licenses/NOTICE"]
# Every contract field is the adapter's.
for key, value in {"execution_mode": "managed", "adapter_abi": "kapsl-managed-v1",
                   "kv_mode": "native", "priority": 7, "compatible_kapsl": "=9.9.9",
                   "pack_version": "0.1.0", "entrypoint": "bin/kapsl-test-adapter"}.items():
    assert template[key] == value, (key, template[key])
# The Python, the expanded wheel and the adapter all fit.
assert template["installed_bytes"] >= 1000 + len(b"adapter binary\n")

spec = importlib.util.spec_from_file_location(
    "generate_backend_index", ".github/scripts/generate-backend-index.py")
index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(index)
index.validate_template(template, template_path)
index.validate_payload(template, json.loads((payload / "backend-pack.json").read_text()), template_path)
PY

expect_refusal() { # message, extra arguments
  local message="$1"
  shift
  set +e
  run_helper "$@" >"$test_root/refusal.log" 2>&1
  status=$?
  set -e
  if [ "$status" -eq 0 ]; then
    echo "$message" >&2
    exit 1
  fi
}

reset_payload() {
  rm -rf "$payload/adapter" "$payload/backend-pack.json" "$template"
}

# A payload that already holds an adapter is not packaged twice.
expect_refusal "package-managed-adapter-pack.py packaged a payload twice."
grep -qF 'already holds an adapter' "$test_root/refusal.log"

# A pack that is not a managed pack is refused.
reset_payload
export FAKE_EXECUTION_MODE=external
expect_refusal "package-managed-adapter-pack.py accepted an external pack."
unset FAKE_EXECUTION_MODE
grep -qF 'not a managed pack' "$test_root/refusal.log"
test ! -e "$template"

# --profile reaches the adapter's pack/package.py, and the template is that
# profile's.
reset_payload
run_helper --profile cpu
grep -qF '"profile": "cpu"' "$template"
grep -qF '"profile": "cpu"' "$payload/backend-pack.json"

# A pack/package.py that answers with another profile is refused.
reset_payload
export FAKE_PROFILE=cu130
expect_refusal "package-managed-adapter-pack.py accepted another profile than the one asked for." --profile cpu
unset FAKE_PROFILE
grep -qF 'is profile cu130, not cpu' "$test_root/refusal.log"
test ! -e "$template"

# --container-root also lays out the pack that runs this one in its container
# image: an entrypoint that starts the image's install of the pack, the payload
# manifest and the notices. Its template waits for the release to name the
# image, and the index generator takes it once that is done.
reset_payload
container_root="$test_root/container"
container_template="$test_root/dist/kapsl-backend-test-container.tar.gz.manifest.json"
run_helper --profile cpu --container-root "$container_root" --container-template "$container_template"
python3 - "$container_root" "$container_template" "$template" "$test_root" <<'PY'
import hashlib
import importlib.util
import json
import os
import sys
import tarfile
from pathlib import Path

root, template_path, process_path, scratch = (Path(argument) for argument in sys.argv[1:5])
template = json.loads(template_path.read_text(encoding="utf-8"))
process = json.loads(process_path.read_text(encoding="utf-8"))
files = template["files"]
assert set(files) == {"bin/kapsl-test-adapter", "backend-pack.json", "LICENSE", "NOTICE",
                      "licenses/LICENSE", "licenses/NOTICE"}, sorted(files)
for name, digest in files.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
assert sorted(str(path.relative_to(root)).replace(os.sep, "/") for path in root.rglob("*") if path.is_file()) \
    == sorted(files)
entrypoint = root / "bin/kapsl-test-adapter"
assert os.access(entrypoint, os.X_OK)
# The launcher names the pack it belongs to: the adapter in the image would
# name itself by the pack it was installed from.
assert 'exec /opt/kapsl/backend/bin/kapsl-test-adapter --kapsl-pack-profile=cpu-container "$@"\n' \
    in entrypoint.read_text(), entrypoint.read_text()
payload = json.loads((root / "backend-pack.json").read_text(encoding="utf-8"))
assert payload["profile"] == template["profile"] == "cpu-container", (payload, template["profile"])
assert template["installer"] == {"kind": "extract"}
assert template["container"] == {"image_record": "test/cpu"}
assert template["installed_bytes"] == sum((root / name).stat().st_size for name in files)
assert [notice["path"] for notice in template["licenses"]] == ["LICENSE", "licenses/LICENSE", "licenses/NOTICE"]
# The contract is the pack's own: only the identity, the files and the image differ.
for key in set(process) | set(template):
    if key not in ("profile", "installer", "installed_bytes", "files", "licenses", "container"):
        assert template.get(key) == process.get(key), key

spec = importlib.util.spec_from_file_location(
    "generate_backend_index", ".github/scripts/generate-backend-index.py")
index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(index)
try:
    index.validate_template(template, template_path)
except SystemExit as error:
    assert "the release names the image of a container pack" in str(error), error
else:
    raise AssertionError("the index generator signed a container pack without its image")
template["container"] = {"image": "ghcr.io/kapsl-runtime/kapsl-backend@sha256:" + "4" * 64, "image_bytes": 1}
index.validate_template(template, template_path)
index.validate_payload(template, payload, template_path)
archive = scratch / "container.tar.gz"
with tarfile.open(archive, "w:gz") as bundle:
    bundle.add(root, arcname=".")
index.validate_extract_file_hashes(template, archive)
assert index.payload_manifest(archive) == payload
PY

# The two container options go together.
reset_payload
rm -rf "$container_root" "$container_template"
expect_refusal "package-managed-adapter-pack.py took --container-root alone." --container-root "$container_root"
grep -qF 'go together' "$test_root/refusal.log"
test ! -e "$container_root"

# --container-shm-bytes sizes the /dev/shm of the container pack, and of no
# other pack.
reset_payload
run_helper --profile cpu --container-root "$container_root" --container-template "$container_template" \
  --container-shm-bytes 2147483648
python3 - "$container_template" "$template" <<'PY'
import json
import sys

container, process = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:3])
assert container["container"] == {"image_record": "test/cpu", "shm_bytes": 2147483648}, container["container"]
assert "container" not in process
PY
reset_payload
rm -rf "$container_root" "$container_template"
expect_refusal "package-managed-adapter-pack.py sized the /dev/shm of a pack that runs in no container." \
  --container-shm-bytes 2147483648
grep -qF -- '--container-shm-bytes' "$test_root/refusal.log"
reset_payload
expect_refusal "package-managed-adapter-pack.py took a /dev/shm of no size." \
  --profile cpu --container-root "$container_root" --container-template "$container_template" \
  --container-shm-bytes 0
grep -qF -- '--container-shm-bytes' "$test_root/refusal.log"
test ! -e "$container_root"

echo "Managed adapter pack packaging tests passed."
