#!/usr/bin/env bash
set -euo pipefail

# Exercise bootstrap-transformers-backend.sh against a fake Python and a
# stand-in adapter: a good install of each profile, a mismatched manifest that
# must leave the previous install in place, and a tampered adapter or
# wheelhouse that must be refused.

test_root="$(mktemp -d)"
cleanup() {
  rm -rf "$test_root"
}
trap cleanup EXIT INT TERM

bootstrap_root="$test_root/bootstrap"
target_root="$test_root/install/backends/transformers"
export FAKE_PIP_LOG="$test_root/pip.log"
mkdir -p "$bootstrap_root/python/bin" "$bootstrap_root/wheels" "$target_root"

# The manifest check runs on the real python3; pip and the check of the
# installed environment are faked.
cat > "$bootstrap_root/python/bin/python3.12" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -eq 0 ]; then
  cat >/dev/null
  printf '%s\n' '{"adapter":"0.1.0","backend":"transformers"}'
  exit 0
fi
if [ "${1:-}" = "-" ]; then
  exec python3 "$@"
fi
if [ "${1:-}" = "-m" ] && [ "${2:-}" = "pip" ]; then
  printf '%s\n' "$*" >> "$FAKE_PIP_LOG"
  exit 0
fi
echo "unexpected fake Python invocation: $*" >&2
exit 1
EOF
chmod 755 "$bootstrap_root/python/bin/python3.12"
printf 'fixture wheel\n' > "$bootstrap_root/wheels/fixture.whl"
# A stand-in for the backend contract v1 adapter: the bootstrap only installs it.
mkdir -p "$bootstrap_root/adapter/bin" "$bootstrap_root/adapter/lib/kapsl_transformers_adapter"
printf '#!/bin/sh\nexit 0\n' > "$bootstrap_root/adapter/bin/kapsl-transformers"
chmod 755 "$bootstrap_root/adapter/bin/kapsl-transformers"
printf '__version__ = "0.1.0"\n' > "$bootstrap_root/adapter/lib/kapsl_transformers_adapter/__init__.py"
printf 'adapter license\n' > "$bootstrap_root/adapter/LICENSE"
printf 'adapter notice\n' > "$bootstrap_root/adapter/NOTICE"
printf 'fixture==1.0\n' > "$bootstrap_root/requirements.lock"
write_manifest() { # profile torch cuda-runtime-json
  cat > "$bootstrap_root/installed-manifest.json" <<EOF
{
  "schema_version": 1,
  "integrations_ref": "1111111111111111111111111111111111111111",
  "profile": "$1",
  "python": "3.12.3",
  "torch": "$2",
  "cuda_runtime": $3,
  "transformers": "5.19.0",
  "sentence_transformers": "6.3.0",
  "adapter": "0.1.0"
}
EOF
}
write_checksums() {
  (cd "$bootstrap_root" && {
    find python wheels adapter -type f -print0
    printf 'requirements.lock\0installed-manifest.json\0'
  } | sort -z | xargs -0 sha256sum > SHA256SUMS)
}
set_manifest_field() { # key json-value
  python3 - "$bootstrap_root/installed-manifest.json" "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
manifest = json.loads(path.read_text(encoding="utf-8"))
manifest[sys.argv[2]] = json.loads(sys.argv[3])
path.write_text(json.dumps(manifest), encoding="utf-8")
PY
}
expect_failure() { # message
  set +e
  .github/scripts/bootstrap-transformers-backend.sh "$bootstrap_root" "$target_root" >/dev/null 2>&1
  status=$?
  set -e
  if [ "$status" -eq 0 ]; then
    echo "$1" >&2
    exit 1
  fi
}

# The CUDA profile installs the PyPI build of PyTorch.
write_manifest cu130 2.14.1 '"13.0"'
write_checksums
printf 'old installation\n' > "$target_root/old-installation"
.github/scripts/bootstrap-transformers-backend.sh "$bootstrap_root" "$target_root"

test -x "$target_root/bin/python"
test -x "$target_root/bin/python3"
test -x "$target_root/bin/python3.12"
test -x "$target_root/bin/kapsl-transformers"
test -f "$target_root/lib/kapsl_transformers_adapter/__init__.py"
test -f "$target_root/LICENSE"
test -f "$target_root/NOTICE"
cmp -s .github/scripts/bootstrap-transformers-backend.sh "$target_root/bootstrap.sh"
test -f "$target_root/kapsl-transformers-backend.json"
test ! -e "$target_root/old-installation"
grep -qF '"profile": "cu130"' "$target_root/kapsl-transformers-backend.json"
grep -qF '"adapter": "0.1.0"' "$target_root/kapsl-transformers-backend.json"
grep -qF -- '--no-index' "$FAKE_PIP_LOG"
grep -qF ' torch==2.14.1 transformers==5.19.0 sentence-transformers==6.3.0' "$FAKE_PIP_LOG"

# The CPU profile installs PyTorch's CPU-only build.
: > "$FAKE_PIP_LOG"
write_manifest cpu 2.14.1+cpu null
write_checksums
.github/scripts/bootstrap-transformers-backend.sh "$bootstrap_root" "$target_root"
grep -qF '"profile": "cpu"' "$target_root/kapsl-transformers-backend.json"
grep -qF ' torch==2.14.1+cpu transformers==5.19.0 sentence-transformers==6.3.0' "$FAKE_PIP_LOG"

# A profile's manifest with the other profile's PyTorch is refused and the
# previous install stays in place.
set_manifest_field torch '"2.14.1"'
write_checksums
expect_failure "A CPU manifest with the CUDA build of PyTorch unexpectedly succeeded."
grep -qF '"torch": "2.14.1+cpu"' "$target_root/kapsl-transformers-backend.json"

# So is a manifest for another Transformers release.
set_manifest_field torch '"2.14.1+cpu"'
set_manifest_field transformers '"5.18.0"'
write_checksums
expect_failure "A mismatched Transformers installed manifest unexpectedly succeeded."

# And a profile this bootstrap does not know.
set_manifest_field transformers '"5.19.0"'
set_manifest_field profile '"cu126"'
write_checksums
expect_failure "A Transformers manifest for an unknown profile unexpectedly succeeded."

# And an integrations ref that is not an exact commit.
set_manifest_field profile '"cpu"'
set_manifest_field integrations_ref '"feature/transformers-pack"'
write_checksums
expect_failure "A Transformers manifest without an exact integrations commit unexpectedly succeeded."

# An adapter or a wheelhouse that no longer matches its checksums is refused.
set_manifest_field integrations_ref '"1111111111111111111111111111111111111111"'
write_checksums
cp -p "$bootstrap_root/adapter/lib/kapsl_transformers_adapter/__init__.py" "$test_root/adapter.good"
printf 'tampered = True\n' >> "$bootstrap_root/adapter/lib/kapsl_transformers_adapter/__init__.py"
expect_failure "A tampered Transformers adapter unexpectedly installed."
cp -p "$test_root/adapter.good" "$bootstrap_root/adapter/lib/kapsl_transformers_adapter/__init__.py"
printf 'corrupt\n' >> "$bootstrap_root/wheels/fixture.whl"
expect_failure "A corrupted Transformers bootstrap unexpectedly succeeded."
test -x "$target_root/bin/python"
test -f "$target_root/kapsl-transformers-backend.json"

echo "Transformers backend bootstrap tests passed."
