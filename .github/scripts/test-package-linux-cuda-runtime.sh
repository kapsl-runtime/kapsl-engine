#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
test_root="$(mktemp -d)"
work_dir="${test_root}/work"
runner_temp="${test_root}/runner"

cleanup() {
  rm -rf "$test_root"
}
trap cleanup EXIT INT TERM

mkdir -p \
  "$work_dir/.github/scripts" \
  "$work_dir/kapsl-runtime/target/release" \
  "$runner_temp"

cp "$repo_root/.github/scripts/package-linux-cuda-runtime.sh" \
  "$work_dir/.github/scripts/package-linux-cuda-runtime.sh"
cp "$repo_root/.github/scripts/check-linux-abi-ceiling.py" \
  "$work_dir/.github/scripts/check-linux-abi-ceiling.py"

write_binary() {
  {
    echo '#!/bin/sh'
    printf '%s\n' "$@"
    echo 'echo kapsl'
  } > "$work_dir/kapsl-runtime/target/release/kapsl"
  chmod +x "$work_dir/kapsl-runtime/target/release/kapsl"
}

run_packager() {
  (
    cd "$work_dir"
    RUNNER_OS=Linux \
    RUNNER_ARCH=X64 \
    RUNNER_TEMP="$runner_temp" \
    KAPSL_VERSION=9.9.9 \
      bash .github/scripts/package-linux-cuda-runtime.sh
  )
}

# A portable build has no CUDA driver bindings.
write_binary '# portable build'
portable_log="${test_root}/portable.log"
if run_packager >"$portable_log" 2>&1; then
  echo "CUDA packager accepted a binary without CUDA driver bindings." >&2
  exit 1
fi
grep -q 'has no CUDA driver bindings' "$portable_log"

write_binary '# cudarc driver symbol: cuMemAddressReserve'
run_packager

archive="$work_dir/dist/kapsl-9.9.9-linux-x86_64-cuda12.tar.gz"
test -f "$archive"
test -f "$archive.sha256"
contents="$(tar -tzf "$archive" | grep -v '^\./$' | sort)"
if [ "$contents" != "./kapsl" ]; then
  echo "CUDA archive must hold only the runtime; found:" >&2
  printf '%s\n' "$contents" >&2
  exit 1
fi

echo "Linux CUDA package passed."
