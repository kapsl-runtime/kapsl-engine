#!/usr/bin/env bash
# Build the llama.cpp packs for this runner's platform: cpu and cuda12 on
# linux-x86_64, cpu on linux-aarch64, macos-aarch64 (without Metal) and
# windows-x86_64 (under Git Bash). Packs are built natively on each platform;
# there is no cross-compilation.
#
# Both profiles are backend contract v1 packs: the library exports
# `kapsl_backend_v1`, and the signed manifest describes what that table
# reports. The cuda12 pack takes its KV memory from the engine through the
# `kapsl-kv-native` host extension and allocates its weights and workspace
# itself (`memory_behavior.device_allocation: backend`).
#
# On macOS, set KAPSL_LLAMA_PACK_MACOS_SIGNING_HOOK to re-sign the pack's
# library with the Developer ID that signs kapsl (see
# sign-macos-pack-libraries.sh).
set -euo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"

selected_profile="${KAPSL_LLAMA_PACK_PROFILE:-all}"
case "$selected_profile" in
  all|cpu|cuda12) ;;
  *) echo "KAPSL_LLAMA_PACK_PROFILE must be all, cpu or cuda12." >&2; exit 1 ;;
esac
build_only="${KAPSL_LLAMA_BUILD_ONLY:-false}"
case "$build_only" in
  true|false) ;;
  *) echo "KAPSL_LLAMA_BUILD_ONLY must be true or false." >&2; exit 1 ;;
esac

host_os="${RUNNER_OS:-$(uname -s)}"
host_arch="${RUNNER_ARCH:-$(uname -m)}"
case "$host_os-$host_arch" in
  Linux-X64 | Linux-x86_64) platform=linux-x86_64; architecture=x86_64 ;;
  Linux-ARM64 | Linux-aarch64) platform=linux-aarch64; architecture=aarch64 ;;
  macOS-ARM64 | Darwin-arm64) platform=macos-aarch64; architecture=aarch64 ;;
  Windows-X64 | MINGW64_NT*-x86_64 | MSYS_NT*-x86_64) platform=windows-x86_64; architecture=x86_64 ;;
  *)
    echo "llama.cpp native packs are published for linux-x86_64, linux-aarch64, macos-aarch64 and windows-x86_64, not $host_os $host_arch." >&2
    exit 1
    ;;
esac
if [ "$selected_profile" = cuda12 ] && [ "$platform" != linux-x86_64 ]; then
  echo "The llama.cpp cuda12 pack is published only for linux-x86_64." >&2
  exit 1
fi
signing_hook="${KAPSL_LLAMA_PACK_MACOS_SIGNING_HOOK:-}"
if [ -n "$signing_hook" ] && [ "$platform" != macos-aarch64 ]; then
  echo "KAPSL_LLAMA_PACK_MACOS_SIGNING_HOOK applies to macOS packs only." >&2
  exit 1
fi
python_bin="${KAPSL_PYTHON:-python3}"
if [ "$platform" = windows-x86_64 ] && [ -z "${KAPSL_PYTHON:-}" ]; then
  python_bin=python
fi
case "$platform" in
  windows-x86_64)
    library_name="kapsl_backend_llama_cpp.dll"
    required_commands=(cargo objdump "$python_bin" tar)
    ;;
  macos-aarch64)
    library_name="libkapsl_backend_llama_cpp.dylib"
    required_commands=(cargo codesign file nm otool "$python_bin" tar)
    # The newest macOS a pack may require, the same as for the ORT CPU pack.
    # rustc, cc and CMake all build for it.
    maximum_macos=13.4
    export MACOSX_DEPLOYMENT_TARGET="$maximum_macos"
    ;;
  *)
    library_name="libkapsl_backend_llama_cpp.so"
    required_commands=(cargo file ldd nm patchelf "$python_bin" readelf tar)
    ;;
esac
entrypoint="lib/$library_name"

for command_name in "${required_commands[@]}"; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "$command_name is required to package llama.cpp backend packs." >&2
    exit 1
  fi
done

llama_license=".github/licenses/LLAMA-CPP-LICENSE"
for required in "$llama_license" LICENSE NOTICE; do
  if [ ! -f "$required" ]; then
    echo "Missing required llama.cpp pack input: $required" >&2
    exit 1
  fi
done

# The pack source lives in kapsl-integrations. Release builds check out the
# exact commit pinned in .github/llama-cpp-integration.lock beside the engine
# and resolve only the published SDK crates locked by that repository.
integrations_dir="${KAPSL_LLAMA_INTEGRATIONS_DIR:-kapsl-integrations-llama}"
verifier=".github/scripts/verify-llama-cpp-integration-checkout.sh"

verify_integrations_checkout() {
  : "${KAPSL_LLAMA_INTEGRATIONS_REF:?KAPSL_LLAMA_INTEGRATIONS_REF is required to build llama.cpp packs}"
  "$verifier" "$integrations_dir" "$KAPSL_LLAMA_INTEGRATIONS_REF"
}

# The pack label names what the pack was built from: the llama.cpp fork release
# vendored by the `kapsl-llama-cpp-sys-2` crate that the pinned checkout locks,
# plus that checkout's commit. A caller-supplied library carries no such
# record, so its caller must state the label.
llama_sys_crate="kapsl-llama-cpp-sys-2"

resolve_pack_version() {
  override="$1"
  # This function runs in a command substitution, where errexit is cleared, so
  # every failure stops explicitly.
  if [ -n "$override" ]; then
    label="${KAPSL_LLAMA_PACK_VERSION:-}"
    if [ -z "$label" ]; then
      echo "KAPSL_LLAMA_PACK_VERSION is required to label a caller-supplied llama.cpp library." >&2
      exit 1
    fi
  else
    if [ -n "${KAPSL_LLAMA_PACK_VERSION:-}" ]; then
      echo "KAPSL_LLAMA_PACK_VERSION must not override the label of a pack built from the pinned checkout." >&2
      exit 1
    fi
    : "${KAPSL_LLAMA_INTEGRATIONS_REF:?KAPSL_LLAMA_INTEGRATIONS_REF is required to build llama.cpp packs}"
    lockfile="$integrations_dir/Cargo.lock"
    if [ ! -f "$lockfile" ]; then
      echo "Pinned kapsl-integrations checkout has no Cargo.lock: $lockfile" >&2
      exit 1
    fi
    sys_versions="$(awk -v crate="$llama_sys_crate" '
      { sub(/\r$/, "") }
      /^\[\[package\]\]$/ { named = 0; next }
      $0 == "name = \"" crate "\"" { named = 1; next }
      named && /^version = "/ {
        sub(/^version = "/, ""); sub(/"$/, ""); print; named = 0
      }
    ' "$lockfile")" || exit 1
    if [ -z "$sys_versions" ] || [ "$(printf '%s\n' "$sys_versions" | wc -l | tr -d ' ')" != "1" ]; then
      echo "Pinned kapsl-integrations checkout must lock exactly one $llama_sys_crate version, found: ${sys_versions:-none}" >&2
      exit 1
    fi
    # A version that already carries build metadata takes the commit as one
    # more dot-separated metadata field.
    case "$sys_versions" in
      *+*) separator="." ;;
      *) separator="+" ;;
    esac
    label="llama.cpp-${sys_versions}${separator}$(printf '%s' "$KAPSL_LLAMA_INTEGRATIONS_REF" | cut -c1-12)"
  fi
  # The engine uses the label as a cache path component.
  if ! printf '%s\n' "$label" | grep -Eq '^llama\.cpp-[0-9]+\.[0-9]+\.[0-9]+[0-9A-Za-z.+_-]*$'; then
    echo "Invalid llama.cpp pack version label: $label" >&2
    exit 1
  fi
  printf '%s\n' "$label"
}

work_parent="${RUNNER_TEMP:-/tmp}"
target_root="${KAPSL_LLAMA_TARGET_ROOT:-}"
if [ "$platform" = windows-x86_64 ]; then
  # The runner gives D:\... paths; Git Bash tools need /d/... ones.
  work_parent="$(cygpath -u "$work_parent")"
  if [ -n "$target_root" ]; then
    target_root="$(cygpath -u "$target_root")"
  fi
fi
work_root="$(mktemp -d "${work_parent%/}/kapsl-llama-packs.XXXXXX")"
cleanup() {
  rm -rf "$work_root"
}
trap cleanup EXIT INT TERM
mkdir -p dist

build_profile() {
  profile="$1"
  feature="$2"
  override="$3"
  kv_mode="$4"
  if [ -n "$override" ]; then
    if [ ! -f "$override" ]; then
      echo "Configured $profile llama.cpp library does not exist: $override" >&2
      exit 1
    fi
    printf '%s\n' "$override"
    return
  fi

  # A caller-owned target survives packaging cleanup and can be restored on
  # another runner. Keep CPU and CUDA/PIC feature builds in separate targets.
  target_dir="${target_root:-$work_root/targets}/$profile"
  # Build with the toolchain reviewed for the pinned integrations commit.
  toolchain="$(sed -nE 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' \
    "$integrations_dir/rust-toolchain.toml" | head -n 1)"
  if [ -z "$toolchain" ]; then
    echo "Pinned kapsl-integrations checkout does not declare a Rust toolchain." >&2
    exit 1
  fi
  cargo_args=(
    build
    --manifest-path "$integrations_dir/Cargo.toml"
    -p kapsl-backend-llama-cpp
    --release
    --locked
    --no-default-features
    --features "$feature"
    --target-dir "$target_dir"
  )
  # The backend entrypoint is a cdylib which statically links llama.cpp's
  # C/CUDA archives. Force every CMake target (including nvcc objects) to be
  # position independent so the final shared object is linkable on Linux.
  # This function runs in a command substitution, where errexit is cleared, so
  # stop explicitly instead of packaging a stale library from a cached target.
  CMAKE_POSITION_INDEPENDENT_CODE=ON RUSTUP_TOOLCHAIN="$toolchain" \
    cargo "${cargo_args[@]}" || exit 1
  printf '%s\n' "$target_dir/release/$library_name"
}

# The names a library exports: defined dynamic text symbols on Linux, the PE
# export table on Windows, defined external text symbols without their leading
# underscore on macOS.
exported_names() {
  case "$platform" in
    windows-x86_64)
      objdump -p "$1" | tr -d '\r' | awk '
        /\[Ordinal\/Name Pointer\] Table/ { table = 1; next }
        table && /^[[:space:]]*\[[[:space:]]*[0-9]+\]/ { print $NF; next }
        table && NF == 0 { table = 0 }
      '
      ;;
    macos-aarch64)
      nm -gU "$1" | awk '$2 == "T" { name = $3; sub(/^_/, "", name); print name }'
      ;;
    *)
      nm -D --defined-only "$1" | awk '$2 == "T" { print $3 }'
      ;;
  esac
}

# A macOS pack names itself by @rpath, builds for at most $maximum_macos, and
# depends only on macOS itself: libraries in /usr/lib and system frameworks,
# which the dyld shared cache provides. The CPU pack must not link Metal.
check_macos_library() {
  library="$1"
  install_name="$(otool -D "$library" | sed -n '2p')"
  if [ "$install_name" != "@rpath/$library_name" ]; then
    echo "llama.cpp pack install name is '$install_name', expected @rpath/$library_name" >&2
    exit 1
  fi
  # awk reads to the end, so otool never dies of SIGPIPE under pipefail.
  minimum_macos="$(otool -l "$library" | awk '
    $1 == "cmd" { build_version = ($2 == "LC_BUILD_VERSION") }
    build_version && $1 == "minos" && !found { print $2; found = 1 }
  ')"
  if [ -z "$minimum_macos" ]; then
    echo "llama.cpp pack declares no minimum macOS version: $library" >&2
    exit 1
  fi
  if ! "$python_bin" - "$minimum_macos" "$maximum_macos" <<'PY'
import sys

def parse(version):
    return tuple(int(part) for part in version.split("."))

sys.exit(0 if parse(sys.argv[1]) <= parse(sys.argv[2]) else 1)
PY
  then
    echo "llama.cpp pack requires macOS $minimum_macos; packs may require at most macOS $maximum_macos" >&2
    exit 1
  fi
  dependencies="$(otool -L "$library" | tail -n +2 | awk '{ print $1 }')"
  if [ -z "$dependencies" ]; then
    echo "Cannot read the dylib dependencies of $library" >&2
    exit 1
  fi
  while IFS= read -r dep; do
    case "$dep" in
      "$install_name")
        ;;
      /System/Library/Frameworks/Metal.framework/* | \
        /System/Library/Frameworks/MetalKit.framework/* | \
        /System/Library/Frameworks/MetalPerformanceShaders*.framework/*)
        echo "The llama.cpp CPU pack links Metal: $dep" >&2
        exit 1
        ;;
      /usr/lib/* | /System/Library/Frameworks/*)
        ;;
      *)
        echo "llama.cpp pack depends on $dep, which is not part of macOS." >&2
        exit 1
        ;;
    esac
  done <<< "$dependencies"
}

# A Windows pack may depend only on Windows itself and on the Visual C++
# runtime, which Kapsl needs too. Anything else would have to ship in the pack.
check_windows_dependencies() {
  library="$1"
  dependencies="$(objdump -p "$library" | tr -d '\r' | sed -n 's/^[[:space:]]*DLL Name: //p')"
  if [ -z "$dependencies" ]; then
    echo "Cannot read the DLL imports of $library" >&2
    exit 1
  fi
  while IFS= read -r dep; do
    case "$(printf '%s' "$dep" | tr '[:upper:]' '[:lower:]')" in
      api-ms-win-*.dll | advapi32.dll | bcrypt.dll | bcryptprimitives.dll | \
        kernel32.dll | ntdll.dll | ole32.dll | oleaut32.dll | shell32.dll | \
        user32.dll | userenv.dll | ws2_32.dll | ucrtbase.dll)
        ;;
      msvcp140.dll | msvcp140_*.dll | vcruntime140.dll | vcruntime140_1.dll | vcomp140.dll)
        ;;
      *)
        echo "llama.cpp pack depends on $dep, which is neither part of Windows nor the Visual C++ runtime." >&2
        exit 1
        ;;
    esac
  done <<< "$dependencies"
}

copy_runtime_dependencies() {
  library="$1"
  destination="$2"
  accelerator="$3"
  resolved_deps="$(ldd "$library")"
  while IFS= read -r row; do
    dep="$(awk '{print $1}' <<< "$row")"
    marker="$(awk '{print $2}' <<< "$row")"
    resolved="$(awk '{print $3}' <<< "$row")"
    [ "$marker" = "=>" ] || continue
    if [ "$accelerator" = "cpu" ]; then
      case "$dep" in
        libcudart.so* | libcublas.so* | libcublasLt.so* | libcufft.so* | \
          libcurand.so* | libcusolver.so* | libcusparse.so* | libnvrtc.so* | \
          libnvJitLink.so* | libnccl.so*)
          echo "CPU llama.cpp pack unexpectedly depends on CUDA library $dep" >&2
          exit 1
          ;;
      esac
    fi
    case "$dep" in
      libcuda.so* | libnvidia-*.so*)
        if [ "$accelerator" != "cuda" ]; then
          echo "CPU llama.cpp pack unexpectedly depends on NVIDIA driver library $dep" >&2
          exit 1
        fi
        # Driver libraries belong to the host and must match its driver.
        continue
        ;;
      libc.so* | libm.so* | libdl.so* | librt.so* | libpthread.so* | \
        libgcc_s.so* | libstdc++.so* | ld-linux*)
        # Use the deployment platform's baseline C/C++ runtime.
        continue
        ;;
    esac
    if [ "$resolved" = "not" ] || [ ! -f "$resolved" ]; then
      echo "Cannot resolve llama.cpp CUDA dependency $dep from: $row" >&2
      exit 1
    fi
    if [ -f "$destination/$dep" ] && ! cmp -s "$resolved" "$destination/$dep"; then
      echo "Conflicting llama.cpp CUDA dependency named $dep" >&2
      exit 1
    fi
    cp -L "$resolved" "$destination/$dep"
  done <<< "$resolved_deps"

  driver_library="$(find "$destination" -maxdepth 1 -type f \
    \( -name 'libcuda.so*' -o -name 'libnvidia-*.so*' \) -print -quit)"
  if [ -n "$driver_library" ]; then
    echo "NVIDIA driver libraries must not be bundled in a llama.cpp pack." >&2
    exit 1
  fi
}

package_profile() {
  profile="$1"
  accelerator="$2"
  feature="$3"
  override="$4"
  kv_mode="$5"
  root="$work_root/payload-$profile"
  mkdir -p "$root/lib" "$root/licenses"

  if [ -z "$override" ]; then
    verify_integrations_checkout
  fi
  # Resolve the label before the build so an unlabelled source fails early.
  pack_version="$(resolve_pack_version "$override")" || exit 1
  library="$(build_profile "$profile" "$feature" "$override" "$kv_mode")"
  if [ -z "$override" ]; then
    # The build must not modify the certified source checkout.
    verify_integrations_checkout
  fi
  if [ ! -f "$library" ]; then
    echo "llama.cpp $profile build did not produce $library" >&2
    exit 1
  fi
  if [ "$build_only" = true ]; then
    echo "Built llama.cpp $profile dependencies for the trusted release cache."
    return
  fi
  case "$platform" in
    windows-x86_64)
      headers="$(objdump -p "$library" | tr -d '\r')"
      if ! grep -q 'file format pei-x86-64' <<< "$headers" \
        || ! grep -Eq '^[[:space:]]+DLL$' <<< "$headers"; then
        echo "llama.cpp $profile entrypoint is not an x86-64 DLL: $library" >&2
        exit 1
      fi
      ;;
    macos-aarch64)
      if ! file "$library" | grep -q 'Mach-O 64-bit dynamically linked shared library arm64'; then
        echo "llama.cpp $profile entrypoint is not an arm64 Mach-O dylib: $library" >&2
        exit 1
      fi
      ;;
    *)
      if ! file "$library" | grep -q 'ELF .* shared object'; then
        echo "llama.cpp $profile entrypoint is not an ELF shared object: $library" >&2
        exit 1
      fi
      ;;
  esac
  exports="$(exported_names "$library")"
  # Every profile serves every task through the backend-neutral table. A
  # library that still exports the llama.cpp-specific table was built from an
  # adapter older than backend contract v1.
  if ! grep -qx 'kapsl_backend_v1' <<< "$exports"; then
    echo "llama.cpp $profile entrypoint is missing kapsl_backend_v1" >&2
    exit 1
  fi
  if grep -qx 'kapsl_llama_cpp_backend_v1' <<< "$exports"; then
    echo "llama.cpp $profile entrypoint exports kapsl_llama_cpp_backend_v1, the table of an adapter older than backend contract v1" >&2
    exit 1
  fi
  if [ "${platform%%-*}" = linux ]; then
    undefined_symbols="$(nm -D --undefined-only "$library")"
    if grep -q '__isoc23_' <<< "$undefined_symbols"; then
      echo "llama.cpp $profile entrypoint requires glibc C23 symbols outside the Linux release baseline." >&2
      grep '__isoc23_' <<< "$undefined_symbols" >&2 || true
      exit 1
    fi
  fi
  if ! grep -aFq "KAPSL_LLAMA_CPP_KV_MODE=$kv_mode" "$library"; then
    echo "llama.cpp $profile binary marker does not match signed KV mode $kv_mode" >&2
    exit 1
  fi

  cp "$library" "$root/$entrypoint"
  cp LICENSE "$root/licenses/KAPSL-LICENSE"
  cp NOTICE "$root/licenses/KAPSL-NOTICE"
  cp "$llama_license" "$root/licenses/LLAMA-CPP-LICENSE"
  case "$platform" in
    windows-x86_64) check_windows_dependencies "$library" ;;
    macos-aarch64) check_macos_library "$library" ;;
    *) copy_runtime_dependencies "$library" "$root/lib" "$accelerator" ;;
  esac
  gcc_runtime="$(find "$root/lib" -maxdepth 1 -type f \
    \( -name 'libgomp.so*' -o -name 'libatomic.so*' -o -name 'libquadmath.so*' \) \
    -print -quit)"
  if [ -n "$gcc_runtime" ]; then
    gcc_license="${KAPSL_GCC_RUNTIME_LICENSE_FILE:-}"
    gcc_licenses=/usr/share/licenses/gcc
    if [ -n "$gcc_license" ] || [ -f /usr/share/doc/libgomp1/copyright ]; then
      # Debian and Ubuntu ship one notice for the runtime.
      gcc_license="${gcc_license:-/usr/share/doc/libgomp1/copyright}"
      if [ ! -f "$gcc_license" ]; then
        echo "Missing GCC runtime redistribution notice for $gcc_runtime." >&2
        exit 1
      fi
      cp "$gcc_license" "$root/licenses/GCC-RUNTIME-COPYRIGHT"
    elif [ -f "$gcc_licenses/COPYING.RUNTIME" ] && [ -f "$gcc_licenses/COPYING3" ]; then
      # The RHEL family ships GCC's own texts: the runtime library exception
      # and the GPL it is an exception to.
      cat "$gcc_licenses/COPYING.RUNTIME" "$gcc_licenses/COPYING3" \
        > "$root/licenses/GCC-RUNTIME-COPYRIGHT"
    else
      echo "Missing GCC runtime redistribution notice for $gcc_runtime." >&2
      exit 1
    fi
  fi
  if [ "$accelerator" = "cuda" ]; then
    nvidia_license="${KAPSL_NVIDIA_LICENSE_FILE:-}"
    if [ -z "$nvidia_license" ] && [ -n "${KAPSL_CUDA_RUNTIME_ROOT:-}" ]; then
      nvidia_license="${KAPSL_CUDA_RUNTIME_ROOT%/}/NVIDIA-CONTAINER-LICENSE"
    fi
    nvidia_license="${nvidia_license:-/NGC-DL-CONTAINER-LICENSE}"
    if [ ! -f "$nvidia_license" ]; then
      echo "Missing NVIDIA redistribution license for llama.cpp CUDA pack: $nvidia_license" >&2
      exit 1
    fi
    cp "$nvidia_license" "$root/licenses/NVIDIA-CONTAINER-LICENSE"
  fi
  # Windows finds a DLL's dependencies beside it without an rpath, and the
  # macOS pack has no dependencies of its own.
  if [ "${platform%%-*}" = linux ]; then
    while IFS= read -r -d '' elf; do
      if file "$elf" | grep -q 'ELF .* shared object'; then
        patchelf --set-rpath '$ORIGIN' "$elf"
      fi
    done < <(find "$root/lib" -maxdepth 1 -type f -print0 | sort -z)
    # Everything the pack brings must load on the oldest Linux Kapsl
    # supports, not only on the host that built it (engine #574).
    "$python_bin" .github/scripts/check-linux-abi-ceiling.py "$root"
  fi
  # arm64 macOS loads only signed code. The linker's ad-hoc signature does for
  # an unsigned kapsl; the release kapsl runs with the hardened runtime and
  # needs its own team's signature, which the hook applies to the staged copy
  # before the manifest records its digest.
  if [ "$platform" = macos-aarch64 ]; then
    if [ -n "$signing_hook" ]; then
      "$signing_hook" "$root/$entrypoint"
    fi
    codesign --verify --strict "$root/$entrypoint"
  fi

  cat > "$root/backend-pack.json" <<EOF
{
  "schema_version": 1,
  "backend": "llama-cpp",
  "profile": "$profile",
  "pack_version": "$pack_version",
  "runtime_abi": 1,
  "adapter_abi": "kapsl-backend-v1",
  "platform": "$platform",
  "execution_mode": "native",
  "kv_mode": "$kv_mode",
  "entrypoint": "$entrypoint"
}
EOF

  archive="dist/kapsl-backend-llama-cpp-${profile}-${KAPSL_VERSION}-${platform}.tar.gz"
  template="${archive}.manifest.json"
  "$python_bin" - "$root" "$template" "$profile" "$accelerator" "$KAPSL_VERSION" "$kv_mode" \
    "$pack_version" "$platform" "$architecture" "$entrypoint" <<'PY'
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
template_path = pathlib.Path(sys.argv[2])
profile = sys.argv[3]
accelerator = sys.argv[4]
version = sys.argv[5]
kv_mode = sys.argv[6]
pack_version = sys.argv[7]
platform = sys.argv[8]
architecture = sys.argv[9]
entrypoint = sys.argv[10]

files = {}
installed_bytes = 0
licenses = []
for path in sorted(item for item in root.rglob("*") if item.is_file()):
    relative = path.relative_to(root).as_posix()
    payload = path.read_bytes()
    installed_bytes += len(payload)
    files[relative] = hashlib.sha256(payload).hexdigest()
    if relative.startswith("licenses/"):
        licenses.append({"name": path.name, "path": relative})

template = {
    "schema_version": 1,
    "backend": "llama-cpp",
    "profile": profile,
    "pack_version": pack_version,
    "runtime_abi": 1,
    "compatible_kapsl": f"={version}",
    "platform": platform,
    "architecture": architecture,
    "accelerator_profile": accelerator,
    "execution_mode": "native",
    "kv_mode": kv_mode,
    "entrypoint": entrypoint,
    "installed_bytes": max(installed_bytes, 1),
    "memory": {
        "host_bytes": 67108864,
        "accelerator_bytes": 0 if accelerator == "cpu" else 67108864,
        "workspace_weight_ppm": 125000,
        "minimum_workspace_bytes": 268435456,
    },
    "installer": {"kind": "extract"},
    "files": files,
    "licenses": licenses,
    "priority": 100,
}
if accelerator == "cuda":
    template["minimum_cuda"] = "12.0"
    template["minimum_driver"] = "560.28.03"
# Backend contract v1. These values must match what the library's
# `kapsl_backend_v1` table reports for its profile: its capabilities and its
# descriptor. The CPU pack also serves pooled GGUF tasks. The cuda12 pack
# generates text one request at a time with its KV in the engine's pool, and
# allocates its weights and workspace itself.
shared_pool = kv_mode == "shared_pool"
template.update(
    {
        "aliases": ["llama_cpp", "llama.cpp"],
        "adapter_abi": "kapsl-backend-v1",
        "formats": ["gguf"],
        "model_types": (
            ["causal-lm"] if accelerator == "cuda" else ["causal-lm", "embedding", "seq-classifier"]
        ),
        "tasks": (
            ["generate"] if accelerator == "cuda" else ["classify", "embed", "generate", "rerank"]
        ),
        "capabilities": {
            "batching": True,
            "streaming": True,
            "cancellation": True,
            "memory_reporting": True,
            "governed_device_allocator": False,
            "scoped_device_allocator": False,
            "kv_participation": shared_pool,
            "concurrent_inference": True,
        },
        "accelerator_requirements": {
            "kind": accelerator,
            "execution_providers": [accelerator],
            "implicit_cpu_fallback": False,
        },
        "memory_behavior": {
            "allocation_scope": None,
            "device_allocation": "none" if accelerator == "cpu" else "backend",
            "planned_reporting": True,
            "live_reporting": True,
            "request_reporting": True,
            "synchronize_before_free": False,
        },
    }
)
# LF line endings on every platform, so a template is the same bytes everywhere.
with template_path.open("w", encoding="utf-8", newline="\n") as stream:
    stream.write(json.dumps(template, indent=2, sort_keys=True) + "\n")
PY

  if [ "$platform" = macos-aarch64 ]; then
    # macOS tar would add AppleDouble ._* members and extended attributes,
    # which are not part of the signed file set.
    COPYFILE_DISABLE=1 tar --no-xattrs -C "$root" -czf "$archive" .
  else
    tar -C "$root" -czf "$archive" .
  fi
  # The record sha256sum writes, without needing sha256sum.
  "$python_bin" - "$archive" <<'PY'
import hashlib
import pathlib
import sys

archive = sys.argv[1]
digest = hashlib.sha256(pathlib.Path(archive).read_bytes()).hexdigest()
with open(archive + ".sha256", "w", encoding="utf-8", newline="\n") as stream:
    stream.write(f"{digest}  {archive}\n")
PY
  echo "Packaged $archive"
}

if [ "$selected_profile" = all ] || [ "$selected_profile" = cpu ]; then
  package_profile cpu cpu cpu "${KAPSL_LLAMA_CPU_LIBRARY:-}" native
fi
if [ "$selected_profile" = cuda12 ] \
  || { [ "$selected_profile" = all ] && [ "$platform" = linux-x86_64 ]; }; then
  package_profile cuda12 cuda cuda12-shared-pool "${KAPSL_LLAMA_CUDA_LIBRARY:-}" shared_pool
fi
