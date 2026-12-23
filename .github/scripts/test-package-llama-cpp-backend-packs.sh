#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
test_root="$(mktemp -d)"
cleanup() {
  rm -rf "$test_root"
}
trap cleanup EXIT INT TERM

mkdir -p \
  "$test_root/repo/.github/scripts" \
  "$test_root/repo/.github/licenses" \
  "$test_root/bin" \
  "$test_root/runner"

printf 'fixture NVIDIA redistribution terms\n' > "$test_root/NVIDIA-CONTAINER-LICENSE"

cp "$repo_root/.github/scripts/package-llama-cpp-backend-packs.sh" \
  "$repo_root/.github/scripts/check-linux-abi-ceiling.py" \
  "$test_root/repo/.github/scripts/"
cp "$repo_root/.github/licenses/LLAMA-CPP-LICENSE" "$test_root/repo/.github/licenses/"
cp "$repo_root/LICENSE" "$repo_root/NOTICE" "$test_root/repo/"

# A backend contract v1 library: the backend-neutral table and the marker of
# the KV mode it was built with.
cat > "$test_root/fake-pack.c" <<'EOF'
#ifdef TEST_SHARED_POOL
__attribute__((used, visibility("default")))
const char KAPSL_LLAMA_CPP_KV_MODE_V1[] = "KAPSL_LLAMA_CPP_KV_MODE=shared_pool";
#else
__attribute__((used, visibility("default")))
const char KAPSL_LLAMA_CPP_KV_MODE_V1[] = "KAPSL_LLAMA_CPP_KV_MODE=native";
#endif

static const int TABLE = 1;
const void *kapsl_backend_v1(void) { return &TABLE; }

#ifdef TEST_LEGACY_TABLE
const void *kapsl_llama_cpp_backend_v1(void) { return &TABLE; }
#endif
EOF
cc -shared -fPIC -O2 "$test_root/fake-pack.c" -o "$test_root/libllama-cpu.so"
cc -shared -fPIC -O2 -DTEST_LEGACY_TABLE=1 "$test_root/fake-pack.c" \
  -o "$test_root/libllama-legacy.so"
cat > "$test_root/fake-cudart.c" <<'EOF'
int kapsl_fixture_cuda_runtime(void) { return 12; }
EOF
cc -shared -fPIC -O2 \
  -Wl,-soname,libcudart.so.12 \
  "$test_root/fake-cudart.c" \
  -o "$test_root/libcudart.so.12"
cat >> "$test_root/fake-pack.c" <<'EOF'
#ifdef TEST_CUDA_LINK
extern int kapsl_fixture_cuda_runtime(void);
int kapsl_fixture_cuda_link(void) { return kapsl_fixture_cuda_runtime(); }
#endif
EOF
cc -shared -fPIC -O2 \
  -DTEST_SHARED_POOL=1 \
  -DTEST_CUDA_LINK=1 \
  "$test_root/fake-pack.c" \
  -L "$test_root" \
  -Wl,-rpath,"$test_root" \
  -Wl,--no-as-needed \
  -Wl,-l:libcudart.so.12 \
  -o "$test_root/libllama-cuda.so"

cat > "$test_root/bin/patchelf" <<'EOF'
#!/usr/bin/env sh
exit 0
EOF
chmod +x "$test_root/bin/patchelf"

# A library built from an adapter older than backend contract v1 is refused.
if (
  cd "$test_root/repo"
  PATH="$test_root/bin:$PATH" \
  RUNNER_OS=Linux \
  RUNNER_ARCH=X64 \
  RUNNER_TEMP="$test_root/runner" \
  KAPSL_VERSION=1.2.3 \
  KAPSL_LLAMA_PACK_PROFILE=cpu \
  KAPSL_LLAMA_CPU_LIBRARY="$test_root/libllama-legacy.so" \
  KAPSL_LLAMA_PACK_VERSION="llama.cpp-1.2.3-fixture.4+0123456789ab" \
  .github/scripts/package-llama-cpp-backend-packs.sh
) > "$test_root/legacy.log" 2>&1; then
  echo "A library that exports the legacy llama.cpp table was packaged." >&2
  exit 1
fi
grep -q 'exports kapsl_llama_cpp_backend_v1' "$test_root/legacy.log"
rm -rf "$test_root/repo/dist"

# A library that needs a newer C++ runtime than the oldest supported Linux is
# refused (engine #574: Ubuntu 22.04's GCC 12 libstdc++ gave the 0.3.3 packs
# GLIBCXX_3.4.30, which the RHEL 9 family lacks). This readelf reports that
# need for the pack's library when the test asks, and is the real one otherwise.
real_readelf="$(command -v readelf)"
cat > "$test_root/bin/readelf" <<EOF
#!/usr/bin/env sh
if [ "\${KAPSL_TEST_LIBSTDCXX_TOO_NEW:-}" = 1 ]; then
  for last in "\$@"; do :; done
  case "\$last" in
    */libkapsl_backend_llama_cpp.so)
      printf "Version needs section '.gnu.version_r' contains 1 entry:\n"
      printf "  000000: Version: 1  File: libstdc++.so.6  Cnt: 1\n"
      printf "  0x0010:   Name: GLIBCXX_3.4.30  Flags: none  Version: 2\n"
      exit 0
      ;;
  esac
fi
exec "$real_readelf" "\$@"
EOF
chmod +x "$test_root/bin/readelf"
if (
  cd "$test_root/repo"
  PATH="$test_root/bin:$PATH" \
  RUNNER_OS=Linux \
  RUNNER_ARCH=X64 \
  RUNNER_TEMP="$test_root/runner" \
  KAPSL_VERSION=1.2.3 \
  KAPSL_LLAMA_PACK_PROFILE=cpu \
  KAPSL_LLAMA_CPU_LIBRARY="$test_root/libllama-cpu.so" \
  KAPSL_LLAMA_PACK_VERSION="llama.cpp-1.2.3-fixture.4+0123456789ab" \
  KAPSL_TEST_LIBSTDCXX_TOO_NEW=1 \
  .github/scripts/package-llama-cpp-backend-packs.sh
) > "$test_root/too-new.log" 2>&1; then
  echo "A library that needs GLIBCXX_3.4.30 was packaged." >&2
  exit 1
fi
grep -q 'needs GLIBCXX_3.4.30 from libstdc++.so.6; the floor has GLIBCXX_3.4.29' \
  "$test_root/too-new.log"
if compgen -G "$test_root/repo/dist/kapsl-backend-llama-cpp-*.tar.gz" >/dev/null; then
  echo "A refused llama.cpp pack left an archive behind." >&2
  exit 1
fi
rm -rf "$test_root/repo/dist"

(
  cd "$test_root/repo"
  PATH="$test_root/bin:$PATH" \
  RUNNER_OS=Linux \
  RUNNER_ARCH=X64 \
  RUNNER_TEMP="$test_root/runner" \
  KAPSL_VERSION=1.2.3 \
  KAPSL_CUDA_RUNTIME_ROOT="$test_root" \
  KAPSL_LLAMA_CPU_LIBRARY="$test_root/libllama-cpu.so" \
  KAPSL_LLAMA_CUDA_LIBRARY="$test_root/libllama-cuda.so" \
  KAPSL_LLAMA_PACK_VERSION="llama.cpp-1.2.3-fixture.4+0123456789ab" \
  .github/scripts/package-llama-cpp-backend-packs.sh
)

openssl genpkey -algorithm ED25519 -out "$test_root/backend-key.pem" >/dev/null 2>&1
public_key="$(openssl pkey -in "$test_root/backend-key.pem" -pubout -outform DER \
  | tail -c 32 | base64 | tr -d '\n')"
"$repo_root/.github/scripts/generate-backend-index.py" \
  --version 1.2.3 \
  --artifacts-dir "$test_root/repo/dist" \
  --output "$test_root/repo/dist/backend-index.json" \
  --signing-key "$test_root/backend-key.pem" \
  --expected-public-key "$public_key"

python3 - "$test_root/repo/dist" "$test_root/extracted" <<'PY'
import ctypes
import hashlib
import json
import pathlib
import sys
import tarfile

dist = pathlib.Path(sys.argv[1])
extracted = pathlib.Path(sys.argv[2])
index = json.loads((dist / "backend-index.json").read_text())
assert {(pack["backend"], pack["profile"]) for pack in index["packs"]} == {
    ("llama-cpp", "cpu"),
    ("llama-cpp", "cuda12"),
}
# The label is the one the caller stated for its prebuilt libraries, in the
# index, the signed manifest and the payload alike.
stated_label = "llama.cpp-1.2.3-fixture.4+0123456789ab"
assert {pack["pack_version"] for pack in index["packs"]} == {stated_label}

for profile, accelerator, kv_mode in (
    ("cpu", "cpu", "native"),
    ("cuda12", "cuda", "shared_pool"),
):
    archive = dist / f"kapsl-backend-llama-cpp-{profile}-1.2.3-linux-x86_64.tar.gz"
    template = json.loads(pathlib.Path(str(archive) + ".manifest.json").read_text())
    assert template["backend"] == "llama-cpp"
    assert template["profile"] == profile
    assert template["accelerator_profile"] == accelerator
    assert template["execution_mode"] == "native"
    assert template["kv_mode"] == kv_mode
    assert template["entrypoint"] == "lib/libkapsl_backend_llama_cpp.so"
    assert template["compatible_kapsl"] == "=1.2.3"
    assert template["pack_version"] == stated_label
    assert len(template["licenses"]) == (3 if profile == "cpu" else 4)
    root = extracted / profile
    root.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(root)
    payload = json.loads((root / "backend-pack.json").read_text())
    assert payload["profile"] == profile
    assert payload["pack_version"] == stated_label
    assert payload["kv_mode"] == kv_mode
    # Both profiles are backend contract v1 packs.
    assert template["adapter_abi"] == payload["adapter_abi"] == "kapsl-backend-v1"
    assert template["aliases"] == ["llama_cpp", "llama.cpp"]
    assert template["formats"] == ["gguf"]
    capabilities = template["capabilities"]
    assert capabilities["governed_device_allocator"] is False
    assert capabilities["streaming"] is capabilities["batching"] is True
    assert template["accelerator_requirements"] == {
        "kind": accelerator,
        "execution_providers": [accelerator],
        "implicit_cpu_fallback": False,
    }
    # Requests run side by side in both builds; the engine would otherwise
    # serve them one after the other.
    assert capabilities["concurrent_inference"] is True
    if profile == "cpu":
        assert template["tasks"] == ["classify", "embed", "generate", "rerank"]
        assert capabilities["kv_participation"] is False
        assert template["memory_behavior"]["device_allocation"] == "none"
    else:
        # Its KV comes from the engine; its weights and workspace it
        # allocates itself.
        assert template["tasks"] == ["generate"]
        assert template["model_types"] == ["causal-lm"]
        assert capabilities["kv_participation"] is True
        assert template["memory_behavior"]["device_allocation"] == "backend"
    assert not (root / "include").exists()
    if profile == "cpu":
        assert not (root / "lib/libcudart.so.12").exists()
    else:
        assert (root / "lib/libcudart.so.12").is_file()
        assert (root / "licenses/NVIDIA-CONTAINER-LICENSE").is_file()
    for relative, expected in template["files"].items():
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        assert actual == expected, relative
    native = ctypes.CDLL(str(root / "lib/libkapsl_backend_llama_cpp.so"))
    native.kapsl_backend_v1.restype = ctypes.c_void_p
    assert native.kapsl_backend_v1()

assert "minimum_cuda" not in next(
    pack for pack in index["packs"] if pack["profile"] == "cpu"
)
assert next(pack for pack in index["packs"] if pack["profile"] == "cuda12")["minimum_cuda"] == "12.0"
PY

echo "Linux llama.cpp backend packager tests passed."
