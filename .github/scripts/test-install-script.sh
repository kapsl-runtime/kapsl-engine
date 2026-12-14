#!/bin/sh
# Exercise the public installers against a local fixture release.
set -eu

version="9.9.9"
script_dir="$(CDPATH= cd "$(dirname "$0")" && pwd)"
repository_root="$(CDPATH= cd "${script_dir}/../.." && pwd)"
installer_dir="${repository_root}/installers"
test_root="$(mktemp -d)"
release_dir="${test_root}/release"
asset_dir="${release_dir}/runtime/v${version}"
beta_asset_dir="${release_dir}/runtime/beta/v${version}"
fake_bin="${test_root}/bin"
server_log="${test_root}/http-server.log"
server_pid=""
base_url="http://127.0.0.1:18081"
failures=0

cleanup() {
    if [ -n "${server_pid}" ]; then
        kill "${server_pid}" 2>/dev/null || true
        wait "${server_pid}" 2>/dev/null || true
    fi
    rm -rf "${test_root}"
}
trap cleanup EXIT INT TERM

mkdir -p "${asset_dir}" "${beta_asset_dir}" "${fake_bin}"

# Keep the test runnable on developer Macs while exercising the production
# Linux x86_64 selection path byte-for-byte.
cat > "${fake_bin}/uname" <<'EOF'
#!/bin/sh
case "${1:-}" in
    -s) echo Linux ;;
    -m) echo x86_64 ;;
    *) echo Linux ;;
esac
EOF
chmod +x "${fake_bin}/uname"
cat > "${fake_bin}/nvidia-smi" <<'EOF'
#!/bin/sh
exit 1
EOF
chmod +x "${fake_bin}/nvidia-smi"

# --- fixture payloads -------------------------------------------------------
# make_bundle <asset> <marker> <current|legacy-cpu|legacy-cuda> [yes|no]
# A current bundle (0.3.2 and later) holds only kapsl. A legacy one also carries
# ONNX Runtime, and a legacy CUDA archive its CUDA provider and the provider
# marker. The fourth argument says whether the fixture runtime has
# `kapsl backend install` (older ones do not).
make_bundle() {
    bundle_asset="$1"
    marker="$2"
    layout="$3"
    backend_install="${4:-yes}"
    payload="${test_root}/payload-${marker}"
    rm -rf "${payload}"
    mkdir -p "${payload}"
    echo '#!/bin/sh' > "${payload}/kapsl"
    if [ "${backend_install}" = "yes" ]; then
        # Stand in for `kapsl backend install`: record each request next to
        # the binary instead of fetching a pack.
        cat >> "${payload}/kapsl" <<'EOF'
if [ "${1:-}" = "backend" ] && [ "${2:-}" = "install" ]; then
    [ "${3:-}" = "--help" ] && exit 0
    if [ -n "${FIXTURE_BACKEND_INSTALL_FAILS:-}" ]; then
        echo "fixture pack signature mismatch" >&2
        exit 1
    fi
    echo "$*" >> "$(dirname "$0")/backend-install.log"
    exit 0
fi
EOF
    else
        cat >> "${payload}/kapsl" <<'EOF'
if [ "${1:-}" = "backend" ]; then
    echo "error: unrecognized subcommand '${2:-}'" >&2
    exit 2
fi
EOF
    fi
    echo "echo \"${marker}\"" >> "${payload}/kapsl"
    chmod +x "${payload}/kapsl"
    case "${layout}" in
        legacy-cpu | legacy-cuda)
            echo "core sidecar" > "${payload}/libonnxruntime.so.1"
            ;;
    esac
    if [ "${layout}" = "legacy-cuda" ]; then
        echo '{}' > "${payload}/kapsl-provider-cuda12.json"
        echo "cuda provider" > "${payload}/libonnxruntime_providers_cuda.so"
        echo "cudnn" > "${payload}/libcudnn.so.9"
    fi
    tar -czf "${asset_dir}/${bundle_asset}" -C "${payload}" .
}

portable_asset="kapsl-${version}-linux-x86_64.tar.gz"
cuda_asset="kapsl-${version}-linux-x86_64-cuda12.tar.gz"
arm_asset="kapsl-${version}-linux-aarch64.tar.gz"
make_bundle "${portable_asset}" "portable" current
make_bundle "${cuda_asset}" "cuda12" current
make_bundle "${arm_asset}" "arm-portable" current

# Only releases before 0.3.2 publish a TensorRT provider pack.
provider_payload="${test_root}/payload-provider-tensorrt10"
mkdir -p "${provider_payload}"
echo '{}' > "${provider_payload}/kapsl-provider-tensorrt10.json"
tar -czf "${asset_dir}/kapsl-provider-tensorrt10-${version}-linux-x86_64.tar.gz" \
    -C "${provider_payload}" .

cat > "${asset_dir}/kapsl-${version}-linux-x86_64" <<'EOF'
#!/bin/sh
echo "single-exe"
EOF

# install-cuda.sh fetches the general installer from the same origin.
cp "${installer_dir}/install.sh" "${release_dir}/install.sh"
cp "${installer_dir}/install.sh" "${release_dir}/install-beta-base.sh"
cp "${asset_dir}/${portable_asset}" "${beta_asset_dir}/${portable_asset}"
cp "${asset_dir}/${cuda_asset}" "${beta_asset_dir}/${cuda_asset}"

# --- fixture server ---------------------------------------------------------
# Unbuffered, so the log holds every request when the server is stopped.
PYTHONUNBUFFERED=1 python3 -m http.server 18081 \
    --bind 127.0.0.1 \
    --directory "${release_dir}" \
    >"${server_log}" 2>&1 &
server_pid="$!"

attempt=1
while ! curl -fsSLI "${base_url}/runtime/v${version}/${portable_asset}" >/dev/null; do
    if [ "${attempt}" -ge 20 ]; then
        cat "${server_log}" >&2
        echo "Timed out waiting for the fixture HTTP server." >&2
        exit 1
    fi
    attempt=$((attempt + 1))
    sleep 1
done

# --- harness ----------------------------------------------------------------
# run_install <name> <accelerator|->; sets install_dir/log_file/install_status.
run_install() {
    case_name="$1"
    accelerator="$2"
    prefetch="${3:-}"
    install_dir="${test_root}/install-${case_name}"
    log_file="${test_root}/log-${case_name}"
    rm -rf "${install_dir}"

    set -- --version "${version}" --base-url "${base_url}" --install-dir "${install_dir}"
    if [ "${accelerator}" != "-" ]; then
        set -- "$@" --accelerator "${accelerator}"
    fi
    if [ -n "${prefetch}" ]; then
        set -- "$@" --prefetch-backends "${prefetch}"
    fi

    set +e
    PATH="${fake_bin}:${PATH}" sh "${installer_dir}/install.sh" "$@" >"${log_file}" 2>&1
    install_status=$?
    set -e
}

run_cuda_wrapper() {
    case_name="$1"
    wrapper="$2"
    prefetch="${3:-}"
    install_dir="${test_root}/install-${case_name}"
    log_file="${test_root}/log-${case_name}"
    rm -rf "${install_dir}"

    set +e
    KAPSL_BASE_URL="${base_url}" \
    KAPSL_VERSION="${version}" \
    KAPSL_INSTALL_DIR="${install_dir}" \
    KAPSL_PREFETCH_BACKENDS="${prefetch}" \
    PATH="${fake_bin}:${PATH}" \
        sh "${wrapper}" >"${log_file}" 2>&1
    install_status=$?
    set -e
}

fail() {
    echo "  FAIL: $1" >&2
    if [ -f "${log_file}" ]; then
        sed 's/^/        /' "${log_file}" >&2
    fi
    failures=$((failures + 1))
}

expect_status() {
    expected="$1"
    if [ "${install_status}" -ne "${expected}" ]; then
        fail "installer exited ${install_status}; expected ${expected}"
    fi
}

expect_binary() {
    expected="$1"
    if [ ! -x "${install_dir}/kapsl" ]; then
        fail "no kapsl installed; expected '${expected}'"
        return
    fi
    actual="$("${install_dir}/kapsl" 2>/dev/null || echo "<unrunnable>")"
    if [ "${actual}" != "${expected}" ]; then
        fail "installed '${actual}', expected '${expected}'"
    fi
}

expect_log() {
    if ! grep -qF "$1" "${log_file}"; then
        fail "expected output containing '$1'"
    fi
}

reject_log() {
    if grep -qF "$1" "${log_file}"; then
        fail "output must not contain '$1'"
    fi
}

expect_file() {
    if [ ! -f "${install_dir}/$1" ]; then
        fail "expected '$1' to be installed"
    fi
}

# A current install holds kapsl and nothing else of the release's.
expect_only_kapsl() {
    extra="$(ls -A "${install_dir}" | grep -vxF -e kapsl -e backend-install.log || true)"
    if [ -n "${extra}" ]; then
        fail "expected only kapsl to be installed; also found: $(echo "${extra}" | tr '\n' ' ')"
    fi
}

# The fixture runtime logs each `kapsl backend install` request it receives.
expect_backend_install() {
    if ! grep -qxF "$1" "${install_dir}/backend-install.log" 2>/dev/null; then
        fail "expected the installer to run 'kapsl $1'"
    fi
}

reject_backend_install() {
    if [ -e "${install_dir}/backend-install.log" ]; then
        fail "expected no 'kapsl backend install'; got $(tr '\n' ';' < "${install_dir}/backend-install.log")"
    fi
}

# --- cases ------------------------------------------------------------------
echo "case: CUDA installs the CUDA build alone; its packs come on first use"
run_install "cuda" cuda
expect_status 0
expect_binary "cuda12"
expect_only_kapsl
expect_log "signed llama.cpp and ONNX Runtime CUDA packs, verified and installed on first use"
reject_log "CUDA compiled"
expect_log "installed on first eligible run"
reject_backend_install

echo "case: direct CUDA wrapper selects the same CUDA build"
run_cuda_wrapper "cuda-wrapper" "${installer_dir}/install-cuda.sh"
expect_status 0
expect_binary "cuda12"
expect_only_kapsl
reject_backend_install

echo "case: beta CUDA wrapper selects the beta CUDA build"
run_cuda_wrapper "beta-cuda-wrapper" "${installer_dir}/install-beta-cuda.sh"
expect_status 0
expect_binary "cuda12"
reject_backend_install

echo "case: generic beta wrapper selects portable runtime without an NVIDIA driver"
run_cuda_wrapper "beta-wrapper-cpu" "${installer_dir}/install-beta.sh"
expect_status 0
expect_binary "portable"

echo "case: generic beta wrapper detects a working NVIDIA driver"
cat > "${fake_bin}/nvidia-smi" <<'EOF'
#!/bin/sh
case "${1:-}" in
    -L) echo 'GPU 0: fixture' ;;
    --query-gpu=*) echo '0, fixture GPU, 20480, 24576' ;;
esac
exit 0
EOF
chmod +x "${fake_bin}/nvidia-smi"
run_cuda_wrapper "beta-wrapper-cuda" "${installer_dir}/install-beta.sh"
expect_status 0
expect_binary "cuda12"
expect_log "Free GPU memory: GPU 0 (fixture GPU) 20.0 GB of 24.0 GB"

echo "case: vllm prefetch goes through kapsl backend install"
run_install "cuda-prefetch" cuda vllm
expect_status 0
expect_backend_install "backend install vllm --target linux-x86_64-cuda"
if grep -qvF "backend install vllm " "${install_dir}/backend-install.log" 2>/dev/null; then
    fail "a vllm prefetch also asked for another backend"
fi
expect_log "managed vLLM backend installed"

echo "case: llama-cpp and onnx prefetch goes through kapsl backend install"
run_install "cpu-prefetch-packs" cpu "llama-cpp, onnx"
expect_status 0
expect_binary "portable"
expect_backend_install "backend install llama-cpp --target linux-x86_64-cpu"
expect_backend_install "backend install onnx --target linux-x86_64-cpu"

echo "case: all prefetches managed vLLM and every signed pack on CUDA"
run_install "cuda-prefetch-all" cuda all
expect_status 0
expect_backend_install "backend install vllm --target linux-x86_64-cuda"
expect_log "managed vLLM backend installed"
expect_backend_install "backend install llama-cpp --target linux-x86_64-cuda"
expect_backend_install "backend install onnx --target linux-x86_64-cuda"
expect_backend_install "backend install sglang --target linux-x86_64-cuda"

echo "case: all on a CPU install skips the CUDA-only servers"
run_install "cpu-prefetch-all" cpu all
expect_status 0
expect_backend_install "backend install llama-cpp --target linux-x86_64-cpu"
expect_backend_install "backend install onnx --target linux-x86_64-cpu"
if grep -qF "sglang" "${install_dir}/backend-install.log" 2>/dev/null; then
    fail "all on a CPU install asked for sglang"
fi
if grep -qF "vllm" "${install_dir}/backend-install.log" 2>/dev/null; then
    fail "all on a CPU install asked for vllm"
fi

echo "case: a TensorRT install fetches the TensorRT ONNX pack, not a provider pack"
run_install "tensorrt" tensorrt
expect_status 0
expect_binary "cuda12"
expect_only_kapsl
expect_backend_install "backend install onnx --target linux-x86_64-tensorrt"
reject_log "provider pack"

echo "case: a TensorRT install asks for the TensorRT ONNX pack and SGLang"
run_install "tensorrt-prefetch-onnx" tensorrt "onnx,sglang"
expect_status 0
expect_backend_install "backend install onnx --target linux-x86_64-tensorrt"
expect_backend_install "backend install sglang --target linux-x86_64-tensorrt"
if grep -qF "llama-cpp" "${install_dir}/backend-install.log" 2>/dev/null; then
    fail "an onnx,sglang prefetch also asked for llama-cpp"
fi
if grep -qF "vllm" "${install_dir}/backend-install.log" 2>/dev/null; then
    fail "an onnx,sglang prefetch also asked for vllm"
fi

echo "case: vllm or sglang named on a CPU install fails before downloading"
for backend in vllm sglang; do
    run_install "cpu-prefetch-${backend}" cpu "${backend}"
    if [ "${install_status}" -eq 0 ]; then
        fail "a ${backend} prefetch on a CPU install unexpectedly succeeded"
    fi
    expect_log "vllm and sglang run on CUDA only"
    if [ -e "${install_dir}/kapsl" ]; then
        fail "a ${backend} prefetch on a CPU install installed a runtime"
    fi
done

echo "case: an unknown backend prefetch fails before downloading"
run_install "prefetch-invalid" cpu "llama-cpp,triton"
if [ "${install_status}" -eq 0 ]; then
    fail "an unknown backend prefetch unexpectedly succeeded"
fi
expect_log "Unsupported backend prefetch 'triton'"
if [ -e "${install_dir}/kapsl" ]; then
    fail "an unknown backend prefetch installed a runtime"
fi

echo "case: a failed pack prefetch fails the install"
export FIXTURE_BACKEND_INSTALL_FAILS=1
run_install "prefetch-fails" cpu llama-cpp
unset FIXTURE_BACKEND_INSTALL_FAILS
if [ "${install_status}" -eq 0 ]; then
    fail "a failed pack prefetch unexpectedly succeeded"
fi
expect_log "fixture pack signature mismatch"

echo "case: llama-cpp and onnx packs are prefetched on linux-aarch64 too"
cp "${fake_bin}/uname" "${test_root}/uname-x86_64"
cat > "${fake_bin}/uname" <<'EOF'
#!/bin/sh
case "${1:-}" in
    -m) echo aarch64 ;;
    *) echo Linux ;;
esac
EOF
run_install "arm-prefetch" cpu "llama-cpp,onnx"
cp "${test_root}/uname-x86_64" "${fake_bin}/uname"
expect_status 0
expect_binary "arm-portable"
expect_backend_install "backend install llama-cpp --target linux-aarch64-cpu"
expect_backend_install "backend install onnx --target linux-aarch64-cpu"

echo "case: an older runtime without backend install"
cp "${asset_dir}/${portable_asset}" "${test_root}/current-portable.tar.gz"
make_bundle "${portable_asset}" "old-portable" legacy-cpu no
run_install "old-prefetch" cpu llama-cpp
if [ "${install_status}" -eq 0 ]; then
    fail "a named prefetch on a runtime without backend install unexpectedly succeeded"
fi
expect_log "has no 'kapsl backend install' command"
run_install "old-prefetch-all" cpu all
expect_status 0
expect_binary "old-portable"
expect_log "it fetches the llama-cpp pack on first use"
expect_log "it fetches the onnx pack on first use"
cp "${test_root}/current-portable.tar.gz" "${asset_dir}/${portable_asset}"
cp "${asset_dir}/${cuda_asset}" "${test_root}/current-cuda.tar.gz"
make_bundle "${cuda_asset}" "old-cuda12" legacy-cuda no
run_install "old-prefetch-vllm" cuda vllm
if [ "${install_status}" -eq 0 ]; then
    fail "a named vllm prefetch on a runtime without backend install unexpectedly succeeded"
fi
expect_log "so the vllm pack cannot be prefetched"
run_install "old-prefetch-cuda-all" cuda all
expect_status 0
expect_binary "old-cuda12"
expect_log "it fetches the vllm pack on first use"
expect_log "it fetches the sglang pack on first use"
expect_log "managed vLLM will be verified and installed on first eligible run"
cp "${test_root}/current-cuda.tar.gz" "${asset_dir}/${cuda_asset}"

echo "case: a CUDA release before 0.3.2 keeps its built-in engines and TensorRT provider pack"
cp "${asset_dir}/${cuda_asset}" "${test_root}/current-cuda.tar.gz"
make_bundle "${cuda_asset}" "legacy-cuda12" legacy-cuda
run_install "legacy-cuda" cuda
expect_status 0
expect_binary "legacy-cuda12"
expect_file "kapsl-provider-cuda12.json"
expect_file "libonnxruntime_providers_cuda.so"
expect_log "GGUF models: CUDA compiled"
expect_log "ONNX models: CUDA execution provider installed"
reject_backend_install
run_install "legacy-tensorrt" tensorrt
expect_status 0
expect_binary "legacy-cuda12"
expect_file "kapsl-provider-tensorrt10.json"
expect_log "Installing Kapsl tensorrt10 provider pack"
reject_backend_install
cp "${test_root}/current-cuda.tar.gz" "${asset_dir}/${cuda_asset}"

echo "case: CPU and the default install remain portable"
run_install "cpu" cpu
expect_status 0
expect_binary "portable"
expect_only_kapsl
expect_log "Checking the connection to 127.0.0.1:18081... ok"
expect_log "Free disk space:"
if [ -r /proc/meminfo ]; then
    expect_log "Free memory:"
fi
reject_log "CUDA compiled"
reject_backend_install
run_install "default" -
expect_status 0
expect_binary "portable"
reject_log "CUDA compiled"
reject_backend_install

echo "case: a vllm pack that fails verification fails the install"
export FIXTURE_BACKEND_INSTALL_FAILS=1
run_install "vllm-fails" cuda vllm
unset FIXTURE_BACKEND_INSTALL_FAILS
if [ "${install_status}" -eq 0 ]; then
    fail "a failed vllm pack install unexpectedly succeeded"
fi
expect_log "fixture pack signature mismatch"
reject_log "managed vLLM backend installed"

echo "case: missing CUDA bundle fails instead of silently installing CPU"
mv "${asset_dir}/${cuda_asset}" "${test_root}/held-cuda.tar.gz"
run_install "cuda-missing" cuda
if [ "${install_status}" -eq 0 ]; then
    fail "missing CUDA bundle unexpectedly succeeded"
fi
expect_log "no CPU runtime was substituted"
if [ -e "${install_dir}/kapsl" ]; then
    fail "missing CUDA bundle installed a runtime"
fi
mv "${test_root}/held-cuda.tar.gz" "${asset_dir}/${cuda_asset}"

echo "case: corrupt CUDA bundle fails instead of silently installing CPU"
cp "${asset_dir}/${cuda_asset}" "${test_root}/valid-cuda.tar.gz"
printf 'corrupt' > "${asset_dir}/${cuda_asset}"
run_install "cuda-corrupt" cuda
if [ "${install_status}" -eq 0 ]; then
    fail "corrupt CUDA bundle unexpectedly succeeded"
fi
expect_log "no CPU runtime was substituted"
cp "${test_root}/valid-cuda.tar.gz" "${asset_dir}/${cuda_asset}"

echo "case: an unreachable download server stops the install before downloading"
saved_base_url="${base_url}"
base_url="http://127.0.0.1:1"
run_install "unreachable" cpu
if [ "${install_status}" -eq 0 ]; then
    fail "an install from an unreachable server unexpectedly succeeded"
fi
expect_log "Cannot reach 127.0.0.1:1: the connection was refused"
if [ -e "${install_dir}" ]; then
    fail "an install from an unreachable server created ${install_dir}"
fi
run_cuda_wrapper "unreachable-wrapper" "${installer_dir}/install-cuda.sh"
if [ "${install_status}" -eq 0 ]; then
    fail "a wrapper whose installer download failed unexpectedly succeeded"
fi
expect_log "Cannot download the Kapsl installer from http://127.0.0.1:1/install.sh"
base_url="${saved_base_url}"

echo "case: a disk without room stops the install before it fills up"
cat > "${fake_bin}/df" <<'EOF'
#!/bin/sh
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "fixture 1000 1000 ${FIXTURE_DF_FREE_KIB} 100% /"
EOF
chmod +x "${fake_bin}/df"
export FIXTURE_DF_FREE_KIB=0
run_install "no-room-download" cpu
if [ "${install_status}" -eq 0 ]; then
    fail "an install onto a full disk unexpectedly succeeded"
fi
expect_log "Not enough disk space: the download of ${portable_asset} needs"
expect_log "which has 0 bytes free"
if [ -e "${install_dir}/kapsl" ]; then
    fail "an install onto a full disk installed a runtime"
fi
# Room for the archive, not for what it holds.
export FIXTURE_DF_FREE_KIB=4
run_install "no-room-unpack" cpu
if [ "${install_status}" -eq 0 ]; then
    fail "an install onto a nearly full disk unexpectedly succeeded"
fi
expect_log "Not enough disk space: unpacking ${portable_asset} needs"
if [ -e "${install_dir}/kapsl" ]; then
    fail "an install onto a nearly full disk installed a runtime"
fi
unset FIXTURE_DF_FREE_KIB
rm -f "${fake_bin}/df"

echo "case: old CPU release without a bundle uses the bare executable"
mv "${asset_dir}/${portable_asset}" "${test_root}/held-portable.tar.gz"
run_install "cpu-no-bundle" cpu
expect_status 0
expect_binary "single-exe"
mv "${test_root}/held-portable.tar.gz" "${asset_dir}/${portable_asset}"

echo "case: the release check covers every asset install.sh downloaded"
checked="${test_root}/checked-assets"
"${script_dir}/verify-installer-assets.sh" \
    --version "${version}" --platform linux-x86_64 --list > "${checked}"
covered="${test_root}/covered-assets"
cp "${checked}" "${covered}"
"${script_dir}/verify-installer-assets.sh" \
    --version "${version}" --platform linux-aarch64 --list >> "${covered}"
# One download is not required of a release: the TensorRT provider pack, which
# only releases before 0.3.2 have.
echo "kapsl-provider-tensorrt10-${version}-linux-x86_64.tar.gz" >> "${covered}"
requested="${test_root}/requested-assets"
sed -n 's#.*"GET /runtime/\(beta/\)\{0,1\}v'"${version}"'/\([^ ]*\) HTTP.*#\2#p' "${server_log}" \
    | sort -u > "${requested}"
log_file="${requested}"
if [ ! -s "${requested}" ]; then
    fail "the fixture server recorded no asset downloads"
fi
while IFS= read -r asset; do
    if ! grep -Fxq "${asset}" "${covered}"; then
        fail "install.sh downloaded '${asset}', which verify-installer-assets.sh does not check"
    fi
done < "${requested}"
while IFS= read -r asset; do
    if ! grep -Fxq "${asset}" "${requested}"; then
        fail "the release check requires '${asset}', which no case downloaded"
    fi
done < "${checked}"

if [ "${failures}" -ne 0 ]; then
    echo "${failures} install.sh case(s) failed." >&2
    exit 1
fi

echo "All install.sh cases passed."
