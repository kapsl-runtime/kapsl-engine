#!/usr/bin/env sh
# Published Kapsl CLI installer
# Usage: curl -fsSL https://downloads.kapsl.net/install.sh | sh
# CUDA: curl -fsSL https://downloads.kapsl.net/install-cuda.sh | sh
set -e

BASE_URL="${KAPSL_BASE_URL:-https://downloads.kapsl.net}"
BIN_NAME="kapsl"
INSTALL_DIR="${KAPSL_INSTALL_DIR:-$HOME/.local/bin}"
ACCELERATOR="${KAPSL_ACCELERATOR:-cpu}"
CHANNEL="${KAPSL_CHANNEL:-stable}"
VERSION="${KAPSL_VERSION:-}"
PREFETCH_BACKENDS="${KAPSL_PREFETCH_BACKENDS:-}"

usage() {
    cat <<'EOF'
Install Kapsl

Usage:
  install.sh [--accelerator cpu|cuda|tensorrt] [--channel stable|beta]
             [--version VERSION] [--install-dir DIR] [--base-url URL]
             [--prefetch-backends LIST]

  llama.cpp and ONNX Runtime come from signed backend packs, which Kapsl
  downloads and verifies on first use: CPU packs on every platform, plus CUDA
  (llama-cpp, onnx) and TensorRT (onnx) packs on Linux x86_64. A TensorRT
  install is the CUDA runtime with the TensorRT ONNX Runtime pack prefetched.

  --prefetch-backends takes a comma-separated list of vllm, sglang, llama-cpp
  and onnx, or all, or none. Listed backends are downloaded and verified now
  instead of on first use. vllm and sglang need a CUDA or TensorRT install.

Examples:
  curl -fsSL https://downloads.kapsl.net/install.sh | sh
  curl -fsSL https://downloads.kapsl.net/install-cuda.sh | sh
  curl -fsSL https://downloads.kapsl.net/install.sh | sh -s -- --accelerator tensorrt
  curl -fsSL https://downloads.kapsl.net/install.sh | sh -s -- --prefetch-backends llama-cpp,onnx
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --accelerator)
            [ "$#" -ge 2 ] || { echo "--accelerator requires a value" >&2; exit 1; }
            ACCELERATOR="$2"
            shift 2
            ;;
        --channel)
            [ "$#" -ge 2 ] || { echo "--channel requires a value" >&2; exit 1; }
            CHANNEL="$2"
            shift 2
            ;;
        --version)
            [ "$#" -ge 2 ] || { echo "--version requires a value" >&2; exit 1; }
            VERSION="$2"
            shift 2
            ;;
        --install-dir)
            [ "$#" -ge 2 ] || { echo "--install-dir requires a value" >&2; exit 1; }
            INSTALL_DIR="$2"
            shift 2
            ;;
        --base-url)
            [ "$#" -ge 2 ] || { echo "--base-url requires a value" >&2; exit 1; }
            BASE_URL="$2"
            shift 2
            ;;
        --prefetch-backends)
            [ "$#" -ge 2 ] || { echo "--prefetch-backends requires a value" >&2; exit 1; }
            PREFETCH_BACKENDS="$2"
            shift 2
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown installer option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

case "$CHANNEL" in
    stable) RUNTIME_PATH="runtime" ;;
    beta) RUNTIME_PATH="runtime/beta" ;;
    *)
        echo "Unsupported channel '${CHANNEL}'. Use stable or beta." >&2
        exit 1
        ;;
esac

# ---------------------------------------------------------------------------
# Detect OS and arch
# ---------------------------------------------------------------------------
detect_platform() {
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$os" in
        Linux)  os="linux" ;;
        Darwin) os="macos" ;;
        *)
            echo "Unsupported OS: $os" >&2
            exit 1
            ;;
    esac

    case "$arch" in
        x86_64 | amd64) arch="x86_64" ;;
        aarch64 | arm64) arch="aarch64" ;;
        *)
            echo "Unsupported architecture: $arch" >&2
            exit 1
            ;;
    esac

    echo "${os}-${arch}"
}

# ---------------------------------------------------------------------------
# Resolve latest version from R2
# ---------------------------------------------------------------------------
latest_version() {
    url="${BASE_URL}/${RUNTIME_PATH}/latest.txt"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- "$url"
    else
        echo "curl or wget is required" >&2
        exit 1
    fi
}

# ---------------------------------------------------------------------------
# Download a file
# ---------------------------------------------------------------------------
download() {
    url="$1"
    dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --progress-bar "$url" -o "$dest"
    else
        wget -q --show-progress "$url" -O "$dest"
    fi
}

# ---------------------------------------------------------------------------
# Connection, disk and memory checks
# ---------------------------------------------------------------------------
# Stop before anything is downloaded when the download server cannot be
# reached. Any HTTP answer, a 404 included, shows that the connection works.
check_connection() {
    server="${BASE_URL#*://}"
    server="${server%%/*}"
    probe="${BASE_URL}/${RUNTIME_PATH}/latest.txt"
    printf "Checking the connection to %s... " "$server"
    status=0
    if command -v curl >/dev/null 2>&1; then
        curl -sSL -o /dev/null --connect-timeout 10 --max-time 30 "$probe" 2>/dev/null || status=$?
        case "$status" in
            0) reason="" ;;
            5) reason="the proxy's host name could not be resolved" ;;
            6) reason="its host name could not be resolved" ;;
            7) reason="the connection was refused" ;;
            28) reason="the connection timed out" ;;
            35 | 51 | 53 | 54 | 58 | 59 | 60 | 77 | 80 | 82 | 83 | 90 | 91)
                reason="the secure (TLS) connection failed"
                ;;
            *) reason="curl failed with exit code ${status}" ;;
        esac
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O /dev/null --timeout=15 --tries=1 "$probe" 2>/dev/null || status=$?
        case "$status" in
            # 8: the server answered with an error.
            0 | 8) reason="" ;;
            4) reason="a network error occurred" ;;
            5) reason="the secure (TLS) connection failed" ;;
            *) reason="wget failed with exit code ${status}" ;;
        esac
    else
        echo ""
        echo "curl or wget is required" >&2
        exit 1
    fi
    if [ -z "$reason" ]; then
        echo "ok"
        return 0
    fi
    echo "failed"
    echo "Cannot reach ${server}: ${reason}." >&2
    echo "Check this host's internet connection, and any proxy (HTTPS_PROXY) or firewall between it and ${server}." >&2
    exit 1
}

# BYTES as people read them, for example 12.4 GB.
human_size() {
    awk -v bytes="$1" 'BEGIN {
        split("bytes KB MB GB TB", unit, " ")
        size = bytes + 0
        i = 1
        while (size >= 1024 && i < 5) { size /= 1024; i++ }
        if (i == 1) printf "%d %s\n", size, unit[i]
        else printf "%.1f %s\n", size, unit[i]
    }'
}

# DIR, or its nearest parent that exists: df needs an existing path.
existing_dir() {
    dir="$1"
    while [ ! -d "$dir" ] && [ "$dir" != "/" ] && [ "$dir" != "." ]; do
        dir="$(dirname "$dir")"
    done
    echo "$dir"
}

# The bytes free on the disk that holds DIR, or nothing when df cannot say.
free_bytes() {
    free_kib="$(df -Pk "$(existing_dir "$1")" 2>/dev/null | awk 'NR == 2 { print $4 }')"
    case "$free_kib" in
        "" | *[!0-9]*) ;;
        *) echo "$((free_kib * 1024))" ;;
    esac
}

# The filesystem that holds DIR.
filesystem_of() {
    df -P "$(existing_dir "$1")" 2>/dev/null | awk 'NR == 2 { print $1 }'
}

# Stop unless the disk that holds DIR has NEED bytes free for WHAT.
check_room() {
    room_need="$1"
    room_what="$2"
    room_dir="$3"
    room_free="$(free_bytes "$room_dir")"
    [ -n "$room_free" ] || return 0
    [ "$room_free" -lt "$room_need" ] || return 0
    echo "Not enough disk space: ${room_what} needs $(human_size "$room_need") on the disk that holds ${room_dir}, which has $(human_size "$room_free") free." >&2
    echo "Free some space, or choose another directory: --install-dir for Kapsl, TMPDIR for the download." >&2
    exit 1
}

# The size in bytes of the file at URL, or nothing when the server does not
# say.
remote_size() {
    if command -v curl >/dev/null 2>&1; then
        curl -fsSLI --connect-timeout 10 --max-time 30 "$1" 2>/dev/null
    else
        wget -q -S --spider --timeout=15 --tries=1 "$1" 2>&1
    fi | tr -d '\r' | awk 'tolower($1) == "content-length:" && $2 ~ /^[0-9]+$/ { size = $2 } END { print size }'
}

# Where Kapsl caches backend packs, as the runtime chooses it.
backend_cache_dir() {
    if [ -n "${KAPSL_BACKEND_CACHE_DIR:-}" ]; then
        echo "$KAPSL_BACKEND_CACHE_DIR"
    elif [ "$(uname -s)" = "Darwin" ]; then
        echo "${HOME}/Library/Application Support/kapsl/backends"
    else
        echo "${XDG_DATA_HOME:-${HOME}/.local/share}/kapsl/backends"
    fi
}

# The free and total memory of this host, or nothing when it cannot be read.
memory_text() {
    case "$(uname -s)" in
        Linux)
            [ -r /proc/meminfo ] || return 0
            mem_total="$(awk '$1 == "MemTotal:" { print $2 }' /proc/meminfo)"
            mem_free="$(awk '$1 == "MemAvailable:" { print $2 }' /proc/meminfo)"
            [ -n "$mem_free" ] || mem_free="$(awk '$1 == "MemFree:" { print $2 }' /proc/meminfo)"
            mem_total="${mem_total:+$((mem_total * 1024))}"
            mem_free="${mem_free:+$((mem_free * 1024))}"
            ;;
        Darwin)
            mem_total="$(sysctl -n hw.memsize 2>/dev/null || true)"
            mem_free="$(vm_stat 2>/dev/null | awk '
                /page size of/ { for (i = 1; i < NF; i++) if ($i == "of") size = $(i + 1) }
                /^Pages (free|inactive|speculative):/ { sub(/\.$/, "", $NF); pages += $NF }
                END { if (size && pages) printf "%.0f\n", pages * size }' || true)"
            ;;
        *) return 0 ;;
    esac
    case "${mem_total}:${mem_free}" in
        *[!0-9:]* | :* | *:) return 0 ;;
    esac
    echo "$(human_size "$mem_free") of $(human_size "$mem_total")"
}

# Show what this host has free for Kapsl: disk space, memory and GPU memory.
# Information only: each download checks its own room.
report_resources() {
    pack_dir="$(backend_cache_dir)"
    echo "Free disk space:"
    for place in "${INSTALL_DIR}|Kapsl" "$(dirname "$TMP_DIR")|download" "${pack_dir}|backend packs"; do
        place_dir="${place%|*}"
        place_free="$(free_bytes "$place_dir")"
        if [ -n "$place_free" ]; then
            echo "  $(human_size "$place_free") in ${place_dir} (${place##*|})"
        else
            echo "  unknown in ${place_dir} (${place##*|})"
        fi
    done
    memory="$(memory_text)"
    if [ -n "$memory" ]; then
        echo "Free memory: ${memory}"
    fi
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null \
        | while IFS=',' read -r gpu_index gpu_name gpu_free gpu_total; do
            gpu_index="$(echo "$gpu_index" | tr -d ' ')"
            gpu_name="$(echo "$gpu_name" | sed 's/^ *//; s/ *$//')"
            gpu_free="$(echo "$gpu_free" | tr -d ' ')"
            gpu_total="$(echo "$gpu_total" | tr -d ' ')"
            # Some GPUs report no memory of their own ([N/A]).
            case "${gpu_free}:${gpu_total}" in
                *[!0-9:]* | :* | *:) continue ;;
            esac
            echo "Free GPU memory: GPU ${gpu_index} (${gpu_name}) $(human_size "$((gpu_free * 1048576))") of $(human_size "$((gpu_total * 1048576))")"
        done
}

# Install a bundle tarball into "$INSTALL_DIR". Returns non-zero (after
# reporting why) if it could not be downloaded, unpacked, or did not carry the
# binary, so the caller can try a different bundle.
install_bundle() {
    bundle_file="$1"
    bundle_url="${BASE_URL}/${RUNTIME_PATH}/v${VERSION}/${bundle_file}"
    bundle_tmp="${TMP_DIR}/${bundle_file}"
    extract_dir="${TMP_DIR}/extract-${bundle_file}"

    bundle_bytes="$(remote_size "$bundle_url")"
    if [ -n "$bundle_bytes" ]; then
        check_room "$bundle_bytes" "the download of ${bundle_file}" "$TMP_DIR"
    fi
    if ! download "$bundle_url" "$bundle_tmp"; then
        echo "Bundle ${bundle_file} is unavailable." >&2
        return 1
    fi

    # The archive's contents go to the temporary directory, then to the
    # install directory.
    unpacked_bytes="$(gzip -l "$bundle_tmp" 2>/dev/null | awk 'NR == 2 { print $2 }' || true)"
    case "$unpacked_bytes" in
        "" | *[!0-9]*) ;;
        *)
            if [ "$(filesystem_of "$TMP_DIR")" = "$(filesystem_of "$INSTALL_DIR")" ]; then
                check_room "$((unpacked_bytes * 2))" "unpacking ${bundle_file}" "$INSTALL_DIR"
            else
                check_room "$unpacked_bytes" "unpacking ${bundle_file}" "$TMP_DIR"
                check_room "$unpacked_bytes" "installing ${bundle_file}" "$INSTALL_DIR"
            fi
            ;;
    esac

    mkdir -p "$extract_dir"
    if ! tar -xzf "$bundle_tmp" -C "$extract_dir"; then
        echo "Failed to extract ${bundle_file}." >&2
        return 1
    fi

    bundle_bin="$(find "$extract_dir" -type f -name "$BIN_NAME" | head -n 1)"
    if [ -z "$bundle_bin" ]; then
        echo "Bundle ${bundle_file} does not contain ${BIN_NAME}." >&2
        return 1
    fi

    cp -R "$(dirname "$bundle_bin")/." "$INSTALL_DIR/"
    chmod +x "${INSTALL_DIR}/${BIN_NAME}"
    INSTALLED_BUNDLE_DIR="$(dirname "$bundle_bin")"
}

# Releases before 0.3.2 carry ONNX Runtime in the runtime and add TensorRT
# through a provider pack beside the binary. Only those releases publish one.
install_provider_pack() {
    provider="$1"
    provider_version="$2"
    pack_file="kapsl-provider-${provider}${provider_version}-${VERSION}-${PLATFORM}.tar.gz"
    pack_url="${BASE_URL}/${RUNTIME_PATH}/v${VERSION}/${pack_file}"
    pack_tmp="${TMP_DIR}/${pack_file}"

    echo "Installing Kapsl ${provider}${provider_version} provider pack..."
    download "$pack_url" "$pack_tmp"
    tar -xzf "$pack_tmp" -C "$INSTALL_DIR"
}

# On Linux, confirm the installed binary's shared libraries resolve; a missing
# one (typically libgomp.so.1) would otherwise fail at first run.
check_runtime_libs() {
    [ "$(uname -s)" = "Linux" ] || return 0
    missing=""
    if command -v ldd >/dev/null 2>&1; then
        missing="$(LD_LIBRARY_PATH="${INSTALL_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
            ldd "${INSTALL_DIR}/${BIN_NAME}" 2>/dev/null | awk '/not found/ { print $1 }')"
    elif command -v ldconfig >/dev/null 2>&1 \
        && grep -aFq 'libgomp.so.1' "${INSTALL_DIR}/${BIN_NAME}" \
        && ! ldconfig -p 2>/dev/null | grep -Fq 'libgomp.so.1'; then
        missing="libgomp.so.1"
    fi
    [ -n "$missing" ] || return 0

    echo "Kapsl was installed to ${INSTALL_DIR}/${BIN_NAME} but cannot run: missing $(echo "$missing" | tr '\n' ' ')" >&2
    case "$missing" in
        *libgomp*)
            echo "Kapsl needs libgomp1: run sudo apt-get install -y libgomp1" >&2
            echo "On Fedora/RHEL: run sudo dnf install -y libgomp" >&2
            ;;
    esac
    exit 1
}

# Download, verify and cache one signed backend pack through the installed
# runtime, which owns the pack index, its signature and the cache layout.
prefetch_backend_pack() {
    backend="$1"
    kapsl_bin="${INSTALL_DIR}/${BIN_NAME}"
    with_libs="${INSTALL_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

    if ! LD_LIBRARY_PATH="$with_libs" "$kapsl_bin" backend install --help >/dev/null 2>&1; then
        if [ -n "$PREFETCH_ALL" ]; then
            echo "kapsl ${VERSION} cannot prefetch backend packs; it fetches the ${backend} pack on first use."
            return 0
        fi
        echo "kapsl ${VERSION} has no 'kapsl backend install' command, so the ${backend} pack cannot be prefetched." >&2
        echo "Install a newer version, or leave ${backend} out of --prefetch-backends." >&2
        exit 1
    fi

    echo "Prefetching the signed ${backend} backend pack..."
    LD_LIBRARY_PATH="$with_libs" "$kapsl_bin" backend install "$backend" \
        --target "${PLATFORM}-${PACK_ACCELERATOR}"
    if [ "$backend" = "vllm" ]; then
        PREFETCHED_VLLM=1
    fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
PLATFORM="$(detect_platform)"

# The backend-pack target family this install serves (`kapsl backend install
# --target <platform>-<cpu|cuda|tensorrt>`).
case "$ACCELERATOR" in
    cpu) PACK_ACCELERATOR="cpu" ;;
    cuda | cuda12) PACK_ACCELERATOR="cuda" ;;
    tensorrt | tensorrt10) PACK_ACCELERATOR="tensorrt" ;;
    *)
        echo "Unsupported accelerator '${ACCELERATOR}'. Use cpu, cuda, or tensorrt." >&2
        exit 1
        ;;
esac

PREFETCH_ALL=""
PREFETCH_VLLM=""
PREFETCHED_VLLM=""
PREFETCH_SGLANG=""
PREFETCH_LLAMA_CPP=""
PREFETCH_ONNX=""
set -f
saved_ifs="$IFS"
IFS=', '
for backend in $PREFETCH_BACKENDS; do
    case "$backend" in
        "" | none) ;;
        all) PREFETCH_ALL=1 PREFETCH_VLLM=1 PREFETCH_SGLANG=1 PREFETCH_LLAMA_CPP=1 PREFETCH_ONNX=1 ;;
        vllm) PREFETCH_VLLM=1 ;;
        sglang) PREFETCH_SGLANG=1 ;;
        llama-cpp | llama_cpp | llama.cpp) PREFETCH_LLAMA_CPP=1 ;;
        onnx) PREFETCH_ONNX=1 ;;
        *)
            echo "Unsupported backend prefetch '${backend}'. Use a comma-separated list of vllm, sglang, llama-cpp and onnx, or all, or none." >&2
            exit 1
            ;;
    esac
done
IFS="$saved_ifs"
set +f

# `all` means "whatever this install can use"; a named backend is a request
# the installer must not silently drop.
# vLLM and SGLang run on CUDA only.
if [ "$PACK_ACCELERATOR" = "cpu" ]; then
    if [ -z "$PREFETCH_ALL" ] && { [ -n "$PREFETCH_VLLM" ] || [ -n "$PREFETCH_SGLANG" ]; }; then
        echo "vllm and sglang run on CUDA only; install with --accelerator cuda or tensorrt to prefetch them." >&2
        exit 1
    fi
    PREFETCH_VLLM=""
    PREFETCH_SGLANG=""
fi

case "$ACCELERATOR" in
    cuda | cuda12 | tensorrt | tensorrt10)
        if [ "$PLATFORM" != "linux-x86_64" ]; then
            echo "The ${ACCELERATOR} runtime is currently available only for Linux x86_64." >&2
            exit 1
        fi
        ;;
esac

check_connection

if [ -z "$VERSION" ]; then
    printf "Fetching latest version... "
    VERSION="$(latest_version)"
    echo "$VERSION"
fi

case "$ACCELERATOR" in
    cpu)
        BUNDLE_FILE="${BIN_NAME}-${VERSION}-${PLATFORM}.tar.gz"
        ;;
    cuda | cuda12 | tensorrt | tensorrt10)
        # The CUDA build of Kapsl. Its llama.cpp and ONNX Runtime packs carry
        # their own CUDA libraries, so only the NVIDIA driver is a host
        # prerequisite.
        BUNDLE_FILE="${BIN_NAME}-${VERSION}-${PLATFORM}-cuda12.tar.gz"
        ;;
esac

BIN_FILE="${BIN_NAME}-${VERSION}-${PLATFORM}"
DOWNLOAD_URL="${BASE_URL}/${RUNTIME_PATH}/v${VERSION}/${BIN_FILE}"

echo "Installing kapsl ${VERSION} (${CHANNEL}, ${PLATFORM}) to ${INSTALL_DIR}..."

mkdir -p "$INSTALL_DIR"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

report_resources

if ! install_bundle "$BUNDLE_FILE"; then
    if [ "$ACCELERATOR" != "cpu" ]; then
        echo "The requested ${ACCELERATOR} runtime is unavailable; no CPU runtime was substituted." >&2
        exit 1
    fi

    # Old CPU releases may only have the bare executable. Accelerator installs
    # deliberately do not use this fallback because it cannot run GGUF on CUDA.
    echo "Falling back to single executable." >&2
    tmp="${TMP_DIR}/${BIN_FILE}"
    download "$DOWNLOAD_URL" "$tmp"
    chmod +x "$tmp"
    mv "$tmp" "${INSTALL_DIR}/${BIN_NAME}"
fi

# A CUDA archive from before 0.3.2 carries ONNX Runtime with its CUDA provider,
# marked by kapsl-provider-cuda12.json. From 0.3.2 the archive holds only
# kapsl, and a TensorRT install fetches the TensorRT ONNX Runtime pack.
BUILT_IN_ENGINES=""
if [ "$PACK_ACCELERATOR" != "cpu" ] && [ -f "${INSTALLED_BUNDLE_DIR}/kapsl-provider-cuda12.json" ]; then
    BUILT_IN_ENGINES=1
fi
if [ "$PACK_ACCELERATOR" = "tensorrt" ]; then
    if [ -n "$BUILT_IN_ENGINES" ]; then
        install_provider_pack "tensorrt" "10"
    else
        PREFETCH_ONNX=1
    fi
fi
check_runtime_libs

# Prefetch is explicit. Normal installations leave these packs, some of them
# several gigabytes, to Kapsl's signed lazy backend manager. PREFETCH_VLLM and
# PREFETCH_SGLANG are set only for CUDA and TensorRT installs.
if [ -n "$PREFETCH_LLAMA_CPP" ]; then
    prefetch_backend_pack llama-cpp
fi
if [ -n "$PREFETCH_ONNX" ]; then
    prefetch_backend_pack onnx
fi
if [ -n "$PREFETCH_VLLM" ]; then
    prefetch_backend_pack vllm
fi
if [ -n "$PREFETCH_SGLANG" ]; then
    prefetch_backend_pack sglang
fi

echo "Installed to ${INSTALL_DIR}/${BIN_NAME}"

# Remind user to add to PATH if needed
case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo ""
        echo "Add the following to your shell profile to use kapsl:"
        echo "  export PATH=\"\$PATH:${INSTALL_DIR}\""
        ;;
esac

echo ""
if [ "$ACCELERATOR" != "cpu" ]; then
    echo "Installed accelerator profile: ${ACCELERATOR}"
    if [ -n "$BUILT_IN_ENGINES" ]; then
        echo "GGUF models: CUDA compiled into this runtime build."
        echo "ONNX models: CUDA execution provider installed."
    else
        echo "GGUF and ONNX models: signed llama.cpp and ONNX Runtime CUDA packs, verified and installed on first use."
    fi
    # A vLLM environment beside the binary comes from an earlier installer.
    if [ -n "$PREFETCHED_VLLM" ] || [ -x "${INSTALL_DIR}/backends/vllm/bin/python" ]; then
        echo "SafeTensors generation models: managed vLLM backend installed."
    else
        echo "SafeTensors generation models: managed vLLM will be verified and installed on first eligible run."
    fi
    echo "A compatible NVIDIA driver is required."
fi
echo "Run 'kapsl --help' to get started."
