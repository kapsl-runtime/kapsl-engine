#!/usr/bin/env bash
# Check that a release carries every asset the public installers request.
#
# installers/install.sh and installers/install.ps1 build their download names
# from the version and the platform. A release that lacks one of those names
# leaves a published install command that cannot work, so each release channel
# runs this check on the assembled assets before it uploads anything, and
# against the public download host after the upload.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
usage: verify-installer-assets.sh --version VERSION --platform PLATFORM...
         [--assets-dir DIRECTORY] [--public-root URL] [--list]

  --platform     linux-x86_64, linux-aarch64, macos-x86_64, macos-aarch64 or
                 windows-x86_64; repeat it for every platform the release builds
  --assets-dir   require every asset as a non-empty file in DIRECTORY
  --public-root  require every asset at URL/<asset> on the download host
  --list         print the asset names and exit
EOF
  exit 2
}

version=""
assets_dir=""
public_root=""
list_only=false
platforms=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --version) [ "$#" -ge 2 ] || usage; version="$2"; shift 2 ;;
    --platform) [ "$#" -ge 2 ] || usage; platforms+=("$2"); shift 2 ;;
    --assets-dir) [ "$#" -ge 2 ] || usage; assets_dir="$2"; shift 2 ;;
    --public-root) [ "$#" -ge 2 ] || usage; public_root="${2%/}"; shift 2 ;;
    --list) list_only=true; shift ;;
    *) usage ;;
  esac
done
if [ -z "$version" ] || [ "${#platforms[@]}" -eq 0 ]; then
  usage
fi
if [ "$list_only" = false ] && [ -z "$assets_dir" ] && [ -z "$public_root" ]; then
  usage
fi

# The names below mirror the installers. test-install-script.sh fails when
# install.sh downloads a name this list does not cover.
installer_assets() {
  platform="$1"
  case "$platform" in
    linux-x86_64 | linux-aarch64 | macos-x86_64 | macos-aarch64)
      # install.sh, CPU: the bundle, then the bare executable as its fallback.
      echo "kapsl-${version}-${platform}.tar.gz"
      echo "kapsl-${version}-${platform}"
      ;;
    windows-x86_64)
      # install.ps1: the bundle, then the bare executable as its fallback.
      echo "kapsl-${version}-${platform}.zip"
      echo "kapsl-${version}-${platform}.exe"
      # install.ps1 -Accelerator cuda and tensorrt.
      echo "kapsl-provider-cuda12-${version}-${platform}.zip"
      echo "kapsl-provider-tensorrt10-${version}-${platform}.zip"
      ;;
    *)
      echo "Unsupported installer platform: $platform" >&2
      return 1
      ;;
  esac
  if [ "$platform" = linux-x86_64 ]; then
    # install.sh --accelerator cuda and tensorrt.
    echo "kapsl-${version}-${platform}-cuda12.tar.gz"
    echo "kapsl-provider-tensorrt10-${version}-${platform}.tar.gz"
    # install.sh --prefetch-backends vllm, which also verifies the checksum.
    echo "kapsl-backend-vllm-${version}-${platform}.tar.gz"
    echo "kapsl-backend-vllm-${version}-${platform}.tar.gz.sha256"
  fi
}

assets=()
for platform in "${platforms[@]}"; do
  names="$(installer_assets "$platform")" || exit 1
  while IFS= read -r name; do
    assets+=("$name")
  done <<< "$names"
done

if [ "$list_only" = true ]; then
  printf '%s\n' "${assets[@]}"
  exit 0
fi

missing=0
if [ -n "$assets_dir" ]; then
  if [ ! -d "$assets_dir" ]; then
    echo "Release asset directory does not exist: $assets_dir" >&2
    exit 1
  fi
  for name in "${assets[@]}"; do
    if [ ! -s "$assets_dir/$name" ]; then
      echo "Missing installer asset: $name (not in $assets_dir)" >&2
      missing=$((missing + 1))
    fi
  done
  if [ "$missing" -ne 0 ]; then
    echo "$missing asset(s) that the public installers request are missing from this release." >&2
    exit 1
  fi
  echo "All ${#assets[@]} installer assets are present in $assets_dir"
fi

if [ -n "$public_root" ]; then
  # A new object can take a moment to appear behind the public host.
  attempts="${KAPSL_INSTALLER_ASSET_ATTEMPTS:-10}"
  delay="${KAPSL_INSTALLER_ASSET_RETRY_SECONDS:-30}"
  for name in "${assets[@]}"; do
    url="$public_root/$name"
    attempt=1
    while true; do
      status="$(curl --silent --head --location --output /dev/null \
        --connect-timeout 15 --max-time 60 --write-out '%{http_code}' "$url" || true)"
      if [ "$status" = 200 ]; then
        break
      fi
      case "$status" in
        000 | 404 | 408 | 429 | 5??) ;;
        *) attempt="$attempts" ;;
      esac
      if [ "$attempt" -ge "$attempts" ]; then
        echo "Installer asset is not public: $url (HTTP $status)" >&2
        missing=$((missing + 1))
        break
      fi
      attempt=$((attempt + 1))
      sleep "$delay"
    done
  done
  if [ "$missing" -ne 0 ]; then
    echo "$missing asset(s) that the public installers request are not downloadable from $public_root." >&2
    exit 1
  fi
  echo "All ${#assets[@]} installer assets are public under $public_root"
fi
