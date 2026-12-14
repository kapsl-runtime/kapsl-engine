#!/usr/bin/env sh
# Published one-command Linux x86_64 CUDA installer for the beta channel.
set -e

base_url="${KAPSL_BASE_URL:-https://downloads.kapsl.net}"

if command -v curl >/dev/null 2>&1; then
    fetch="curl -fsSL --connect-timeout 10"
elif command -v wget >/dev/null 2>&1; then
    fetch="wget -qO- --timeout=15 --tries=1"
else
    echo "curl or wget is required" >&2
    exit 1
fi

# Download the installer before running it: piped, a failed download would
# run an empty script and look like success.
url="${base_url}/install-beta-base.sh"
if ! installer="$($fetch "$url")"; then
    echo "Cannot download the Kapsl installer from ${url}." >&2
    echo "Check this host's internet connection, and any proxy (HTTPS_PROXY) or firewall between it and the server." >&2
    exit 1
fi
printf '%s\n' "$installer" | KAPSL_ACCELERATOR=cuda KAPSL_CHANNEL=beta sh -s -- "$@"
