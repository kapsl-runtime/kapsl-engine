#!/usr/bin/env bash
# Re-sign a backend pack's dylibs with the Developer ID that signs kapsl.
#
# The kapsl in the macOS .pkg runs with the hardened runtime, whose library
# validation loads only libraries signed by Apple or by kapsl's own team. Pack
# builds call this as their macOS signing hook (`HOOK LIBRARY...`) on staged
# copies, before the archive and its digests are made. It needs the certificate
# in a keychain (.github/actions/import-apple-signing) and APPLE_TEAM_ID.
set -euo pipefail

: "${APPLE_TEAM_ID:?APPLE_TEAM_ID is required to sign pack libraries}"
if [ "$#" -eq 0 ]; then
  echo "usage: $0 LIBRARY..." >&2
  exit 2
fi
for library in "$@"; do
  if [ ! -f "$library" ] || [ -L "$library" ]; then
    echo "Not a regular file: $library" >&2
    exit 1
  fi
done

# The same identity as the kapsl binary in the .pkg.
codesign --force --timestamp --options runtime \
  --sign "Developer ID Application: Kapsl ($APPLE_TEAM_ID)" "$@"
codesign --verify --strict "$@"
