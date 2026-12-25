#!/usr/bin/env bash
set -euo pipefail

# Publishes the backend image of a release that is out. The pack build pushed
# it, after its check, to the private staging repository; this copies it to
# the public repository under its release tag. skopeo copies the manifest as
# it is (--preserve-digests), so the image keeps the digest the release's
# record, and a container pack's signed manifest, name.
#
#   publish-backend-image.sh RECORD
#
# RECORD is a dist/<archive>.image.json that build-backend-image.sh wrote with
# KAPSL_BACKEND_IMAGE_PUSH=1, for release $KAPSL_VERSION. Log in first (skopeo
# login, or docker login, whose credentials skopeo also reads).
# KAPSL_BACKEND_IMAGE_TLS_VERIFY=false allows a plain-HTTP registry, as the
# pull request check's local one.

if [ "$#" -ne 1 ]; then
  echo "usage: publish-backend-image.sh RECORD" >&2
  exit 2
fi
: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
record="$1"
tls="${KAPSL_BACKEND_IMAGE_TLS_VERIFY:-true}"

read -r tag staged image backend profile < <(python3 - "$record" <<'PY'
import json, sys
record = json.load(open(sys.argv[1]))
print(*(record.get(key) or "-" for key in ("tag", "staged", "image", "backend", "profile")))
PY
)
digest="${image#*@}"
if [[ ! "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || [ "${staged#*@}" != "$digest" ]; then
  echo "$record names no staged image and published image of one digest; was the image pushed?" >&2
  exit 1
fi
if [ "$tag" != "${image%@*}:$KAPSL_VERSION-$backend-$profile" ]; then
  echo "$record is not the $backend $profile image of release $KAPSL_VERSION: $tag" >&2
  exit 1
fi

skopeo copy --quiet --preserve-digests \
  --src-tls-verify="$tls" --dest-tls-verify="$tls" \
  "docker://$staged" "docker://$tag"
published="$(skopeo inspect --tls-verify="$tls" --format '{{.Digest}}' "docker://$tag")"
if [ "$published" != "$digest" ]; then
  echo "$tag is $published after the copy, not $digest" >&2
  exit 1
fi
skopeo inspect --raw --tls-verify="$tls" "docker://$image" > /dev/null
echo "Published $tag as $image"
