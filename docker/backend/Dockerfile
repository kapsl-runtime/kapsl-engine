# syntax=docker/dockerfile:1

# The userland of one managed backend pack, for a pack that runs in a container
# (backend contract, "Running in a container"). The pack's own bootstrap.sh
# installs its standalone Python and its offline wheelhouse at
# /opt/kapsl/backend, as an install of the pack on a host does, so the image
# holds the same certified versions as the pack. As on a host, the pack's
# backend-pack.json goes next to them: an adapter reads its profile there.
#
# The image has no entrypoint of its own: the engine runs the pack's
# entrypoint in it, as the engine's user, with no network and every
# capability dropped.
#
# The build context is an extracted pack archive (its backends/ folder).
# .github/scripts/build-backend-image.sh builds and checks the image.

ARG BASE_IMAGE=ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

FROM ${BASE_IMAGE} AS install
# A registry takes layers up to a size, and the CUDA environments are larger
# than that in one piece. The CUDA libraries and PyTorch go into layers of
# their own, the rest into a third. Installing and splitting in one step moves
# the files instead of copying them; the pack is mounted, not copied in.
RUN --mount=type=bind,source=backends,target=/tmp/pack/backends,rw \
    set -eu; \
    set -- /tmp/pack/backends/*-bootstrap; \
    if [ "$#" -ne 1 ] || [ ! -x "$1/bootstrap.sh" ]; then \
      echo "The build context needs exactly one backends/<name>-bootstrap with bootstrap.sh" >&2; \
      exit 1; \
    fi; \
    "$1/bootstrap.sh" "$1" /opt/kapsl/backend; \
    cp "$1/backend-pack.json" /opt/kapsl/backend/backend-pack.json; \
    site=/opt/kapsl/backend/lib/python3.12/site-packages; \
    test -d "$site"; \
    for part in nvidia torch; do \
      mkdir -p "/layers/$part$site"; \
      if [ -d "$site/$part" ]; then mv "$site/$part" "/layers/$part$site/"; fi; \
    done; \
    mkdir -p /layers/rest/opt/kapsl; \
    mv /opt/kapsl/backend /layers/rest/opt/kapsl/

FROM ${BASE_IMAGE}
# The compiler packages the backend needs while it runs. Triton, which PyTorch
# and the CUDA backends use, compiles a small launcher with the system C
# compiler when it first runs a kernel. SGLang builds the allocator of an
# elastic KV pool with the C++ compiler at every start.
ARG COMPILERS=""
RUN if [ -n "$COMPILERS" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends $COMPILERS libc6-dev \
      && rm -rf /var/lib/apt/lists/*; \
    fi
COPY --from=install /layers/nvidia/ /
COPY --from=install /layers/torch/ /
COPY --from=install /layers/rest/ /
# The engine passes no PATH, and the pack's scripts start `python3` by name.
ENV PATH=/opt/kapsl/backend/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

ARG KAPSL_VERSION=""
ARG KAPSL_REVISION=""
ARG KAPSL_BACKEND=""
ARG KAPSL_PROFILE=""
LABEL org.opencontainers.image.title="kapsl-backend ${KAPSL_BACKEND} ${KAPSL_PROFILE}" \
      org.opencontainers.image.description="Userland of the Kapsl ${KAPSL_BACKEND} ${KAPSL_PROFILE} backend pack" \
      org.opencontainers.image.source="https://github.com/kapsl-runtime/kapsl-engine" \
      org.opencontainers.image.version="${KAPSL_VERSION}" \
      org.opencontainers.image.revision="${KAPSL_REVISION}" \
      net.kapsl.backend="${KAPSL_BACKEND}" \
      net.kapsl.profile="${KAPSL_PROFILE}"
