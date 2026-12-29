# syntax=docker/dockerfile:1.7
# Commit image for triton-inference-server/backend (libtritonbackend), built on the org base.
FROM ghcr.io/savantenvs/base:20261023

ARG COMMIT
ARG REPO_URL
ARG SOURCE_DATE_EPOCH
ARG SANITIZER_FLAGS
ARG COVERAGE_FLAGS=
ARG MAYHEM_JOBS=

# rapidjson (header-only) is what TritonJson wraps; pinned through SOURCE_DATE_EPOCH when set.
USER root
RUN [ -n "$SOURCE_DATE_EPOCH" ] && repro-sources-list.sh || true ; \
    apt-get update && apt-get install -yq --no-install-recommends rapidjson-dev \
 && rm -rf /var/lib/apt/lists/*

# triton common (TritonJson, AsyncWorkQueue) and core (C API headers; the library itself is the Triton
# server, which a backend never links statically), at pinned commits, source only (SPEC §6.2 item 19).
ARG TRITON_COMMON_REV=53b818bb1799d6fc1f0de82be8bf93fa1985efbb
ARG TRITON_CORE_REV=cbd6a7e7236fb9045807498aaff7cda2e2f3ddc0
RUN set -e; \
    for spec in "common:${TRITON_COMMON_REV}" "core:${TRITON_CORE_REV}"; do \
      name="${spec%%:*}"; rev="${spec##*:}"; d="/opt/toolchains/deps/triton-${name}"; \
      mkdir -p "$d/src" && git -C "$d/src" init -q \
      && git -C "$d/src" fetch -q --depth 1 "https://github.com/triton-inference-server/${name}.git" "$rev" \
      && git -C "$d/src" checkout -q FETCH_HEAD && rm -rf "$d/src/.git"; \
    done \
 && chmod -R a+rX /opt/toolchains/deps

USER mayhem
WORKDIR /mayhem
COPY --chown=2000:2000 . /mayhem

RUN if [ -x /opt/mayhem/ccache/prefill ]; then /opt/mayhem/ccache/prefill bash mayhem/build.sh; \
    else bash mayhem/build.sh; fi

RUN if [ -f mayhem/test.sh ]; then bash mayhem/test.sh; else echo "no mayhem/test.sh"; fi

LABEL org.opencontainers.image.source="${REPO_URL}" \
      org.opencontainers.image.revision="${COMMIT}" \
      rlenv.tier="commit" \
      rlenv.source_date_epoch="${SOURCE_DATE_EPOCH}" \
      rlenv.user="mayhem"

USER mayhem
WORKDIR /mayhem
