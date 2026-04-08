# ToolsmithBench sandbox image.
#
# A small, fixed environment used for executing both built-in tools and
# agent-authored tools. Network is disabled at run time via --network=none;
# this image only needs to ship a few language runtimes and common parsers.
FROM python:3.13-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        bash coreutils findutils grep sed gawk \
        ca-certificates \
        g++ \
        jq \
        libxml2-utils \
        miller \
        nodejs \
        sqlite3 \
        file \
 && rm -rf /var/lib/apt/lists/*

# Tiny, dependency-free helpers the harness expects to exist on PATH.
RUN pip install --no-cache-dir 'jsonschema==4.21.1'

# Non-root user. Tool entries run as this user; mounted dirs must be writable.
RUN useradd --create-home --shell /bin/bash --uid 1000 agent
USER agent
WORKDIR /work

# Container is started by `docker run -d ... sleep infinity`; the harness
# drives execution via `docker exec`.
CMD ["sleep", "infinity"]
