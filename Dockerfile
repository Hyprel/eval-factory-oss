# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# The app image: FastAPI on :8765 serving /api, /v1/traces, the compat routes and the built frontend.
# Build: docker build --platform linux/amd64 -t voice-bench-app:local .
# the release script builds from `git archive HEAD`, so only committed files reach the image.
#
# Build args, each true or false (default: the ARG lines below):
#   INCLUDE_HARVESTER       the bundled intent harvester; false builds a tree without harvester/
#   INCLUDE_INSIGHTS_MODEL  bake Insights' embedding model in; false leaves it out (Insights then needs it at run time)
#
# `--target web` builds the self-hosted web server instead (nginx with the same frontend; selfhost/web/).
# Base images are pinned by digest, so a build today and one next month start from the same files. The pins hold back
# security fixes too: refresh them before each release and when the image scan asks for it
# (`docker buildx imagetools inspect <name>:<tag>` prints a tag's digest of today).
ARG INCLUDE_HARVESTER=false

# ---------------------------------------------------------------- harvester: its code, prompts and config, or nothing
# Only the stage INCLUDE_HARVESTER names is built, so harvester/ need not exist when it is false.
FROM scratch AS harvester-true
COPY harvester/harvester/ /app/harvester/harvester/
COPY harvester/prompts/ /app/harvester/prompts/
COPY harvester/config/ /app/harvester/config/

FROM scratch AS harvester-false
# Empty: nothing is copied.

FROM harvester-${INCLUDE_HARVESTER} AS harvester

# ---------------------------------------------------------------- frontend: frontend/dist
# On the builder's own architecture: the bundle is the same for every platform.
FROM --platform=$BUILDPLATFORM node:22-trixie-slim@sha256:45721e27b64d8e502e2f73c1662ecc4ec1e21da6c750402cbff7b508b4e42298 AS frontend
# The pnpm the lockfiles were written with (lockfileVersion 9.0).
ARG PNPM_VERSION=12.29.0
RUN npm install -g "pnpm@${PNPM_VERSION}" && pnpm --version
WORKDIR /src/frontend
COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile
COPY frontend/ ./
RUN pnpm build

# ---------------------------------------------------------------- web: the self-hosted web server (not in the app image)
FROM nginx:1.30-alpine@sha256:83cc137be6094da4a311e2882a048eb15d463ff06250f4c05dd611d27468bdce AS web
# Alpine's security fixes since this base was published: here they come sooner than a new base image does.
RUN apk upgrade --no-cache
COPY selfhost/web/main.conf /etc/nginx/nginx.conf
COPY selfhost/web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --chmod=755 selfhost/web/start.sh /usr/local/bin/voice-bench-web
COPY --from=frontend /src/frontend/dist/ /usr/share/nginx/html/
RUN rm -rf /docker-entrypoint.d /docker-entrypoint.sh && chown -R 101:101 /var/cache/nginx
# The nginx user, by number so that Kubernetes can tell it is not root. The root filesystem may be read-only: only /tmp
# (settings, pid) and /var/cache/nginx (uploads on their way through) are written.
USER 101:101
EXPOSE 8080
HEALTHCHECK --interval=5s --timeout=3s --start-period=5s --retries=10 \
  CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:8080/healthz"]
ENTRYPOINT ["/usr/local/bin/voice-bench-web"]

# ---------------------------------------------------------------- python: the dependencies
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS python-base

FROM python-base AS python-deps
COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# Cached until uv.lock changes. Runtime only: the dev group (pytest) stays out.
COPY pyproject.toml uv.lock .python-version ./
COPY packages/piimask/ packages/piimask/
# --no-editable: piimask is copied into the venv, so the app stage needs no packages/
RUN uv sync --frozen --no-dev --no-install-project --no-editable --no-cache

# ---------------------------------------------------------------- python: the app
FROM python-base AS app
# No package tools in the image that runs: uv stays in the stage above, and pip goes.
RUN rm -rf /usr/local/lib/python3.12/site-packages/pip* /usr/local/lib/python3.12/ensurepip /usr/local/bin/pip*

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DATA_DIR=/app/data

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
COPY --from=python-deps /app/.venv /app/.venv

# Insights' embedding model (backend/app/insights.py, INSIGHTS_EMBED_MODEL default), baked in so the server never
# downloads it. It lives outside /app/data because that path is the data-disk volume and would hide it.
ARG EMBED_MODEL=BAAI/bge-small-en-v1.5
ARG INCLUDE_INSIGHTS_MODEL=true
ENV INSIGHTS_EMBED_MODEL=${EMBED_MODEL} \
    INSIGHTS_MODEL_DIR=/opt/models
RUN if [ "$INCLUDE_INSIGHTS_MODEL" = "true" ]; then \
      python -c "import os, fastembed; m = fastembed.TextEmbedding(os.environ['INSIGHTS_EMBED_MODEL'], cache_dir='/opt/models'); assert len(list(m.embed(['ok']))[0]) > 0" \
      && chmod -R a+rX /opt/models; \
    fi

# Code: backend, the bundled harvester (code, prompts and config; never its data/, out/ or state/), ops scripts, the frontend.
COPY backend/ backend/
COPY --from=harvester / /
# the pull connectors we ship (CONNECTORS_PATH); self-hosted Compose mounts its own folder over this one
COPY selfhost/connectors/ connectors/
COPY scripts/ scripts/
COPY deploy/pii-profiles/ deploy/pii-profiles/
COPY --from=frontend /src/frontend/dist/ frontend/dist/

# `doctor`: checks an install (backend/app/doctor.py). PYTHONPATH is for this command alone: set for the whole image, the
# app's subprocesses would inherit it.
COPY --chmod=755 <<'EOF' /usr/local/bin/doctor
#!/bin/sh
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
PYTHONPATH=/app/backend exec python -m app.doctor "$@"
EOF

# Non-root. The data dirs are volumes on the VM's data disk, owned by this uid there.
# harvester/config is writable too: the harvester's approve step adds approved sources to it.
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home app \
 && mkdir -p /app/data \
 && chown -R app:app /app/data \
 && if [ -d /app/harvester/harvester ]; then \
      mkdir -p /app/harvester/data /app/harvester/out /app/harvester/state \
      && chown -R app:app /app/harvester/data /app/harvester/out /app/harvester/state /app/harvester/config; \
    fi
USER app

# The baked model loads with no network (insights.py tries local_files_only first).
RUN if [ "$INCLUDE_INSIGHTS_MODEL" = "true" ]; then \
      HF_HUB_OFFLINE=1 python -c "import os, fastembed; fastembed.TextEmbedding(os.environ['INSIGHTS_EMBED_MODEL'], cache_dir='/opt/models', local_files_only=True)"; \
    fi

VOLUME ["/app/data"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=4).status == 200 else 1)"]

# --no-proxy-headers: uvicorn never takes the client address or scheme from X-Forwarded-* headers. The app's port is
# reachable from the compose networks (the metric-code sandbox shares one), so such a header could come from anyone;
# the socket peer must stay the real one, because a loopback peer is the only request let through without a Cloudflare
# Access JWT (backend/app/cf_access.py, which also restores the https scheme on requests that came through Access).
# The /api/auth proxy takes the client address from cf-connecting-ip, and only on requests with a valid Access JWT.
# --timeout-graceful-shutdown leaves time for the lifespan shutdown (backend/app/main.py) inside compose's
# stop_grace_period.
CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8765", \
     "--no-proxy-headers", "--timeout-graceful-shutdown", "10"]
