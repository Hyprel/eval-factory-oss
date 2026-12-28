#!/usr/bin/env bash
# Run a self-hosted Langfuse in podman: an optional, export-only mirror of platform traces; nothing in the app reads it.
# First start writes secrets to data/langfuse.env and the API keys (LANGFUSE_*) to .env.
# Usage: scripts/langfuse.sh [start|stop|logs|login]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SECRETS="$ROOT/data/langfuse.env"
COMPOSE=(podman-compose --in-pod false -p voice-bench-langfuse -f "$ROOT/scripts/langfuse/compose.yml")
export LANGFUSE_PORT="${LANGFUSE_PORT:-3100}"

hex() { openssl rand -hex "$1"; }

secrets() {
    mkdir -p "$ROOT/data"
    if [ ! -f "$SECRETS" ]; then
        umask 077
        cat >"$SECRETS" <<EOF
LANGFUSE_PUBLIC_KEY=pk-lf-$(hex 16)
LANGFUSE_SECRET_KEY=sk-lf-$(hex 16)
LF_UI_EMAIL=dev@voicebench.local
LF_UI_PASSWORD=$(hex 12)
LF_POSTGRES_PASSWORD=$(hex 16)
LF_CLICKHOUSE_PASSWORD=$(hex 16)
LF_REDIS_PASSWORD=$(hex 16)
LF_MINIO_PASSWORD=$(hex 16)
LF_SALT=$(hex 16)
LF_ENCRYPTION_KEY=$(hex 32)
LF_NEXTAUTH_SECRET=$(hex 32)
EOF
    fi
    set -a
    # shellcheck disable=SC1090
    . "$SECRETS"
    set +a
    # The app reads its Langfuse settings from .env; add them once.
    if ! grep -q '^LANGFUSE_PUBLIC_KEY=' "$ROOT/.env" 2>/dev/null; then
        printf '\n# Self-hosted Langfuse (scripts/langfuse.sh)\nLANGFUSE_HOST=http://127.0.0.1:%s\nLANGFUSE_PUBLIC_KEY=%s\nLANGFUSE_SECRET_KEY=%s\n' \
            "$LANGFUSE_PORT" "$LANGFUSE_PUBLIC_KEY" "$LANGFUSE_SECRET_KEY" >>"$ROOT/.env"
        echo "added LANGFUSE_HOST and keys to .env (restart the app to pick them up)"
    fi
}

start() {
    secrets
    # Up to three tries: on a first boot langfuse-web can exit before Postgres accepts connections, and `up -d`
    # starts it again.
    for _ in 1 2 3; do
        "${COMPOSE[@]}" up -d || true  # a container caught mid-restart fails this try; the next one starts it
        for _ in $(seq 45); do
            curl -fs "http://127.0.0.1:$LANGFUSE_PORT/api/public/health" >/dev/null 2>&1 && break 2
            sleep 2
        done
    done
    curl -fs "http://127.0.0.1:$LANGFUSE_PORT/api/public/health" && echo
    echo "Langfuse UI: http://127.0.0.1:$LANGFUSE_PORT  (scripts/langfuse.sh login prints the sign-in)"
}

case "${1:-start}" in
    start) start ;;
    stop) secrets >/dev/null; "${COMPOSE[@]}" stop ;;
    logs) secrets >/dev/null; "${COMPOSE[@]}" logs -f langfuse-web langfuse-worker ;;
    login) secrets >/dev/null; echo "$LF_UI_EMAIL / $LF_UI_PASSWORD" ;;
    *) echo "usage: $0 [start|stop|logs|login]" >&2; exit 2 ;;
esac
