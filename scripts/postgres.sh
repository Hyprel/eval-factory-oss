#!/usr/bin/env bash
# Run the app's Postgres in podman. Data lives in data/utils/postgres, owned by you on the host.
# Usage: scripts/postgres.sh [start|stop|logs|psql]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME=voice-bench-postgres
IMAGE=docker.io/library/postgres:18
VOLUME="$ROOT/data/utils/postgres"
PORT="${POSTGRES_PORT:-5432}"
USER_NAME="${POSTGRES_USER:-voicebench}"
PASSWORD="${POSTGRES_PASSWORD:-voicebench}"
DB="${POSTGRES_DB:-voicebench}"

start() {
    mkdir -p "$VOLUME"
    if podman container exists "$NAME"; then
        podman start "$NAME" >/dev/null
    else
        # keep-id maps your host user to the image's postgres user (999), so the files stay yours
        podman run -d --name "$NAME" \
            --userns=keep-id:uid=999,gid=999 \
            -p "127.0.0.1:$PORT:5432" \
            -e POSTGRES_USER="$USER_NAME" -e POSTGRES_PASSWORD="$PASSWORD" -e POSTGRES_DB="$DB" \
            -v "$VOLUME:/var/lib/postgresql" \
            "$IMAGE" >/dev/null
    fi
    for _ in $(seq 30); do
        podman exec "$NAME" pg_isready -U "$USER_NAME" -d "$DB" >/dev/null 2>&1 && break
        sleep 1
    done
    podman exec "$NAME" pg_isready -U "$USER_NAME" -d "$DB"
    echo "DATABASE_URL=postgresql+psycopg://$USER_NAME:$PASSWORD@127.0.0.1:$PORT/$DB"
}

case "${1:-start}" in
    start) start ;;
    stop) podman stop "$NAME" ;;
    logs) podman logs -f "$NAME" ;;
    psql) podman exec -it "$NAME" psql -U "$USER_NAME" -d "$DB" ;;
    *) echo "usage: $0 [start|stop|logs|psql]" >&2; exit 2 ;;
esac
