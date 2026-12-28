#!/usr/bin/env bash
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# Two throwaway Postgres servers for the database settings' tests (tests/test_database_settings.py and
# auth/database-settings.test.js), in DIR, on localhost:
#   postgres_servers.sh start DIR TLS_PORT ASCII_PORT
#   postgres_servers.sh stop DIR
#   postgres_servers.sh resign DIR CA-NAME      # the TLS server's certificate, now signed by ca or other-ca
# tls:   TLS only, certificate for `localhost` signed by DIR/ca.pem (DIR/other-ca.pem signed nothing).
# ascii: no TLS, SQL_ASCII unless a database says otherwise, in another time zone.
# On both, the user `app` is no superuser and has the password p@ss/w:rd#?%&+ "é'. Databases: `ready` (UTF8, with a schema
# of its own for app), `no_rights`, `no_schema`, `read_only`, and `ascii` on the second.
set -euo pipefail
export LC_ALL=C  # macOS: Postgres does not start without a locale

# PG_BIN wins; otherwise PATH, Homebrew kegs, then Debian/Ubuntu's versioned lib dirs. macOS sort has no -V.
find_pg_bin() {
  local d newest=""
  if [ -n "${PG_BIN:-}" ]; then
    [ -x "$PG_BIN/initdb" ] && [ -x "$PG_BIN/pg_ctl" ] && { echo "$PG_BIN"; return 0; }
    return 1
  fi
  if command -v initdb >/dev/null 2>&1; then
    dirname "$(command -v initdb)"
    return 0
  fi
  for d in /opt/homebrew/opt/postgresql@18/bin /opt/homebrew/opt/postgresql@17/bin \
           /opt/homebrew/opt/postgresql@16/bin /opt/homebrew/opt/postgresql/bin \
           /usr/local/opt/postgresql@18/bin /usr/local/opt/postgresql@17/bin \
           /usr/local/opt/postgresql@16/bin /usr/local/opt/postgresql/bin \
           /opt/homebrew/bin /usr/local/bin; do
    [ -x "$d/initdb" ] && [ -x "$d/pg_ctl" ] && { echo "$d"; return 0; }
  done
  for d in /usr/lib/postgresql/*/bin; do
    [ -x "$d/initdb" ] && [ -x "$d/pg_ctl" ] && newest="$d"
  done
  [ -n "$newest" ] && { echo "$newest"; return 0; }
  return 1
}
bin="$(find_pg_bin)" || { echo "no Postgres server programs (initdb) on this machine" >&2; exit 3; }
dir="$2"

if [ "$1" = stop ]; then
  for name in tls ascii; do
    [ ! -f "$dir/$name/postmaster.pid" ] || "$bin/pg_ctl" -D "$dir/$name" -m immediate -w stop >/dev/null
  done
  exit
fi

sign() { # CA-NAME
  openssl x509 -req -in "$dir/server.csr" -CA "$dir/$1.pem" -CAkey "$dir/$1.key" -set_serial 1 -days 2 -extfile "$dir/server.ext" -out "$dir/server.pem" 2>/dev/null
}
if [ "$1" = resign ]; then
  sign "$3"
  "$bin/pg_ctl" -D "$dir/tls" reload >/dev/null
  exit
fi

ca() { # NAME
  openssl req -x509 -newkey rsa:2048 -nodes -days 2 -subj "/CN=$1" -keyout "$dir/$1.key" -out "$dir/$1.pem" \
    -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" 2>/dev/null
}
ca ca && ca other-ca
openssl req -newkey rsa:2048 -nodes -subj "/CN=localhost" -keyout "$dir/server.key" -out "$dir/server.csr" 2>/dev/null
printf 'subjectAltName=DNS:localhost\nbasicConstraints=CA:FALSE\n' >"$dir/server.ext"
sign ca
chmod 600 "$dir/server.key"

serve() { # NAME PORT ENCODING HBA-TYPE EXTRA-SETTINGS...
  local data="$dir/$1" port="$2" encoding="$3" type="$4" setting
  shift 4
  "$bin/initdb" -D "$data" -U postgres --encoding="$encoding" --locale=C --auth=trust --no-sync >/dev/null
  # no socket: a test folder's path can be too long for one
  printf 'host all postgres 127.0.0.1/32 trust\n%s all app 127.0.0.1/32 scram-sha-256\n%s all app ::1/128 scram-sha-256\n' "$type" "$type" >"$data/pg_hba.conf"
  {
    printf "port = %s\nlisten_addresses = 'localhost'\nunix_socket_directories = ''\nfsync = off\nmax_connections = 60\n" "$port"
    for setting in "$@"; do echo "$setting"; done
  } >>"$data/postgresql.conf"
  "$bin/pg_ctl" -D "$data" -l "$dir/${data##*/}.log" -w -t 30 start >/dev/null
  "$bin/psql" -q -v ON_ERROR_STOP=1 -h 127.0.0.1 -p "$port" -U postgres -d postgres <<'SQL'
SET client_encoding = 'UTF8';
SET password_encryption = 'scram-sha-256';
CREATE ROLE app LOGIN PASSWORD 'p@ss/w:rd#?%&+ "é''';
CREATE DATABASE ready ENCODING 'UTF8' TEMPLATE template0;
CREATE DATABASE no_rights ENCODING 'UTF8' TEMPLATE template0;
CREATE DATABASE no_schema ENCODING 'UTF8' TEMPLATE template0;
CREATE DATABASE read_only ENCODING 'UTF8' TEMPLATE template0;
CREATE DATABASE ascii ENCODING 'SQL_ASCII' TEMPLATE template0;
ALTER DATABASE read_only SET default_transaction_read_only = on;
\connect ready
-- another application's tables, further along the search path, with names of ours
CREATE TABLE public.member (id int);
CREATE TABLE public.projects (id int);
GRANT SELECT ON ALL TABLES IN SCHEMA public TO app;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
CREATE SCHEMA app AUTHORIZATION app;
\connect no_rights
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
\connect no_schema
DROP SCHEMA public;
SQL
}
serve tls "$3" UTF8 hostssl "ssl = on" "ssl_cert_file = '$dir/server.pem'" "ssl_key_file = '$dir/server.key'"
serve ascii "$4" SQL_ASCII host "timezone = 'Asia/Kolkata'"
