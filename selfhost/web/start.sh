#!/bin/sh
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# Start the web server with its two settings, which nginx cannot read from the environment itself:
#   BACKEND_URL      where the backend is, as http://host:port. Default http://backend:8765.
#   TRUSTED_PROXIES  addresses or CIDR ranges of the proxies in front, separated by commas. Only a request that comes from
#                    one of them has its X-Forwarded-For believed, and in it the last address that is not a trusted proxy.
#                    Default: none; every caller is the address it connects from. The widest range taken is /8 (10.0.0.0/8,
#                    the largest private network) or, for IPv6, /32 (what one organization is given at most): a wider one,
#                    or two halves of everything, would let strangers name their own address.
set -eu

fail() {
    echo "voice-bench web: refusing to start: $1" >&2
    exit 1
}

backend="${BACKEND_URL:-http://backend:8765}"
backend="${backend%/}"
# The values go into nginx's configuration, so only the characters an address needs are let through.
printf '%s' "$backend" | tr '\n' ' ' | grep -Eq '^http://([A-Za-z0-9._-]+|\[[0-9A-Fa-f:.]+\])(:[0-9]{1,5})?$' ||
    fail "BACKEND_URL must look like http://backend:8765 (http, a host and a port, no path)"

conf=/tmp/voice-bench
mkdir -p "$conf"
echo "proxy_pass $backend;" >"$conf/backend.conf"

: >"$conf/proxies.conf"
for proxy in $(printf '%s' "${TRUSTED_PROXIES:-}" | tr ',\n\t' '   '); do
    printf '%s' "$proxy" | grep -Eq '^[0-9A-Fa-f.:]+(/[0-9]{1,3})?$' ||
        fail "TRUSTED_PROXIES takes IP addresses and CIDR ranges separated by commas, not '$proxy'"
    case "$proxy" in
        *:*/*) widest=32 ;;
        */*) widest=8 ;;
        *) widest=0 ;;
    esac
    [ "$widest" = 0 ] || [ "${proxy##*/}" -ge "$widest" ] ||
        fail "TRUSTED_PROXIES: '$proxy' covers too many addresses (at most a /$widest): anyone in it could claim to be someone else. List only your proxies"
    echo "set_real_ip_from $proxy;" >>"$conf/proxies.conf"
done
if [ -s "$conf/proxies.conf" ]; then
    printf 'real_ip_header X-Forwarded-For;\nreal_ip_recursive on;\n' >>"$conf/proxies.conf"
fi

exec nginx -g 'daemon off;'
