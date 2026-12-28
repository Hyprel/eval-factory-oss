#!/usr/bin/env bash
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# Pack everything an install without internet needs into one file: the images compose.yaml names (Postgres included) for
# one architecture, the compose files, the settings template and the docs.
#
#   selfhost/scripts/save-images.sh [--pull] [--platform linux/amd64|linux/arm64] [OUT_DIR]
#
# --pull      fetch the images first. Without it they must be on this machine.
# --platform  default: this machine's. Another one needs --pull.
# Writes OUT_DIR (default: the current folder)/voice-bench-<version>-<os>-<arch>.tar and its .sha256, which finds a damaged
# copy but does not say who made it. The archives of a release are signed as well (docs/self-hosting/install.md, "Install without internet").
# On the other side: unpack it and run selfhost/scripts/load-images.sh in it (docs/self-hosting/install.md, "Install without internet").
set -euo pipefail

die() { echo "save-images: $*" >&2; exit 1; }
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

pull=0 platform="" out=.
while [ $# -gt 0 ]; do
    case "$1" in
        --pull) pull=1; shift ;;
        --platform) platform="${2:?--platform needs a value}"; shift 2 ;;
        -h | --help) sed -n '3,14s/^# \{0,1\}//p' "$0"; exit 0 ;;
        -*) die "unknown option $1" ;;
        *) out="$1"; shift ;;
    esac
done

root="$(cd "$(dirname "$0")/../.." && pwd)"
top="$root"  # where compose.yaml, README.md and .env.example are: selfhost/ in the source repository
[ -f "$top/compose.yaml" ] || top="$root/selfhost"
[ -f "$top/compose.yaml" ] || die "no compose.yaml in $root"
mkdir -p "$out" && out="$(cd "$out" && pwd)"

here="$(docker version -f '{{.Server.Os}}/{{.Server.Arch}}')" || die "Docker does not answer"
platform="${platform:-$here}"
case "$platform" in linux/amd64 | linux/arm64) ;; *) die "no images for $platform: use linux/amd64 or linux/arm64" ;; esac

names="$(docker compose --project-directory "$root" -f "$top/compose.yaml" config --images | sort -u)"
[ -n "$names" ] || die "compose.yaml names no images"
images=()
while IFS= read -r name; do
    [[ "$name" != *@* && "${name##*/}" == *:* ]] || die "$name needs a tag and no digest: an archive keeps images by tag only"
    images+=("$name")
done <<<"$names"

for image in "${images[@]}"; do
    [ "$pull" = 0 ] || docker pull --quiet --platform "$platform" "$image" >/dev/null || die "cannot pull $image"
    found="$(docker image inspect -f '{{.Os}}/{{.Architecture}}' "$image" 2>/dev/null)" || die "$image is not on this machine: use --pull"
    [ "$found" = "$platform" ] || die "$image is here for $found, not $platform: use --pull, or a machine of that architecture"
done

backend="$(grep '/backend:' <<<"$names")" || die "compose.yaml names no backend image"
bundle="voice-bench-${backend##*:}-${platform/\//-}"
stage="$(mktemp -d "$out/.save-images.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
dir="$stage/$bundle"
mkdir -p "$dir/images" "$dir/selfhost/scripts" "$dir/selfhost/secrets" "$dir/docs/backend/app"

cp "$top/compose.yaml" "$top/.env.example" "$top/README.md" "$top/LICENSE" "$top/SECURITY.md" "$dir/"
cp "$root/selfhost/compose.external-db.yaml" "$root/selfhost/VERSION" "$root/selfhost/load_examples.py" "$dir/selfhost/"
cp -R "$root/selfhost/examples" "$root/selfhost/clickhouse" "$root/selfhost/connectors" "$dir/selfhost/"  # compose.yaml mounts the ClickHouse settings and the connectors folder
cp "$root/selfhost/scripts/load-images.sh" "$root/selfhost/scripts/backup.py" "$root/selfhost/scripts/restore.py" "$dir/selfhost/scripts/"
cp "$root/selfhost/secrets/.gitignore" "$dir/selfhost/secrets/"
cp "$root/docs/network.md" "$dir/docs/"
cp -R "$root/docs/self-hosting" "$root/docs/assets" "$dir/docs/"  # README.md links to the guides and shows the pictures
[ ! -f "$root/docs/backend/app/doctor.md" ] || cp "$root/docs/backend/app/doctor.md" "$dir/docs/backend/app/"

save=(docker save)
api="$(docker version -f '{{.Server.APIVersion}}')"
# From API 1.48 on, name the platform: a machine can hold one image for several.
[ "$(printf '1.48\n%s\n' "$api" | sort -V | head -1)" != 1.48 ] || save+=(--platform "$platform")
echo "saving ${#images[@]} images for $platform; this takes a few minutes"
"${save[@]}" "${images[@]}" | gzip >"$dir/images/images.tar.gz"
printf '%s\n' "${images[@]}" >"$dir/images/images.txt"
echo "$platform" >"$dir/images/platform.txt"
(cd "$dir/images" && sha256 images.tar.gz images.txt platform.txt >SHA256SUMS)

COPYFILE_DISABLE=1 tar -C "$stage" -cf "$out/$bundle.tar" "$bundle"
(cd "$out" && sha256 "$bundle.tar" >"$bundle.tar.sha256")
echo "wrote $out/$bundle.tar"
echo "wrote $out/$bundle.tar.sha256"
