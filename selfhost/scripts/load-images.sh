#!/usr/bin/env bash
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# On a machine without internet: check the images that save-images.sh packed and load them into Docker.
#
#   (first make sure who made the archive: docs/self-hosting/install.md, "Install without internet")
#   tar xf voice-bench-<version>-linux-<arch>.tar && cd voice-bench-<version>-linux-<arch>
#   selfhost/scripts/load-images.sh
#
# Then go on as in README.md: .env, `docker compose up -d`. Nothing is fetched from a network.
#
# The checks here find a damaged copy and an archive that holds other images than it lists. They cannot tell who made it:
# this script and its lists come out of the same archive.
set -euo pipefail

die() { echo "load-images: $*" >&2; exit 1; }
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

root="$(cd "$(dirname "$0")/../.." && pwd)"
[ -f "$root/images/SHA256SUMS" ] || die "no images/ in $root: run this inside an unpacked voice-bench-<version>-linux-<arch>.tar"
[ "$(wc -l <"$root/images/SHA256SUMS")" -eq 3 ] || die "images/SHA256SUMS is damaged. Copy the archive again"
echo "checking the files"
(cd "$root/images" && sha256 -c SHA256SUMS >/dev/null) || die "a file in images/ is damaged or was changed. Copy the archive again"

here="$(docker version -f '{{.Server.Os}}/{{.Server.Arch}}')" || die "Docker does not answer"
platform="$(cat "$root/images/platform.txt")"
[ "$here" = "$platform" ] || die "these images are for $platform and this machine is $here: get the archive for $here"

# What Docker will tag is written inside the archive: in manifest.json, and for newer versions in index.json. Both must name
# exactly the images of images.txt.
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
list="$root/images/images.txt"
export LC_ALL=C                                               # one order for sort and comm
short() { sed -E 's#^docker\.io/(library/)?##' | sort -u; }  # Docker's name: docker.io/library/postgres:18 is postgres:18
strange() { die "the archive does not hold exactly the images it lists ($1). Nothing was loaded"; }
tar -tzf "$root/images/images.tar.gz" >"$tmp/files" || die "images.tar.gz cannot be read"
grep -E '(^|/)(manifest\.json|index\.json|repositories)$' "$tmp/files" | sort >"$tmp/indexes" || true
[ "$(grep -cxF manifest.json "$tmp/indexes")" = 1 ] || strange "it has no manifest.json, or more than one"
[ -z "$(uniq -d "$tmp/indexes")" ] && ! grep -vxE 'manifest\.json|index\.json|repositories' "$tmp/indexes" >/dev/null || strange "it has a second index"
indexes=(manifest.json)
! grep -qxF index.json "$tmp/indexes" || indexes+=(index.json)
tar -xzf "$root/images/images.tar.gz" -C "$tmp" "${indexes[@]}"
for index in "${indexes[@]}"; do
    # one line, no spaces; an escaped character could hide a name from the search below
    tr -d ' \t\r\n' <"$tmp/$index" >"$tmp/$index.line"
    ! grep -q '\\' "$tmp/$index.line" || strange "$index has escaped characters"
done
entries="$(grep -oi '"Config":' "$tmp/manifest.json.line" | wc -l)"
tagged="$(grep -oiE '"RepoTags":\["[^]]+\]' "$tmp/manifest.json.line" | wc -l)"
[ "$entries" -gt 0 ] && [ "$entries" -eq "$tagged" ] || strange "one has no name"
grep -oiE '"RepoTags":\[[^]]*\]' "$tmp/manifest.json.line" | sed 's/^[^[]*//' | grep -oE '"[^"]+"' | tr -d '"' | short >"$tmp/tags"
short <"$list" >"$tmp/listed"
others="$(comm -23 "$tmp/tags" "$tmp/listed" | tr '\n' ' ')"
[ -z "$others" ] || strange "not listed: $others"
absent="$(comm -13 "$tmp/tags" "$tmp/listed" | tr '\n' ' ')"
[ -z "$absent" ] || strange "missing: $absent"
if [ -f "$tmp/index.json.line" ]; then
    { grep -oiE '"io\.containerd\.image\.name":"[^"]*"' "$tmp/index.json.line" || true; } | cut -d'"' -f4 | short >"$tmp/names"
    others="$(comm -23 "$tmp/names" "$tmp/listed" | tr '\n' ' ')"
    [ -z "$others" ] || strange "not listed: $others"
fi

id() { docker image inspect -f '{{.Id}}' "$1" 2>/dev/null || true; }
echo "loading these images; this takes a few minutes"
: >"$tmp/before"
while IFS= read -r image; do
    old="$(id "$image")"
    note=""
    [ -z "$old" ] || note=" (already here: the name will mean the image of this archive)"
    echo "  $image$note"
    echo "$old $image" >>"$tmp/before"
done <"$list"
docker load -i "$root/images/images.tar.gz" >"$tmp/loaded" || die "docker load failed (is the disk full?)"
grep '^Loaded image' "$tmp/loaded" || true
others="$(sed -n 's/^Loaded image: //p' "$tmp/loaded" | short | comm -23 - "$tmp/listed" | tr '\n' ' ')"
[ -z "$others" ] && ! grep -q '^Loaded image ID' "$tmp/loaded" || die "Docker also loaded images that are not listed: ${others:-one without a name}. Remove them (docker image rm)"
while IFS= read -r line; do
    old="${line%% *}" image="${line#* }" new="$(id "${line#* }")"
    [ -n "$new" ] || die "$image is missing after loading"
    [ -z "$old" ] || [ "$old" = "$new" ] ||
        echo "WARNING: $image was already on this machine and now means the archive's image. Containers that run keep the old one; whatever is created from $image from now on, by other projects too, gets the new one. The old one was $old" >&2
done <"$tmp/before"

# What compose will ask for must be what was loaded, or it would try to fetch it.
wanted="$(cd "$root" && docker compose config --images | sort -u)" || die "docker compose cannot read compose.yaml and .env"
while IFS= read -r image; do
    grep -Fxq -- "$image" "$root/images/images.txt" ||
        die "loaded, but compose.yaml and .env ask for $image, which is not in this archive: set VOICE_BENCH_IMAGE_REPO, VOICE_BENCH_VERSION, VOICE_BENCH_POSTGRES_IMAGE and VOICE_BENCH_CLICKHOUSE_IMAGE in .env to match images/images.txt"
done <<<"$wanted"
echo "done: go on with .env and docker compose up -d (README.md)"
