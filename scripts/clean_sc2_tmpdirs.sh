#!/bin/bash
# Remove the StarCraft II working directories that no live process is using.
#
# Every time StarCraft II is started it makes a directory under /tmp, and those
# directories are not removed when the process ends.  A long collection makes
# tens of thousands of them, which fills the disk, so they are cleaned up
# here.  Three conditions have to hold before a directory is removed:
#
#   * it belongs to this account;
#   * no running StarCraft II process claims it -- checked twice, once from
#     the process list and once from the working directory the processes
#     actually sit in;
#   * it has not been touched for a while, so a directory that was in use a
#     moment ago is never removed.
#
# On top of that the script refuses to run when the number of directories it
# would remove is much larger than the number that are in use, because that
# would mean the "in use" test is broken rather than that the disk is full.
#
# Usage: bash scripts/clean_sc2_tmpdirs.sh
set -uo pipefail

tmp_list="$(mktemp)"
cwd_list="$(mktemp)"
stale="$(mktemp)"
trap 'rm -f "$tmp_list" "$cwd_list" "$stale"' EXIT

# the working directories the running StarCraft II processes are using
# (the process list shows them with a trailing slash, the directory names
# below do not have one, so the slash is taken off before comparing)
ps -eo args | grep "[/]home/jxy/StarCraftII" | grep -o -- "-tempDir [^ ]*" \
    | awk '{print $2}' | sed 's:/*$::' | sort -u > "$tmp_list"

# the same thing, read from where the processes actually are
for link in /proc/[0-9]*/cwd; do
    target="$(readlink "$link" 2>/dev/null)" || continue
    case "$target" in
        /tmp/sc-*) printf '%s\n' "${target%/}" ;;
    esac
done | sort -u > "$cwd_list"

live_count="$(wc -l < "$tmp_list")"

# every directory under /tmp that belongs to this account, that no running
# StarCraft II process claims, and that has not been touched for a while
find /tmp -maxdepth 1 -name "sc-*" -user "$(id -un)" -mmin "+${STALE_MINUTES:-30}" 2>/dev/null \
    | sed 's:/*$::' | grep -vx -F -f "$tmp_list" | grep -vx -F -f "$cwd_list" > "$stale" || true

count="$(wc -l < "$stale")"
if [ "$count" -gt 0 ] && [ "$count" -gt $((live_count + 200)) ]; then
    echo "refusing to remove $count directories while only $live_count are in use; the check looks broken"
    exit 1
fi
if [ "$count" -gt 0 ]; then
    while IFS= read -r dir; do
        [ -n "$dir" ] && rm -rf -- "$dir" 2>/dev/null
    done < "$stale"
fi
echo "removed $count stale StarCraft II working directories ($live_count in use)"
