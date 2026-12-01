#!/bin/bash
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "run with sudo: sudo $0 [username]" >&2
  exit 1
fi

target_user=${1:-${SUDO_USER:-}}
if [ -z "$target_user" ] || [ "$target_user" = root ] || ! id "$target_user" >/dev/null 2>&1; then
  echo "usage: sudo $0 <username>" >&2
  exit 1
fi

root=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
dest=/usr/local/libexec/victory-cgroup-scope
sudoers=/etc/sudoers.d/victory-cgroup

install -d -m 0755 -o root -g root /usr/local/libexec
install -m 0755 -o root -g root "$root/tools/victory-cgroup-scope" "$dest"

tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
printf '%s ALL=(root) NOPASSWD: %s\n' "$target_user" "$dest" > "$tmp"
chmod 0440 "$tmp"
visudo -cf "$tmp" >/dev/null
install -m 0440 -o root -g root "$tmp" "$sudoers"

echo "installed $dest and $sudoers for user $target_user"
