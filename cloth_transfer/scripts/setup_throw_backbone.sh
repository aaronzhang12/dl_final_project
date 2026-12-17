#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
root="${1:-$project/external/throw-learning}"
lock="$project/containers/throw_learning.lock.json"
read_lock() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$lock" "$1"; }
mkdir -p "$root"
if [[ ! -d "$root/dinov2" ]]; then
  git clone --no-checkout "$(read_lock source_url)" "$root/dinov2"
  git -C "$root/dinov2" checkout --detach "$(read_lock dino_commit)"
fi
test "$(git -C "$root/dinov2" rev-parse HEAD)" = "$(read_lock dino_commit)"
if [[ ! -f "$root/dino.pth" ]]; then
  temp="$(mktemp "$root/weights.XXXXXX")"
  trap 'rm -f "$temp"' EXIT
  curl -fL "$(read_lock checkpoint_url)" -o "$temp"
  echo "$(read_lock checkpoint_sha256)  $temp" | shasum -a 256 -c -
  mv "$temp" "$root/dino.pth"
fi
echo "$(read_lock checkpoint_sha256)  $root/dino.pth" | shasum -a 256 -c -
