#!/bin/bash
# Transport committed Git objects to an isolated bare mirror on the user's Oscar account.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
branch=${1:-main}
case "$branch" in main|aaron/adafold-probe-reproduction|aaron/adafold-feedback-budget|aaron/towel-unfolding-study|codex/towel-pickup-test) ;; *) exit 2 ;; esac
base=76f7165f87a8cd468eafb428cdb503e4c9cca309
if [[ "$branch" == main ]]; then base=a9fd0eadc8ec9d546595bed2f3ac48d8129ba25f; fi
sha=$(git rev-parse "$branch")
tmp=$(mktemp -d)
trap 'rm -f "$tmp/source.bundle"; rmdir "$tmp"' EXIT
git bundle create "$tmp/source.bundle" "$branch" "^$base"
ssh -o BatchMode=yes oscar "umask 077; mkdir -p ~/scratch/adafold-reproduction-v1/bundles; cat > ~/scratch/adafold-reproduction-v1/bundles/$sha.partial && mv ~/scratch/adafold-reproduction-v1/bundles/$sha.partial ~/scratch/adafold-reproduction-v1/bundles/$sha.bundle" < "$tmp/source.bundle"
ssh -o BatchMode=yes oscar bash -s -- "$sha" "$branch" <<'REMOTE'
set -euo pipefail
base="$HOME/scratch/adafold-reproduction-v1"
mkdir -p "$base/source"
exec 9>"$base/deploy.lock"
flock 9
if [[ ! -d "$base/mirror.git" ]]; then
    git clone -q --bare --no-hardlinks "$HOME/projects/dl_final_project" "$base/mirror.git"
fi
git -C "$base/mirror.git" fetch -q "$base/bundles/$1.bundle" "refs/heads/$2"
test "$(git -C "$base/mirror.git" rev-parse FETCH_HEAD)" = "$1"
if [[ ! -d "$base/source/$1" ]]; then
    git -C "$base/mirror.git" worktree add -q --detach "$base/source/$1" "$1"
fi
echo "$base/source/$1/adafold_reproduction"
REMOTE
