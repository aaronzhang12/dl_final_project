#!/bin/bash
# Publish only a fully validated campaign, inside the project's private Oscar mirror.
set -euo pipefail
: "${SLURM_JOB_ID:?}" "${AF_BASE:?}"
py="$1"
mirror="$AF_BASE/mirror.git"
sha=$(git rev-parse HEAD)
ref=refs/heads/aaron/adafold-probe-reproduction
work="$AF_BASE/completed-worktree-$SLURM_JOB_ID"
old=$(git --git-dir="$mirror" rev-parse --verify --quiet "$ref" || true)
if [[ -n "$old" ]]; then
    git --git-dir="$mirror" merge-base --is-ancestor "$old" "$sha"
fi
git --git-dir="$mirror" worktree add --detach "$work" "$sha"
dest="$work/adafold_reproduction/results"
tmp=$(mktemp -d)
"$py" report.py --out "$tmp"
cmp "$tmp/comparison.json" "$AF_BASE/results/comparison.json"
cmp "$tmp/checkpoint-sha256.json" "$AF_BASE/results/checkpoint-sha256.json"
rsync -rt "$AF_BASE/results/" "$dest/"
mkdir -p "$dest/ledger"
cp "$AF_BASE"/ledger/*.json "$dest/ledger/"
cp "$AF_BASE/data/"{complete,split,dino}.json "$dest/"
git -C "$work" add -- adafold_reproduction/results
git -C "$work" diff --cached --check
author=$(git show -s --format=%an HEAD)
email=$(git show -s --format=%ae HEAD)
git -C "$work" -c user.name="$author" -c user.email="$email" commit -m 'Record completed AdaFold and paired non-fold probe results'
result=$(git -C "$work" rev-parse HEAD)
git --git-dir="$mirror" update-ref "$ref" "$result" "${old:-0000000000000000000000000000000000000000}"
git --git-dir="$mirror" bundle create "$AF_BASE/completed-results.bundle.partial" "$ref" "^$sha"
mv "$AF_BASE/completed-results.bundle.partial" "$AF_BASE/completed-results.bundle"
printf '%s\n' "$result" > "$AF_BASE/result-commit.txt"
git --git-dir="$mirror" worktree remove "$work"
