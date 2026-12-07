#!/usr/bin/env bash
# Launcher for scripts/collect_rail.py on Oscar: one simulator run inside the current
# Slurm GPU allocation. Called as: oscar_launcher.sh MODE --config /output/NAME.json
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
output="$project_root/runs/${CLOTH_EXPERIMENT_ID:?Missing experiment ID}"
mode="$1"
config="$output/${3#/output/}"
label="oscar-$mode-$(date -u +%Y%m%dT%H%M%S%NZ)"
export EGL_GPU="${EGL_GPU:-0}"
bash "$project_root/scripts/oscar_runtime.sh" exec \
    bash "$project_root/scripts/softgym.sh" demo --mode "$mode" --config "$config" --output "$output/$label"
