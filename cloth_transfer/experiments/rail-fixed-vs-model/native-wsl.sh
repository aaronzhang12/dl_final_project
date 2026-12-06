#!/usr/bin/env bash
set -eu

runtime=${RAIL_NATIVE_PROJECT:?Set RAIL_NATIVE_PROJECT to the staged SoftGym project}
base="$HOME/.local/share/cloth-rail-pilot"
project="$(git rev-parse --show-toplevel)/cloth_transfer"
output="$project/runs/${CLOTH_EXPERIMENT_ID:?Missing experiment ID}"
mode="$1"
config="$output/${3#/output/}"
label="wsl-drape-$(date -u +%Y%m%dT%H%M%S%NZ)"

export PATH="$base/sim-env/bin:/usr/lib/wsl/lib:$PATH"
export LD_LIBRARY_PATH="$runtime/display/usr/lib/x86_64-linux-gnu:$base/sim-env/lib:/usr/lib/wsl/lib"
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 SOFTGYM_CLOTH_ONLY=1 force_glsl_version=130
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
cd "$runtime"
bash scripts/softgym.sh demo --mode "$mode" --config "$config" --output "$output/$label"
