#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="${SOFTGYM_SOURCE_DIR:-$project_root/external/softgym}"
lock_file="$project_root/containers/softgym.lock.json"
operation="${1:-help}"
if [ "$#" -gt 0 ]; then shift; fi

if [ "$operation" = fetch ]; then
    revision="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["commit"])' "$lock_file")"
    if [ -e "$source_dir" ]; then
        test "$(git -C "$source_dir" rev-parse HEAD)" = "$revision"
        test -z "$(git -C "$source_dir" status --porcelain --untracked-files=no)"
        printf 'Pinned checkout already present: %s\n' "$source_dir"
        exit 0
    fi
    mkdir -p "$project_root/external"
    git clone https://github.com/Xingyu-Lin/softgym.git "$source_dir"
    git -C "$source_dir" checkout --detach "$revision"
    exit 0
fi

if [ "$operation" = help ]; then
    printf '%s\n' 'Usage: bash scripts/softgym.sh {fetch|env|build|demo [options]|probe [options]}'
    exit 0
fi
case "$operation" in env|build|demo|probe) ;; *) printf 'Unknown operation: %s\n' "$operation" >&2; exit 2 ;; esac
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    printf '%s\n' 'SoftGym needs Linux x86_64/NVIDIA. Use the local geometry preview on this host.' >&2
    exit 2
fi
if [ "$operation" = env ]; then
    conda env create -f "$project_root/containers/environment.sim.yml"
    exit 0
fi
test -d "$source_dir/.git"
revision="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["commit"])' "$lock_file")"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$revision"
test -z "$(git -C "$source_dir" status --porcelain --untracked-files=no)"
export PYFLEXROOT="$source_dir/PyFlex"
# PyFlex copies this path plus a file name into 100-byte buffers at start-up and aborts
# with "buffer overflow detected" when it does not fit.
if [ "${#PYFLEXROOT}" -gt 81 ]; then
    printf 'PYFLEXROOT is too long (%s characters); PyFlex allows at most 81. Use a shorter checkout or the /softgym container bind.\n' "${#PYFLEXROOT}" >&2
    exit 2
fi
export PYTHONPATH="$project_root/src:$source_dir:$PYFLEXROOT/bindings/build${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PYFLEXROOT/external/SDL2-2.0.4/lib/x64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ "$operation" = build ]; then
    python -c 'import sys; assert sys.version_info[:2] == (3, 6), "Activate cloth-transfer-sim first"'
    mkdir -p "$PYFLEXROOT/bindings/build"
    cd "$PYFLEXROOT/bindings/build"
    cmake -DPYBIND11_PYTHON_VERSION=3.6 -DPYTHON_EXECUTABLE="$(command -v python)" ..
    make -j "${BUILD_JOBS:-2}"
elif [ "$operation" = probe ]; then
    python "$project_root/scripts/probe_smoke.py" "$@"
else
    python "$project_root/scripts/sim_demo.py" "$@"
fi
