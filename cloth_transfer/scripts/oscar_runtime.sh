#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
operation="${1:-help}"
if [ "$#" -gt 0 ]; then shift; fi
if [ "$operation" = help ]; then
    printf '%s\n' 'Usage: bash scripts/oscar_runtime.sh {environment|build|exec COMMAND...}'
    exit 0
fi
: "${SLURM_JOB_ID:?Run setup/build inside a Slurm allocation}"
mkdir -p "$HOME/envs" "$HOME/scratch/cloth-transfer/conda-pkgs"
sim_env="$(cd "$HOME/envs" && pwd -P)/cloth-transfer-sim"
image_path="${SOFTGYM_IMAGE:-$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif}"
case "$operation" in
    environment)
        module load anaconda3/2023.09-0-aqbc
        export CONDA_PKGS_DIRS="$HOME/scratch/cloth-transfer/conda-pkgs"
        if [ -d "$sim_env/conda-meta" ]; then
            CONDA_OVERRIDE_GLIBC=2.27 "$CONDA_PYTHON_EXE" -m conda env update \
                --prefix "$sim_env" --file "$project_root/containers/environment.sim.yml"
        else
            CONDA_OVERRIDE_GLIBC=2.27 "$CONDA_PYTHON_EXE" -m conda env create \
                --prefix "$sim_env" --file "$project_root/containers/environment.sim.yml"
        fi
        ;;
    build|exec)
        test -f "$image_path"
        test -x "$sim_env/bin/python"
        scratch_root="$(cd "$HOME/scratch/cloth-transfer" && pwd -P)"
        source_flags=()
        if [ -d "$project_root/external/softgym" ]; then
            source_root="$(cd "$project_root/external/softgym" && pwd -P)"
            source_flags=(--bind "$source_root:/softgym:ro" --env SOFTGYM_SOURCE_DIR=/softgym)
            if [ "$operation" = build ]; then source_flags=(--bind "$source_root:$source_root"); fi
        fi
        runtime_path="$sim_env/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        gpu_flags=()
        if [ "$operation" = exec ]; then
            : "${CUDA_VISIBLE_DEVICES:?GPU execution requires an allocated visible GPU}"
            gpu_flags=(--nv)
        fi
        if [ "$operation" = build ]; then
            bash "$project_root/scripts/softgym.sh" fetch
            set -- bash -c 'python -c "import numpy, scipy, gym, cv2, pybind11; print(\"Simulation dependencies import successfully\")" && bash "$1/scripts/softgym.sh" build' bash "$project_root"
        fi
        apptainer exec --cleanenv "${gpu_flags[@]}" \
            --bind "$project_root:$project_root" --bind "$sim_env:$sim_env" \
            --bind "$scratch_root:$scratch_root" \
            "${source_flags[@]}" \
            --env "PATH=$runtime_path" \
            --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}" \
            --env "EGL_GPU=${EGL_GPU:-0}" \
            --env "LD_LIBRARY_PATH=$sim_env/lib:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:/.singularity.d/libs" \
            --env "__EGL_VENDOR_LIBRARY_FILENAMES=$project_root/containers/nvidia-egl.json" \
            --env PYTHONNOUSERSITE=1 \
            "$image_path" "$@"
        ;;
    *) printf 'Unknown operation: %s\n' "$operation" >&2; exit 2 ;;
esac
