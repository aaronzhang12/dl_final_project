#!/usr/bin/env bash
#SBATCH --job-name=cloth-task-screen
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
set -euo pipefail
: "${CLOTH_PROJECT_ROOT:?Use the bounded task campaign runner}"
output_root="$HOME/scratch/cloth-transfer/runs/task-screen-$SLURM_JOB_ID"
mkdir -p "$output_root"
nvidia-smi > "$output_root/nvidia-smi.txt"
sha256sum "$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif" > "$output_root/container.sha256"
git -C "$CLOTH_PROJECT_ROOT" rev-parse HEAD > "$output_root/checkout.txt"
git -C "$CLOTH_PROJECT_ROOT" diff > "$output_root/working-tree.patch"
export EGL_GPU=0
if [[ "$(basename "$1")" == placement_completion.json ]]; then
    diagnostics() {
        nvidia-smi -q > "$output_root/nvidia-$1.txt" 2>&1 || true
        timeout 20 bash "$CLOTH_PROJECT_ROOT/scripts/oscar_runtime.sh" exec python \
            "$CLOTH_PROJECT_ROOT/scripts/cuda_diagnostic.py" > "$output_root/cuda-$1.json" 2>&1
    }
    trap 'code=$?; diagnostics exit || true; exit "$code"' EXIT
    diagnostics start
fi
bash "$CLOTH_PROJECT_ROOT/scripts/oscar_runtime.sh" exec python \
    "$CLOTH_PROJECT_ROOT/scripts/task_screen.py" --plan "$1" --output "$output_root/screen"
