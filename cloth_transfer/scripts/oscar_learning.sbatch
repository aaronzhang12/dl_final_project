#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
set -euo pipefail
: "${CLOTH_PROJECT_ROOT:?Use campaign runner}"
: "${CLOTH_LEARNING_STAGE:?Use campaign runner}"
output_root="$HOME/scratch/cloth-transfer/runs/learning-$SLURM_JOB_ID"
mkdir "$output_root"
nvidia-smi > "$output_root/nvidia-smi.txt"
git -C "$CLOTH_PROJECT_ROOT" rev-parse HEAD > "$output_root/checkout.txt"
git -C "$CLOTH_PROJECT_ROOT" diff > "$output_root/working-tree.patch"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
if [[ "$CLOTH_LEARNING_STAGE" == probes ]]; then
    export EGL_GPU=0
    sha256sum "$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif" > "$output_root/container.sha256"
    bash "$CLOTH_PROJECT_ROOT/scripts/oscar_runtime.sh" exec python \
        "$CLOTH_PROJECT_ROOT/scripts/material_screen.py" --plan "$1" --output "$output_root/screen"
else
    module load python/3.11.11-5e66
    "$HOME/envs/cloth-transfer-learn-py311/bin/python" "$CLOTH_PROJECT_ROOT/scripts/run_learning_comparison.py" \
        --probe-job "$CLOTH_PROBE_JOB" --output "$output_root"
fi
