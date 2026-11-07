#!/usr/bin/env bash
#SBATCH --job-name=cloth-fold-pilot
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
set -euo pipefail
: "${CLOTH_PROJECT_ROOT:?Use the bounded folding campaign runner}"
: "${CLOTH_FOLD_REPEAT:?Missing repeat index}"
[[ "$CLOTH_FOLD_REPEAT" =~ ^[01]$ ]]
output_root="$HOME/scratch/cloth-transfer/runs/fold-pilot-$SLURM_JOB_ID"
mkdir -p "$output_root"+nvidia-smi > "$output_root/nvidia-smi.txt"
sha256sum "$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif" > "$output_root/container.sha256"
git -C "$CLOTH_PROJECT_ROOT" rev-parse HEAD > "$output_root/checkout.txt"
git -C "$CLOTH_PROJECT_ROOT" diff > "$output_root/working-tree.patch"
tar --exclude=__pycache__ --exclude='*.pyc' -czf "$output_root/project-source.tar.gz" \
    -C "$CLOTH_PROJECT_ROOT" scripts src configs containers pyproject.toml
export EGL_GPU=0
bash "$CLOTH_PROJECT_ROOT/scripts/oscar_runtime.sh" exec python \
    "$CLOTH_PROJECT_ROOT/scripts/fold_pilot.py" --plan "$1" \
    --repeat "$CLOTH_FOLD_REPEAT" --output "$output_root/screen"
