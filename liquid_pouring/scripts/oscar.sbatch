#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
: "${CLOTH_PROJECT_ROOT:?Use liquid campaign runner}"
output_root="$HOME/scratch/cloth-transfer/runs/liquid-$SLURM_JOB_ID"
mkdir -p "$output_root"
nvidia-smi > "$output_root/nvidia-smi.txt"
sha256sum "$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif" > "$output_root/container.sha256"
git -C "$CLOTH_PROJECT_ROOT" rev-parse HEAD > "$output_root/checkout.txt"
git -C "$CLOTH_PROJECT_ROOT" diff > "$output_root/working-tree.patch"
bash "$CLOTH_PROJECT_ROOT/scripts/oscar_runtime.sh" exec python "$CLOTH_PROJECT_ROOT/../liquid_pouring/scripts/batch.py" --plan "$1" --output "$output_root/screen"
