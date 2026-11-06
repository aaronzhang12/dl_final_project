#!/usr/bin/env bash
#SBATCH --job-name=cloth-screen
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
set -euo pipefail
project_root="${CLOTH_PROJECT_ROOT:-$HOME/projects/dl_final_project/cloth_transfer}"
plan_path="${1:-$project_root/configs/material_screen.json}"
test -f "$plan_path"
output_root="$HOME/scratch/cloth-transfer/runs/material-screen-$SLURM_JOB_ID"
mkdir -p "$output_root"
nvidia-smi > "$output_root/nvidia-smi.txt"
sha256sum "$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif" > "$output_root/container.sha256"
git -C "$project_root" rev-parse HEAD > "$output_root/checkout.txt"
git -C "$project_root" diff > "$output_root/working-tree.patch"
tar --exclude=__pycache__ --exclude='*.pyc' -czf "$output_root/project-source.tar.gz" \
    -C "$project_root" scripts src configs containers pyproject.toml
export EGL_GPU=0
bash "$project_root/scripts/oscar_runtime.sh" exec python \
    "$project_root/scripts/material_screen.py" --plan "$plan_path" --output "$output_root/screen"
