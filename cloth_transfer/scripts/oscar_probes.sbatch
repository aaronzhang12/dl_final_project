#!/usr/bin/env bash
#SBATCH --job-name=cloth-probes
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
set -euo pipefail
project_root="${CLOTH_PROJECT_ROOT:-$HOME/projects/dl_final_project/cloth_transfer}"
output_root="$HOME/scratch/cloth-transfer/runs/probes-$SLURM_JOB_ID"
mkdir -p "$output_root"
export EGL_GPU=0
nvidia-smi > "$output_root/nvidia-smi.txt"
sha256sum "$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif" > "$output_root/container.sha256"
git -C "$project_root" rev-parse HEAD > "$output_root/checkout.txt"
git -C "$project_root" diff > "$output_root/working-tree.patch"
tar --exclude=__pycache__ --exclude='*.pyc' -czf "$output_root/project-source.tar.gz" \
    -C "$project_root" scripts src configs containers pyproject.toml
for probe in lift pull; do
    bash "$project_root/scripts/oscar_runtime.sh" exec \
        bash "$project_root/scripts/softgym.sh" probe --probe "$probe" \
        --config "$project_root/configs/probe_visual.json" \
        --output "$output_root/$probe"
done
