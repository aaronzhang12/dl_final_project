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
bash "$CLOTH_PROJECT_ROOT/scripts/oscar_runtime.sh" exec bash -c '
  set -euo pipefail
  python -m pip install --no-deps --target "$1/deps" Shapely==1.8.5.post1
  export PYTHONPATH="$1/deps"
  python "$2/../liquid_pouring/scripts/batch.py" --plan "$3" --output "$1/screen"
' bash "$output_root" "$CLOTH_PROJECT_ROOT" "$1"
