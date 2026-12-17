#!/bin/bash -l
#SBATCH --job-name=throw-collect
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --constraint=driver575
#SBATCH --mem=16G
#SBATCH --time=00:20:00
set -euo pipefail

# Arguments: plan and dataset directory under scratch, material ID, probes|throws|both
project="$(cd "${CLOTH_PROJECT_ROOT:-$HOME/projects/dl_final_project/cloth_transfer}" && pwd -P)"
env_root="$(cd "$HOME/envs" && pwd -P)"
sim_env="$env_root/cloth-transfer-sim-rebuild"
source_dir="$project/external/softgym"
scratch_root="$(cd "$HOME/scratch/cloth-transfer" && pwd -P)"
plan="$(realpath "$1")"
mkdir -p "$2"
output="$(cd "$2" && pwd -P)"
image="$scratch_root/containers/softgym-candidate.sif"
log="$output/jobs/$SLURM_JOB_ID"
mkdir -p "$log"
nvidia-smi > "$log/gpu.txt"
git -C "$project" rev-parse HEAD > "$log/commit.txt"
cp "$project"/scripts/{throw_pilot,collect_throws,probe_smoke}.py "$project/src/cloth_transfer/data/throws.py" "$plan" "$log/"
sha256sum "$image" > "$log/container.sha256"
apptainer exec --cleanenv --nv --bind "$project:$project" --bind "$source_dir:/softgym:ro" \
  --bind "$env_root:$env_root" --bind "$scratch_root:$scratch_root" \
  --env "PATH=$sim_env/bin:$env_root/cloth-transfer-git/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin" \
  --env "PYTHONPATH=$project/src:$source_dir:$source_dir/PyFlex/bindings/build" \
  --env PYFLEXROOT=/softgym/PyFlex \
  --env "LD_LIBRARY_PATH=/softgym/PyFlex/external/SDL2-2.0.4/lib/x64:$sim_env/lib:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:/.singularity.d/libs" \
  --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?No GPU allocated}" --env EGL_GPU=0 \
  --env "__EGL_VENDOR_LIBRARY_FILENAMES=$project/containers/nvidia-egl.json" \
  --env PYTHONNOUSERSITE=1 --env PYTHONFAULTHANDLER=1 --env PYTHONUNBUFFERED=1 \
  "$image" "$sim_env/bin/python" "$project/scripts/collect_throws.py" \
  --plan "$plan" --output "$output" --material "$3" --stage "$4"
