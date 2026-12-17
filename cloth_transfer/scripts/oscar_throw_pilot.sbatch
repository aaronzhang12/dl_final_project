#!/bin/bash -l
#SBATCH --job-name=cloth-throw
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --constraint=driver575
#SBATCH --mem=16G
#SBATCH --time=00:10:00
set -euo pipefail

project="$(cd "${CLOTH_PROJECT_ROOT:-$HOME/projects/dl_final_project/cloth_transfer}" && pwd -P)"
env_root="$(cd "$HOME/envs" && pwd -P)"
sim_env="$env_root/cloth-transfer-sim-rebuild"
source_dir="$project/external/softgym"
scratch_root="$(cd "$HOME/scratch/cloth-transfer" && pwd -P)"
image="$scratch_root/containers/softgym-candidate.sif"
out="$scratch_root/runs/throw-$SLURM_JOB_ID"
mkdir -p "$out"
nvidia-smi > "$out/gpu.txt"
git -C "$project" rev-parse HEAD > "$out/checkout.txt"
cp "$project/scripts/throw_pilot.py" "$project/scripts/oscar_throw_pilot.sbatch" "$out/"
sha256sum "$image" > "$out/container.sha256"
failed_controls=0
for material in firm bend_soft; do
  for action in drop slow fast; do
    echo "Running $material $action"
    status=0
    apptainer exec --cleanenv --nv --bind "$project:$project" --bind "$source_dir:/softgym:ro" \
      --bind "$env_root:$env_root" --bind "$scratch_root:$scratch_root" \
      --env "PATH=$sim_env/bin:$env_root/cloth-transfer-git/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin" \
      --env "PYTHONPATH=$project/src:$source_dir:$source_dir/PyFlex/bindings/build" \
      --env PYFLEXROOT=/softgym/PyFlex \
      --env "LD_LIBRARY_PATH=/softgym/PyFlex/external/SDL2-2.0.4/lib/x64:$sim_env/lib:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:/.singularity.d/libs" \
      --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?No GPU allocated}" --env EGL_GPU=0 \
      --env "__EGL_VENDOR_LIBRARY_FILENAMES=$project/containers/nvidia-egl.json" \
      --env PYTHONNOUSERSITE=1 --env PYTHONUNBUFFERED=1 --env PYTHONFAULTHANDLER=1 \
      "$image" "$sim_env/bin/python" "$project/scripts/throw_pilot.py" \
      --material "$material" --action "$action" --output "$out/$material/$action" || status=$?
    if [[ $status == 3 && $action == drop ]]; then
      echo "Stationary control timed out for $material; retained its manifest. Continuing throws."
      failed_controls=$((failed_controls + 1))
    elif [[ $status != 0 ]]; then
      exit "$status"
    fi
  done
done
if (( failed_controls )); then exit 3; fi
