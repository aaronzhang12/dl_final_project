#!/bin/bash -l
#SBATCH --job-name=throw-learn
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -euo pipefail
project="${CLOTH_PROJECT_ROOT:-$HOME/projects/dl_final_project/cloth_transfer}"
module load python/3.11.11-5e66
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"${THROW_LEARN_PYTHON:-$HOME/envs/cloth-transfer-learn-py311/bin/python}" \
  "$project/scripts/run_throw_learning.py" "$@" --device cuda
