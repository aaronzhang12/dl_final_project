#!/usr/bin/env bash
#SBATCH --job-name=cloth-collect
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
# Usage: sbatch scripts/oscar_collect.sbatch EXPERIMENT_FOLDER_NAME [--frozen-test]
set -euo pipefail
project_root="${CLOTH_PROJECT_ROOT:-$HOME/projects/dl_final_project/cloth_transfer}"
experiment="$project_root/experiments/${1:?Name an experiment folder}"
shift
nvidia-smi
export CLOTH_RAIL_LAUNCHER="$project_root/scripts/oscar_launcher.sh"
python3 "$project_root/scripts/collect_rail.py" "$experiment" "$@"
