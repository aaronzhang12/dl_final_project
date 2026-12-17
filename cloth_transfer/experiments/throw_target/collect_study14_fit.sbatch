#!/bin/bash -l
#SBATCH --job-name=throw-fit-data
#SBATCH --array=1-7,24-25%2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --constraint=driver575
#SBATCH --mem=16G
#SBATCH --time=00:20:00
set -euo pipefail

# Use the same collector and dataset as the completed m00 job.
project="${CLOTH_PROJECT_ROOT:-$HOME/projects/dl_final_project/cloth_transfer}"
dataset="$HOME/scratch/cloth-transfer/throw-study14"
plan="$project/experiments/throw_target/study14.json"
printf -v material 'm%02d' "${SLURM_ARRAY_TASK_ID:?Expected a Slurm array task}"
echo "Collecting $material"
exec bash "$project/scripts/oscar_throw_collect.sbatch" "$plan" "$dataset" "$material" both
