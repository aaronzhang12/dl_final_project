#!/bin/bash -l
#SBATCH --job-name=throw-fit-retry
#SBATCH --array=5-6%1
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --constraint=driver575
#SBATCH --mem=16G
#SBATCH --time=00:10:00
set -euo pipefail

project="${CLOTH_PROJECT_ROOT:-$HOME/projects/dl_final_project/cloth_transfer}"
dataset="$HOME/scratch/cloth-transfer/throw-study14"
plan="$project/experiments/throw_target/study14.json"
printf -v material 'm%02d' "${SLURM_ARRAY_TASK_ID:?Expected a Slurm array task}"

# Flex can exit the process while the episode manifest still says "running".
PYTHONPATH="$project/src" python3 - "$dataset" "$plan" "$material" <<'PY'
import fcntl
import sys
import tempfile
from pathlib import Path

from cloth_transfer.data.throws import read, throw_dir

dataset, plan_path = map(Path, sys.argv[1:3])
material = sys.argv[3]
if material not in ("m05", "m06"):
    raise SystemExit("Expected m05 or m06")
shard = dataset / "shards" / material
plan = read(plan_path)
with (shard / "lock").open("r+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if read(shard / "plan.json") != plan:
        raise SystemExit("Stored collection plan differs for " + material)
    for action in ("v06", "v08"):
        episode = throw_dir(dataset / "throws", plan, material, 2, action)
        if not episode.exists():
            continue
        manifest = read(episode / "manifest.json")
        if manifest["status"] == "completed":
            continue
        if (manifest["status"] not in ("running", "failed") or manifest["material"] != material
                or manifest["action"] != action or manifest["initial_x_offset"] != plan["initial_x_offsets"][2]):
            raise SystemExit("Unexpected manifest in " + str(episode))
        archive = dataset / "interrupted-attempts" / material / "start-02"
        archive.mkdir(parents=True, exist_ok=True)
        saved = Path(tempfile.mkdtemp(dir=str(archive))) / action
        episode.rename(saved)
        print("Preserved interrupted attempt at", saved)
PY

exec bash "$project/scripts/oscar_throw_collect.sbatch" "$plan" "$dataset" "$material" both
