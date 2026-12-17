#!/usr/bin/env bash
# Run from the Mac terminal that can authenticate to Brown.
set -euo pipefail
cd "$(dirname "$0")/../.."
py="${THROW_LEARN_PYTHON:-/opt/anaconda3/envs/csci2470/bin/python}"
host="${OSCAR_HOST:-mgkorimi@ssh.ccv.brown.edu}"
inputs=runs/throw-inputs
pair="$inputs/bend-soft-probes/pair-00"
throws="$inputs/throw-10180264"
firm=../dl_proj
previous=runs/throw-learning-10180264
base=runs/throw-pooled-10180264

test -f "$throws/bend_soft/fast/manifest.json"
test -f "$firm/lift/model_frames.json"
test -f "$previous/plan.json"
test -x "$py"
mkdir -p "$inputs/bend-soft-probes" "$base"

if [[ ! -f "$pair/lift/model_frames.json" || ! -f "$pair/pull/model_frames.json" ]]; then
  session="$(mktemp -d /tmp/throw-ssh.XXXXXXXX)"
  sock="$session/ssh"
  cleanup() {
    ssh -S "$sock" -O exit "$host" >/dev/null 2>&1 || true
    rmdir "$session" 2>/dev/null || true
  }
  trap cleanup EXIT
  ssh -o ControlMaster=yes -S "$sock" -fN "$host"
  remote_project=projects/dl_final_project/cloth_transfer
  remote_work=scratch/cloth-transfer/throw-learning
  ssh -S "$sock" "$host" "mkdir -p $remote_work"
  rsync -rtR -e "ssh -S $sock" scripts/collect_throws.py scripts/oscar_throw_collect.sbatch \
    src/cloth_transfer/data/throws.py "$host:$remote_project/"
  rsync -t -e "ssh -S $sock" "$previous/plan.json" "$host:$remote_work/throw-10180264-plan.json"
  ssh -S "$sock" "$host" 'bash -s' <<'REMOTE'
set -euo pipefail
cd "$HOME/projects/dl_final_project/cloth_transfer"
work="$HOME/scratch/cloth-transfer/throw-learning"
dataset="$work/throw-10180264-probes"
pair="$dataset/probes/bend_soft/pair-00"
if [[ ! -f "$pair/lift/model_frames.json" || ! -f "$pair/pull/model_frames.json" ]]; then
  echo "Waiting for the two bend-soft probes. Slurm records the job output in $work/pooled-%j.log"
  sbatch --wait --time=00:10:00 --output="$work/pooled-%j.log" scripts/oscar_throw_collect.sbatch \
    "$work/throw-10180264-plan.json" "$dataset" bend_soft probes
fi
REMOTE
  # Run again after an interrupted transfer to fill any missing files.
  transfer="$(mktemp -d "$inputs/bend-soft-probes/incoming.XXXXXXXX")"
  rsync -rt -e "ssh -S $sock" "$host:$remote_work/throw-10180264-probes/probes/bend_soft/pair-00/" "$transfer/"
  if [[ -d "$pair" ]]; then rsync -rt "$transfer/" "$pair/"; else mv "$transfer" "$pair"; fi
  cleanup
  trap - EXIT
fi

# Fit only the new model. Reuse the two existing baseline evaluations.
run="$(mktemp -d "$base/run.XXXXXXXX")"
"$py" scripts/throw_data.py prepare --partition pilot --plan "$previous/plan.json" --throws "$throws" \
  --probe-pair "firm=$firm" --probe-pair "bend_soft=$pair" --output "$run/episodes.json"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
"$py" scripts/cache_throw_features.py --index "$run/episodes.json" --output "$run/features" \
  --reuse-pair runs/throw-features-firm/pair.json --dino-repo external/throw-learning/dinov2 \
  --weights external/throw-learning/dino.pth
"$py" scripts/train_throw.py fit --method pooled_video --index "$run/features/pilot.json" \
  --overfit --epochs 100 --seed 0 --output "$run/pooled_video-0"
"$py" - "$previous" "$run" <<'PY'
import json, sys
from pathlib import Path
previous, run = map(Path, sys.argv[1:])
print("Six-throw in-sample comparison")
for method in ("speed_only", "image_only", "pooled_video"):
    root = run if method == "pooled_video" else previous
    result = json.loads((root / (method + "-0") / "metrics.json").read_text())
    choices = ", ".join(f"{r['material']}={r['selected']}" for r in result["selections"])
    print(f"{method}: offset RMSE {result['offset_rmse']:.4f}, "
          f"selected center error {result['selected_center_error_widths']:.4f} widths, {choices}")
print("Saved results:", run)
PY
