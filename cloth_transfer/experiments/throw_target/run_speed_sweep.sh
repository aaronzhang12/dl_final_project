#!/usr/bin/env bash
# Submit once; reconnect to the same job on a subsequent invocation.
set -euo pipefail
cd "$(dirname "$0")/../.."
host="${OSCAR_HOST:-mgkorimi@ssh.ccv.brown.edu}"
experiment=experiments/throw_target
local_run=runs/throw-speed-sweep-v1
remote_run=scratch/cloth-transfer/throw-speed-sweep-v1
mkdir -p "$local_run"
session="$(mktemp -d /tmp/sweep-ssh.XXXXXXXX)"
sock="$session/ssh"
cleanup() {
  ssh -S "$sock" -O exit "$host" >/dev/null 2>&1 || true
  rmdir "$session" 2>/dev/null || true
}
trap cleanup EXIT
ssh -o ControlMaster=yes -S "$sock" -fN "$host"
ssh -S "$sock" "$host" "mkdir -p $remote_run"
remote_project=projects/dl_final_project/cloth_transfer
# Transfer only when staging a new job; reconnects never alter job inputs.
if ! ssh -S "$sock" "$host" "test -s $remote_run/job.id"; then
  rsync -rtR -e "ssh -S $sock" scripts/{throw_pilot.py,collect_throws.py,oscar_throw_collect.sbatch} \
    src/cloth_transfer/data/throws.py "$host:$remote_project/"
  rsync -t -e "ssh -S $sock" "$experiment/speed_sweep.json" "$host:$remote_run/"
fi
ssh -S "$sock" "$host" 'bash -s' <<'REMOTE'
set -euo pipefail
cd "$HOME/projects/dl_final_project/cloth_transfer"
out="$HOME/scratch/cloth-transfer/throw-speed-sweep-v1"
(
  flock -x 9
  if [[ ! -s "$out/job.id" ]]; then
    job=$(sbatch --parsable --job-name=throw-speed-sweep --partition=gpu --nodes=1 --ntasks=1 \
      --cpus-per-task=4 --mem=16G --gres=gpu:nvidia_a40:1 --constraint=driver575 --time=00:15:00 \
      --output="$out/job-%j.log" --export=ALL,SWEEP_ROOT="$out" \
      --wrap='set -e; for material in firm bend_soft; do bash scripts/oscar_throw_collect.sbatch "$SWEEP_ROOT/speed_sweep.json" "$SWEEP_ROOT" "$material" throws; done')
    printf '%s\n' "${job%%;*}" > "$out/job.id"
  fi
) 9>"$out/submit.lock"
job=$(cat "$out/job.id")
echo "Oscar job $job. Re-running this command reconnects to this job."
while [[ -n "$(squeue -h -j "$job" -o '%i')" ]]; do sleep 15; done
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed
tail -n 12 "$out/job-$job.log"
REMOTE
rsync -rt -e "ssh -S $sock" "$host:$remote_run/" "$local_run/"
python3 "$experiment/analyze_speed_sweep.py" "$local_run" --plan "$local_run/speed_sweep.json"
