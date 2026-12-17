#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through the experiment campaign}"
module load python/3.11.11-5e66
export AF_BASE="$HOME/scratch/adafold-reproduction-v1"
export AF_UPSTREAM="$AF_BASE/upstream"
export AF_DIR="$PWD"
export MPLCONFIGDIR="$AF_BASE/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XFORMERS_DISABLED=1
py="$HOME/envs/cloth-transfer-learn-py311/bin/python"
export PYTHONPATH="$AF_BASE/site:$AF_UPSTREAM:$PWD/pilot:${PYTHONPATH:-}"
mkdir -p "$AF_BASE/data" "$AF_BASE/checkpoints" "$AF_BASE/results"
git rev-parse HEAD
hostname
date -Is
case "$1" in
  towel-*) bash towel/run.sh "${1#towel-}" ;;
  setup) bash setup.sh "$py" ;;
  collect) "$py" -u collect.py ;;
  smoke|paper|matched|probe) nvidia-smi; "$py" -u train.py "$1" ;;
  eval-paper|eval-probe) nvidia-smi; "$py" -u evaluate.py "$1" ;;
  verify) nvidia-smi; "$py" -u verify.py ;;
  report) "$py" -u report.py ;;
  fb-bank) PYTHONPATH="$PWD:$PYTHONPATH" "$py" -u feedback_budget/sim.py ;;
  fb-reference|fb-join) PYTHONPATH="$PWD:$PYTHONPATH" "$py" -u feedback_budget/reference.py "$1" ;;
  fb-summary) PYTHONPATH="$PWD:$PYTHONPATH" "$py" -u feedback_budget/summary.py ;;
  fb-compare) PYTHONPATH="$PWD:$PYTHONPATH" "$py" -u feedback_budget/learn.py ;;
  publish) bash publish.sh "$py" ;;
  rate|fixed) "$py" -u scope_checks.py "$1" ;;
  *) exit 2 ;;
esac
