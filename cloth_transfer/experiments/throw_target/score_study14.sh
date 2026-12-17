#!/usr/bin/env bash
# Run on the Mac once Oscar has completed collection for m30 through m33.
set -euo pipefail
cd "$(dirname "$0")/../.."
py="${THROW_LEARN_PYTHON:-/opt/anaconda3/envs/csci2470/bin/python}"
experiment=experiments/throw_target
study=runs/throw-study14
test -s "$study/fit/runs.json"

"$py" "$experiment/fetch_study14.py" test
result=$(mktemp -d "$study/held-out.XXXXXXXX")
echo "Saving held-out results to $result"
export OMP_NUM_THREADS=4
"$py" scripts/run_throw_learning.py test --plan "$study/fit/plan.json" \
  --throws "$study/data/throws" --probes "$study/data/probes" --models "$study/fit" \
  --output "$result/test"
"$py" scripts/report_throws.py "$result/test" "$result/report" --landing-offset-study
echo "Figure and per-cloth results: $result/report"
