#!/usr/bin/env bash
# Run from an activated Python environment; keep each experiment's outputs together.
set -euo pipefail
cd "$(dirname "$0")"
: "${CONTINUOUS_OUT:?Set CONTINUOUS_OUT to an absolute fresh output directory}"
: "${CONTINUOUS_DATA:?Set CONTINUOUS_DATA to an absolute fresh data directory}"
mkdir -p "$CONTINUOUS_OUT" "$CONTINUOUS_DATA"
cp PROTOCOL.md "$CONTINUOUS_OUT/PROTOCOL.md"
python movies.py
python pilot.py
python dev_checks.py
python data.py train
python surface.py
python data.py val
python diagnostic.py val
python learn.py
python policies.py val
python shared_check.py design
python data.py test
python policies.py test
python diagnostic.py test
python executions.py
python shared_check.py execute
python analysis.py
python shared_check.py report
python audit.py
python examples.py
python figure.py
python tables.py
python package_data.py
