#!/bin/bash
# Run on the Mac with the project's working Oscar SSH alias.
set -euo pipefail
cd "$(dirname "$0")/../.."
remote_source=$(bash adafold_reproduction/deploy.sh "${1:-main}")
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes oscar bash -s -- "$remote_source" <<'REMOTE'
set -euo pipefail
cd "$1"
python3 campaign.py towel-setup
python3 campaign.py towel-smoke
REMOTE
