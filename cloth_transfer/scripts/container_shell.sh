#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    printf '%s\n' 'Run this on Linux x86_64 with an NVIDIA GPU, not Docker Desktop on Mac.' >&2
    exit 2
fi
: "${CONDA_ROOT:?Set CONDA_ROOT to the absolute Linux Miniconda/Anaconda installation path}"
test -x "$CONDA_ROOT/bin/conda"
container_image="${SOFTGYM_IMAGE:-xingyu/softgym:latest}"
docker pull "$container_image"
mkdir -p "$project_root/runs/setup"
docker image inspect "$container_image" > "$project_root/runs/setup/container-image.json"
container_id="$(docker image inspect --format '{{.Id}}' "$container_image")"
docker run --rm -it --gpus "${SOFTGYM_GPUS:-device=0}" \
    --user "$(id -u):$(id -g)" \
    -e NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute \
    -e CONDA_ROOT="$CONDA_ROOT" \
    -e HOME=/tmp/cloth-transfer-home \
    -v "$CONDA_ROOT:$CONDA_ROOT" \
    -v "$project_root:$project_root" \
    -w "$project_root" \
    "$container_id" bash --noprofile --norc
