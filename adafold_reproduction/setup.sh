#!/bin/bash
set -euo pipefail
py="$1"
site="$AF_BASE/site"
assets="$AF_BASE/dependencies"
mkdir -p "$assets" "$site"
if [[ ! -d "$AF_UPSTREAM/.git" ]]; then
    git clone -q https://github.com/albiLo17/Adafold.git "$AF_UPSTREAM"
fi
git -C "$AF_UPSTREAM" checkout -q a517a4850f8fcd8caebee48bb2ce30d47ee615c9
export PIP_DISABLE_PIP_VERSION_CHECK=1
if [[ ! -f "$assets/python-ready" ]]; then
    "$py" -m pip install --target "$site" 'numpy<2' 'scipy<1.16' 'matplotlib<3.11' 'Pillow<13' 'torch-geometric==2.6.1' 'setuptools<71' wheel
    "$py" -m pip install --target "$site" --no-index --no-deps torch-scatter torch-cluster \
        -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
    touch "$assets/python-ready"
fi
if ! "$py" -c 'import pybullet' 2>/dev/null; then
    if [[ ! -f "$assets/bullet.tgz" ]]; then
        curl -fLsS --retry 2 https://codeload.github.com/Zackory/bullet3/tar.gz/a3804acdaf21f535ffa37d4045f7432e21955b11 -o "$assets/bullet.tmp"
        mv "$assets/bullet.tmp" "$assets/bullet.tgz"
    fi
    build="${TMPDIR:-/tmp}/adafold-bullet-$SLURM_JOB_ID"
    mkdir -p "$build"
    tar xzf "$assets/bullet.tgz" --strip-components=1 -C "$build"
    sed -i 's/N = 2 \* multiprocessing.cpu_count()/N = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))/' "$build/setup.py"
    CC=gcc CXX=g++ CFLAGS="-O2 -include stdio.h" CXXFLAGS="-O2 -include stdio.h" \
        "$py" -m pip install --target "$site" --no-deps --no-build-isolation "$build"
fi
"$py" -c 'import torch, torch_geometric, torch_cluster, torch_scatter, pybullet; print(torch.__version__,torch_geometric.__version__,pybullet.__file__)'
git -C "$AF_UPSTREAM" rev-parse HEAD
touch "$assets/ready"
