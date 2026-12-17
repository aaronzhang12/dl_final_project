#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through the Oscar campaign runner}"
stage=${1:?Expected setup, smoke, training or development}
root="$AF_BASE/towel-unfolding-v1"
mkdir -p "$root"
root=$(realpath "$root")
src="$root/flingbot"
prefix=$(realpath "$HOME/envs/cloth-transfer-sim")
image="$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif"
sha=c5f35c785c6bc5d49282fb10117aa66ca04bf144
if [[ "$stage" == setup ]]; then
    if [[ ! -d "$src/.git" ]]; then
        git clone https://github.com/real-stanford/flingbot.git "$src"
        git -C "$src" checkout --detach "$sha"
    fi
    test "$(git -C "$src" rev-parse HEAD)" = "$sha"
    if [[ ! -s "$root/flingbot.pth" ]]; then
        curl --fail --location --retry 2 --output "$root/flingbot.partial" https://flingbot.cs.columbia.edu/data/flingbot.pth
        test "$(wc -c < "$root/flingbot.partial")" -gt 100000
        mv "$root/flingbot.partial" "$root/flingbot.pth"
    fi
fi
test "$(git -C "$src" rev-parse HEAD)" = "$sha"
test -z "$(git -C "$src" status --porcelain --untracked-files=no)"
test -x "$prefix/bin/python"
test -f "$image"
flags=(--cleanenv --pwd /study/towel --bind "$root:/fling" --bind "$prefix:$prefix:ro" --bind "$PWD:/study:ro"
       --bind "$PWD/../cloth_transfer/containers/nvidia-egl.json:/egl.json:ro"
       --env "PATH=$prefix/bin:/usr/local/cuda/bin:/usr/bin:/bin" --env "CMAKE_PREFIX_PATH=$prefix" --env PYFLEXROOT=/fling/flingbot/PyFlex
       --env PYTHONPATH=/fling/build:/fling/flingbot:/study/towel:/fling/openexr/lib/python3.6/site-packages:/fling/runtime-packages
       --env "LD_LIBRARY_PATH=/fling/openexr/lib:/fling/flingbot/PyFlex/external/SDL2-2.0.4/lib/x64:$prefix/lib:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:/.singularity.d/libs"
       --env __EGL_VENDOR_LIBRARY_FILENAMES=/egl.json --env MPLBACKEND=Agg --env PYTHONNOUSERSITE=1
       --env "SLURM_JOB_ID=$SLURM_JOB_ID" --env "TOWEL_EXPERIMENT_COMMIT=$(git rev-parse HEAD)")
if [[ "$stage" == setup ]]; then
    echo "18ef2f5ff502b5bc432ed58f7b012460e8cd53ebbc7e809b0328c1645de34ac9  $root/flingbot.pth" | sha256sum -c -
    # The shared simulator installation supplies Python and the original build tools.
    # Install FlingBot's imports in a directory belonging only to this experiment.
    test "$(PYTHONPATH= "$prefix/bin/python" -c 'import platform; print(platform.python_version())')" = 3.6.13
    mkdir -p "$root/build"
    if [[ ! -d "$root/runtime-packages" ]]; then
        stage_dir=$(mktemp -d "$root/runtime-staging.XXXXXXXX")
        # A copy of the verified wheels can also be staged in scratch for offline installs.
        index=(--index-url https://pypi.org/simple --find-links https://download.pytorch.org/whl/torch_stable.html)
        if [[ -d "$root/verified-wheels" ]]; then
            index=(--no-index --find-links "$root/verified-wheels")
        fi
        PYTHONPATH= "$prefix/bin/python" -m pip --isolated install --disable-pip-version-check \
            --target "$stage_dir" --ignore-installed --no-deps --only-binary=:all: \
            --platform manylinux2014_x86_64 --platform manylinux2010_x86_64 \
            --platform manylinux1_x86_64 --platform linux_x86_64 --platform manylinux_2_17_x86_64 \
            --require-hashes "${index[@]}" -r towel/runtime-cp36.txt
        mv "$stage_dir" "$root/runtime-packages"
    fi
    # FlingBot imports the Blender image reader at startup even when using OpenGL.
    # Ship the matching Python binding and its two C++ libraries together.
    if [[ ! -d "$root/openexr" ]]; then
        exr_stage=$(mktemp -d "$root/openexr-staging.XXXXXXXX")
        while read -r digest archive; do
            curl --fail --location --silent --show-error --retry 2 \
                "https://conda.anaconda.org/conda-forge/linux-64/$archive" -o "$exr_stage/$archive"
            echo "$digest  $exr_stage/$archive" | sha256sum -c -
            tar -xjf "$exr_stage/$archive" -C "$exr_stage" --wildcards 'lib/*'
        done < towel/openexr-linux64.sha256
        mv "$exr_stage" "$root/openexr"
    fi
    apptainer exec "${flags[@]}" "$image" bash -ec '
      cd /fling/build
      cmake -DCMAKE_BUILD_TYPE=Release -DPYBIND11_PYTHON_VERSION=3.6 -DPYTHON_EXECUTABLE="$(command -v python)" /fling/flingbot/PyFlex/bindings
      make -j4'
    sha256sum "$root/flingbot.pth" "$root"/build/pyflex*.so > "$root/artifact-digests.txt"
    apptainer exec "${flags[@]}" "$image" python -c '
from pathlib import Path
import OpenEXR
assert Path(OpenEXR.__file__).parent == Path("/fling/openexr/lib/python3.6/site-packages")
print("Loaded OpenEXR from", OpenEXR.__file__)
from execute import RecordingEnv, config_parser, setup_network
args = config_parser().parse_args(["--eval", "--load", "/fling/flingbot.pth", "--render_engine", "opengl"])
policy, _, _ = setup_network(args)
print("Loaded FlingBot weights for", policy.device)
'
    PYTHONPATH= "$prefix/bin/python" -m pip list --path "$root/runtime-packages" --format=freeze > "$root/python-packages.txt"
    exit
fi
case "$stage" in smoke|training|development|pickup) ;; *) exit 2 ;; esac
sha256sum -c "$root/artifact-digests.txt"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
if [[ "$stage" == pickup ]]; then
    exec apptainer exec --nv "${flags[@]}" --env EGL_GPU=0 --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?}" "$image" python -u /study/towel/pickup_experiment.py
fi
apptainer exec --nv "${flags[@]}" --env EGL_GPU=0 --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?}" "$image" \
    python -u /study/towel/execute.py "$stage" /fling/flingbot.pth /fling/output
