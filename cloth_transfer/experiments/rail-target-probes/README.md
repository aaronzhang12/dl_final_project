# Can target-cloth probes help choose a rail release?

The earlier rail pilot supplied bending stiffness as a known number. It tested whether material-dependent releases could improve a drape. Here the robot gets a requested overhang and a still image of the target cloth hanging from the grippers. We ask whether seeing the target cloth in two earlier interactions helps choose a better release. The robot resets after each probe and gets one draping attempt. Probing costs two extra physical interactions.

## Matched folding protocol

Aaron's [folding report](https://github.com/aaronzhang12/dl_final_project/blob/120730206f44c9b6fbf71fcc79e31c763501c0d5/cloth_transfer/results/learning-v1.md) and our [design](design.json) specify the same material split. Shear is 0.9 throughout.

| Material | Stretch | Bend | Role |
| --- | ---: | ---: | --- |
| Firm | 0.8 | 1.00 | Training |
| Both soft | 0.2 | 0.03 | Training |
| Stretch-soft | 0.2 | 1.00 | Validation |
| Bend-soft | 0.8 | 0.03 | Validation |

Each material gets a 1.8-second lift-and-release and a 1.8-second pull-and-release. Each recording supplies 32 ordered cloth-only frames. Two appearance transformations of each physical pair reproduce Aaron's two visual contexts. Each task context uses the same hanging image for every candidate, captured during the hold before the grippers start moving over the rail. Neither method sees a stiffness number, the eventual drape, or any command from the probe clips.

Aaron evaluated six folding trajectories. We evaluate six rail releases (0.070, 0.090, 0.105, 0.125, 0.140, and 0.175). Four materials, two repeats, and six releases produce 48 physical drapes, split 24/24. Each measured outcome is scored against two fixed requests, 27% and 54% overhang. This yields 48 training rows and 48 validation rows. The two labels per drape share the same outcome. Aaron had one goal and one label per fold.

Both methods receive the requested overhang and the proposed release. They predict the negative absolute overhang error, with an additional cost of 1.0 if the cloth misses the hang. Candidate ranking chooses the highest predicted score. Evaluation reports overhang error in percentage points and missed hangs separately.

## Models

The preprocessing, DINOv2 ViT-S/14 weights, feature pooling, quality predictor, optimizer, checkpoint selection, and GRU eligibility test come from Aaron's pinned branch. The task-specific action fields are release distance and requested overhang. The still-image predictor scores from the image and these two fields. The pooled-video predictor also averages DINOv2 features across the lift and pull frames. Both heads use layers of 128 and 64 units. Each method uses seeds 0 and 1. A separate GRU is eligible for downstream scoring only if its encoder passes Aaron's validation variance check.

We use a single fixed release per goal as a reference. It is chosen by mean training quality across the two training cloths and both repeats. We also report the best measured outcome in each validation grid as a hindsight reference. Pooling the clip features discards frame order.

## Validation results

We used these two materials to select checkpoints by mean squared error on predicted quality. We then froze the predictors and evaluated them on [eight new test materials](../rail-held-out/README.md).

Each number is the mean absolute overhang error in percentage points across eight validation decisions. All selected actions kept the cloth on the rail. The fixed rule uses release 0.070 for the 27% goal and 0.140 for the 54% goal.

| Inputs used to choose the release | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Goal alone, fixed release per goal | 10.51 | 10.51 |
| Goal and hanging still | 2.29 | 2.29 |
| Goal, hanging still, lift and pull clips | 3.94 | 3.54 |
| Best of the six releases after seeing every outcome | 1.81 | 1.81 |

Adding the clips changed two of the eight choices for each seed. Both changes came on the bend-soft cloth at the 27% goal. On the first repeat, the image model chose 0.125 and missed by 0.05 points. With seed 0, the video model chose 0.090 and missed by 8.05 points. The two methods chose the same releases for the other six decisions. [All choices and errors](results.json)

Neither GRU training run reached the required feature standard deviation of 0.10. The highest qualifying statistic observed was 0.053 for seed 0 and 0.070 for seed 1, so there is no GRU action score. These runs support a narrow conclusion about averaging features from the two probe clips. They leave open whether a model that learns the order of the motion could use the clips more effectively.

## Reproduce locally

The experiment was run from a local checkout at 15ef6f9 with the rail comparison changes, the RTX 5090 WSL SoftGym runtime from the [previous test](../rail-fixed-vs-model/README.md#reproduce), and a separate CPU learning environment (Python 3.12, PyTorch 2.5.1, torchvision 0.20.1, NumPy 1.26.4, Pillow 11). Set `RAIL_NATIVE_PROJECT` to the staged SoftGym project and include the current `scripts/probe_smoke.py` in its `scripts/` directory. The frozen encoder is checked against Aaron's source and weight hashes.

```bash
exp=cloth_transfer/experiments/rail-target-probes
b="$HOME/.local/share/cloth-rail-pilot"
export RAIL_NATIVE_PROJECT="${RAIL_NATIVE_PROJECT:?Set the staged SoftGym directory}"
(
  export PATH="$b/sim-env/bin:/usr/lib/wsl/lib:$PATH"
  export LD_LIBRARY_PATH="$RAIL_NATIVE_PROJECT/display/usr/lib/x86_64-linux-gnu:$b/sim-env/lib:/usr/lib/wsl/lib"
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
  export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 SOFTGYM_CLOTH_ONLY=1 force_glsl_version=130
  /usr/bin/python3 "$exp/collect.py"
)
export PYTHONPATH=cloth_transfer/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
"$b/dino-env/bin/python" "$exp/fit.py" --dino-source "$b/dino/source" --weights "$b/dino/backbone.pth"
"$b/dino-env/bin/python" "$exp/score.py"
```

The [collector](collect.py) records the grid. The [preparation script](prepare.py) checks probe identity, timing, and pre-motion images. It copies the bundled training code into the run directory and sets the two rail action fields there. This works with a ZIP of the project. The [training driver](fit.py) still needs a clean Git checkout of DINOv2 and the weights specified in the [learning lock](../../containers/learning.lock.json). The [scorer](score.py) pairs choices by goal, validation material, repeat, and seed. The [experiment record](provenance.json) gives the local output directory for frames, feature caches, checkpoints and histories.
