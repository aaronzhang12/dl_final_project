# Small probe-only material screen

This is temporary calibration, not training/validation/test data. No folds or
learned models run. Review the response gallery before choosing final ranges.

## First screen

`configs/material_screen.json` lists seven distinct settings and a repeated
baseline, with two probes each (16 episodes maximum). Coefficient order is
stretch, bend, shear. The screen tests:

| Case | Stretch | Bend | Shear |
| --- | ---: | ---: | ---: |
| Baseline | 0.8 | 1.0 | 0.9 |
| Lower bend | 0.8 | 0.1 | 0.9 |
| Lowest bend | 0.8 | 0.01 | 0.9 |
| Lower stretch | 0.1 | 1.0 | 0.9 |
| Lower shear | 0.8 | 1.0 | 0.1 |
| Soft combination | 0.1 | 0.01 | 0.1 |
| Stiff combination | 1.0 | 1.0 | 1.0 |

These are simulator constraint coefficients, not measured fabric moduli or
linearly spaced real materials. At the pinned source, `cloth_env.py:set_scene`
passes `ClothStiff` as scene entries 5–7; `softgym_cloth.h` passes them in the same
order to `CreateSpringGrid`. FleX's `NvFlex.h` describes distance constraints rather
than traditional physical springs, with valid stiffness values in [-1,1]; negative
values mean unilateral tether constraints, not softer cloth. We use positive
coefficients only. No native coefficient readback has been added.

Keep mass 0.5, grid 48×32, seed, camera, 0.01-second timestep, solver, capture
schedule, and commands identical. Holding mass fixed avoids confusing mass changes
with stiffness response. The repeated baseline is a limited repeatability check,
not a statistical estimate from many independent samples.

## Run on Oscar

After the existing SoftGym installation passes its smoke tests, run in your own
Oscar login terminal (no interactive GPU allocation is necessary for submission):

```bash
cd ~/projects/dl_final_project/cloth_transfer
mkdir -p ~/scratch/cloth-transfer/setup-logs
sbatch --output="$HOME/scratch/cloth-transfer/setup-logs/material-screen-%j.log" scripts/oscar_material_screen.sbatch
squeue -u "$USER"
```

The job requests one GPU, four CPU cores, 16 GB RAM, and at most 10 minutes. Each
probe runs in a fresh process with a 180-second subprocess timeout. Do not edit or
sync active scripts during the job. Outputs are isolated by job ID under
`~/scratch/cloth-transfer/runs/material-screen-JOB_ID/`.

## Inspect before selecting a range

Open `screen/index.html` after downloading the entire run directory. A shared
slider synchronizes all clips: lift on the left and pull on the right. Parameter
labels are for human review only; the model allowlist remains RGB paths only.
Each card links to a picker-visible debug replay and the 32-frame candidate input.

`screen/summary.json` records failures, command-hash consistency, capture-schedule
consistency, camera-boundary contact, and geometry differences from the baseline.
Geometry is privileged diagnostics, not model input or evidence that differences
are visually learnable. Compare differences with the repeated baseline and inspect
both manipulation and release/recovery. A camera-boundary flag requires review;
it is not silently corrected with material-specific framing.

Reject grasp failures, unstable/unrenderable cases, and clipped views. Avoid claiming
a good parameter space merely because all simulations finished. If only one axis
produces a visible effect, investigate protocol sensitivity or redundant coefficients
before launching a Cartesian grid. Freeze the final protocol and ranges before
creating a fresh held-out test split.

## Shortened observation window

The agreed next observation window is 0–1.8 seconds, identical for every material.
The original 3.22-second recordings remain untouched. To create a separate review
from downloaded files, on the Mac from the repository root:

```bash
python3 cloth_transfer/scripts/material_screen.py --review-existing --output cloth_transfer/runs/material-screen-8466105/screen --end-time 1.8 --frame-count 32
```

Open `index-short.html` in that directory. `short-selection.json` records the exact
selected paths/timestamps. Existing recordings end this selection at 1.79 seconds,
not exactly 1.8. This is review-only resampling, not a new physics run or an update
to the original model allowlists. The script refuses to overwrite a prior short
review. Future dataset collection needs a versioned fixed capture schedule covering
the agreed window. The first plan still records the full original clip; the second
plan below captures the exact shortened window natively.

## Second calibration batch

`configs/material_screen_v2.json` selects six new intermediate combinations plus
baseline/repeat controls, 16 episodes total. The order is stretch/bend/shear:

| Case | Stretch | Bend | Shear |
| --- | ---: | ---: | ---: |
| Baseline and repeat | 0.8 | 1.0 | 0.9 |
| Mixed firm | 0.6 | 0.3 | 0.6 |
| Mixed middle | 0.4 | 0.1 | 0.4 |
| Mixed soft | 0.2 | 0.03 | 0.2 |
| Bend soft | 0.6 | 0.03 | 0.6 |
| Stretch soft | 0.2 | 0.3 | 0.6 |
| Shear soft | 0.6 | 0.3 | 0.2 |

The last three cases each change one coefficient relative to mixed firm. Mass,
environment, camera, solver, and commands through release are unchanged. Protocol
`probe-smoke-v3-1p8-rgb-only` runs the first 180 steps of the previous protocol,
ending at exactly 1.8 seconds: 32 model-candidate frames and 55 diagnostic frames.
This retains 0.58 seconds of recovery after picker withdrawal. The original plan
continues to use the original 322-step protocol; do not mix their temporal samples
as if the schedules were identical. Neither batch is held-out test data.

Commit/push on the Mac, then pull the clean checkout on Oscar before submitting:

```bash
cd ~/projects/dl_final_project
git pull --ff-only
cd cloth_transfer
sbatch --output="$HOME/scratch/cloth-transfer/setup-logs/material-screen-%j.log" scripts/oscar_material_screen.sbatch "$PWD/configs/material_screen_v2.json"
```

The output remains job-isolated under `material-screen-JOB_ID/screen/index.html`.
No manual file copies or new simulator build are required.

## Next screen and split policy

The second batch implements a bounded calibration screen (six new combinations plus
baseline/repeat controls), emphasizing intermediate mixed stiffness values rather
than a dense Cartesian grid. Only broaden an axis when the current observations
justify it. Keep mass, environment, commands, mesh, and framing fixed. No next
screen results or final parameter bounds are established by this document.

After that review, freeze parameter bounds, observation window, sampling, and
protocol. Then generate a seeded, versioned material-level split manifest. The
existing main budget is 24 training, 6 validation, and 8 test configurations; it
is a plan, not a promise that the dataset is sufficient. Current calibration cases
are not final test cases. Keep all repetitions, appearances, probe types, frame-rate
variants, and later folds of one material in its single assigned split.

Cover the parameter range in training while reserving distinct interior combinations
for validation/test. Choose a normalized parameter representation and minimum
separation rule using calibration only, avoiding nearly identical configurations
across splits. Log spacing may be useful for positive stiffness coefficients spanning
orders of magnitude, but numerical separation alone does not prove response separation.
Keep extrapolation beyond the training range a separate optional experiment.

Frame-rate ablations should use the same observation window, material splits,
source recordings, and evaluation protocol. Compare frame counts (for example
16/32/64) rather than changing duration and frame count together. Sixty-four unique
frames in 1.8 seconds require denser captures than the current approximately 30-fps
diagnostic stream; do not manufacture temporal evidence by duplicating frames.
Use validation to choose sampling, then evaluate the locked choice on test once.
