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

The job requests one GPU, four CPU cores, 16 GB RAM, and at most 20 minutes. Each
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
