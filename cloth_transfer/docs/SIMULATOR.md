# Explore the simulator first

**Current scope:** [two non-folding probes](PROBE_SMOKE.md), now rendered on Oscar.
Review their [results](../results/probe-smoke-8219255.md) before proceeding to folding
or models. The trajectory preview below is optional geometry, not the probe test.

For the first cluster session, start with [the Oscar walkthrough](OSCAR_FIRST_RUN.md).
You do not need to install Linux or Docker on Oscar.

## Local preview

From the repository root, with no dependencies installed:

```bash
PYTHONPATH=cloth_transfer/src python3 -m cloth_transfer preview
```

Open `cloth_transfer/runs/trajectory-preview.html` in a browser. Play, pause, scrub,
and switch views to inspect two synchronized paths. This is geometry only: the
reference cloth stays flat, and no physics is simulated. Choose a fresh
`--output runs/another-preview.html` when regenerating.

To see actual cloth deformation, follow [the GPU setup](../containers/README.md).
The headless runner writes browser replays of rendered frames. SoftGym also has a
native Linux viewer; the project's `--window` flag requires a working display.

## Parameters and boundaries

| Setting | Meaning | Current demo choice |
| --- | --- | --- |
| `cloth_size` | Mesh particle counts along X/Z, not meters | 48 × 32 |
| Particle spacing | Fixed by upstream cloth scene | 0.00625 |
| `stretch_stiffness` | Stretch spring coefficient | 0.8 |
| `bend_stiffness` | Bending spring coefficient | 1.0 |
| `shear_stiffness` | Shear coefficient; fixed in the research study | 0.9 |
| `mass` | Total cloth mass in the scene | 0.5 |
| `trajectory.offset1`, `offset2` | Shared XYZ offsets of interior Bézier control points | [0, 0.18, 0] each |
| `trajectory.duration` | Motion time; changes step count, not timestep | 2 seconds |
| `trajectory.timing_bias` | Monotone time-warp bias; positive moves progress earlier | 0 |
| `record_every` | Physics steps between rendered frames | 5 |

These are demo values, not calibrated experimental bounds. Validation limits
stiffness to (0,1], but this interface guard is not evidence that all settings in
that interval produce useful behavior. Only stretch and bend vary in the planned
research study. Keep mesh, shear, mass, friction, damping, and solver fixed after calibration.

Y points upward. X is the folding direction; two left corners move toward their
matching right corners. Each picker follows the same eight-parameter trajectory
relative to its endpoints. The controller converts desired positions to bounded
displacements at the fixed physics timestep. It never uses hidden cloth geometry to
replan mid-fold. Known mesh geometry supplies initial corner setup and final labels.

## What source inspection established

Paths below are relative to pinned SoftGym commit
`bb383f64cd488062587714abbae38f27ed9f2457` in `external/softgym/`:

- `softgym/envs/cloth_env.py`: two `picker` tools, stiffness order
  `[stretch, bend, shear]`, and cloth/particle/both render modes.
- `softgym/action_space/action_space.py`: `picker` accepts
  `[dx, dy, dz, grip]` per picker. Per-axis displacement bounds are ±0.01;
  grip activates above 0.5. Absolute targets belong to a different action mode.
- `PyFlex/bindings/main.cpp`, `Init`: resets `g_dt` to **1/100 second**.
  The earlier global initializer of 1/240 is overwritten.
- `PyFlex/bindings/softgym_scenes/softgym_cloth.h`: 4 substeps and 30 iterations,
  fixed friction/damping and particle radius; total mass is divided among particles.
- `softgym/envs/cloth_fold.py`: stock variation generation randomizes mesh size and
  in-plane rotation. The project subclass replaces that with a fixed, flat grid.
- `softgym/envs/flex_env.py`: reset restores cached state then runs `_reset`;
  state includes particles, velocities, shapes, phases, and camera. Demo checks compare
  two resets with an intervening step. This is a check, not a determinism guarantee.
- The upstream fold reward is negative pair error minus 1.2 × stationary-half error.
  The demo also divides by initial width as required by the project spec.
  It does not use the separate upstream `normalized_performance` field.

Keypoint observations are used internally to avoid rendering on every physics step.
Those privileged observations are discarded, not supplied to learned models.
Rendering is explicit at the requested interval. Corner placement uses the upstream
reset-only positioning API before motion; exact corner acquisition is checked before
the trajectory starts. State phase/color is not modified for appearance.

## Shared implementation boundaries

- `control/trajectory.py`: standard-library geometry shared by preview and GPU runner.
- `sim/softgym_adapter.py`: PyFlex environment construction and stepping.
- `sim/demo_config.py`: demo configuration validation.
- `analysis/viewers.py`: portable geometry preview and rendered-frame replay.
- `scripts/sim_demo.py`: legacy-process orchestration and debug provenance.

Next: validate on one Linux/NVIDIA machine; add lateral pull-release; freeze the
episode schema and tests; calibrate physical/controller ranges; collect a small pilot.
No representation learning or benchmark results are claimed.
