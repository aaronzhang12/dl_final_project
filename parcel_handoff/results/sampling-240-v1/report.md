# Faster slide sampling — November 17, 2026

**Decision: faster sampling alone does not validate the skid estimator.** The
high-friction fit now returns a number, but that number is substantially biased.
The next measurement repair should improve spatial resolution at the same fixed
command and physics; no learning conclusion follows from this tracker limitation.

## Executed comparison

Nine new CPU slide episodes, one for each of the existing contact settings,
recorded at 240 fps (every physics step), with unchanged 320×240 camera, 1.2 m
horizontal field, 0.6 m/s command, 2 s horizon, simulator and contact settings.
All nine completed; no retries. Total measured episode time: **51.919 seconds**.
The previous smoke ledger and outputs are preserved. No launches, drops, training,
or Oscar allocations were added in this batch.

The 120/60 fps comparisons subsample these same clips and do not consume further
physical episodes. All nine full per-step diagnostic traces are exactly equal to
the corresponding original 60 fps smoke traces. Thus changes in results arise
from measurement sampling, not altered simulated motion. These deterministic
replays are not independent robustness samples.

## Measured results

Values below are RGB fitted decelerations in m/s². All three restitution settings
produce the same values at a given friction. The diagnostic reference fits true
positions over the RGB-selected time window; it is for audit only and never enters
the RGB estimator.

| Configured friction | 60 fps | 120 fps | 240 fps | Diagnostic reference at 240 fps window | 240 fps error |
|---|---:|---:|---:|---:|---:|
| 0.15 | 1.533 | 1.493 | 1.487 | 1.471 | 1.1% |
| 0.40 | 4.179 | 4.316 | 4.495 | 3.953 | 13.7% |
| 0.75 | insufficient frames | approximately 0 | 13.091 | 7.688 | 70.3% |

High-friction fit uses 10 frames at 240 fps over 0–0.0375 s, compared with five
frames at 120 fps and too few at 60 fps. More samples do not create more spatial
information: measured total travel is 22.5 mm, only six pixels at 3.75 mm/pixel.
At 120 fps the quantized positions happen to form a near-perfect line, yielding
an incorrect near-zero deceleration and near-zero residual. This demonstrates
why residual size and the existing `valid` flag (enough unclipped samples to fit)
are insufficient quality checks. Treat the high-friction estimates as unresolved.

Maximum horizontal centroid errors are 3.69/3.74/3.47 mm for low/middle/high
friction. Maximum rotation in the traces is below 0.0021 radians. Reviewed
[actual early-slide frames](early-slide-frames.png) show level boxes with small
horizontal motion, no clipping or gross tipping. Pixel quantization and the short,
endpoint-selected fit window are the leading measurement limitations; this is not
evidence that a neural temporal model is needed.

## Verification and next step

Three reference tests pass. Re-running the completed batch resumes without
executing additional episodes. Exact trace equality verifies that the higher
render rate did not alter dynamics. Raw PNGs and timestamps are authoritative;
animated WebP previews round frame durations and may play differently in viewers.

Keep 240 fps available, but increase pixels per meter with a fixed tighter probe
view or higher image resolution, then audit the fit again. Add explicit
measurement-quality/censoring criteria before treating all returned fits as
usable. Preserve the original physics and launch geometry. The scored launch
screen remains pending its separate feasibility checks.

Reproduce:

```sh
.venv/bin/python -m parcel_handoff.cli smoke --config parcel_handoff/configs/sampling_240.json --output parcel_handoff/runs/sampling-240-v1
.venv/bin/python -m parcel_handoff.scripts.sampling_review
.venv/bin/python -m parcel_handoff.cli report --output parcel_handoff/runs/sampling-240-v1
```

See [audit.json](audit.json) for every setting, fit window, diagnostic comparison,
rotation/position audit and runtime; [ledger.json](ledger.json) records reservations
and configuration/source/manifest hashes.
