# Parcel handoff pilot

Implements the reference-scene/probe milestone of [the pilot assignment](../PARCEL_HANDOFF_PILOT.md).
This is an isolated CPU PyBullet project; it does not use SoftGym or any existing
campaign reservation. No neural training is implemented.

## Local development smoke

From the repository root, in a Python environment with `requirements.txt` installed:

```sh
python -m parcel_handoff.cli doctor
python -m unittest discover -s parcel_handoff/tests -v
python -m parcel_handoff.cli smoke
python -m parcel_handoff.cli report
```

The smoke cap is 23 attempts: nine slide/drop pairs, one stationary retained
fixture, and four development launches. Fresh simulation per episode; initial
RGB is rendered after reset. All surfaces use the same explicit liner (friction
1, restitution 1), including rims; parcel damping and rolling/spinning friction
are zero. Box inertia is fixed analytically. Low-speed restitution threshold is
explicitly 0.2 m/s. These are simulated effective contacts, not physical materials.
The fixed rim can catch, redirect, and retain a box; that is part of this hardware.

`runs/smoke-v1/index.html` shows actual clean RGB clips. PNG frames with timestamps
are stored separately from per-step poses/contact traces. RGB tracking reads color
pixels only and uses identical box appearance across settings. Small rebounds are
censored; tracking and orientation limitations must be audited before scoring.
The reference judge requires every sample in the final 0.25 s to meet all-corner
containment, upward floor support, linear speed <0.02 m/s and angular speed
<0.10 rad/s. Rim-only support cannot qualify.

A write-ahead ledger reserves attempts, counts failures, rejects changed source or
config on resume, and blocks automatic retries. A crash leaves its reservation
unresolved. Do not remove a lock from a live process. Outputs are ignored by Git.
The local smoke is development data and cannot support an adaptation claim.

## Remaining gates

Review probe renders and RGB/state agreement; verify distinct skid/rebound levels
and orientation reliability. Check representative success, bounce, and threshold
at 1/480 s. Freeze settings/action table, explicit development/confirmation
perturbations and the provisional 10-point gain criterion before screening.
Then implement scored `screen`/`confirm` commands and grouped RGB descriptor
selection, respecting the assignment's stop rules. No scored commands are exposed
yet; running the smoke is not running the 135-cell screen.

Oscar orchestration must use a separate parcel ledger, CPU allocation, immutable
pushed source snapshot, locks and duplicate checks. Profile local CPU smoke first;
do not reuse the liquid/cloth GPU budgets or submit directly with sbatch.

## macOS build note

The native Apple Silicon build of PyBullet 3.2.7 encountered a bundled-zlib
`fdopen` macro conflict with the installed Xcode SDK. This environment built the
unmodified release successfully using:

```sh
ARCHFLAGS='-arch arm64' CFLAGS='-include stdio.h' python -m pip install pybullet==3.2.7
```

The orthographic camera uses a narrow 2.5–3.5 m depth slab around the 3 m viewing
distance. TinyRenderer derives clipping limits from projection entries using
perspective assumptions; a broad orthographic slab produced blank frames. The
narrow slab passes the rendered position/scale and reset tests. This is a camera
configuration fix, not a physics modification.

## Faster sampling follow-up

The nine-slide [240 fps follow-up](results/sampling-240-v1/report.md) preserves
all physics and camera parameters. Use `--config configs/...` relative to the
repository root as shown in that report, and a separate `--output` directory.
The runner now reads frame strides, included probe types and the attempt cap
from the resolved config. Default smoke behavior remains unchanged.

Higher sampling fixes the frame-count shortage but not high-friction measurement
accuracy at 320×240. A returned `rgb_features.valid` means the numerical fit had
enough unclipped samples; it does **not** certify accurate physical measurement.
The current high-friction fit remains unresolved after diagnostic review.
