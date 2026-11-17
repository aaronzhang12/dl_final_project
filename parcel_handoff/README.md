# Parcel handoff pilot

Implements the bounded probe and launch screen from [the pilot assignment](../PARCEL_HANDOFF_PILOT.md).
This is an isolated CPU PyBullet project; it does not use SoftGym or any existing
campaign reservation. No neural training is implemented.

**Current status: closed at the scientific stop gate.** The repaired RGB probes
pass their measurement audit; the 135-launch screen has two settings with no
retained action and an adaptation gain confined to one extreme setting. Read the
[complete report and renders](results/report.md). No confirmation or training ran.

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

## Campaign and analysis

`python -m parcel_handoff.scripts.campaign --plan <plan> --output <directory>`
was used for bounded local CPU launch execution. The closed campaign registry now
rejects further runs. See `PROTOCOL.md` for limits and `results/report.md` for
analysis-only reproduction commands and source provenance. Historical run
resumption requires its recorded source revision; do not clear a ledger to bypass
a source mismatch. The smoke commands above describe initial development usage,
not a request to repeat or expand a closed pilot.

No Oscar jobs were needed. Any future cluster work must use a separately authorized
plan and dedicated parcel ledger with immutable source, locks and duplicate checks.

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
That low-resolution fit remained unresolved. The subsequent fixed-camera resolution
repair passed; see the current report linked above.
