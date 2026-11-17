# Resolved RGB probes

Measurement gate passed across all nine contact settings. Eighteen new probe
rollouts completed with unchanged physics/commands: fixed 640×480 orthographic
cameras spanning .44 m, slide 240 fps/drop 120 fps. Original smoke and 240 fps
low-resolution runs remain preserved. CPU episode time: 227.145 s.

| Friction | RGB deceleration (m/s²) | Relative error against same-window diagnostic fit |
|---|---:|---:|
| .15 | 1.47196 | .06% |
| .40 | 3.93220 | .42% |
| .75 | 7.38791 | 2.19% |

Every restitution at each friction gives the same skid estimate. All physical
traces equal their original smoke counterparts exactly. Initial RGB hashes are
identical across all nine settings separately for each probe type; there is no
setting-dependent initial-appearance cue in these deterministic probes. Repeat
execution checks reproducibility, not independent robustness.

Low rebound remains censored below 5 mm; middle/high RGB rebound heights are
16.844/55.687 mm. These are effective contact measurements, not recovered engine
parameters. Dropping from .08 m is not necessarily representative of oblique launch
impacts. Diagnostic traces are audit-only, never inputs to the RGB tracker.

[Actual probe frames](probes.png) show level, unclipped boxes and clearly different
skid/rebound responses. The contact/reference frames and rebound frames were
reviewed across the nine settings. The compact sheet resizes frames for display;
measurements use the original clean 640×480 PNGs. See [audit.json](audit.json) for
complete tracking, rotation and trace-equality checks.

The improvement came from resolving motion in pixels, not a learned representation.
Continue to the fixed launch feasibility and screening protocol; do not infer an
adaptation benefit from probe separability alone.
