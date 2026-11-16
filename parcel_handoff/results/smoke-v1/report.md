# Parcel reference-scene smoke — November 16, 2026

Decision: fix probe sampling and finish launch feasibility validation before the
scored grid. This is an initial implementation milestone, not a completed pilot
or evidence that adaptation beats a common launch.

## Executed

23 CPU-only development episodes: 18 probes (nine settings × slide/drop), a
stationary retained fixture, four launches. No failures, retries, neural training,
scored screen, or Oscar allocations. Total measured episode wall time 15.422 s
(includes rendering/writing clips; excludes installation and unit tests). All
runs used PyBullet 3.2.7, 240 Hz stepping, 50 solver iterations and the original
reference geometry. See the checked-in ledger for config/source hashes and
attempt accounting. Full frames/traces remain in ignored `runs/smoke-v1`.

Three unit tests pass: analytic candidate interception; free flight, fresh reset
and RGB position calibration; supported retention versus a clear miss.

## Probe review

Actual rendered comparisons: [probe sequence](probes.png) and
[nine-setting grid](nine-settings.png). The latter compresses vertical display
size for review only; the tracker uses the original 320×240 PNGs.
The same appearance and pose are used for all settings. Slide displacement and
rebound differ visibly. No corner tipping is apparent in the reviewed probe
frames. Maximum per-coordinate RGB centroid error against diagnostic traces
across all saved probe frames is 3.75 mm (one pixel at the fixed scale).
Traces were used for this audit only, not feature extraction.

| Configured friction | RGB fitted deceleration | RGB stop distance |
|---|---:|---:|
| 0.15 | 1.533 m/s² | 120 mm |
| 0.40 | 4.179 m/s² | 45 mm |
| 0.75 | unresolved fit | about 22.5 mm |

Each friction's measurements agree across its three restitution settings. At
0.75 the motion lasts too few 60 Hz frames for the current minimum-five-frame
fit. This is a sampling problem, not evidence for a temporal neural encoder.
Next repair: increase slide recording rate to 240 Hz and magnify the fixed probe
view, preserving the 0.6 m/s command, contact settings, and scene physics.

| Configured restitution | RGB rebound height |
|---|---:|
| 0.10 | censored below 5 mm |
| 0.40 | 18.75 mm |
| 0.75 | 56.25 mm |

These are pixel measurements of effective response, not recovered engine
coefficients. Low rebound's detected local trough is not a reliable first-impact
time. The tracker still needs an orientation reliability flag and a better
contact-reference/censoring audit before use in the grouped selector.

## Launch review

[Actual launch frames](launches.png) show four distinct development outcomes:

- 0°, 2.003 m/s: first contact with near rim at 0.225 s; knocked back and misses.
- 0°, 3.197 m/s: first tray-floor contact at 0.2375 s; exits beyond far rim.
- 0°, 4.390 m/s: far-rim contact at 0.2208 s; exits beyond tray.
- 20°, 2.399 m/s: tray-floor contact at 0.3375 s; ends tipped over the far rim.
  Near-zero final velocity does not make this a success: it fails full containment.

All four use the middle contact setting and fail retention. The stationary
fixture is retained correctly. These four cases do not establish that the full
15-action family is infeasible, and cannot support any comparison between a
shared and a parcel-specific selector. No geometry has been changed to manufacture
an adaptation advantage.

## Remaining work

Use a separately recorded, bounded smoke repair for the high-friction tracker;
verify an actual retained launch, then check success/bounce/threshold at 480 Hz.
Add a top diagnostic view because side views alone cannot validate lateral
containment and escape. Current launch framing intentionally centers the tray
and loses far-away misses; diagnostic traces retain their positions.

Freeze explicit development and fresh matched confirmation perturbation tables,
selection/tie rules, and the provisional 10-point practical-gain gate. Then
implement the 135-cell screen and subsequent comparisons, including grouped
RGB-feature selection and strong shared alternatives. Stop at the assignment's
negative-result gates. No scientific conclusion or representation-learning
recommendation is justified by this smoke alone.

The measured CPU cost is low enough that Oscar is not presently needed. Any
cluster execution must use a dedicated parcel campaign runner and ledger with
immutable pushed source and the existing locking/provenance conventions.
