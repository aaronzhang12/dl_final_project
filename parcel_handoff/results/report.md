# Parcel handoff pilot: stop at the action-family gate

The RGB measurement pipeline now works on the calibration probes. The frozen
launch screen does **not** justify proceeding to representation learning or
claiming robust parcel-specific control. Stop this pilot at its predeclared gate.

## What was actually established

The repaired fixed probe view (640×480, .44 m horizontal span, 240 fps slides)
recovers skid deceleration to within **2.2%** of same-window diagnostic fits across
all nine settings. Clean RGB alone supplies the estimate. Physics traces exactly
match earlier runs; initial RGB is identical across settings for each probe.
Rebound remains visibly distinct, with sub-5 mm responses explicitly censored.
[Probe measurements and renders](probe-resolution-v1/report.md).

The original reference tray, nine contacts, 15 common actions, 240 Hz physics,
3 s horizon and .25 s final dwell were then frozen. All **135 nominal launches**
completed. Forty retained; 94 contacted the tray without retention; one remained
unsettled at the deadline. Every launch contacted the tray, so the main problem
is post-contact retention rather than empty-space misses.

| Nominal development strategy | Settings retained |
|---|---:|
| Best shared speed and angle | 6/9 |
| Shared angle with setting-specific speed | 7/9 |
| Setting-specific speed and angle | 7/9 |

The selected shared launch is **20°, 2.6771 m/s** (ballistic aim .87 m). Another
shared pair ties its six nominal successes; the declared neighboring-action
retention tie-break selects the 20° pair. Speed-only adaptation selects 10°.
These are selection-set comparisons, **not fresh confirmation performance**.

| Configured friction | Configured restitution | Successful actions / 15 | Selected shared retained |
|---|---|---:|---|
| .15 | .10 | 9 | yes |
| .15 | .40 | 3 | yes |
| .15 | .75 | 0 | no |
| .40 | .10 | 8 | yes |
| .40 | .40 | 2 | yes |
| .40 | .75 | 0 | no |
| .75 | .10 | 7 | yes |
| .75 | .40 | 8 | yes |
| .75 | .75 | 3 | no |

[Full angle/speed retention map](screen/retention-map.png).
Actual speed/angle values and all outcomes are in [selection.json](screen/selection.json)
and [outcomes.json](screen/outcomes.json). Action labels' x values are ballistic
aim points, not observed landing positions.

## Why stop here

Two high-rebound settings have **no retained launch in the tested action family**.
One of their 30 outcomes is still settling at 3 s; it is reported separately,
not silently relabeled as success or a simulator fault. This does not prove the
parcels are impossible to transfer with another family or longer deadline.

The entire nominal improvement over the shared launch is **one additional extreme
setting**, friction .75/restitution .75. The 11.1-point pooled nominal difference
therefore fails the predeclared requirement for gains across at least two settings,
and has no fresh perturbation evidence. It would be misleading to sell the pooled
number as an adaptation result. Angle adaptation adds no nominal successes over
speed-only adaptation.

The specification calls for stopping when successful per-setting actions are
missing or an apparent gap is isolated to one extreme cell. Accordingly, no
shared-candidate expansion, development perturbation batch, confirmation batch,
RGB outcome selector fit, or neural training was run. The remaining allowances
are unused, not a reason to keep searching. The campaign registry is closed.

## Mechanical and visual review

[Shared-launch sequences across all nine settings](screen/shared-sequences.png)
show retained low/middle-rebound parcels versus high-rebound exits. The common
recipe already works across six settings; high friction plus high rebound is
the sole setting with available successes that this recipe misses.

Top views of **all 135 outcomes** were inspected, with a blue diagnostic overlay
marking the true interior boundary: [friction .15](screen/friction-0-diagnostic.png),
[friction .40](screen/friction-1-diagnostic.png),
[friction .75](screen/friction-2-diagnostic.png). These overlays are review-only;
clean frames remain separate. Some failed parcels exit the camera field; traces
retain their positions. Top views alone do not certify support or settling, so
the judge also uses floor contact, all-corner containment, velocity and dwell.

The trace heuristic labels 84 failures as rim interference and ten as bounce-out;
these are diagnostic classifications, not rigorously separated causal mechanisms.
The rim strongly shapes the outcome. A hardware/liner solution remains a relevant
engineering alternative, and this pilot establishes no need for adaptation on
other receiving hardware.

A six-episode 240/480 Hz check found a material timestep sensitivity: a near-rim
collision at 20°/2.101 m/s failed at 240 Hz and retained at 480 Hz. A hard bounce
and a far-rim perch failed at both rates. [Actual timestep comparison](feasibility/report.md).
The screen kept the original timestep rather than adopting the successful solver
result. This is another reason to avoid a robust-control claim.

## Accounting and reproducibility

This continuation executed 18 repaired probes, six feasibility/timestep cases,
and 135 screened launches: **159 episodes**, with no failed jobs or retries and
351.88 seconds summed episode wall time. Across the three parcel turns, the
recorded experiment ledgers total **191 episodes** (23 + 9 + 18 + 6 + 135).
These totals exclude installation, analysis, and automated test fixtures; the
summed episode wall time is not total human/session time. All simulation was
local CPU; no Oscar allocation or neural training was used.

Launch execution used pushed commit `5d7f58e`; its runtime source hashes, full
resolved configs, binary hashes, release states, timestamps and per-step traces
are retained in the ledgers/run manifests. Results added afterward do not alter
those snapshots. The untracked advisor note and user edit to the pilot document
were preserved. Four reference tests pass, covering ballistic actions, free
flight/reset, resolved RGB scale, perturbed release and retention/miss judging.

Analysis-only commands from the repository root (require saved run artifacts):

```sh
.venv/bin/python -m parcel_handoff.scripts.probe_review
.venv/bin/python -m parcel_handoff.scripts.launch_review feasibility
.venv/bin/python -m parcel_handoff.scripts.launch_review screen
.venv/bin/python -m parcel_handoff.scripts.select_screen
.venv/bin/python -m parcel_handoff.scripts.screen_gallery
```

Raw runs remain ignored locally; compact metrics, ledgers, configs and reviewed
renders are versioned. The runner uses per-stage caps, a global lock/registry,
write-ahead reservations, immutable plan/source hashes and no automatic retries.
It rejects new execution after closure. No cluster compatibility is claimed.

**Conclusion:** the measurement bottleneck is repaired, but this fixed
parcel-handoff pilot has not found a defensible learning opportunity. Preserve
this negative/inconclusive result; do not expand the action, contact or geometry
search merely to obtain a positive result.
