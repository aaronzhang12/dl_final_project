# Placement grid: partial results (job 9106967)

Superseded by [COMPLETED_RESULTS.md](COMPLETED_RESULTS.md), which includes the
authorized recovery. This document preserves the original partial analysis.

## Status

Execution commit a54a6a7. Main allocation FAILED with exit 1:0 after 34 valid
placements: all 24 repeat-0 cases, all six firm repeat-1 cases, and the first four
bend-soft repeat-1 cases. The next case (bend_soft/sweep_mid/repeat 1) exited 255:
FleX reported that it could not open/initialize the CUDA driver. Thirteen cases
were never attempted; fourteen planned outcomes are unavailable. This log alone
does not identify the driver failure's root cause. No retry was submitted.
The campaign remains REVIEW_REQUIRED; this partial analysis is not a passed audit.

All 34 saved episodes pass local checks of shared-state hashes and exact initial
particle positions, suspended clearance (minimum .04815), planned commands,
actual release pose, no pause before release, and forward sweep velocity.
Actual top and side final renders were inspected for all 34 episodes.

## Complete first replay: footprint IoU

| Material | Direct low | Direct mid | Direct high | Sweep low | Sweep mid | Sweep high |
|---|---:|---:|---:|---:|---:|---:|
| Firm | .726 | .709 | .675 | .979 | **.983** | .898 |
| Bend-soft | .886 | .828 | .774 | .891 | .924 | **.981** |
| Stretch-soft | .722 | .696 | .739 | .958 | **.972** | .900 |
| Both-soft | .868 | .857 | .821 | .835 | .898 | **.963** |
| Mean | .800 | .772 | .752 | .916 | **.944** | .936 |

Best shared action is sweep-mid. Per-material hindsight choices are mid for firm
and stretch-soft, high for bend-soft and both-soft. Mean IoU rises from .9443 to
.9749, a .0305 absolute gain. The gains are zero, .0572, zero, and .0649 for
firm, bend-soft, stretch-soft, and both-soft respectively. These are same-replay
hindsight estimates, not repeat-tested or learned performance.

## Shape and placement, separately

Sweep outcomes look largely flat across all four materials; they remove the
obvious raised edge in bend-soft/direct-low and the wrinkles/bunching in
both-soft/direct variants. Stretch-soft/direct-high also has a raised edge.
Direct firm placements are flat but displaced. These distinctions agree with
projected area and height diagnostics rather than requiring a new weighted score.

For bend-soft, sweep-mid to sweep-high improves target coverage .9577 to .9865
and reduces outside fraction .0367 to .0055. For both-soft, coverage improves
.9433 to .9788 and outside fraction .0503 to .0161. Both alternatives look flat:
this is chiefly an alignment/overhang improvement, not recovery from a heap.
All first-replay sweep projected areas are .992–.999 of canonical area; those
ratios alone would not certify flatness, but actual side views support it here.

Sweep-mid looks plausibly usable for all four materials under the locked broad
staging rubric. Target accuracy has no task-grounded numerical acceptance cutoff,
so label practical placement acceptance borderline/unresolved, not four proven
successes or material-specific failure recovery. Sweep-high is also broadly flat
but sacrifices target alignment for firm and stretch-soft. There is no defensible
unique usable-count winner without a clearer downstream placement tolerance.

## Repeat limitation and recommendation

Firm's sweep-mid preference survives repeat 1 (IoU approximately .980 versus
.891 high). Ten available paired IoU changes range from -.0066 to +.0486;
the largest is bend-soft/direct-mid, whose repeat-1 render has an obvious raised
edge absent in repeat 0. Thus deterministic reset construction does not imply
identical numerical/rendered outcomes. These replays are not independent reset
robustness trials. The decisive bend-soft mid/high and both-soft comparisons
lack a second replay; full bidirectional selection/evaluation cannot be reported.

Call: INCONCLUSIVE for material-conditioned selection, with a much better shared
placement controller. Do not train yet or expand the grid. If continuing, the
bounded next step is diagnose the CUDA launch failure and obtain approval to
complete only the fourteen missing outcomes at the same frozen plan/physics.
Even if the ranking reversal persists, a roughly three-point mean IoU gain among
already-flat placements may be too small to justify probing for broad staging.
Do not invent tighter acceptance thresholds to manufacture a learning benefit.

## Local artifacts

`cloth_transfer/runs/campaigns/placement-grid-v1/grid-review/placement-review.html`
contains actual top/side renders and calibrated triangle-union footprint masks
for every valid episode, explicitly marked partial. `placement-metrics.json`
retains invalid rows and per-case metrics; no automatic usable labels.
The campaign index retains full episode replays and the failure ledger.
