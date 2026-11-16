# Autonomous liquid feasibility search, 2026-11-16

Aaron authorized broader experiments and larger allocations without further resource
confirmation. This explicitly supersedes the closed v1 scientific limits for a new
search, while preserving its results and ledger. No training or feature extraction.

Coordinator ceiling: six single-GPU allocations, 60 minutes, 32 GiB/four CPUs each;
240 attempted episodes including failed reservations, at most two diagnosed retries.
Use search_campaign.py, immutable pushed commits, locks and provenance. Review
actual outputs between batches. No held-out tests; all settings remain exploratory.
Stop when the evidence answers the question or the cap is exhausted; do not continue
until a favorable result appears. Report every plan, failure and revision.

1. Fix the usable dose range: matched source states, original viscosity 2/6/10,
   common candidate angles 82/85/90 degrees, holds 0/1 s; common 1.6 s ramps
   (90-degree smooth ramp remains under the .015 rad per-step clip). 18 pours.
2. If original settings are nearly interchangeable, screen a declared wider
   viscosity range (up to 100, fixed other coefficients) under one common scene
   and motion. These remain dimensionless simulator settings, not real liquids.
   Include probes and measure whether differences are visible and useful.
3. Freeze a five-hold family resolving the target and evaluate two reproducibility
   replays on the chosen exploratory settings. Cross-replay shared versus per-setting
   selection, signed/absolute error, spill, boundary sensitivity, and elapsed time.
4. Challenge any gap with a better shared interpolated hold and a privileged
   receiver-count feedback cutoff before recommending learning. Separate calibration
   from its evaluation, and count the three-second probe cost.

Thin walls are not the first change: preserve geometry to isolate angle/time and
viscosity effects. Source/receiver interiors and all timing remain explicit.
If the range must change or a feasibility issue appears, record it before the next
batch; never describe revised exploratory data as held-out confirmation.

## Initial launch status

The first preflight on 2026-11-16 reached Oscar but SSH rejected authentication
with `Permission denied (keyboard-interactive)`. The established `oscar-login009`
route failed at the same `oscar` proxy. No allocation or submission intent was
created; the new ledger has zero reservations. Authentication requires Aaron to
restore access; no Duo response or credential handling was automated.

Local tests passed for the closed-campaign guard, six-job/240-episode ceilings,
unknown-submission reconciliation requirement, duplicate-plan rejection and
all 82/85/90-degree ramp increments staying below the pinned controller limit.

## Angle screen result and wider-range plan

Job 9190707: 82 degrees brackets 50% at zero/one-second holds for all original
settings; 85/90 degrees usually overshoot even at zero hold. All 18 endpoints
had zero final outside liquid and stable receiver counts. Actual final frames reviewed.

Next frozen screen: settings 2/10/50/100, one nonpouring probe each; 82-degree
holds 0/.1/.25/.5/1.5 s plus 83.5-degree endpoints 0/1.5 s as a predeclared
fallback if the higher-viscosity settings cannot reach target at 82. Total 32
exploratory episodes. Same geometry, other fluid coefficients, cameras and ramps.
Probe RGB remains 30 fps; pour review RGB is 10 fps with diagnostics every physics
step. Intermediate viscosities are not held-out tests; no realism labels implied.

## Frozen repeat grid

Job 9191090 completed all 32 episodes with zero final outside liquid. At 82 degrees,
settings 50/100 remain below target at 1.5 s. At 83.5 degrees all four settings
bracket 50 between zero and 1.5 s. Therefore freeze **83.5 degrees, 1.6-second
ramps, holds 0/.05/.3/.6/1.2 s**, two reproducibility replays for settings 2/10/50/100:
40 pours plus eight fixed probes. Holds resolve the rapid low-viscosity crossing
and slower high-viscosity response rather than filling the grid with saturation.
Repeat 0 reuses the broad-screen start files by hash; repeat 1 reconstructs the
same deterministic initialization. No independent random-start robustness claim.
Select on each replay and evaluate on the other; do not change this grid after
looking at its results. Existing static peak and common-window RGB cue rules stay
unchanged. Challenge any gain with an interpolated shared recipe before learning.

## Shared-recipe confirmation (chosen before execution)

Job 9191924: all 40 grid pours and eight probes completed. Both replays produce
identical doses; shared .3 s has mean absolute error 2.799 pp, per-setting holds
.05/.05/.3/.6 s yield 1.128 pp, all final outside zero. These are deterministic
reproducibility checks, not independent uncertainty estimates. Reviewed all final
RGB frames. Choose exactly one additional shared hold **.25 s**: minimization of
piecewise-linear repeat-0 grid dose curves on the simulator .01 s time lattice
predicts mean absolute error 2.522 pp. Execute on all four settings and both saved
starts (eight pours); no further interpolated shared recipes in this search.

## Privileged feedback baseline plan

If the interpolated shared recipe does not erase the gap, use the same common
83.5-degree motion and 1.6-second ramps, max hold 1.5 s, with receiver-count
cutoffs **25/30/35/40/45%** on repeat 0 only (20 calibration episodes). Check every
.01 s during tilt/hold and return from the actual current angle immediately on
crossing. Select one shared cutoff by lowest calibration mean absolute error,
using final outside as the tie-breaker within one-particle resolution, then run
that unchanged cutoff on repeat 1 for all four settings (four evaluation pours).
No probe; sensing is privileged particle counting, not a camera result. Compare
full elapsed time against the per-setting recipe plus its three-second probe.
This is one fixed feedback policy, not an exhaustive feedback-controller search.

## RGB initial-frame defect

Restored-state probes in the repeated grid have a stale, fluid-free render at
exactly t=0; all subsequent frames show the fluid. Actual particle reset and
per-step diagnostic counts are valid. Preserve full raw clips. For exploratory
cue extraction, exclude t=0 for all eight clips, including fresh-start replays;
use the same remaining upright window, surface columns, peak time and recovery
rule. The resulting cues agree across repeats. This is an explicit measurement
revision after an observation failure, not a pre-registered confirmatory test.
Any later RGB dataset must fix renderer initialization before collection.

## Frozen feedback evaluation

Job 9192394 calibrated 25/30/35/40/45% receiver cutoffs, with mean absolute errors
1.562/1.194/1.063/2.083/3.364 pp. All cutoffs reached; final outside zero and endpoints
stable. Reviewed all 20 final RGB frames. Select **35%** before evaluating repeat 1
on its four hashed saved starts. Calibration average elapsed 6.448 s, versus
9.450 s for the per-setting grid choices including the 3 s probe. This sensing
baseline already looks competitive; await evaluation before the final decision.

## Completed decision

Job 9192607 reproduced the chosen cutoff35 calibration exactly on replay1:
MAE1.063 pp, outside0, mean cycle6.4475 s. Per-setting grid oracle gives1.128 pp
with a proposed probe-inclusive cycle9.45 s; its accuracy advantage over the
confirmed shared recipe2.365 pp does not establish an advantage over feedback.
Decision: **STOP the separate probe-conditioned learning study for this task as
currently framed**. Pouring itself is feasible and exhibits material-dependent
open-loop timing, but privileged feedback undercuts the current motivation.
There was no trained RGB selector and no held-out generalization test.

All six jobs completed, 130 episodes, zero retries, 18 min58 s cumulative allocated
GPU elapsed time (six60-minute limits, not six hours consumed). Grid ran on RTX
A5000, feedback evaluation on Quadro RTX6000, other search batches on RTX3090;
selected feedback results reproduced exactly across hardware. Ledger closed.
Report and actual clips: results/search-v2/index.html. Boundaries ±1mm preserve
rankings; 3.3mm inward erosion changes them, so broader measurement uncertainty
makes the ranking inconclusive. Preserve the initial RGB-frame defect and fix
renderer initialization before any later collection. No simulator changes or
training were made, and previous negative findings remain intact.
