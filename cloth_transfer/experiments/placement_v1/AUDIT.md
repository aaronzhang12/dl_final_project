# Historical hanging-laydown audit

## Decision

**Inconclusive for the proposed fully suspended task; sufficient evidence to prepare
one corrected-start smoke/pilot design. No training or new jobs submitted.**

Useful placements and distinct failure modes are visibly achievable: direct
placement is flat and accurately placed for firm/stretch-soft; raised release
removes the rolled edge for both-soft while preserving most target coverage.
However both bending-soft materials already touch the table at the historical
start. The old data is design evidence, not a matched fully suspended comparison.
The average action-selection gap is modest. An intermediate release may erase it;
the proposed small grid must include that strong shared baseline and stop if it does.

## Sources and completeness

32 grid episodes: four materials × slow/fast/sweep/high_release × repeat0/1, jobs
8955462 and 8955477; snapshot 3e58e8dfdaee1d71093427e51b1c7c73bcc91ab1. Smoke episodes
excluded. The old `hanging_fold`, `raised_release` folding and `laydown_fold` families
are excluded because their target geometry/task differs.

Recovered: material coefficients, repeat/configured seed, canonical/initial/task-start/
final particle arrays, mesh dimensions, known corner grasp checks, target commands
at every step, pickup/hold, release command and time, 1.5s settling, final oblique
renders, source/binary/container identities. Full source paths and hashes in audit.json.
There are no measured per-step picker positions/velocities in these manifests.
The stored commands must not be described as independently measured actuator motion.
Actual release pose/velocity will need new telemetry in a new pilot.

## Start and command audit

- All start from the same canonical rectangle; exact canonical/initial arrays agree.
- Two intended corners [0,1488] were correctly acquired in every episode.
- Lift2s to commanded picker height .35 above opposite edge; hold1s. Within each
  material/repeat, setup target commands and environment settings match across actions.
- Task-start particle states are not exactly equal across separately executed actions:
  maximum absolute coordinate difference across the four-candidate comparisons .002903.
  No saved suspended state was reused across actions. Initial command equivalence
  therefore does not establish identical realized starts.
- Firm minimum task-start particle height ~.0207–.0208; stretch-soft ~.0187. Both
  exceed the diagnostic .015 clearance cutoff, with little margin.
- Bend-soft minimum y=.005, ~4.17% of particles at/below .015. Both-soft minimum
  y=.005, ~10% at/below .015. They are already on/near the table before laydown.
  This threshold is a geometric proximity check, not a force/contact sensor.
- Repeat seeds0/1 were recorded, but canonical initialization is fixed and no
  independent initial-state randomization was defined. These are reproducibility
  replays, not independent evidence of robustness to starting-state variation.

Slow versus high_release: both motion2s; identical release x/z (-.146875,
±.096875), same fixed canonical target and final evaluation time6.52s. Release
at5.02s; settling1.5s. Commanded picker release y is .025 for slow and .105 for
high_release (offsets 0 and .08 above the same baseline). This is not the cloth's
surface height. No gripper orientation degree of freedom exists for sphere pickers.

Both old actions use smooth endpoint-stopping motion, not a forward-moving release.
The old sweep has .12 vertical and -.08 horizontal Bezier control offsets, same
low endpoint and2s duration. It too stops at its endpoint; it is not the proposed
backstroke/forward-pass primitive. Across the old candidates, the maximum final
finite-difference command velocity is only .000623 simulator units/s (the fast
candidate); this is nominal command velocity, not measured release velocity.
Fast direct lasts .8s and evaluates after the same1.5s settling, but at an earlier
absolute time5.32s. It is included as a historical baseline, not a matched2s trial.

No intermediate release exists in this compatible task family. The .04/.10 release
levels in the seven-task screen belong to a different folding task and cannot be
substituted here.

## Rescoring definition and numerical check

Fixed target: canonical flat rectangle x=[-.146875,.146875],
z=[-.096875,.096875], same for every material/action/repeat. Mesh connectivity
reconstructed from pinned PyFlex CreateSpringGrid: two triangles per grid cell
with the a→c diagonal. Winding flips do not change projected union.

Project all final triangles onto x/z and mark cell centers contained in ANY
triangle, counting overlaps only once. Target uses the same cell-center grid and
origin. No particle splats, dilation, inferred masks from Q, or layer area double
count. Coverage=intersection/target; outside=(cloth-intersection)/cloth;
IoU=intersection/union. The shared canvas contains every final mesh and target.

Computed at width/256 and width/512. Maximum per-episode IoU difference .005908;
all material/repeat winners unchanged. Small bend-soft gains should still be
interpreted cautiously at this discretization scale. Unit checks cover identity,
half-width translation, reduced footprint and overlapping layers counted once.

## Material-by-action matrix

Means over two reproducibility replays; values are coverage / outside / IoU.
All four historical actions are included so the shared baseline is not restricted
to the two initially promising actions.

| Material | Direct slow | Raised release | Fast direct | Old stopped sweep |
| --- | --- | --- | --- | --- |
| firm | .9967 / .0036 / **.9931** | .9222 / .0761 / .8571 | .9744 / .0113 / .9636 | .5053 / .1820 / .4542 |
| stretch_soft | .9913 / .0084 / **.9831** | .9258 / .0723 / .8634 | .9627 / .0018 / .9611 | .5176 / .1453 / .4757 |
| bend_soft | .9351 / .0019 / .9334 | .9682 / .0278 / **.9421** | .8850 / .0014 / .8839 | .6074 / .2236 / .5169 |
| both_soft | .9017 / .0017 / .9004 | .9802 / .0154 / **.9655** | .9042 / .0001 / .9041 | .7337 / .0864 / .6861 |

The review HTML includes each repeat separately, a final actual frame in every
cell, target/cloth overlap projection and side wireframe. Legacy cameras are
oblique only; reconstructed geometry diagrams are not true top/side renders.

## Visual interpretation and usability

Inspected all32 final renders in a montage and enlarged direct/raised comparisons
for firm, bend-soft and both-soft repeat0, together with projected footprints and
side geometry. Firm direct is flat on target; high release is similarly flat but
shifted outside it. Both-soft direct has a visible rolled edge; raised release is
much flatter. Bend-soft shows the same curl-versus-shift tradeoff, with a smaller
IoU improvement. Fast and old swept actions do not offer a universally better
placement; the stopped sweep leaves severely reduced target coverage.

Each material has at least one visually plausible usable placement among the
historical actions: direct for firm/stretch-soft, raised for bending-soft. These
are qualitative review judgments, not validated binary labels. Direct bend-soft
still has >93% coverage; if a narrow edge curl does not affect the next operation,
it may be similarly usable despite losing IoU. Raised firm is flat; if 7–8% spill
is tolerable, it too may be usable. The application has not specified those tolerances.

Proposed qualitative rubric to lock before new results: a largely flat continuous
surface staged on the marked area, without an obvious doubled/rolled edge or
bunched region that would require manual spreading before the next operation;
minor edge irregularities allowed. Show marked target, coverage and overhang in
review. No numeric acceptance cutoff is justified yet. Borderline placement or
curl judgments must remain borderline, not be relabeled after seeing action winners.
For a future usable-count baseline, review material/action-blinded outcomes with
this rubric before comparing scores; report ties/uncertainty. Do not currently
claim a validated maximum-usable-count shared controller from these provisional
judgments. A shared action could already be adequate for a permissive use case.

## Descriptive repeat transfer

Choose on repeat0, score on1: shared=direct slow; selected=direct for firm/stretch,
raised for bend/both-soft. Mean IoU .951713→.970805, gain .019092.
Reverse: .953333→.971115, gain .017783. Including fast/sweep does not change choices.

Per-material gains: firm0, stretch-soft0, bend-soft .01061/.00679, both-soft
.06576/.06435. Most aggregate benefit comes from the softest material; this is
not a broad guaranteed adaptation gain. The same choices win at both raster
resolutions, but repeats share deterministic construction and slightly different
realized starting states. Because some cloth starts on the table, treat these
as descriptive design evidence, not matched evidence for the new suspended task.

## Next-step boundary

Prepare a common-.42-start pilot draft, with per-repeat saved full simulator state
reused across all candidates and all-particle clearance checked before task motion.
Previous folds suggest .42 may suffice, but clearance must be verified in the
placement scene. Use historical command-height endpoints .025/.105 and midpoint
.065. A true forward-release sweep must be smoke-tested; the old stopped sweep
cannot stand in for it. New measured picker telemetry and actual top/side renders
are required. No held-out materials or training in the feasibility pilot.

The draft main grid is48 placements, plus a proposed8-episode smoke. These are
planning counts, not an approved allocation budget. Historical direct/raised
anchors may coincide with direct-low/high when replayed from the common start;
verify exact command equivalence before deciding if additional anchors are needed.
If distinct, count them explicitly before seeking a final budget. Do not silently
increase the grid or consume an old reservation.
