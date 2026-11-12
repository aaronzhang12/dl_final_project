# Exploratory task screen (not training data)

Aaron requested a broader comparison of harder cloth tasks on 2026-11-12.
This is separate from all earlier campaigns and does not amend the main learning
claim. No held-out materials, trained models, simulator edits, or new physics.

## Approved bounded execution

Aaron approved: at most six single-GPU jobs, twenty minutes each,
32 GiB RAM, four CPUs, and 300 episodes including failures. The predefined screen
uses five jobs and 231 episodes: seven firm-material smoke episodes, then 112
material/action combinations twice, split into four batches. A smaller three-job
budget covers smoke plus one complete screen, without repeats. No automatic
retries, budget expansion, or training. The sixth reservation is not automatically
usable: any repair needs explicit review and a provenance-preserving runner change.

Commit/push first, then `scripts/oscar_task_campaign.py init --approved-by Aaron`.
Submit smoke, run `resume`, visually inspect, and `review --evidence 'actual findings'`.
Aaron approved queueing independent batches together after necessary validation:
submit screen_a, screen_b, repeat_a, repeat_b without waiting between them, then
`resume` to monitor and collect all four. Only known jobs from this campaign may
coexist; unrelated cloth jobs still block submission. No live simulation files
are shared writable between allocations.
The runner freezes the commit, checks clean local/remote trees, uses detached
worktrees and submission intent locks, and never replaces earlier ledgers.

## Shared conditions

- Four calibration materials: firm (.8, 1, .9), bend_soft (.8, .03, .9),
  stretch_soft (.2, 1, .9), both_soft (.2, .03, .9): stretch/bend/shear.
- Same 48 x 32 mesh, mass .5, pinned simulator/image, fixed .01s physics steps.
- First smoke used camera [0, .65, .65]; inspection found a clipped upper picker
  while hanging. Camera-only correction [0, .8, .65] is recorded in the ledger
  and verified with a second smoke, consuming the sixth allocation (238 episodes
  total). Grid/repeats share the corrected camera. 480-square images every .05s.
- Each family has four shared trajectories. Two repeat seeds; not independent
  real fabrics or a robust uncertainty estimate.
- Main motion finishes at zero nominal velocity. Raised release means a stopped
  drop, NOT release with a deliberately imparted ballistic velocity.
- Motion is followed by release and 1.5s settling, with quality/speed traces.
  These traces do not yet define a calibrated acceptable-settling time.

All seven families are custom scripts on the pinned ClothFold scene, not claims
that the native ClothDrop/Flatten environments were evaluated unchanged.

| Family | Initial setup | Four action variants | Motivation / risk |
| --- | --- | --- | --- |
| speed_fold | Canonical flat cloth | 2s/.18 arc; 1s/.18; .7s/.18; .7s/.08 | Throughput; universal fast path may suffice |
| raised_release | Canonical flat cloth | place; release +.04; +.10; +.10 with +.05 x controls | Placement tolerance; less compelling standalone application |
| hanging_laydown | Lift held edge 2s to y=.35 over opposite edge, hold 1s | 2s direct; .8s direct; .12 arc/-.08 x sweep; release +.08 | Lay towel on table; slow universal solution possible |
| hanging_fold | Lift held edge vertically 2s to y=.35, hold 1s | 2s direct; .8s direct; .12 arc/+.08 x sweep; release +.08 | Fold without spreading; could produce heaps |
| disturbed_fold | Compress x to .85, add .035 sinusoidal wrinkle, settle 1s | anchor; +.05 x controls; .08 arc; .8s | Roughly spread towel; start geometry confounds material |
| spread | Compress x to .55, add .06 sinusoidal wrinkle, settle 1s | table pull; .12 arc; .8s/.12 arc; .24 arc | Prepare cloth for processing; only two known mid-edge grasps |
| second_fold | Execute fixed half-fold, release/settle, regrasp orthogonal edge | .18/.08/.26 arcs, .8s/.18 | Quarter folding; point pickers do NOT grasp multiple layers |

Arc values are Bezier control-point offsets, not maximum achieved cloth heights.
Coordinates are simulator units; do not label them as calibrated real-fabric
measurements. Height, setup, duration and full command settings appear in manifests.
Initial compressed meshes are constructed then physically settled, not collected
from a real crumpling process. Their settled geometry can depend on material.
Second-fold setup includes first-fold errors and idealized known grasp locations;
nearest-particle mismatches are recorded rather than called successful multilayer
grasps. Runtime-valid does not imply a usable task or a successful manipulation.

## Evaluation and decision

Preserve failures. Compare candidates only within a family and shared initial
construction; never average quality across different tasks. Folding families use
the previous paired-particle plus 1.2 stationary-displacement error divided by
canonical width. Stationary reference remains canonical even for disturbed starts.
Laydown/spreading and quarter folding instead use negative mean particle distance
to the canonical flat/quarter-fold target, divided by width.

All families additionally record corner-to-target error, whole-target error,
target footprint IoU/coverage (fixed-grid particle splats), height spread, final
RMS speed and post-release metric traces. Footprints are approximate diagnostics,
not image segmentation or a calibrated wrinkle metric. Corner-only scores and
paired distance alone can reward bad folds/heaps; inspect the other metrics and
renders. No binary-success threshold is declared by this exploratory screen.

Compute the best shared candidate and per-material hindsight oracle per task.
Smoke renders are only runtime checks and must not be counted as extra repeats.
Look for practical visual differences, reproducible winner changes and component
metric agreement. A task with uniformly terrible results may have a bad action
family; a task with different scores but one universal winner may not need a
material embedding. A complex task dominated by grasp/state estimation can be a
poor match even when it is genuinely difficult. Repeats assess reproducibility,
not held-out generalization. Recommend a task only after inspecting actual output.
