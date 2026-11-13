# Continuous laydown-then-fold: first feasibility run

Job **8964079**, execution commit **e7c8c6e**, completed 24/24 runtime-valid
episodes in **7m11s**, exit 0:0. One GPU, 32 GiB/four CPUs requested, twenty-minute
cap. All 82 local tests passed before submission. The one authorized allocation
is consumed: no repeat, automatic retry, training or additional jobs started.

## What changed

The held edge starts hanging over the canonical free-edge target. One precomputed
trajectory lowers/moves left to a waypoint, then reverses direction and folds
over toward the right. There is no intermediate reset, regrasp, contact gate,
flatness requirement, or cloth-feedback replanning. See `docs/LAYFOLD.md` for
the six exact paths. Both phases and the unchanged 1.5s settling are recorded.

Every image combines synchronized top/side views plus a separate commanded-path
schematic. The schematic is not measured cloth or an image overlay. Frame labels
show setup, laydown, fold-over, release and settling. Gray is the intended folded
x interval; the dot follows the current picker, including post-release retraction.

## First findings

This family now produces recognizable half-folds for the bending-firm materials,
rather than mostly spreading the cloth out. Bending-soft cloth remains visibly
wrinkled/rolled under several trajectories. It is not uniformly solved, and the
preferred waypoint differs across materials in this one run.

| Material | Best sampled path | Q | Best shared center_high Q | Hindsight gain |
| --- | --- | ---: | ---: | ---: |
| firm | retreat_low | -0.05244 | -0.12684 | 0.07440 |
| bend_soft | center_high | -0.14978 | -0.14978 | 0 |
| stretch_soft | center_mid | -0.05953 | -0.10862 | 0.04910 |
| both_soft | center_high | -0.16222 | -0.16222 | 0 |

Quality retains the paired-particle plus 1.2 stationary-displacement error divided
by canonical width. Higher/closer to zero is better, not success probability.
The best shared candidate is center_high; mean hindsight gain is 0.03087. This
is descriptive selection on the same data, not learned or held-out performance.
Do not interpret small differences among firm/center-low/retreat paths without
repeats; stretch_soft's leading candidates are particularly close.

### What partial support actually looked like

At the end of center_mid's laydown, all stationary-half particles for firm were
within y <= .015 of the table reference. The side view shows an L-like state:
one portion rests on the table and the held portion remains upright. For both_soft,
only about 60% met that proximity criterion and the free side remained curled.
This difference was observed AFTER the command sequence was fixed; it did not
trigger any control decisions. The metric is table proximity, not contact force.

For both_soft, center_low leaves a rolled/overlapping region visible in both
views. Center_high reduces pair error from 0.05433 to 0.02321 and stationary
displacement from 0.04774 to 0.02037 simulation units. Corner error improves
from 0.03731 to 0.01171. However footprint IoU goes DOWN from 0.793 to 0.738,
and its best final state is still wrinkled. Different metrics do not agree
completely; no binary success threshold or fully successful soft-cloth skill
has been established.

Inspected frames: firm retreat_low and center_high finals; firm center_mid
laydown boundary; both_soft center_low/center_high finals and laydown boundaries.
The two camera views are fully rendered from the same state, without extra
physics stepping between them. Intended initial corner grasps passed all checks;
this does not have the previous second-fold prototype's regrasp mismatch.

## Interpretation

This is a more structurally appropriate hanging-fold skill and a promising
feasibility result, not yet a reason to launch the full learning corpus. A
different common waypoint may still work well for all materials. The next
decision, after human visual review, is whether to repeat and refine this small
family, especially the soft-cloth failures, while preserving a strong shared-path
baseline. Do not infer that a GRU is necessary from a coarse single-seed grid.

## Artifacts

- Full gallery: `cloth_transfer/runs/campaigns/layfold-v1/index.html`.
- Curated preview: `cloth_transfer/runs/campaigns/layfold-v1/highlights.html`.
- Small shareable ZIP: `cloth_transfer/runs/layfold-v1-highlights.zip` (six selected
  clips at approximately 10 displayed frames/s; tables retain all 24 cases).
- Full visual ZIP: `cloth_transfer/runs/layfold-v1-visuals.zip` (all 24 clips).
- Extract the entire preview ZIP, then open `START_HERE.html` in a desktop browser.
  For the full ZIP open `index.html`. No server/login/install needed.
- Numeric output: campaign `comparison.json`, and each episode's manifest,
  planned/executed commands, phase-boundary diagnostics and geometry.
- Remote originals: `~/scratch/cloth-transfer/runs/task-screen-8964079`.

Use the material filter for side-by-side candidate comparisons; choose Full
setup to see the hanging initialization or Task motion to begin at laydown.
Click a frame to inspect the original 960x660 composite at full resolution.
