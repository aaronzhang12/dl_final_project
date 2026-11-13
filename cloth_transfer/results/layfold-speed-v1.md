# Final suspended-fold speed screen

Job 9024127 completed in 11m36s (exit 0:0), using one RTX 3090 allocation,
32 GiB RAM/four CPUs. Frozen execution commit: 146147b. All 48 episodes passed
collection/provenance checks; minimum whole-cloth task-start height was .048115,
above the .015 cutoff. No retries, training, or budget expansion occurred.

Four calibration materials × two low paths × three motion durations × two repeats.
Pickup, hold, geometry, solver, camera, arc and settling were fixed. Only the
laydown/fold motion durations changed, equally divided between phases.

## Prespecified decision: stop this fixed-deadline path screen

Mean Q gain from material-specific path selection over a shared path, choosing
on one repeat and evaluating on the other (higher is better):

| Motion duration | Repeat 0 → 1 | Repeat 1 → 0 |
| --- | ---: | ---: |
| 1.2 seconds | 0.00000 | 0.00000 |
| 2.0 seconds | -0.03602 | 0.00000 |
| 3.0 seconds (control) | +0.00484 | -0.00426 |

Neither faster duration meets the frozen >=.03 gain requirement in both directions.
At 1.2 seconds every material/repeat prefers outward low. At 2 seconds firm and
both-soft prefer centered low only in repeat 0; these choices worsen repeat 1.
Do not expand this path family or start training on the claim that this test passed.

## Render review and component metrics

Inspected all 48 final top/side renders at 5.72, 6.52 and 7.52 seconds, plus task
start and both phase boundaries for firm and bend-soft outward-low repeat 0 at
all three speeds. Fast motion produces substantial edge rolling, wrinkling and
misalignment. Outward low generally improves footprint versus centered low.
At 2 seconds, firm and stretch-soft outward-low folds are visibly flatter and
better aligned; centered-low firm varies across repeats. Both-soft remains
wrinkled at 2 seconds. At 3 seconds bend-soft outward low is visibly flatter than
centered low, while firm's path difference is small.

Mean Q for outward low only:

| Material | 1.2 s | 2.0 s | 3.0 s |
| --- | ---: | ---: | ---: |
| firm | -.27655 | -.07158 | -.23166 |
| stretch_soft | -.22157 | -.06852 | -.21816 |
| bend_soft | -.47028 | -.27300 | -.07468 |
| both_soft | -.45430 | -.30817 | -.09703 |

Firm's 2-second versus 3-second outward path improves mean pair error .02844→.01175,
stationary error .03301→.00773, corner error .02084→.00947 and footprint IoU
.83568→.91610. Stretch-soft shows the same direction on all four components.
Bend-soft's 3-second versus 2-second path improves pair error .04214→.01160,
stationary error .03171→.00862, corner error .02053→.01284 and IoU .84169→.85820.
Both-soft also improves these components at 3 seconds. Thus duration effects are
not solely better Q bought with worse target placement.

The 3-second controls broadly reproduce the previous pattern, but individual Q
values differ from layfold-v3 by up to .07783. These are not bit-identical repeats;
the largest differences concern variable soft-cloth centered paths. This run used
an RTX 3090; no controlled hardware-isolation study was performed, so differences
cannot be attributed specifically to hardware.

## Separate exploratory observation: choosing duration

Allowing selection across all six path/duration candidates gives cross-repeat
mean gains +.05927 and +.07571 relative to the shared outward-low 3-second choice.
Both selection repeats choose 2 seconds for firm/stretch-soft and 3 seconds for
bend-soft/both-soft (firm's exact spatial path changes across repeats).

This is a different question from adapting the spatial path under a fixed deadline.
It was not the prespecified passing criterion, and is not evidence of learned or
held-out performance. It does suggest that a simpler duration-selection objective
may be worth discussing using these already collected data. Do not call the
fixed-deadline screen successful, lower its threshold, or launch more jobs on this
basis without a revised objective and approval. Only four calibration materials
and two repeats are available; no neural model has demonstrated this benefit.

## Artifacts

- `runs/campaigns/layfold-speed-v1/highlights.html`: self-contained final comparisons,
  arranged by duration/material with both paths and repeats.
- `runs/campaigns/layfold-speed-v1/index.html`: all 48 interactive clips. Its generic
  pooled rankings mix durations and are not the fixed-deadline decision statistic.
- `runs/campaigns/layfold-speed-v1/analysis.json`: separate-deadline analysis.
- Raw records: `runs/campaigns/layfold-speed-v1/roots/cloth-t-layfold-speed-v1-0/screen`.

Recompute the prespecified analysis with:

```bash
.venv/bin/python cloth_transfer/scripts/analyze_speed_screen.py --screen \
  cloth_transfer/runs/campaigns/layfold-speed-v1/roots/cloth-t-layfold-speed-v1-0/screen
```
