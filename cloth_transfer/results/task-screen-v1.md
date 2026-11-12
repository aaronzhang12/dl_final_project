# Seven-task screen: teammate handoff

## Bottom line

There is now a clearer material-dependent action tradeoff, but not a universal
case for a GRU. **Hanging-cloth laydown onto a specified target** is the strongest
new task candidate. **Fold release-height selection** is the lowest-scope change
if the team wants to retain folding. Mildly disturbed folding is a third option.
Do not pick a task merely because some trajectories look terrible.

Important qualification: raised-release laydown makes the firm cloth flat too,
but shifts it away from the target. Its case for conditioning depends on needing
both flatness AND accurate placement. If the application only requires cloth to
be flat anywhere, a common raised release may suffice. This screen does not
establish that material embeddings are necessary or better than a simple rule.

## What ran

- Seven task families, four predefined candidates, four calibration materials,
  two repeat seeds: **224 grid episodes**, plus two seven-episode smoke batches.
- **238/238 runtime-valid episodes**, six completed allocations, no training.
  Runtime-valid means the script executed/released and recorded finite metrics;
  it does NOT mean a successful task or a valid intended grasp in the layered
  prototype. All 32 second-fold grid episodes carry grasp-mismatch warnings.
- First smoke commit `67eef38`: camera clipped an upper hanging picker. Corrected
  camera-only smoke and all grids use `3e58e8d`; same actions, physics and metrics.
- The four grid jobs were queued together after visual smoke validation.
- All six approved reservations are consumed; no additional jobs or retries.

| Batch | Slurm job | Episodes | Elapsed allocation time |
| --- | ---: | ---: | --- |
| Original smoke | 8955183 | 7 | 1m36s |
| Camera verification | 8955364 | 7 | 1m31s |
| First pass, families A | 8955462 | 64 | 10m32s |
| First pass, families B | 8955467 | 48 | 9m07s |
| Repeat, families A | 8955477 | 64 | 10m55s |
| Repeat, families B | 8955490 | 48 | 8m28s |

All reported COMPLETED, exit 0:0. Total allocation elapsed: **42m09s on one GPU
per job**, versus 120 GPU-minutes reserved. Each requested 32 GiB/four CPUs.
This is allocated GPU time, not measured GPU utilization or end-to-end wall time.

## How to view and share

- Full gallery: `cloth_transfer/runs/campaigns/task-screen-v1/index.html`.
- Selected contrasts: `cloth_transfer/runs/campaigns/task-screen-v1/highlights.html`.
- Shareable ZIP: `cloth_transfer/runs/task-screen-highlights.zip`; extract the
  ENTIRE ZIP and open `START_HERE.html` in a desktop browser. No installation.
- Preview contains **28 curated repeat-0 clips**, approximately 10 displayed
  frames/s; comparison tables still use the full grid and both repeats. It is
  intentionally not a random or exhaustive selection. Full renders remain at
  the recorded sampling schedule; physics is 100 steps/s in both versions.
- Choose task/material, then Play or Final frames. Task motion aligns actions;
  Full setup includes lifting/regrasping. Action parameters and stiffness appear
  on cards; full setup/metrics expand below. Click a frame for full resolution.
- For laydown, the initial flat cloth in Full setup shows the reference placement
  before lifting. Compare this location as well as the final flatness.

The complete parameter table, setup construction and metric definitions are in
`cloth_transfer/docs/TASK_SCREEN.md`. All seven are custom protocols on the pinned
ClothFold scene, not unmodified native SoftGym task benchmark results.

## Task-by-task assessment

| Task | Observed difficulty / action dependence | Assessment |
| --- | --- | --- |
| Hanging laydown | Soft bending cloth develops a rolled edge under direct laydown; raised release removes it. Firm cloth prefers direct placement because raised release shifts it. Same winners in both repeats. | Best new candidate IF accurate target placement matters. |
| Raised-release fold | Small +0.04 release helps both bending-soft materials, hurts firm/stretch-soft. +0.10 generally degrades results. | Best minimal change to folding; baseline folds still fairly good. |
| Disturbed-start fold | Firm/stretch-soft prefer low arc; both-soft prefers forward arc. Bend-soft's small score advantage conflicts with footprint ranking. | Plausible, but material and settled initial geometry are confounded. |
| Faster fold | Shared slow path wins almost everywhere; both-soft fast/slow tie reverses across repeats. | Useful throughput baseline, weak motivation for a material selector by itself. |
| Spreading | Table-level pull wins every material in both repeats. Softest cloth retains a wrinkle, but lifting is worse. | Some residual difficulty, no selection advantage in this candidate set. |
| Hanging fold | Sweep wins every material; many other motions lay cloth out inverted rather than folding it. Even sweep has large errors. | Candidate skill is inadequate, not demonstrated need for embeddings. |
| Second fold | Low arc wins every material; all 32 grid episodes grasp particles other than the intended corners. Often bunches or shifts layers. | Grasp/action-interface problem; do not use to support a material-learning claim. |

### 1. Hanging laydown: clearest tradeoff

Both motions last 2s from the same hanging setup. Direct laydown lowers to the
normal endpoint. High release stops +0.08 above that endpoint before releasing;
it is a stopped drop, not a deliberately ballistic throw. Quality here is
negative mean particle-to-flat-target distance divided by canonical cloth width.
Higher is better; it is not a success percentage.

| Material | Direct slow Q | High-release Q | Preferred | Gain over best shared slow |
| --- | ---: | ---: | --- | ---: |
| firm | -0.00291 | -0.07264 | slow | 0 |
| bend_soft | -0.05512 | -0.02474 | high_release | 0.03038 |
| stretch_soft | -0.00724 | -0.06778 | slow | 0 |
| both_soft | -0.07295 | -0.01177 | high_release | 0.06118 |

For both_soft, the mean corner error drops from approximately 0.0130 to 0.0028
simulation units; footprint IoU rises from 0.909 to 0.972. Both repeats visibly
show the rolled right edge under direct laydown and a much flatter result under
high release. For firm, high release remains flat but shifts left: mean corner
error rises from about 0.0007 to 0.0214 and IoU falls from 0.970 to 0.861.

Select candidates on repeat 0 and evaluate on repeat 1: bending-soft gains are
0.03136 and 0.06130. Reverse the repeats: 0.02941 and 0.06105. This is substantially
larger than the compared paths' observed repeat differences (about 0.00196 and
0.00030 respectively), but two seeds do not establish significance/generalization.

The scores reflect target placement as well as shape. Do not present this as
proof that the firm cloth needs a different action merely to become flat. A
single intermediate release height, absent from this four-candidate grid, might
also work well across materials. A stronger shared-path baseline is still needed.

### 2. Raised-release folding: conservative alternative

Quality retains the paired-particle plus 1.2 stationary-motion error / width.
The best shared candidate is ordinary placement. Switching to +0.04 release
improves bend_soft from -0.05460 to -0.03832 and both_soft from -0.07383 to
-0.04371, while firm degrades from -0.04082 to -0.07066. Winners agree in both
repeats. Both_soft footprint IoU improves from 0.911 to 0.960; the visual effect
is better alignment, not a dramatic transition from failure to success.

This shows that release clearance is a useful action dimension without changing
the task or forcing all policies to release high. It does not solve the concern
that an ordinary precise fold already looks acceptable. Decide whether this
increment is meaningful before choosing it as the project's main contribution.

### 3. Disturbed folding: promising with more confounds

Both_soft's forward arc improves Q by 0.02554 over the best shared low arc;
its mean corner error drops from about 0.0195 to 0.0146. However footprint IoU
does not improve (about 0.855 versus 0.852). Bend_soft's fastest candidate wins
Q by only 0.00462 over low, while low has better footprint IoU (0.907 vs 0.859).
The best shared candidate itself switches anchor/low across individual repeats.

The initial compression/wrinkle construction is fixed, but its settled shape
depends on material. An initial-image-only selector may already explain much of
the effect. This is a reason to retain that control, not to call the task invalid.

## What not to conclude

- No trained policy, representation, held-out material, or real cloth was tested.
- Oracle is a hindsight best candidate from this small grid, not a learned
  result or an upper bound over every possible trajectory/controller.
- Scores across families use different formulas; their magnitudes are not a
  cross-task leaderboard. No binary-success threshold was calibrated here.
- Seven task families were explored on the same four calibration materials.
  Selecting a task from this screen introduces selection bias; confirm any
  chosen setup on development materials while preserving the final test split.
- Second-fold differences cannot be attributed cleanly to material dynamics:
  every grid episode missed intended corner particles, and the tool does not
  grasp multiple layers. Its finite scores are diagnostic only.
- A two-way bending-sensitive rule, cheap probe statistic, or initial-image model
  could capture the main tradeoff. The GRU must outperform those controls.
- Count probe acquisition time in any efficiency claim; a faster individual
  manipulation is not automatically a faster complete probe-plus-action system.

## Recommendation for the team

Discuss **precise hanging laydown** versus **release-aware half-folding**. The
first has clearer visible shape/placement differences; the second preserves the
existing project scope and infrastructure but offers subtler practical gains.
Do not expand all seven into a multitask project. Keep these results as task
selection/calibration evidence, choose one task, then approve a small baseline
learning experiment rather than launching the full corpus immediately.

Representative frames reviewed include both repeats of both_soft laydown
slow/high_release, firm slow/high_release, hanging-fold sweep in firm/both_soft,
raised-release place/drop_low in both_soft and firm drop_high, disturbed both_soft
forward, spread table-pull in firm/both_soft, and second-fold firm anchor/both_soft
low. Setup frames were inspected for hanging and constructed disturbed states.

## Reproduce the analysis and packaging

```bash
python3 cloth_transfer/scripts/oscar_task_campaign.py report
python3 cloth_transfer/scripts/analyze_task_screen.py --directory cloth_transfer/runs/campaigns/task-screen-v1
python3 cloth_transfer/scripts/package_task_review.py --directory cloth_transfer/runs/campaigns/task-screen-v1 --output cloth_transfer/runs/task-screen-highlights.zip
```

Local ignored artifacts contain the full ledger, per-episode manifests, commands,
geometry, frames, `comparison.json` and `findings.json`. Remote originals remain
under `~/scratch/cloth-transfer/runs/task-screen-JOBID`. The ZIP includes only
the preview HTML, selected PNGs, and opening instructions, not credentials,
source snapshots, simulator binaries, or raw job logs.
