# Remaining-trajectory diagnostic results

Both allocations completed with exit 0:0 at frozen commit
`0bdf81c1214839450158542460cb411ad886f6de`: job 8569079 (3m04s) and
8569393 (3m25s). All 64 folds passed collection checks; no cells failed.
Each job requested one GPU, 32 GiB RAM, four CPUs, and ten minutes maximum.
Total allocation elapsed time was 6m29s. Both approved jobs are consumed.
The code passed 53 tests before submission. No training or further jobs started.

## Review locally

Open `cloth_transfer/runs/campaigns/fold-trajectory-v2/index.html` for synchronized
playback, final frames, and per-repeat tables. Detailed results are in the adjacent
`comparison.json` and each repeat's `screen/summary.json`. Generated artifacts are
not committed; this report preserves the findings for teammates.

## Results

Mean quality across two repeats (higher/closer to zero is better):

| Material | Shared medium_slow | forward_arc | Mean-best path | Gain over shared | Qualifies |
| --- | ---: | ---: | --- | ---: | --- |
| firm | -0.04075 | -0.06905 | medium_slow | 0 | No |
| bend_soft | -0.05460 | -0.04683 | forward_arc | 0.00778 | No |
| stretch_soft | -0.04115 | -0.06624 | lateral_curve | 0.00004 | No |
| both_soft | -0.07426 | -0.06283 | forward_arc | 0.01144 | Yes |

The best shared path remains medium_slow. Unlike the earlier four-path pilot,
there is a reproducible winner change: forward_arc wins both repeats for
bend_soft and both_soft, but hurts firm and stretch_soft. This path shifts both
intermediate control points by +0.05 along x; endpoints and duration stay fixed.

Only both_soft clears the predeclared threshold: gain > max(0.01, twice the
larger repeat difference of the compared paths), with the same winner in both
repeats. Its threshold is 0.01; gain is 0.01144. Bend_soft's gain is consistent
but below that practical threshold. Stretch_soft is a near tie with inconsistent
repeat winners, not evidence of a useful benefit.

Selecting paths on repeat 0 and evaluating on repeat 1 yields gains of 0.00768
for bend_soft and 0.01161 for both_soft. Reversing the repeats yields 0.00787 and
0.01126 respectively. These are repeat-transfer checks on the same calibration
materials, not held-out-material evaluations.

## Score components and visual checks

Quality is negative (pair error + 1.2 * stationary-half error) / initial width.
It is not a success percentage. Mean component errors in simulation units:

| Material | Path | Pair error | Stationary error |
| --- | --- | ---: | ---: |
| firm | medium_slow | 0.011662 | 0.000257 |
| firm | forward_arc | 0.018757 | 0.001271 |
| bend_soft | medium_slow | 0.015735 | 0.000253 |
| bend_soft | forward_arc | 0.013495 | 0.000216 |
| stretch_soft | medium_slow | 0.011823 | 0.000221 |
| stretch_soft | forward_arc | 0.018112 | 0.001121 |
| both_soft | medium_slow | 0.021553 | 0.000218 |
| both_soft | forward_arc | 0.017968 | 0.000407 |

Both_soft improves paired alignment while slightly increasing stationary-half
motion; its gain is not solely a reduction in that motion penalty. Representative
settled renders inspected: both_soft medium_slow/forward_arc in both repeats,
firm medium_slow/forward_arc in repeat 0, and bend_soft forward_arc in repeat 1.
These show folded-over cloth with exposed lower-layer edges rather than obvious
collapsed heaps. Visual differences are modest, not dramatic success/failure
changes. Debug pickers are visible here; these are not encoder inputs.

## Decision

This bounded diagnostic supports a modest material-dependent trajectory-selection
opportunity in this candidate set. It does not establish that learned embeddings
are necessary, that they can identify the right path, or that the advantage will
generalize. Two repeats do not establish statistical significance; the qualifying
gain only narrowly clears the engineering threshold. A simpler bending-sensitive
selector remains an important alternative explanation/baseline.

Stop trajectory search here and review the gallery with Aaron. If approved,
proceed with a small first-pass representation/predictor experiment and compare
against the best fixed trajectory before scaling collection. Keep these inspected
calibration materials out of held-out evaluation. Do not automatically launch
training or claim binary fold success from this scalar metric.
