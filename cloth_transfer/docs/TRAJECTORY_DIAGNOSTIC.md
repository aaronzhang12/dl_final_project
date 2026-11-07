# Remaining-trajectory diagnostic (predeclared)

This is the last bounded calibration check before deciding whether to pursue
material-conditioned folding. It is not a search continued until a positive
result appears, and it does not use the reserved main train/validation/test data.

Use `configs/fold_trajectory_v2.json` with the existing four calibration materials
and unchanged physics, endpoints, controller, camera, scoring, and settling.
Both pickers retain the same relative path shape; asymmetry here means unequal
early/late Bézier control-point heights, not independent picker policies.

Eight predefined paths: previous medium_slow winner; early/late high arcs;
positive/negative timing bias; forward/backward control-point shifts; a lateral
S-shaped offset. All have 2s motion duration and the same endpoints. Fixed dt
remains 0.01s. The code checks the nominal path's per-step displacement before
submission; the live executor independently enforces workspace/displacement limits.
This tests a modest predefined set, not all combinations of the eight parameters.

Budget approved by Aaron: 4 materials x 8 trajectories x 2 repeats = 64 folds,
two single-GPU jobs, at most 10 minutes and 32 GiB RAM each. No automatic retries,
new parameter tuning, or training jobs. The earlier campaigns remain untouched.

## Decision rule, set before collecting results

Compute mean quality across both repeats and select the best global mean path.
A material-specific alternative qualifies for further consideration only if:

1. Its mean-best path differs from that global path and wins in both repeats.
2. Its mean quality gain over the global path exceeds 0.01 (one percent of initial
   width in the weighted error measure; not a success probability).
3. That gain also exceeds twice the larger absolute repeat-to-repeat difference
   of the two compared paths for that material.

Also select paths on repeat 0 and measure their gains on repeat 1, then reverse
the roles. Report the per-material and global comparisons, all failed cells,
alignment/stationary errors, and actual rendered folds. These criteria are an
engineering diagnostic, not a significance test. Two repeats cannot establish
robust uncertainty or generalization, and near ties must not be oversold.

If no material qualifies, stop the search and report that this setup has not
demonstrated a material-dependent selection advantage. Do not collect the large
training corpus under the original adaptation rationale without revisiting it.
If a material qualifies, inspect the renders and error components before choosing
the next step; do not automatically launch training based on the scalar score.

## Execution

From a clean committed/pushed checkout:

```bash
python3 cloth_transfer/scripts/oscar_fold_campaign.py init --campaign fold-trajectory-v2 --approved-by Aaron
python3 cloth_transfer/scripts/oscar_fold_campaign.py submit --campaign fold-trajectory-v2 --repeat 0
python3 cloth_transfer/scripts/oscar_fold_campaign.py resume --campaign fold-trajectory-v2
python3 cloth_transfer/scripts/oscar_fold_campaign.py submit --campaign fold-trajectory-v2 --repeat 1
python3 cloth_transfer/scripts/oscar_fold_campaign.py resume --campaign fold-trajectory-v2
open cloth_transfer/runs/campaigns/fold-trajectory-v2/index.html
```

Review repeat 0 for runtime/render failures before submitting repeat 1, but do
not alter paths or drop unpromising cases between repeats. Both allocations run
the same frozen Git commit and plan, with repeat seeds 0/1. Repeats quantify
simulator variation, not independent material samples.
