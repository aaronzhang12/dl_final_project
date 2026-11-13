# Final suspended-fold speed check

Aaron explicitly approved this budget with “let's run it” on 2026-11-13.
Submission and collection are tracked in the separate layfold-speed-v1 ledger.

Completed: job 9024127, 48/48 valid episodes, 11m36s. Neither faster deadline
passed the frozen criterion. Stop fixed-deadline spatial-path expansion; see
[the reviewed results](../results/layfold-speed-v1.md) for renders, repeat-transfer
comparisons and the separately labeled exploratory duration-selection observation.
No training or further allocation was launched.

Question: does a tighter, shared motion deadline make material-dependent path
selection materially better than one shared path? This is the final bounded
trajectory screen, not permission for another open-ended search.

Two spatial paths only: center_low_fixed and retreat_low_fixed from layfold-v3.
Test total laydown+fold durations **1.2,2.0,3.0 seconds**, divided equally between
the two phases. Pickup2s, hanging hold1s, .42 start height, arc.08, waypoint y=.12,
release and settling1.5s, geometry, stiffness, cameras and solver remain fixed.
Only x=0 versus-.04 differs between the two paths at each deadline.

The fastest .6s phases respect the existing per-axis .01 displacement/step limit.
A .4s laydown would exceed it; do not change/clamp the adapter to force faster
motion. Timestep remains .01. The unchanged3s cases provide same-job controls.
Whole-cloth clearance at task start must exceed .015 as in layfold-v3. No contact
feedback, intermediate resets or replanning.

Approved budget: **one20-minute single-GPU job,32GiB/four CPUs,48 episodes**:
four calibration materials x two paths x three speeds x two repeats. No retries,
training or automatic allocation expansion. Stop if the cap is insufficient.
Runner: `oscar_task_campaign.py --campaign layfold-speed-v1`, batch
`suspended_speed`.

## Decision rule frozen before results

Evaluate each deadline separately. Never compare a fast universal controller
with a slow material-specific controller. Include the same fixed settling period
for both paths; this is a deadline on manipulation, not on full wall-clock cycle.

1. Report mean Q, pair/stationary/corner errors and footprint for each cell, plus
   actual-time top/side clips. Keep poor folds and invalid trials visible.
2. At each duration, choose the best shared path and each material's best path
   using repeat0; score both choices on repeat1. Reverse the roles. No test data.
3. Require **mean material-specific gain >=.03 Q in BOTH directions** at at least
   one faster deadline (1.2s or2s), plus a visible alignment/wrinkle improvement
   rather than a switch between unusable heaps. The .03 cutoff is a pragmatic
   calibration decision, not a validated success threshold or statistical test;
   it is fixed before this run and will not be lowered to pass the result.
4. Verify the advantage is not solely a better score with worse target placement.
   Inspect the relevant renders and component metrics before declaring a pass.
5. Compare the3s control to previous results; record repeat instability and
   hardware drift. Even a passing screen on four materials is only pilot evidence.

If no faster deadline passes, stop expanding this suspended-fold path family and
discuss a revised project objective/task. Faster motion merely making all paths
bad is a failure of this screen, not evidence that a GRU is needed. A passing
screen does not authorize a larger dataset or neural training automatically.

After collection, run `scripts/analyze_speed_screen.py --screen SCREEN_DIRECTORY`
to compute the separate-deadline repeat-transfer comparisons. The generic task
gallery also displays pooled trajectory rankings; do not use those pooled rankings
for this stopping decision because they mix deadlines. The analysis explicitly
requires a complete valid grid and flags only numerical eligibility, leaving the
render/component review mandatory.
