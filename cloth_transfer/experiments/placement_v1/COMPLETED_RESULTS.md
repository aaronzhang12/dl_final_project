# Completed placement grid

The 34 valid outcomes from failed job 9106967 plus fourteen audited outcomes from
recovery job 9109375 complete the original 48-cell grid. Neither source run is
overwritten. The original allocation remains failed in the ledger; the recovery
is collected and visually reviewed. Scientific episode code, trajectories and
physics are unchanged. The saved bend-soft repeat-1 state was reused by hash.
See COMPLETION.md for CUDA diagnostics and allocation accounting.

## Repeat-tested numerical opportunity

| Material | Best action, both replays | IoU replay 0 | IoU replay 1 | Shared-mid IoU replay 0 / 1 |
|---|---|---:|---:|---|
| Firm | sweep-mid | .9831 | .9803 | .9831 / .9803 |
| Stretch-soft | sweep-mid | .9719 | .9704 | .9719 / .9704 |
| Bend-soft | sweep-high | .9811 | .9890 | .9239 / .9204 |
| Both-soft | sweep-high | .9633 | .9647 | .8984 / .8974 |

Selecting on replay 0 and evaluating on replay 1: shared sweep-mid .94213;
material-specific .97610; gain .03397. Reverse direction: shared sweep-mid .94433;
material-specific .97485; gain .03052. Both selection directions choose the same
shared action and the same material-specific actions. This is a repeat-tested
reference, not learned generalization or a global optimum. Four calibration
materials and deterministic reset construction do not establish robustness.
The recovery used another node; cross-job runtime variation remains a limitation.

## Render review and practical interpretation

Actual top/side final renders of all fourteen recovered episodes were inspected,
completing review of all 48. All sweep variants look largely flat. In both-soft,
the direct motions retain conspicuous wrinkles/raised regions; sweep removes them.
Stretch-soft direct-high has a lifted edge; bend-soft direct-low also curls up.
Thus moving release is a useful improvement over the historical direct family.

The adaptive height benefit is chiefly target alignment. For bend-soft in replay 1,
high versus mid increases coverage .9555 to .9906 and reduces outside fraction
.0383 to .0017. For both-soft it increases coverage .9429 to .9794 and reduces
outside fraction .0511 to .0153. Neither middle-height outcome is a compact heap
or a clearly failed spreading attempt. Increasing height universally sacrifices
firm/stretch-soft alignment, so the ranking reversal is real within this grid.

Under the locked broad staging rubric, shared sweep-mid looks plausibly usable
across all four settings. There is no defensible numerical cutoff establishing
that its small overhang makes it unusable. Therefore there is no demonstrated
increase in usable-placement count from material selection; a unique usable-count
winner cannot be established without an application-grounded tolerance.
Do not retroactively tighten that tolerance to manufacture failed placements.

Recommendation: STOP — shared action appears good enough for broad staging.
The modest, repeatable alignment benefit is real, but insufficient evidence of a
necessary material-aware decision for the current application. Do not train or
widen this grid. Retain this as a useful negative feasibility result. A genuine
precision-placement application could change the interpretation, but would need
an independently justified tolerance and probe-cost analysis before more work.

## Artifacts

`runs/campaigns/placement-grid-v1/completed-review/placement-review.html`: all 48
actual final top/side views and triangle-union target masks, with coverage,
outside fraction, IoU and shape diagnostics separated.
`placement-metrics.json`: all values, source job per row, both cross-replay tests.
`combined-screen/provenance.json`: original failure and recovery lineage.
`merge_completion.py` constructs this analysis-only view without altering sources.
