# Joint path and duration refinement

Aaron authorized running this follow-up after discussing retaining both spatial
paths and filling in durations between 2 and 3 seconds. This is a revised
joint-selection question; the failed fixed-deadline speed-v1 criterion remains
unchanged and is not retroactively passed.

Bound: one 20-minute single-GPU allocation, 32 GiB RAM/four CPUs, 48 episodes.
Four existing calibration materials × centered/outward low × 2.2/2.5/2.8 seconds
× two repeats. No training, retries, new materials, simulator changes or expansion.
Equal phase durations fit the .01 timestep. All setup, spatial geometry, physics,
cameras, arc, grasping and settling remain fixed. No online feedback or resets
between motion phases. Whole-cloth task-start clearance must exceed .015.

Use campaign `layfold-timing-v1`, batch `suspended_timing`, through
`scripts/oscar_task_campaign.py`. Preserve earlier ledgers and outputs.

## Frozen evaluation

Choose the best shared path-duration pair and per-material pairs on repeat 0;
evaluate both on repeat 1, then reverse. Both selectors have the same candidates
and duration bounds. Compare new intermediate-only grid separately from combined
2/2.2/2.5/2.8/3-second grid. Exclude 1.2 seconds from this revised question.
Reuse 32 endpoint episodes from job 9024127, not new physical executions. Record
source hashes and verify plan/settings/runtime compatibility before interpreting
combined results; different allocations/hardware and simulator variability remain
limitations. No test data or learned-model claims.

Practical screen: combined-grid mean gain >=.03 Q in both transfer directions,
with visible improvements and supporting pair/stationary/corner/footprint metrics.
Report selected duration and repeat instability. The threshold is a pragmatic
screen, not statistical significance or a success probability. If a shared
intermediate pair closes this gap, stop. If only pooled cross-run evidence passes,
flag that dependence rather than presenting it as independent replication. A pass
is only a reason to discuss further validation, never automatic training or jobs.

Render both paths/repeats and phase transitions with explicit durations. Do not
hide invalid cases, poor folds, or tradeoffs with placement. The generic gallery's
pooled in-sample ranks are descriptive; use repeat-transfer results for decisions.

```bash
.venv/bin/python cloth_transfer/scripts/analyze_timing_screen.py --screen NEW_SCREEN
.venv/bin/python cloth_transfer/scripts/analyze_timing_screen.py --screen NEW_SCREEN \
  --endpoints cloth_transfer/runs/campaigns/layfold-speed-v1/roots/cloth-t-layfold-speed-v1-0/screen
```
