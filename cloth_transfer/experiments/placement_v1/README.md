# Placement v1: stage a rectangular cloth on a marked work area

This series is separate from folding/timing experiments. Reuse the pinned simulator,
material settings, fixed RGB probes and campaign machinery, but preserve all older
results and stopping decisions. No neural training or full-state prediction.

First deliverable completed: [historical audit](AUDIT.md), based ONLY on original
`hanging_laydown` episodes, not laydown-then-fold. New projected-triangle union
metrics replace particle splats for this audit; original labels remain untouched.

Files:
- `audit.py`: offline source/start/release audit, footprint rescoring and review matrix.
- `footprint.py`, `test_footprint.py`: shared-grid triangle-union implementation and checks.
- `pilot_manifest.draft.json`: non-executable proposed smoke/main design. NOT approval
  to submit, not a frozen scored-run manifest. Resolve listed blockers before execution.
- `AUDIT.md`: findings, visual review, limitations and recommendation.

Run locally from repository root:

```bash
.venv/bin/python -m unittest discover -s cloth_transfer/experiments/placement_v1 -p 'test_*.py'
.venv/bin/python cloth_transfer/experiments/placement_v1/audit.py
```

Artifacts: `cloth_transfer/runs/placement-v1-audit/index.html` (self-contained matrix)
and `audit.json` (32 episode records, source paths/hashes, setup comparisons,
command metadata and both raster resolutions). Actual oblique final renders are
shown alongside geometry-derived top masks/side wireframes, explicitly labeled.
No new top/side simulator renders exist for these historical episodes.

A next run requires its own bounded campaign approval/ledger and smoke review.
Do not reuse any older campaign's unused reservation, bypass runners, or submit
this draft directly. First test common-start clearance, actual release motion,
and geometry/render agreement. Do not call the old seed repeats independent trials.
