# Approved outward-motion refinement

Aaron approved running the entire frozen grid in one allocation: one 40-minute
single-GPU job, 32 GiB/four CPUs, 64 episodes (four calibration materials x eight
paths x two repeats). Both repeats run without intermediate tuning. No training,
automatic retry, or use of previous budgets. Unique repeat-specific episode
folders preserve both recordings.

## Initial sanity check: curl may start before laydown

The saved task-initial geometry from layfold-v1 center_high shows the entire
free edge of both bending-soft materials already at table height before the
laydown command begins. At t=3.01s, min/median/max free-edge y were:

| Material | Minimum | Median | Maximum | Fraction y <= .015 |
| --- | ---: | ---: | ---: | ---: |
| firm | .02077 | .02103 | .02142 | 0 |
| bend_soft | .00500 | .00500 | .00502 | 1 |
| stretch_soft | .01870 | .01894 | .01931 | 0 |
| both_soft | .00500 | .00500 | .00500 | 1 |

These are coordinates/proximity, not contact-force measurements. Inspected
both_soft frames at 3.01, 3.50 and 4.00s: the low/free edge is already hooked at
the hanging start and becomes a visible rolled edge during lowering. Thus
"too far down, not far enough out" is plausible but not the only explanation.
The starting configuration also differs mechanically across material settings.

## Fixed comparison plan

Two original controls retain their physics/motion exactly. A higher hanging
start is tested before adding outward-motion changes, so setup and trajectory
effects are not silently conflated. All cases retain fold duration 1.5s,
fold-over arc .08, ordinary endpoint release, and 1.5s final settling.

| Path | Hang y | Transition x/y | Lay seconds | Lay shape |
| --- | ---: | --- | ---: | --- |
| center_high | .35 | 0 / .22 | 1.5 | original straight |
| retreat_low | .35 | -.04 / .12 | 1.5 | original straight |
| clear_hang | .42 | 0 / .22 | 1.5 | straight; setup-height control |
| outward_high | .42 | -.04 / .22 | 1.5 | straight |
| farther_out | .42 | -.08 / .22 | 1.5 | straight |
| outward_mid | .42 | -.04 / .18 | 1.5 | straight |
| outward_slow | .42 | -.04 / .22 | 2.5 | straight; timing control |
| outward_first | .42 | -.04 / .22 | 1.5 | earlier outward motion, later descent |

Outward means negative x, away from the free-edge target. The outward_first
Bezier control offsets are [-.08,+.05,0] and [-.04,+.02,0]; endpoints and duration
match outward_high. This changes the geometric path, not simply playback speed.
Greater outward displacement may drag the free edge, so lower curling alone is
not enough to declare improvement. All units are simulator coordinates.

Top camera y=.9 for every new case, to contain the higher hanging setup; side
view unchanged. This changes diagnostic framing only, not physical settings.
The mesh, mass, stiffness values, solver, timestep and phase execution remain
fixed. Both phases are precomputed; no intermediate reset or feedback gates.

## Review before showing results

1. Verify commands, grasps, provenance, finite metrics and unclipped dual views.
2. Check whether the higher start actually clears the soft free edge; never
   assume it does or modify an episode based on that observation.
3. At phase boundaries inspect table proximity, last-eight-column height p95,
   free-edge positions and stationary-half displacement together with images.
   Proximity and height are diagnostics, not validated curl/contact metrics.
4. Compare final pair error, stationary displacement, corner error and footprint
   IoU. Flag conflicting metrics, sliding and heaps even if Q improves.
5. Compare both unchanged repeats; retain failures and do not tune or retry.
6. Present repeated candidate rankings and best-shared versus material-specific
   choices, including negative results. No claims of significance or learned
   performance from two repeats. Stop within the approved cap.

Use the existing task campaign runner with `--campaign layfold-v2` and batch
`layfold_refine`. The separate ledger preserves previous campaigns and budgets.
