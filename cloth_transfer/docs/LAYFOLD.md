# Continuous laydown-then-fold feasibility pilot

One approved allocation: GPU x1, 20 minutes, 32 GiB, four CPUs, 24 episodes.
Four existing calibration materials x six predefined paths, one repeat only.
This is skill feasibility, not training or a held-out/generalization experiment.
Earlier task-screen budgets and ledgers remain unchanged.

## Motion

1. From the flat reference, grasp the left edge and lift it to y=.35 above the
   right edge over 2s. Hold for 1s to establish the common hanging start.
2. Precompute the complete two-phase command sequence before moving: lower and
   move left to a transition waypoint, then reverse horizontal direction along
   a fold-over arc toward the right-edge canonical endpoints.
3. Release only at the final endpoint, retract, and settle 1.5s.

There is no reset, regrasp, scene replacement, or contact-success requirement
between laydown and fold-over. Position is continuous; quintic timing makes speed
smoothly reach zero at the join, but there is no dwell. Commands depend on fixed
waypoints and initial known picker/corner geometry, never intermediate cloth
geometry. Measured table proximity is logged for interpretation only and cannot
trigger, delay, or modify any phase. Partial table support is a hypothesis, not
an enforced starting condition for the fold.

| Variant | Transition x | Transition y | Laydown / fold seconds | Fold control-point height offset |
| --- | ---: | ---: | --- | ---: |
| center_mid | 0 | .16 | 1.5 / 1.5 | .08 |
| center_low | 0 | .10 | 1.5 / 1.5 | .08 |
| center_high | 0 | .22 | 1.5 / 1.5 | .08 |
| retreat_low | -.04 | .12 | 1.5 / 1.5 | .08 |
| tall_fold | 0 | .16 | 1.5 / 1.5 | .18 |
| faster | 0 | .16 | .8 / .8 | .08 |

Coordinates are simulator units, not calibrated real-fabric measurements.
Canonical width is approximately .29375. Both pickers share x/y motion and keep
their respective z positions. Ordinary endpoint placement, no raised release.
The 48x32 geometry, material stiffnesses, mass, shear, solver and dt remain fixed.

## Visual and numeric review

Each recorded frame combines synchronized top and side renders of the SAME
physics state with a labeled phase/time and a separate commanded x/y path
schematic. The schematic is not projected onto the photograph or measured cloth.
Gray denotes the intended supported/folded x interval. Camera switching performs
no extra physics steps. Diagnostic renders are not material-encoder inputs.

At each phase boundary record the stationary/moving half's fraction of particles
at y <= .015 and the free-edge positions. This approximates table proximity,
not actual contact force or frictional anchoring. Check whether the free half
slides, whether overlap forms, and whether the final shape is a recognizable
half-fold rather than a flat sheet or heap.

Scoring remains paired-particle error plus 1.2 stationary displacement divided
by canonical width; additionally inspect corner error, target footprint IoU,
height spread, final velocity and the actual frames. No success threshold yet.
One repeat is insufficient to interpret small ranking differences. First assess
whether this action family can execute the intended skill, then decide whether
a repeated material-dependence study is warranted. No automatic follow-up jobs.

## Run

After committing/pushing:

```bash
python3 cloth_transfer/scripts/oscar_task_campaign.py init --campaign layfold-v1 --approved-by Aaron
python3 cloth_transfer/scripts/oscar_task_campaign.py submit --campaign layfold-v1 --batch layfold
python3 cloth_transfer/scripts/oscar_task_campaign.py resume --campaign layfold-v1
open cloth_transfer/runs/campaigns/layfold-v1/index.html
```
