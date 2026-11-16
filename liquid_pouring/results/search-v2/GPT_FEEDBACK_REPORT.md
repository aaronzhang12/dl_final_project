# Liquid-pouring pilot: report for research-direction feedback

We completed a no-training SoftGym liquid-pouring pilot to test whether a short, non-pouring RGB probe could help select a better first pour for an unknown liquid. **Pouring is feasible and material-dependent timing matters, but the results do not currently justify a separate probe-conditioned learning system: simple privileged level feedback matches the per-liquid oracle’s accuracy while avoiding the probe’s time cost.**

No model was trained, and no DINOv2 features were extracted. The expanded search used 130 episodes across six single-GPU allocations, totaling approximately 19 minutes of allocated GPU time.

## What we tried and why

The target was 50% of the initial source fill. We fixed the scene, fill, 1,152 equal-mass particles, cup geometry, positions, fluid color, and camera. Default fill and geometry randomization were disabled.

Initial experiments used simulator viscosity settings 2, 6, and 10. The pinned implementation assigns viscosity independently of cohesion; other coefficients remained fixed. These are simulator settings, not claims about real water, oil, or honey.

At 60°, almost nothing transferred. At 80°, delivered doses plateaued around 46–47%. Extending the hold from 2 to 8 seconds produced no additional transfer. This established that the limitation was the angle/geometry, rather than insufficient waiting.

We retained the thick cup walls and tested 82°, 85°, and 90°. Steeper angles resolved feasibility. Because the original settings behaved similarly, we broadened the exploratory viscosity range to **2, 10, 50, and 100**. At 82°, the higher settings still underfilled; **83.5° bracketed the target for all four**.

We then froze:

- Common pour angle: 83.5°.
- Smooth tilt and return ramps: 1.6 seconds each.
- Hold times: 0, 0.05, 0.30, 0.60, and 1.20 seconds.
- Settling after return: 3 seconds.
- Two reproducibility replays per setting.

Actual cup poses were logged, and no clipping or rejected motion occurred in the scored runs. Each probe and pour started from a separately restored matched state.

## Open-loop dosing results

Delivered dose, as a percentage of initial fill:

| Simulator viscosity | 0 s | 0.05 s | 0.30 s | 0.60 s | 1.20 s |
|---|---:|---:|---:|---:|---:|
| 2 | 48.78 | 50.35 | 54.43 | 56.51 | 58.25 |
| 10 | 47.83 | 48.78 | 53.56 | 55.12 | 57.03 |
| 50 | 43.40 | 45.40 | 51.04 | 53.21 | 53.30 |
| 100 | 37.50 | 39.76 | 47.83 | 51.91 | 55.12 |

Both replays produced identical doses. They therefore establish deterministic reproducibility, **not robustness to independent initial-condition variation**.

Selecting recipes on replay A and evaluating on B, then reversing:

- Best shared grid hold: **0.30 s**, mean absolute error **2.80 percentage points**.
- Per-setting holds: **0.05 / 0.05 / 0.30 / 0.60 s**, mean absolute error **1.13 pp**.

To challenge the coarse-grid advantage, we selected one additional shared hold, **0.25 s**, using interpolation before execution. Its doses were **53.91 / 52.52 / 50.35 / 47.31%**, reducing shared-recipe error to **2.37 pp**.

Thus, per-setting selection retained a modest advantage over the stronger shared recipe. These selections were **oracles using known simulator settings**, not predictions from RGB.

## Probe observations

The standardized probe was:

0.25 s upright → tilt to 15° over 0.50 s → hold 0.25 s → return over 0.50 s → recover for 1.50 s.

All eight scored probes kept every particle inside the source throughout the motion. RGB was recorded at 30 fps.

A simple RGB surface-boundary measurement found recovery within one fitted pixel after approximately **0.30 / 0.70 / >1.50 / >1.50 seconds**. Peak-still surface-to-rim angles were approximately **−5.17 / −4.54 / −3.04 / −3.02°**.

There is a plausible visible cue, but:

- Recovery estimates depend on the pixel threshold.
- The peak still already distinguishes lower from higher settings.
- We have not established that temporal modeling beats an image baseline.
- Restored-state clips have a stale, fluid-free frame at exactly time zero. We preserved it in the clips and excluded time zero consistently from cue measurement. Renderer initialization needs repair before future collection.

## Feedback challenge

We tested a no-probe baseline using privileged receiver particle counts. It followed the common pour motion and began returning upright when the receiver crossed a shared cutoff.

Because substantial liquid arrives during return, waiting until 50% would be too late. We calibrated cutoffs of **25, 30, 35, 40, and 45%** on replay A only, selected **35%**, and evaluated that unchanged cutoff on replay B.

| Approach | Mean absolute dose error | Mean complete cycle |
|---|---:|---:|
| Confirmed shared hold | 2.37 pp | 6.45 s |
| Per-setting oracle, including proposed probe | 1.13 pp | 9.45 s |
| Privileged feedback, no probe | 1.06 pp | 6.45 s |

Feedback evaluation reproduced calibration exactly. Its final doses were **51.91 / 52.00 / 49.91 / 50.26%**.

The small accuracy difference between feedback and the oracle is below one particle’s percentage-point resolution. The meaningful finding is comparable accuracy with approximately **three seconds less cycle time**.

This is particle-count feedback, **not a demonstrated camera-level controller**. Cycle times include simulated motion and settling, plus the proposed three-second probe where indicated; they do not include computational reset overhead or an unimplemented learned selector’s inference time.

## Measurement limitations

All reported endpoints had zero outside liquid under disjoint cup-interior particle-center masks. Source, receiver, and outside counts reconciled, endpoint receiver counts stabilized, and an independent audit using actual cup-wall poses agreed.

Changing boundaries by ±1 mm preserved doses and rankings. However, a **3.3 mm inward erosion excluded wall/floor-adjacent particles and changed recipe rankings**, including a side/rim-only erosion. If that broader boundary uncertainty is considered plausible, the recipe-ranking result is inconclusive.

All four settings were explored during development. There is no held-out-setting generalization result, no learned RGB selector, and no demonstration that a real system could pour immediately after the probe without resetting.

## Current decision and questions for feedback

Stop the proposed separate-probe learning study for this task as currently framed. The task exhibits material-dependent open-loop timing, but accurate level feedback substantially weakens the motivation for identifying the material beforehand.

We would like your assessment of:

1. Whether this leaves a meaningful material-representation research question, rather than merely an open-loop parameter-selection exercise.
2. Whether the next useful experiment should test camera-based level feedback, repair measurement/initialization issues, or move to another task.
3. What task properties would make prior material information useful even with a strong, practical feedback controller.
4. Whether there is a defensible reason to continue pouring without artificially restricting feedback or making the baseline weaker.

## Supporting artifacts

- [Full results, figures, and provenance](index.html)
- [Dose and outside-liquid curves](dose-curves.png)
- [Accuracy and cycle-time comparison](comparison.png)
- [Actual pouring videos and labeled diagnostic cutaways](pours/index.html)
- [Full RGB probe clips and peak stills](probes/index.html)
- [Detailed comparison metrics](comparison.csv)

The report above is self-contained if these local supporting artifacts are not supplied to GPT.
