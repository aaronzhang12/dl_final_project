# Executed-return afterflow audit

## Finding and decision

**Recent receiver flow explains much, but not all, of the observed liquid-dependent afterflow. There is a modest residual signal; it is not a clean pass under the full boundary-sensitivity requirement.** Keep the separate tilt-probe study closed. The logs offer a qualified lead for feedback-active, in-pour afterflow prediction, not evidence to launch training or another pour grid.

In particular, it would be inaccurate to conclude that recent flow completely explains the liquids. One pair with similar receiver levels and measured flow over 0.05, 0.10, and 0.20 seconds differs by **1.39 percentage points (16 particles)** in afterflow. This difference survives ±1 mm bounds and the 3.3 mm side/rim erosion. Under the full 3.3 mm inward erosion, afterflow remains different, but the pre-return flow measurements become badly distorted and the conditional comparison is no longer established.

No new simulations, GPU allocations, neural training, probe repairs, or camera-estimator work were performed. All outcomes below come from returns that actually executed.

## Data and measurement

- Audited **136 completed pours/feedback episodes** from all locally collected pour logs, including earlier angle and duration screens. One collision-failed pour had no valid completed return and was excluded explicitly.
- Collapsed identical complete recorded count/pose traces within the same liquid and protocol for descriptive analysis: **99 distinct observable traces**. Replay duplicates are retained in the episode export, but are not additional independent evidence.
- Primary comparisons use **48 distinct returns at 83.5°**, with the same 1.6-second return ramp. All 48 have the same actual 160-step return pose sequence. Other angles are exported but not pooled into this comparison.
- The balanced feedback subset has **20 distinct returns**: four settings × five executed cutoffs (25/30/35/40/45%). The additional repeat at cutoff 35% duplicates its earlier observed trajectory and is not counted twice.
- `t0` is the logged state immediately before the first return step. The first sampled state after a return command is at `t0 + 0.01 s`; using that later state would miss some afterflow. Afterflow is `final settled receiver percentage − receiver percentage at t0`.
- Receiver counts and recorded particle geometry are available every 0.01 s. Recent flow is the backward difference in receiver percentage over **0.05, 0.10, and 0.20 s**, ending at `t0`, in percentage points per second. This is measured from the logs, not inferred from cup commands. No future samples enter a predictor.
- Particle crossings were also counted. At nominal boundaries, incoming crossings equal net receiver flow in the balanced feedback subset: no particles exit that receiver mask during these windows. Under heavily eroded masks, this equality fails because particles cross the artificial internal boundaries.
- Recomputed nominal afterflow matches the previously logged afterflow for **all 136 completed returns**. Changed masks are applied to the pre-return history **and** the final state, not only to the endpoint.

All percentages use initial source fill as denominator. One particle is 0.0868 percentage points. These are simulator particle-center measures, not validated real liquid volumes.

## Some apparent residuals are short-window confounding

Both of these are actual returns at the executed 25% feedback cutoff:

| Setting | Receiver at return (%) | Last 0.05 s flow (pp/s) | Last 0.10 s flow (pp/s) | Last 0.20 s flow (pp/s) | Afterflow (pp) |
|---|---:|---:|---:|---:|---:|
| 10 | 25.09 | 92.01 | 94.62 | 125.00 | 24.65 |
| 50 | 25.95 | 90.28 | 94.62 | 94.62 | 21.87 |

Their 2.78 pp afterflow difference initially looks unexplained by flow: their 0.10-second rates are identical. But the 0.20-second history differs substantially. A recent-flow history is a stronger explanation than assuming the whole difference requires material identity.

## A smaller residual survives comparable recent-flow measurements

These are actual returns at the executed 45% cutoff, with the identical return motion:

| Setting | Receiver at return (%) | Last 0.05 s flow (pp/s) | Last 0.10 s flow (pp/s) | Last 0.20 s flow (pp/s) | Afterflow (pp) |
|---|---:|---:|---:|---:|---:|
| 2 | 45.57 | 50.35 | 57.29 | 65.54 | 9.11 |
| 50 | 45.31 | 52.08 | 51.22 | 65.54 | 7.73 |

The receiver difference is 0.26 pp; the 0.20-second rates are identical, and the shorter-window rates are similar. Afterflow differs by **1.39 pp**. This exceeds particle resolution and deterministic replay variation. It does not establish robustness to different initial conditions, or prove that material identity is the missing variable: stream geometry, travel time, flow history beyond these windows, and other visible in-pour state could matter.

For a systematic descriptive check, pairs were required to differ by at most 1 pp in receiver level and 10 pp/s in each selected rate window, with both receiver levels between 20% and 46%. These are comparison filters, not manufactured success tolerances. At nominal boundaries there are five cross-setting pairs satisfying all three windows, with absolute afterflow differences **0.26, 0.43, 1.39, 1.48, and 2.34 pp**. These pairs overlap in episodes and are not independent samples. Exact differences and every mask variant are exported; the matched set changes with the boundary convention.

## Simple correction-rule diagnostic

I fitted small least-squares descriptions to the **20 balanced, executed feedback returns**, leaving one entire liquid setting out at a time. This is a retrospective diagnostic on four already-explored settings, not an untouched held-out benchmark, neural training, or a deployed controller. Window comparisons are exploratory.

| Rule for observed afterflow | Leave-one-setting-out MAE (pp) |
|---|---:|
| Constant afterflow across all stop levels | 4.97 |
| Receiver level alone | 1.52 |
| Level + last 0.05 s flow | 1.20 |
| Level + last 0.10 s flow | 1.19 |
| Level + last 0.20 s flow | **0.79** |
| Level + both 0.05 and 0.20 s flow | 0.84 |

The constant across levels is deliberately a basic reference: afterflow naturally changes across the 25–45% stop range. It must not be confused with the already successful **executed fixed-cutoff controller**, which achieved 1.06 pp final-dose error at cutoff 35%. Level-only and level-plus-flow are the more informative offline comparisons.

Across all 48 primary returns, the level-plus-0.20-second-flow rule has 1.24 pp error; on the 32 nominal-boundary returns with pre-return levels 20–46%, it has 0.84 pp error. The balanced 20-return result is therefore not obtained by counting deterministic repeats as new samples. It also does not cover every phase equally well, especially low-flow/saturation states.

**These errors are afterflow-prediction errors at observed return states, not executed dosing errors for a new controller.** I did not read a rollout at an earlier hypothetical cutoff and treat its final outcome as if the robot had returned there. No improvement in executed dose or cycle time has been demonstrated by these fitted rules.

![Observed afterflow, recent flow, and residuals](afterflow.png)

## Cup-mask sensitivity

For the setting-2 versus setting-50 pair at cutoff 45%:

| Receiver-mask change | Afterflow difference, setting 2 minus 50 (pp) | Interpretation |
|---|---:|---|
| Nominal | 1.39 | Similar receiver levels and all three rate windows |
| Full −1 mm | 1.39 | Similar states/rates retained |
| Full +1 mm | 1.30 | Similar states/rates retained |
| Side/rim −3.3 mm; floor unchanged | 1.48 | Similar states/rates retained |
| Full +3.3 mm | 1.22 | Similar states/rates retained |
| Full −3.3 mm | 2.60 | Conditional comparison breaks: short-window flow no longer comparable |

The level-plus-0.20-second-flow diagnostic MAE is 0.79 pp nominal, 0.82 pp at −1 mm, 0.81 pp at +1 mm, 0.76 pp at +3.3 mm, 1.22 pp for side/rim-only −3.3 mm, and 1.63 pp for full −3.3 mm.

Full inward erosion moves the floor boundary into the liquid and creates large apparent inward/outward crossings inside the receiver. On the feedback subset, apparent outward crossing rates reach 328 pp/s over 0.20 s, versus zero nominally. This exposes measurement instability, not actual observed cup leakage. It would be inappropriate either to claim the conditional result is robust to this mask or to interpret those artificial crossing rates as genuine incoming stream flow.

Consequently, **the requested strongest sensitivity gate is inconclusive**. The moderate residual is supported under the nominal, ±1 mm, expanded, and side/rim-only conventions; it is not established as a boundary-independent material effect.

![Actual RGB near the compared returns and at their endpoints](matched-renders.png)

The displayed pre-return RGB frames are the latest recorded images before each actual return; labels state both image and return times. Quantitative measurements use the 0.01-second geometry records, not these lower-rate display frames.

## Research implication

This audit does not justify reopening the separate non-pouring tilt-probe project. It also does not support a stronger claim that current level and a single recent-flow scalar explain everything.

The narrower hypothesis worth retaining is: **with feedback active, in-pour visual history might improve prediction of the remaining arrival after a stop command beyond a strong level/recent-flow rule.** The observed residual is modest, and the mask ambiguity prevents a clean go decision from these logs alone. I have stopped at the requested audit, without another grid or training launch.

If this direction is pursued later, the meaningful comparison is a fixed correction, a recent-flow correction, and a small temporal predictor using only RGB available before the actual decision. A separate tilt clip would need to beat the information already visible during pouring. Entire fluid settings must be held out, and the outcome must be **executed final-dose error at comparable cycle time**, not offline prediction error. Novelty would need to be distinguished from the prior afterflow prediction and visual feedback work identified in the research brief; this audit makes no novelty claim.

Repairing the stale probe frame or training a camera level estimator would address observation infrastructure, not establish the value of a separate material probe.

## Reproducibility and exports

- [Every completed return, every mask, and measured flow](returns.csv)
- [Matched-pair comparisons](matched_pairs.csv)
- [Correction-rule scores](scores.csv)
- [Per-setting diagnostic predictions](predictions.csv)
- [Detailed matched examples](examples.json)
- [Input manifest paths and SHA-256 hashes](input-manifests.json)
- [Excluded incomplete pour](excluded.json)

Reproduce locally with:

```sh
python liquid_pouring/scripts/afterflow_audit.py
python liquid_pouring/scripts/afterflow_analysis.py
```

The audit reads existing local logs and geometry only. Original reports and the closed campaign ledger are preserved.
