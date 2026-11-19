# Executed placement results

Positive paired differences favor the observed policy. Brackets give 95% intervals from 10,000 stratified exterior bootstrap draws. The validation-selected no-probe comparator was **shared**.

| Information and encoder | Gain over no-probe (mm) | Pose error (mm) | Center error (mm) | Success |
|---|---:|---:|---:|---:|
| shared | reference | 34.33 | 28.16 | 21.2% |
| image | -3.15 [-4.21, -1.82] | 37.48 | 33.32 | 18.4% |
| static-tray | -3.64 [-4.75, -2.28] | 37.98 | 34.11 | 17.3% |
| static-nudge | -3.32 [-4.39, -1.97] | 37.65 | 33.74 | 17.7% |
| static-both | -3.43 [-4.53, -2.06] | 37.76 | 33.73 | 17.6% |
| pooled-tray | -2.98 [-4.06, -1.67] | 37.31 | 33.29 | 18.8% |
| pooled-nudge | +6.77 [+5.43, +8.32] | 27.56 | 24.86 | 32.5% |
| pooled-both | +8.04 [+6.39, +10.08] | 26.29 | 23.59 | 36.4% |
| ordered-tray | -4.14 [-5.29, -2.80] | 38.47 | 34.76 | 16.9% |
| ordered-nudge | +9.77 [+8.61, +11.05] | 24.56 | 21.65 | 44.1% |
| ordered-both | +9.80 [+8.56, +11.19] | 24.53 | 21.60 | 43.5% |
| shuffle-tray | -3.38 [-4.48, -2.06] | 37.71 | 33.83 | 17.7% |
| shuffle-nudge | +9.18 [+7.51, +11.29] | 25.15 | 22.45 | 40.3% |
| shuffle-both | +9.22 [+7.59, +11.36] | 25.11 | 22.09 | 40.8% |
| tracked-tray | -1.32 [-2.16, -0.27] | 35.65 | 30.32 | 20.8% |
| tracked-nudge | +9.29 [+7.81, +11.26] | 25.04 | 21.45 | 40.7% |
| tracked-both | +9.61 [+8.11, +11.44] | 24.72 | 21.07 | 42.6% |

## Which observation supplied the gain?

| Paired comparison (first error minus second) | Difference (mm) |
|---|---:|
| shared minus ordered-tray | -4.14 [-5.29, -2.80] |
| shared minus ordered-nudge | +9.77 [+8.61, +11.05] |
| ordered-nudge minus ordered-both | +0.03 [-0.38, +0.44] |
| ordered-tray minus ordered-both | +13.94 [+12.99, +14.89] |
| pooled-nudge minus pooled-both | +1.27 [+0.54, +2.05] |
| tracked-nudge minus tracked-both | +0.32 [-0.11, +0.73] |
| static-tray minus ordered-tray | -0.50 [-0.92, -0.08] |
| static-nudge minus ordered-nudge | +13.09 [+12.25, +13.92] |
| static-both minus ordered-both | +13.23 [+12.45, +14.01] |

## Does order improve the decision?

| Clips | Pooled minus ordered (mm) | Tracked minus ordered (mm) | Shuffled minus ordered (mm) |
|---|---:|---:|---:|
| tray | -1.17 [-1.36, -0.97] | -2.82 [-3.68, -2.03] | -0.76 [-0.91, -0.62] |
| nudge | +3.00 [+2.53, +3.43] | +0.48 [-0.50, +1.25] | +0.59 [-0.35, +1.28] |
| both | +1.76 [+0.92, +2.45] | +0.19 [-0.57, +0.89] | +0.58 [-0.35, +1.25] |

## Family and friction comparisons

Paired gain over the no-probe comparator in mm, equally weighted across exteriors.

| Policy | Box | Cylinder | Triangle | Chamfered | Low friction | High friction |
|---|---:|---:|---:|---:|---:|---:|
| image | -1.59 | -7.30 | -2.70 | -1.00 | -4.63 | -1.67 |
| static-tray | -2.54 | -6.41 | -3.74 | -1.87 | -5.30 | -1.99 |
| static-nudge | -2.13 | -5.98 | -3.67 | -1.48 | -4.76 | -1.87 |
| static-both | -2.13 | -7.44 | -2.60 | -1.54 | -5.08 | -1.78 |
| pooled-tray | -1.53 | -6.64 | -2.50 | -1.23 | -5.29 | -0.66 |
| pooled-nudge | +3.81 | +8.39 | +9.91 | +4.99 | +5.43 | +8.12 |
| pooled-both | +5.77 | +7.54 | +12.35 | +6.51 | +6.07 | +10.01 |
| ordered-tray | -2.47 | -8.07 | -4.26 | -1.77 | -6.72 | -1.56 |
| ordered-nudge | +7.90 | +7.06 | +14.66 | +9.48 | +8.04 | +11.50 |
| ordered-both | +7.78 | +8.99 | +12.93 | +9.51 | +8.45 | +11.15 |
| shuffle-tray | -2.31 | -6.31 | -3.18 | -1.70 | -5.56 | -1.20 |
| shuffle-nudge | +6.28 | +9.63 | +13.79 | +7.04 | +6.57 | +11.80 |
| shuffle-both | +6.78 | +9.41 | +12.05 | +8.64 | +7.57 | +10.88 |
| tracked-tray | -2.63 | -0.04 | -1.35 | -1.24 | -2.71 | +0.07 |
| tracked-nudge | +5.78 | +11.78 | +10.46 | +9.15 | +7.62 | +10.96 |
| tracked-both | +6.51 | +10.90 | +11.95 | +9.10 | +8.03 | +11.20 |

Family and friction intervals below are for the primary contrast. The JSON includes paired intervals and absolute scores for every model.

- box: +7.78 [+5.67, +9.97] mm
- cylinder: +8.99 [+6.10, +13.27] mm
- triangle: +12.93 [+10.58, +15.20] mm
- chamfered: +9.51 [+7.78, +11.36] mm
- low: +8.45 [+7.56, +9.34] mm
- high: +11.15 [+9.26, +13.46] mm

## Matched-load exchange

Each recipient keeps its task view, physics, friction, target and reset. The donor has the same exterior and the opposite fixed ballast sign.

| Input exchanged | Wrong minus correct (mm) | Decisions that changed |
|---|---:|---:|
| pooled-tray | -0.01 [-0.08, +0.06] | 11.1% |
| pooled-nudge | +21.28 [+19.79, +22.76] | 87.7% |
| pooled-both | +22.77 [+21.04, +24.65] | 88.8% |
| ordered-tray | -0.04 [-0.12, +0.04] | 9.3% |
| ordered-nudge | +24.39 [+23.08, +25.65] | 92.8% |
| ordered-both | +23.11 [+21.60, +24.59] | 89.7% |
| tracked-tray | -0.09 [-0.37, +0.19] | 28.3% |
| tracked-nudge | +21.87 [+19.90, +24.28] | 88.1% |
| tracked-both | +22.26 [+20.46, +24.16] | 87.0% |
| ordered-both, only nudge exchanged | +23.09 [+21.57, +24.57] | — |
| ordered-both, only tray exchanged | -0.03 [-0.17, +0.11] | — |

All 80 test exteriors, 320 builds and 2,560 decisions per policy are included. Identical decisions share a physical execution on the same reset (8,555 distinct pushes).

[Validation and checkpoint hashes](freeze.json) · [All metrics and intervals](results.json) · [Chosen actions](decisions.csv.gz) · [Measured executions](executions.csv.gz)
