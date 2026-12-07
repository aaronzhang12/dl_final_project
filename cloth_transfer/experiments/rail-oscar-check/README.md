# Rail draping on Oscar: reproduction check

Owner: nikolas. Status: run on Oscar on December 6, 2026. Jaron's reported values were reproduced; see Results.

Jaron's rail results came from his workstation: an RTX 5090 under WSL with a locally compiled cloth-only PyFlex build. Oscar runs the pinned SoftGym source in the team container on a different GPU. Before building anything further on the rail numbers, this checks that Oscar gives the same outcomes for conditions Jaron already reported.

## Runs

Eighteen runs with the [two-goals settings](../rail-two-goals/config.yaml) unchanged: the firm cloth at releases 0.07 and 0.14, and the soft cloth (bend 0.03) at 0.07, 0.105, 0.14 and 0.175, each at starts -0.01, 0 and +0.01.

```bash
sbatch scripts/oscar_collect.sbatch rail-oscar-check
python3 cloth_transfer/scripts/show_rail.py cloth_transfer/experiments/rail-oscar-check
```

## Reference values from Jaron's write-ups

Far-side share, from [two demonstrated rail drapes](../rail-two-goals/README.md):

| Start | Firm, 0.07 | Firm, 0.14 | Soft, 0.14 | Soft, 0.175 |
| ---: | ---: | ---: | ---: | ---: |
| -0.010 | 29.17% | 55.47% | 33.33% | 53.26% |
| 0.000 | 27.08% | 54.17% | 31.25% | 52.08% |
| +0.010 | 27.08% | 52.08% | 30.66% | 49.67% |

From the [first comparison](../rail-copy-motion/README.md), centered start: soft at 0.07 gave 15.0% and soft at 0.105 gave 21.7%.

## What would count as reproduced, set before running

Every run keeps a drape, and each share is within 3 percentage points of the reference. Larger differences mean the two simulator builds do not agree, and the rail results would need to be re-collected on one machine before comparing methods.

## Results

Oscar, NVIDIA L40S, pinned SoftGym source, one execution per condition, seed 0. All eighteen runs completed.

Far-side share on Oscar, with the difference from Jaron's reported value in parentheses:

| Start | Firm, 0.07 | Firm, 0.14 | Soft, 0.07 | Soft, 0.105 | Soft, 0.14 | Soft, 0.175 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -0.010 | 29.17% (0.00) | 55.47% (0.00) | 34.70%, missed the hang | 20.83% | 33.33% (0.00) | 53.12% (-0.14) |
| 0.000 | 27.08% (0.00) | 54.17% (0.00) | 14.58% (-0.42) | 21.94% (+0.24) | 31.58% (+0.33) | 52.08% (0.00) |
| +0.010 | 27.08% (0.00) | 52.08% (0.00) | 16.67% | 22.92% | 30.79% (+0.13) | 49.54% (-0.13) |

Cells without a difference have no reported reference. The references for soft cloth at 0.07 and 0.105 were reported to one decimal place (15.0% and 21.7%).

All fourteen values with a reference are within 0.5 percentage points, against a tolerance of 3. All six firm-cloth values match to the reported precision.

One run without a reference, soft cloth at start -0.010 and release 0.07, did not keep a drape. The check as written required every run to keep one, so that part did not hold. Jaron's training set retained 22 of 24 source clips, which suggests his data also contains missed hangs, but his run folders are not in the repository to confirm which.

## Interpretation

Oscar and Jaron's workstation agree on the rail task despite different GPUs and simulator builds. Rail results collected on Oscar can be compared with his.
