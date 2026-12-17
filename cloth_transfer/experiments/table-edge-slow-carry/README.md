# Table-edge placement: slower carry

Owner: nikolas. Status: run on Oscar on December 6, 2026. A slower carry did not fix the task; see Results.

The [first sweep](../table-edge-release-sweep/README.md) did not give a usable task: the cloth sprang back toward the table edge after release, and the release distance barely changed the result. Every carry there took 1.2 seconds, so longer carries were faster. This repeats the same ten conditions with one change, a 2.4 second carry, to test whether carry speed caused the spring-back.

## What is new

- `trajectory.duration` is 2.4 in the [base settings](config.yaml). Nothing else differs from the first sweep.
- The simulator now also saves the cloth at the moment of release. The [results table script](../../scripts/show_rail.py) reports the share on the table at release and how far the cloth is stretched along the carry direction, next to the settled share. That separates where the cloth was placed from how far it moved afterwards.

## Runs

Ten runs: bend stiffness 1.0 and 0.03, releases 0.14 to 0.28, centered start.

```bash
sbatch scripts/oscar_collect.sbatch table-edge-slow-carry
python3 cloth_transfer/scripts/show_rail.py cloth_transfer/experiments/table-edge-slow-carry
```

## What would count as a usable task, set before running

On the firm cloth, at least three releases stay on the table with settled shares at least 8 percentage points apart from each other, and the settled share rises with release distance. If that holds, apply the first sweep's rule for comparing firm and soft cloth. If stretch at release stays well above 1.00 for the longer releases, the cloth is being dragged taut over the edge regardless of speed, and the fix is geometric (a lower table or a shorter release range), not a slower carry.

## Results

Oscar, NVIDIA L40S (the first sweep ran on a Quadro RTX 6000), one execution per condition, seed 0. All ten runs completed.

| Bend | Release | Share on table at release | Stretch at release | Share settled |
| ---: | ---: | ---: | ---: | ---: |
| 1.0 | 0.140 | 52.08% | 1.01 | 52.08% |
| 1.0 | 0.175 | 54.17% | 1.02 | 54.17% |
| 1.0 | 0.210 | 55.27% | 1.07 | 51.04% |
| 1.0 | 0.245 | 56.25% | 1.12 | 35.42% |
| 1.0 | 0.280 | 56.25% | 1.18 | 0.00%, fell off |
| 0.03 | 0.140 | 47.92% | 1.02 | 47.92% |
| 0.03 | 0.175 | 47.92% | 1.06 | 47.92% |
| 0.03 | 0.210 | 48.18% | 1.12 | 43.75% |
| 0.03 | 0.245 | 52.08% | 1.17 | 35.42% |
| 0.03 | 0.280 | 52.08% | 1.23 | 6.38% |

Stretch is the mean spacing between neighbouring particles along the carry direction, relative to the rest spacing. Within a run the most stretched column of the mesh reached 1.47 at the longest release.

The usability test failed. Settled shares on the firm cloth do not rise with release distance, and they match the faster first sweep to within about 5 points.

## Interpretation

Carry speed was not the cause. At release, the share of cloth on the table is nearly the same for every release distance (52% to 56% firm, 48% to 52% soft), while stretch rises steadily with distance. The cloth bends over the table's sharp edge early in the carry and then does not slide back up over it, so moving the grippers farther stretches the cloth between the edge and the grippers. On release the stretch relaxes and the cloth pulls back toward the edge, far enough to fall at the longest release. Stretch of 12% to 47% is not cloth-like, so this is a limit of how the simulator handles cloth pulled around a sharp box edge, not a property of the task. The [rounded-edge experiment](../table-edge-rounded-lip/README.md) tests that directly.
