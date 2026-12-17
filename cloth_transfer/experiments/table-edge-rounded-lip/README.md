# Table-edge placement: rounded edge

Owner: nikolas. Status: run on Oscar on December 6, 2026. The rounded edge did not make the task usable; see Results.

The [slower carry](../table-edge-slow-carry/README.md) showed that the cloth catches on the table's sharp edge. Once it has bent over the edge it does not slide back up, so carrying farther stretches it instead of laying more of it on the table. The cloth does slide over the rail in the rail experiments, and the rail is a round bar. This repeats the slower-carry conditions with one change: a round lip of radius 0.015, the rail's radius, along the table's near top edge.

## What is new

`table_edge_radius` is 0.015 in the [base settings](config.yaml). The simulator sets the table box back by that amount and adds a capsule along the edge, flush with the top. The edge position and top height used for scoring are unchanged.

## Runs

Ten runs: bend stiffness 1.0 and 0.03, releases 0.14 to 0.28, centered start, 2.4 second carry.

```bash
sbatch scripts/oscar_collect.sbatch table-edge-rounded-lip
python3 cloth_transfer/scripts/show_rail.py cloth_transfer/experiments/table-edge-rounded-lip
```

## What would count as a usable task, set before running

The same test as the slower carry: on the firm cloth, at least three releases stay on the table with settled shares at least 8 percentage points apart, rising with release distance, and stretch at release stays near 1.00. If that holds, apply the first sweep's rule for comparing firm and soft cloth.

## Results

Oscar, NVIDIA L40S, one execution per condition, seed 0. All ten runs completed.

| Bend | Release | Share on table at release | Stretch at release | Share settled |
| ---: | ---: | ---: | ---: | ---: |
| 1.0 | 0.140 | 50.00% | 1.00 | 50.00% |
| 1.0 | 0.175 | 54.17% | 1.02 | 52.08% |
| 1.0 | 0.210 | 56.25% | 1.06 | 50.00% |
| 1.0 | 0.245 | 58.79% | 1.10 | 29.17% |
| 1.0 | 0.280 | 61.33% | 1.15 | 0.00%, fell off |
| 0.03 | 0.140 | 47.27% | 1.02 | 47.27% |
| 0.03 | 0.175 | 50.00% | 1.06 | 47.92% |
| 0.03 | 0.210 | 52.08% | 1.10 | 43.75% |
| 0.03 | 0.245 | 54.17% | 1.15 | 0.00%, fell off |
| 0.03 | 0.280 | 54.62% | 1.21 | 0.00%, fell off |

The usability test failed again. On the firm cloth the settled share stays near 50% for the three shortest releases and then drops.

## Interpretation

The rounded edge helped a little. Over the release range, the share on the table at release now rises by 11 points on the firm cloth, against 4 with the sharp edge, and stretch is slightly lower. That is still far from the 47 points that laying the cloth down without stretch would give, so most of the extra carry distance still goes into stretching the cloth. The sharp edge was a contributor, not the cause.

Three configurations have now given the same picture: with this approach, where the cloth is hung in front of the table and pulled up over its edge along a low path, release distance does not control how much cloth ends on the table. The rail motion differs in that the grippers pass over the support and descend on the far side, and there release distance does control the outcome ([Oscar check](../rail-oscar-check/README.md)). A table-like task would need that kind of motion, for example draping over a flat-topped beam. The front-approach table task is parked here.
