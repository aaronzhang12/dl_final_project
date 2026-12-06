# Two demonstrated rail drapes

Jaron tested whether changing the source release from 0.070 to 0.140 produces a distinct second goal. The first demonstration left a short overhang. The second was intended to hang roughly evenly. The fixed correction for the second goal moved the target release from 0.140 to 0.175.

## Runs

The [collection script](../../scripts/collect_rail.py) combines the [base settings](config.yaml) and the [experiment design](design.json). Run from the repository root in Ubuntu with the local WSL SoftGym launcher installed.

```bash
python3 cloth_transfer/scripts/collect_rail.py cloth_transfer/experiments/rail-two-goals
```

The RTX 5090 ran FleX in the existing cloth-only SoftGym build. Mesa rendered 240-pixel frames every ten steps. Seed 0, one physical execution per condition, branch `jaron/cloth-rail-pilot` at `a9fd0ea` with the local draping and matched-start implementation plus this experiment. The twelve manifests and browser replays live in the [local output folder](../../runs/20261130T185745463772Z-jaron-rail-two-goals-72eb706d).

## Results

Each percentage is the share of settled particles beyond the center of the rail. Each error compares the soft cloth with the *second* firm demonstration at the same starting position.

| Start | Firm, first goal | Firm, second goal | Soft, copy | Soft, adjusted | Copy error | Adjusted error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| −0.010 | 29.17% | 55.47% | 33.33% | 53.26% | 22.14 pp | 2.21 pp |
| 0.000 | 27.08% | 54.17% | 31.25% | 52.08% | 22.92 pp | 2.08 pp |
| +0.010 | 27.08% | 52.08% | 30.66% | 49.67% | 21.42 pp | 2.41 pp |

All twelve runs retained a drape by the [settled-geometry check](../../src/cloth_transfer/evaluation/rail.py). Within each row the four initial mesh hashes matched, and the second demonstration and its copy used identical gripper commands. The two goals differed by at least 25 percentage points at every start. The fixed correction worked at all three starts for the second goal.

At the centered start, watch the [short overhang](../../runs/20261130T185745463772Z-jaron-rail-two-goals-72eb706d/wsl-drape-20261130T185812488542081Z/index.html), [near-even demonstration](../../runs/20261130T185745463772Z-jaron-rail-two-goals-72eb706d/wsl-drape-20261130T185820428898020Z/index.html), [soft copy](../../runs/20261130T185745463772Z-jaron-rail-two-goals-72eb706d/wsl-drape-20261130T185857345745400Z/index.html), and [soft correction](../../runs/20261130T185745463772Z-jaron-rail-two-goals-72eb706d/wsl-drape-20261130T185904696865535Z/index.html).
