# Choosing a rail release on eight held-out cloths

A single hanging image gave the lowest mean error among the predictors. The robot missed the requested overhang by **4.73 percentage points** on average, compared with 13.84 for a fixed release per goal and 6.96 when we added lift and pull videos.

## Results

We used two materials for [checkpoint selection](../rail-target-probes/README.md) and eight new materials for testing. Each material had two goals (27% and 54% overhang) and two simulator repeats. This gave **8 validation decisions and 32 test decisions** per method. The two training seeds faced the same decisions.

| Release selection | Validation error (pp) | Test error (pp) | Best release chosen on test | Missed hangs on test |
| --- | ---: | ---: | ---: | ---: |
| Fixed release per goal | 10.51 | 13.84 | 12.5% | 2/32 |
| DINOv2 + MLP, hanging still | 2.29 | 4.73 | 68.8% | 0/32 |
| DINOv2 + MLP, still and pooled clips | 3.74 | 6.96 | 48.4% | 0/32 |
| Hindsight, best of six | 1.81 | 3.91 | 100% | 0/32 |

Error is the mean absolute difference between requested and achieved overhang, in percentage points. All decisions enter the mean. Missed hangs are counted separately per run. We averaged the learned methods' errors and selection rates across seeds before rounding. [Validation scores](../rail-target-probes/results.json) · [Test scores, per-material results and individual choices](results.json)

| Predictor | Seed 0 error (pp) | Seed 1 error (pp) | Best choices, seed 0 | Best choices, seed 1 |
| --- | ---: | ---: | ---: | ---: |
| Hanging still | 4.89 | 4.56 | 21/32 | 23/32 |
| Still and pooled clips | 7.87 | 6.04 | 14/32 | 17/32 |

For the 27% goal, adding the clips changed 12 of 16 releases on seed 0 and 11 of 16 on seed 1. Every change moved the release closer to the rail and increased the error. For the 54% goal, both models chose the same release on 13 of 16 decisions on seed 0 and all 16 on seed 1.

## Test design

We froze four trained predictors and the training-selected defaults (0.070 for 27%, 0.140 for 54%) before collecting test data. The [locked design](design.json) records the checkpoint hashes, six release distances, goals, repeats and scoring rule. The test crosses two stretch settings (0.35, 0.65) with four bending settings (0.045, 0.11, 0.27, 0.67). Each pair has equal weight. This tests interpolation under the original camera, simulator and goals.

We simulated all six releases for each material and repeat, giving 96 drapes. Each settled drape can be scored against both goals. We also recorded one lift and one pull per material. Every candidate for a given material and repeat shared the same pre-carry image.

The [evaluator](evaluate.py) first reproduces the validation choices. It records every test prediction before scoring the selected releases. The hindsight comparison then chooses the release with the highest measured quality, which subtracts a penalty of 1 for a missed hang from negative absolute fractional error. Each test decision had a unique best release. The best-release counts are a secondary analysis for the report.

## Reproduce locally

Jaron ran this experiment from `08045ba` with the held-out scripts and local changes to the shared collector and manifest builder. The [experiment record](provenance.json) identifies the shared simulator configuration and output directory.

From the repository root, use the [original WSL setup](../rail-target-probes/README.md#reproduce-locally). The run requires the original four local checkpoints, feature cache, reference code and DINOv2 weights. To check checkpoint hashes and validation choices before evaluating the test materials, run

```bash
exp=cloth_transfer/experiments/rail-held-out
base="$HOME/.local/share/cloth-rail-pilot"
learn="$base/dino-env/bin/python"
PYTHONPATH= "$learn" "$exp/evaluate.py" --audit-only
```

For fresh collection, run the following command inside the same simulator environment block used for the original collector, with `RAIL_NATIVE_PROJECT` set to the staged SoftGym project.

```bash
/usr/bin/python3 cloth_transfer/experiments/rail-held-out/run.py --workers 2
```

With the recorded simulations available, rebuild the manifests and score the frozen models.

```bash
PYTHONPATH=cloth_transfer/src "$learn" "$exp/run.py" --prepare
PYTHONPATH= "$learn" "$exp/evaluate.py" --dino "$base/dino"
```

Compare `cloth_transfer/runs/rail-held-out-interior-v1/results.json` with the [published results](results.json).
