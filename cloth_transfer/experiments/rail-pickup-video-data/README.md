# Rail draping: data for a model that watches the pickup

Owner: nikolas. Status: collected on Oscar on December 6, 2026. The comparison is in [rail-pickup-network](../rail-pickup-network/README.md).

Jaron's stiffness-aware model is told the bending stiffness of both cloths. The next question is whether a network can get the same benefit from watching the new cloth. Every run begins with the same lift and hold before the release is chosen, and firm and soft cloth look different while hanging: in the [Oscar check](../rail-oscar-check/README.md) frames, the firm cloth hangs flat and the soft cloth sags between the grippers. This experiment collects the data to train and test such a network. It contains no model.

## Design

- 48 bending stiffness values, evenly spaced on a log scale from 0.03 to 1.0. The [design](design.json) assigns 32 to training, 8 to validation and 8 to test. The split is by stiffness value, so no test cloth is seen in training.
- 5 start offsets from -0.01 to +0.01 and the rail experiments' 4 releases: 960 drapes.
- 128-pixel frames every 10 steps, which gives 30 lift and hold frames per run.
- Runs that share a cloth and start have identical pickups, so there are 240 distinct pickup clips, 160 of them for training.
- Stretch, shear and mass are fixed, as in the rail experiments. Only bending stiffness varies.

## Runs

About 5.5 seconds per drape on Oscar, so roughly an hour and a half. Collection resumes where it stopped if the job is resubmitted.

```bash
sbatch --time=03:00:00 scripts/oscar_collect.sbatch rail-pickup-video-data
python3 cloth_transfer/scripts/show_rail.py cloth_transfer/experiments/rail-pickup-video-data
```

## Planned comparison, set before collecting

On the 8 test cloths, for both reference goals and all 5 starts (80 tasks), compare the mean miss of:

1. the best fixed release per goal, chosen on the training cloths;
2. a network that sees the test cloth's pickup frames;
3. a model that is told the stiffness.

The test cloths' outcomes are not to be used for any model or setting choice.

## Results

All 960 drapes completed. 49 missed the hang, all at the shortest release (0.07): 33 on training cloths, 8 on validation cloths and 8 on test cloths. On the firm reference cloth, the two demonstrated goals average 27.5% and 53.5% far-side share over the five starts.
