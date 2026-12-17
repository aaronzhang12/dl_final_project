# Rail draping: choosing the release after watching the pickup

Owner: nikolas. Status: trained and tested on December 7, 2026.

Can a model that only watches the new cloth being lifted and held choose a rail release as well as a model that is told the stiffness, and better than one release fixed per goal? The data are the 960 drapes in [rail-pickup-video-data](../rail-pickup-video-data/README.md): 32 training, 8 validation and 8 test stiffness values, split by value.

## Task

A task is a test cloth, a start offset and one of two goals. The goal is the far-side share the firm cloth reached at the same start with release 0.07 or 0.14 (27.5% and 53.5% on average). A method picks one of four releases. Its score is the miss of the drape that was actually simulated for that cloth, start and release, in percentage points. Eight test cloths, five starts and two goals give 80 tasks.

## Methods

Every learned model predicts, for each of the four releases, the far-side share and whether the cloth stays on the rail. The release with the lowest predicted miss for the goal is chosen. The models never see the goal during training.

- **Copy:** the demonstration's release.
- **Best fixed release per goal:** chosen on the training cloths by the existing [fixed-release fit](../../src/cloth_transfer/evaluation/fixed_release.py). It picked 0.105 for the first goal and 0.175 for the second.
- **CNN on pickup frames:** ten grayscale 96-pixel frames from the lift and hold, before the release is chosen. Four convolution layers and a 64-unit layer, 539,048 parameters, trained from scratch. [Model](../../src/cloth_transfer/models/pickup_net.py).
- **PCA and a small network on the same frames:** eight components, then the 16- and 8-unit network used in the earlier rail policy.
- **Network told the stiffness and start:** a 4,872-parameter network on the log bending stiffness and the start offset. This is the privileged reference.
- **Best of the four releases:** chosen after seeing every outcome. No method can do better with these four releases.
- **Control, CNN shown another cloth's pickup:** the same trained CNN given the pickup of the test cloth four places away in the stiffness list, at the same start.

The two networks were trained with five seeds each for 150 epochs, keeping the epoch with the lowest validation loss. Settings are in the [design](design.json) and were not changed after the first validation run. The test stage was run once.

```bash
python3 cloth_transfer/scripts/learn_pickup.py cloth_transfer/experiments/rail-pickup-network train
python3 cloth_transfer/scripts/learn_pickup.py cloth_transfer/experiments/rail-pickup-network test
```

## Results

Mean miss in percentage points. For the two networks, the mean over five seeds with the range across seeds.

| Method | Validation cloths (80 tasks) | Test cloths (80 tasks) | Missed hangs on test |
| --- | ---: | ---: | ---: |
| Copy the demonstrated release | 11.96 | 12.15 | 8 |
| Best fixed release per goal | 5.86 | 5.49 | 0 |
| PCA and a small network on pickup frames | 3.61 | 3.83 | 0 |
| CNN on pickup frames | 3.81 (3.61 to 4.17) | 4.05 (3.80 to 4.56) | 0 |
| Network told the stiffness and start | 3.66 (3.61 to 3.76) | 3.81 (3.79 to 3.84) | 0 |
| Best of the four releases | 3.58 | 3.77 | 0 |
| Control: CNN shown another cloth's pickup | not run | 9.68 (9.08 to 10.56) | 2 to 4 per seed |

Paired differences on the test tasks, with 95% bootstrap intervals over tasks (seed-averaged per task):

- CNN minus best fixed release: -1.44 (-2.26 to -0.69).
- CNN minus the network told the stiffness: +0.23 (+0.12 to +0.36).
- CNN minus PCA and a small network: +0.22 (+0.10 to +0.35).
- CNN minus the same CNN shown another cloth's pickup: -5.64 (-6.84 to -4.47).

By test cloth, the fixed release is within 0.3 points of the best of the four releases on the six softer cloths (bend 0.035 to 0.33). The gain comes from the two firmest test cloths: at bend 0.51 the fixed release misses by 8.6 and the CNN by 5.6, and at bend 0.80 by 11.4 and 2.3.

The start offset does not explain the gain. A fixed release fitted separately for each goal and start on the training cloths picks the same two releases at all five starts and also scores 5.49. Choosing in hindsight one release per goal and test cloth, shared by all five starts, scores 3.81, against 3.77 when the start is also used. Across the three longer releases, the far-side share moves by 2 to 7 points across starts and by 17 to 21 points across cloths. This check was computed from the saved outcomes after the test stage.

## Interpretation

Watching the cloth hang is enough. The models that see the pickup come within about a quarter of a point of the model told the stiffness, and within 0.3 of the best any method could do with four releases. Showing the CNN a different cloth's pickup more than doubles its miss, so it is using the cloth's appearance and not only the goal.

A deep network is not needed for this. The small PCA model matches or slightly beats the CNN.

The fixed release is strong for most cloths. Stiffness values were spaced evenly on a log scale, so most cloths are soft and the fixed release suits them; it fails on the firm ones. A different mix of cloths would change the size of the gap.

## Limits

- Only bending stiffness varies. Stretch, shear and mass are fixed.
- One simulated drape per condition.
- Four candidate releases. The remaining miss of 3.8 points is set by that grid.
- The pickup comes from the same episode as the drape, so no extra interaction with the cloth is used.
- Test outcomes were on disk during development. They were not read by the training stage, and the test stage was run once after settings were fixed.
