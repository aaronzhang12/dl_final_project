# An extra RGB probe before a cloth half-fold

[How AdaFold works and where the probe belongs](METHOD.md) · [One actual episode](results/episode.png)

## Results

All nine material settings were each held out once. The simulator executed six scored continuations and the reference triangle per setting, totaling 63 distinct fold runs. Each neural comparison used three paired initializations. These are nine material settings with repeated analyses of their trajectories.

| Motion selection | Mean executed fold IoU |
|---|---:|
| Reference triangular path | 0.416 |
| Best shared continuation chosen on the eight source settings | 0.671 |
| Feedback lookup using the observed opening | 0.671 |
| Same lookup with the probe clip | 0.671 |
| Small learned dynamics model using fold feedback | 0.586 |
| Same learned architecture trained with an ordered RGB probe | 0.628 |
| Trained probe model given a different cloth's clip at test time | 0.621 |
| Trained probe model given the mean source clip in feature space | 0.603 |
| Best of the six in hindsight, separately for each material | 0.689 |

Providing the clip increased the neural model's score by 0.043 relative to its matched architecture. The paired gains were 0.060, 0.026 and 0.042 across the three initializations. Swapping only the target clip for each of the eight source clips and averaging retained most of this improvement. The correct clip exceeded the wrong-clip average by 0.008. The first-step moving-half point error averaged 2.14 mm with fold feedback and 2.21 mm with the probe. The results provide weak evidence that the distinctive response of the target material improves fold selection.

The shared rule selected the 4 cm apex, 6 cm inward motion in all nine splits. It was best on six settings. In the setting with elastic and bending coefficients both equal to 20, that motion scored 0.175, while the 8 cm inward arc reached 0.318. Holding elasticity at 20 and increasing bending to 100 reversed this comparison to 0.802 versus 0.713. The reversal is real in this simulation. About 86% of the total possible gain over the shared rule in the six-action library came from the (20, 20) setting.

The paper's triangular score was 0.41 on its own simulated material sample. Our 0.416 provides a check on the task setup. The paper's full feedback controller used a larger action search and replanned repeatedly. Its published 0.78 belongs to that different evaluation. [AdaFold Table II](https://arxiv.org/html/2403.06210v2#S7) · [Per-cloth outcomes](results/summary.json) · [Per-seed neural results and clip swaps](results/learned.json)

## What the pilot tested

The fixed task is AdaFold's adjacent-corner half-fold of a flat, 20 cm square. The headless scene uses the authors' 625-vertex cloth, plane, soft-body settings, corner grasp, gripper stepping, release timing and 1 cm occupancy grid. The simulation engine is their specified PyBullet 3.0.9 fork. The RGB view uses one fixed oblique camera and a constant cloth color. All simulated cloths share the same size, mass, friction, damping, appearance and starting pose. The nine settings cross elastic and bending coefficients from three values each, 20, 60 and 100. These are simulator coefficients.

For each setting, a separate interaction grasps the midpoint of the near edge, raises it by 6 cm and lowers it in place. The final downward command stops at the controller's 1 cm gripper-height floor. The camera records 12 frames at 224 × 224. The simulator repeats the clip as a numerical repeatability check. Only one clip is supplied to a model. Each scored fold starts from a fresh reset. As a calibration check, a separate fold follows the released controller's triangular waypoint design with an 8 cm apex.

Each experimental fold starts with the released 1 cm corner lift followed by one common move, 1.2 cm toward the destination and 1.8 cm upward. Then the controller chooses among six continuations. All end at the same target corner. The apex is either 4, 8 or 12 cm above the table, and either on the original left-edge line or 6 cm inward. Every option was physically simulated from the same opening. Looking up a selected option's recorded final IoU therefore scores what happened when that motion was actually executed. Only the retrospective best-of-six calculation sees the held-out option outcomes when choosing.

## Two comparisons from the same executions

**Can source experience transfer between these cloths?** Withhold one entire setting and train on the other eight. The shared baseline chooses the best source-average action. The feedback lookup uses the shape changes seen during grasp and opening to find three similar source cloths, then averages their six recorded outcomes with inverse-distance weights. Its paired variant also uses the RGB clip, resized to 48 × 48. Both groups of distances are normalized by the median pairwise distance on the source set, then averaged. A separate calculation forecasts the opening deformation using only evidence available before that opening.

**Can a visual representation improve a dynamics-based choice?** Two identically initialized compact neural networks learn one-step cloth dynamics on the same source folds. Geometry is compressed to 16 principal components fitted on source shapes. Both models see the current geometry, its last change, gripper position and proposed three-dimensional movement. On the probe arm, differences from the flat RGB frame are resized to 32 × 32, projected into eight source-fitted visual components, and passed in time order through an eight-unit GRU. The matched arm sees zeros through the same branch. A two-hidden-layer network with 64 units per layer predicts the change in shape. The training target is the observed next shape. Simulator material coefficients never enter either network. There are 200 full-batch training updates per model, with three paired initializations per withheld setting.

At the decision point each model imagines the six scripted continuations step by step. For each, it reconstructs the pre-release mesh and computes predicted overlap. It chooses the highest-ranked motion and receives that motion's **actual post-release IoU**. The network receives imagined states after the shared opening. AdaFold itself would read a new real observation and replan after *every* step. This single-decision pilot also uses a compressed full mesh and a terminal cost. It tests the proposed information pathway cheaply and leaves the full PointNet++/MPPI comparison open.

## Reproduce

Use the [AdaFold release](https://github.com/albiLo17/Adafold/tree/a517a4850f8fcd8caebee48bb2ce30d47ee615c9) in `upstream/` and the [authors' PyBullet fork](https://github.com/Zackory/bullet3/tree/a3804acdaf21f535ffa37d4045f7432e21955b11). The pilot needs Python, NumPy, SciPy, Pillow, PyTorch, scikit-learn and Matplotlib. The local simulation used an optimized native build. Building this old fork on Apple Silicon required including `stdio.h` during compilation and changing `trt.derived()` to `trt` in the bundled Eigen `Transpositions.h` line 387. The cloth and contact solver source was unchanged.

```sh
python pilot.py --workers 4
python analyze.py
python learned_pilot.py
python figure.py
```

Run these commands in this folder with the PyBullet extension on the Python path for the first command. The saved physical rollouts also allow the analyses and the figure to run independently of PyBullet. [Physical scene and candidate definitions](pilot.py) · [Source-experience comparison](analyze.py) · [Neural dynamics comparison](learned_pilot.py)
